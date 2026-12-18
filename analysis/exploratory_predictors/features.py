#!/usr/bin/env python3
"""Exploratory: candidate predictors of model error for every fitted training subset.

For each element and each fit cut (selection_export; retentions 1, 2, 5, 10, 25 %, replicates
1-10, the ones the models were trained on) compute properties of the subset that need no
model fit:

  fill_<space>_{mean,q95,max}   nearest-neighbor distance from every atomic environment of the
                                full training set to the subset, in a per-atom descriptor space
                                (soap, behler, bispectrum, quests; z-scored features)
  fillS_<space>                 the same mean restricted to the atoms of the strained cells
  extrap_<space>                mean fraction of features for which a full-set atom lies outside
                                the per-feature range of the subset
  extrapany_<space>             fraction of full-set atoms with at least one feature outside
  vopt_<space>                  mean ridge prediction variance z^T (Z_S^T Z_S + lam I)^-1 z over
                                the full set, per-frame mean descriptor (V-optimality)
  ffill_<space>                 mean frame-level nearest-neighbor distance to the subset
  w1_E, w1_F                    Wasserstein distance between subset and full label distributions
  frange_out                    fraction of full-set force components outside the subset range
  fstd_ratio                    std of subset force components / full
  share_strained, n_classes, tv_comp   class composition of the subset

    python features.py <element> <out.csv>
"""
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from lsp import data, paths, selection

PERCENTS = [1, 2, 5, 10, 25]
NREP = 10
ATOMIC = ["soap", "behler", "bispectrum", "quests"]
FRAME = ["soap_mean", "behler_mean", "bispectrum_mean"]
SPACES = ["soap_mean", "behler_mean", "bispectrum_mean", "chimes", "chimes_fingerprint", "euler"]


def zscore(X):
    X = np.asarray(X, dtype=np.float64)
    sd = X.std(axis=0)
    keep = sd > 1e-12 * max(1.0, np.abs(X).max())
    return (X[:, keep] - X[:, keep].mean(axis=0)) / sd[keep]


def atomic(el, name, n_atoms):
    d = paths.results_dir(el, "descriptors")
    if name == "quests":
        X = np.load(d / "quests_atomic.npy")
    else:
        X = np.load(d / f"{name}_atomic.npz")["X"]
    assert X.shape[0] == n_atoms.sum(), (name, X.shape, n_atoms.sum())
    return zscore(X)


def frame_min_dist(X, off):
    """(n_atoms, n_frames): distance from atom i to the nearest atom of frame f."""
    X = X.astype(np.float32)
    sq = (X * X).sum(axis=1)
    out = np.empty((X.shape[0], len(off) - 1), dtype=np.float32)
    for a in range(0, X.shape[0], 2000):
        d2 = sq[a:a + 2000, None] + sq[None, :] - 2.0 * X[a:a + 2000] @ X.T
        out[a:a + 2000] = np.minimum.reduceat(d2, off[:-1], axis=1)
    return np.sqrt(np.maximum(out, 0.0))


def main(el, out):
    frames = data.load_frames(el)
    names, cat = data.categories(frames)
    n_atoms = np.array([f["num_atoms"] for f in frames])
    off = np.concatenate([[0], np.cumsum(n_atoms)])
    frame_of_atom = np.repeat(np.arange(len(frames)), n_atoms)
    strained = cat == names.index("Strained")
    atom_strained = strained[frame_of_atom]
    e_pa = np.array([f["outputs"]["energy"] / f["num_atoms"] for f in frames])
    forces = [np.asarray(f["outputs"]["forces"]).ravel() for f in frames]
    f_all = np.concatenate(forces)
    fmag = [np.linalg.norm(np.asarray(f["outputs"]["forces"]), axis=1) for f in frames]
    fmag_all = np.concatenate(fmag)
    f_lo = np.array([f.min() for f in forces]); f_hi = np.array([f.max() for f in forces])
    comp_full = np.bincount(cat, minlength=len(names)) / len(cat)

    A = {}
    for name in ATOMIC:
        t0 = time.time()
        X = atomic(el, name, n_atoms)
        D = frame_min_dist(X, off)
        lo = np.minimum.reduceat(X, off[:-1], axis=0); hi = np.maximum.reduceat(X, off[:-1], axis=0)
        A[name] = (X, D, lo, hi)
        print(f"[{el}] {name}: {X.shape} in {time.time() - t0:.0f} s", flush=True)
    F = {}
    for name in FRAME:
        Z = zscore(np.load(paths.results_dir(el, "descriptors") / f"{name}.npy"))
        ok = np.isfinite(Z).all(axis=1)
        Z = np.where(ok[:, None], Z, 0.0)
        dd = np.sqrt(np.maximum((Z * Z).sum(1)[:, None] + (Z * Z).sum(1)[None] - 2 * Z @ Z.T, 0))
        F[name] = (Z, dd)

    methods = ["random"] + [f"{s}-{sp}" for s in selection.SAMPLERS for sp in SPACES]
    rows = []
    for m in methods:
        sel = selection.load(el, m, "selection_export")
        for p, r, idx in selection.iter_cuts(sel):
            if p not in PERCENTS or r >= NREP:
                continue
            idx = np.asarray(idx)
            row = dict(element=el, method=m, percent=p, replicate=r + 1, n_frames=len(idx),
                       n_atoms=int(n_atoms[idx].sum()))
            for name, (X, D, lo, hi) in A.items():
                d = D[:, idx].min(axis=1)
                row[f"fill_{name}_mean"] = d.mean()
                row[f"fill_{name}_q95"] = np.quantile(d, 0.95)
                row[f"fill_{name}_max"] = d.max()
                row[f"fillS_{name}"] = d[atom_strained].mean() if atom_strained.any() else np.nan
                l, h = lo[idx].min(axis=0), hi[idx].max(axis=0)
                outside = (X < l - 1e-9) | (X > h + 1e-9)
                row[f"extrap_{name}"] = outside.mean()
                row[f"extrapany_{name}"] = outside.any(axis=1).mean()
            for name, (Z, dd) in F.items():
                row[f"ffill_{name}"] = dd[:, idx].min(axis=1).mean()
                G = Z[idx].T @ Z[idx]
                lam = 1e-3 * np.trace(Z.T @ Z) / Z.shape[1] * len(idx) / len(Z)
                row[f"vopt_{name}"] = np.einsum("ij,ij->i", Z @ np.linalg.inv(G + lam * np.eye(G.shape[0])), Z).mean()
            row["w1_E"] = wasserstein_distance(e_pa[idx], e_pa) / e_pa.std()
            row["w1_F"] = wasserstein_distance(np.concatenate([fmag[i] for i in idx]), fmag_all) / fmag_all.std()
            fs = np.concatenate([forces[i] for i in idx])
            row["frange_out"] = ((f_all < f_lo[idx].min()) | (f_all > f_hi[idx].max())).mean()
            row["fstd_ratio"] = fs.std() / f_all.std()
            row["erange_out"] = ((e_pa < e_pa[idx].min()) | (e_pa > e_pa[idx].max())).mean()
            comp = np.bincount(cat[idx], minlength=len(names)) / len(idx)
            row["share_strained"] = comp[names.index("Strained")]
            row["n_classes"] = int((comp > 0).sum())
            row["tv_comp"] = 0.5 * np.abs(comp - comp_full).sum()
            rows.append(row)
        print(f"[{el}] {m}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
