#!/usr/bin/env python3
"""Frame-level mean fill distance of every fitted training subset, in each of the six latent spaces.

For a subset S and a latent space (z-scored frame descriptors, as used for selection):
    ffill(S) = (1/N_frames) * sum_i min_{j in S} || z_i - z_j ||      over all training frames i
This is the frame analogue of the per-atom fill distance in features.py (Equation eq:fill).

Output: one row per (element, method, retention, replicate) for the fitted cuts (retentions 1-75 %,
replicates 1-10), then the paper-style median-level table (medians over replicates, log ratio to random,
error averaged as geometric mean over the four models), same procedure as correlate.median_level.

    python frame_fill.py <export csv dir> <out dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lsp import data, descriptors, paths, selection

HERE = Path(__file__).resolve().parent
ELEMENTS = ["Ni", "Cu", "Li", "Mo", "Si", "Ge"]
SPACES = ["soap_mean", "behler_mean", "bispectrum_mean", "chimes", "chimes_fingerprint", "euler"]
PERCENTS = [1, 2, 5, 10, 25, 50, 75]
NREP = 10
SAMPLER = {"FPS": "fps", "k-medoids": "kmedoids", "Leverage": "leverage"}
SPACE = {"SOAP": "soap_mean", "ACSF": "behler_mean", "Bispectrum": "bispectrum_mean", "ChIMES A-matrix": "chimes",
         "ChIMES fingerprint": "chimes_fingerprint", "Euler characteristic": "euler"}
ERR = ["E_MAE", "F_MAE", "C_err"]


def frame_dist(el, name):
    X = np.load(paths.results_dir(el, "descriptors") / f"{name}.npy")
    ok = np.isfinite(X).all(axis=1)
    Zp = descriptors.standardize(X[ok])
    Z = np.zeros((len(X), Zp.shape[1]))
    Z[ok] = Zp
    sq = (Z * Z).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * Z @ Z.T, 0.0))
    return D, ok


def features(el):
    D = {s: frame_dist(el, s) for s in SPACES}
    rows = []
    for m in ["random"] + [f"{s}-{sp}" for s in selection.SAMPLERS for sp in SPACES]:
        sel = selection.load(el, m, "selection_export")
        for p, r, idx in selection.iter_cuts(sel):
            if p not in PERCENTS or r >= NREP:
                continue
            row = dict(element=el, method=m, percent=p, replicate=r + 1)
            for s, (d, ok) in D.items():
                j = np.asarray(idx)[ok[idx]]                    # selected frames with a defined descriptor
                row[f"ffill_{s}"] = d[np.ix_(ok, j)].min(axis=1).mean() if len(j) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def errors(csvdir):
    r = pd.read_csv(csvdir / "subset_results.csv")
    ref = pd.read_csv(csvdir / "dft_elastic_refs.csv").set_index("element")
    c = [f"C{k}" for k in (11, 12, 44)]
    refv = ref.loc[r.element, [x for x in ref.columns if x.startswith("C")][:3]].values
    r["C_err"] = (np.abs(r[c].values - refv) / np.abs(refv)).mean(axis=1) * 100
    r["method"] = np.where(r.sampler == "Random", "random",
                           r.sampler.map(SAMPLER).fillna("") + "-" + r.latent_space.map(SPACE).fillna(""))
    return r.rename(columns={"retention_pct": "percent"})[["element", "model", "method", "percent", "replicate"] + ERR]


def median_level(T, feats):
    key = ["element", "model", "method", "percent"]
    M = T.groupby(key)[ERR + feats].median().reset_index()
    rnd = M[M.method == "random"].set_index(["element", "model", "percent"])
    S = M[M.method != "random"].copy()
    R = rnd.reindex(pd.MultiIndex.from_frame(S[["element", "model", "percent"]]))
    for x in ERR + feats:
        S[x] = np.log(S[x].values / R[x].values)
    return S.groupby(["element", "method", "percent"])[ERR + feats].mean().reset_index()


def main(csvdir, out):
    out.mkdir(parents=True, exist_ok=True)
    F = pd.concat([features(el) for el in ELEMENTS], ignore_index=True)
    F.to_csv(out / "frame_fill_per_cut.csv", index=False)
    T = errors(csvdir).merge(F, on=["element", "method", "percent", "replicate"], how="inner")
    print("fit rows matched:", len(T))
    feats = [f"ffill_{s}" for s in SPACES]
    G = median_level(T, feats)
    G[G.percent <= 25].to_csv(out / "table_frame_fill_1to25.csv", index=False)
    G.to_csv(out / "table_frame_fill_all.csv", index=False)
    print("median-level points:", len(G))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
