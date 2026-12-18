#!/usr/bin/env python3
"""Exploratory: rank subset properties by how well they predict model error.

    python correlate.py <export csv dir> <out dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ELEMENTS = ["Ni", "Cu", "Li", "Mo", "Si", "Ge"]
SAMPLER = {"FPS": "fps", "k-medoids": "kmedoids", "Leverage": "leverage", "Random": "random"}
SPACE = {"SOAP": "soap_mean", "ACSF": "behler_mean", "Bispectrum": "bispectrum_mean", "ChIMES A-matrix": "chimes",
         "ChIMES fingerprint": "chimes_fingerprint", "Euler characteristic": "euler"}
ERR = ["E_MAE", "F_MAE", "C_err"]
BOUNDED = ("H_rel", "D_rel", "coverage", "share_strained", "n_classes", "tv_comp", "extrap", "frange_out", "erange_out")


def load(csvdir):
    r = pd.read_csv(csvdir / "subset_results.csv")
    ref = pd.read_csv(csvdir / "dft_elastic_refs.csv").set_index("element")
    c = [f"C{k}" for k in (11, 12, 44)]
    refv = ref.loc[r.element, [x for x in ref.columns if x.startswith("C")][:3]].values
    r["C_err"] = (np.abs(r[c].values - refv) / np.abs(refv)).mean(axis=1) * 100
    r["method"] = np.where(r.sampler == "Random", "random", r.sampler.map(SAMPLER) + "-" + r.latent_space.map(SPACE).fillna(""))
    r = r.rename(columns={"retention_pct": "percent"})
    f = pd.concat([pd.read_csv(HERE / f"features_{e}.csv") for e in ELEMENTS])
    q = pd.concat([pd.read_csv(ROOT / "results" / e / "analysis" / "quests.csv").assign(element=e) for e in ELEMENTS])
    q = q[["element", "method", "percent", "replicate", "n_atoms", "H_rel", "D_rel", "coverage"]].rename(columns={"n_atoms": "n_atoms_q"})
    f = f.merge(q, on=["element", "method", "percent", "replicate"], how="left")
    bad = (f.n_atoms_q.notna() & (f.n_atoms_q != f.n_atoms)).sum()
    print("feature rows", len(f), "quests cut mismatch", bad)
    T = r.merge(f.drop(columns=["n_frames", "n_atoms", "n_atoms_q"]), on=["element", "method", "percent", "replicate"], how="inner")
    chk = r.merge(f[["element", "method", "percent", "replicate", "n_atoms"]], on=["element", "method", "percent", "replicate"])
    print("fit rows matched", len(T), "n_atoms mismatch", (chk.n_atoms_x != chk.n_atoms_y).sum())
    feats = [c for c in f.columns if c not in ("element", "method", "percent", "replicate", "n_frames", "n_atoms", "n_atoms_q")]
    return T, feats


def per_cut(T, feats, percents):
    """Mean over (element, model, retention) of the Spearman rho across the 190 fitted subsets."""
    rows = []
    for (e, m, p), g in T[T.percent.isin(percents)].groupby(["element", "model", "percent"]):
        for y in ERR:
            for x in feats:
                ok = g[x].notna() & g[y].notna()
                if ok.sum() > 20 and g.loc[ok, x].nunique() > 1:
                    rows.append((e, m, p, y, x, spearmanr(g.loc[ok, x], g.loc[ok, y]).statistic))
    return pd.DataFrame(rows, columns=["element", "model", "percent", "error", "feature", "rho"])


def median_level(T, feats):
    """Paper-style points: (element, sampler, space, retention); medians over replicates, relative to random,
    error as geometric mean over models."""
    key = ["element", "model", "method", "percent"]
    M = T.groupby(key)[ERR + feats].median().reset_index()
    rnd = M[M.method == "random"].set_index(["element", "model", "percent"])
    S = M[M.method != "random"].copy()
    R = rnd.reindex(pd.MultiIndex.from_frame(S[["element", "model", "percent"]]))
    for y in ERR:
        S[y] = np.log(S[y].values / R[y].values)
    for x in feats:
        S[x] = S[x].values - R[x].values if x.startswith(BOUNDED) else np.log(S[x].values / R[x].values)
    return S.groupby(["element", "method", "percent"])[ERR + feats].mean().reset_index()


def main(csvdir, out):
    out.mkdir(exist_ok=True, parents=True)
    T, feats = load(csvdir)
    T.to_csv(out / "table_per_fit.csv", index=False)
    low = [1, 2, 5, 10, 25]
    G = median_level(T, feats)
    G = G[G.percent.isin(low)]
    G.to_csv(out / "table_median_level.csv", index=False)
    rows = []
    for x in feats:
        row = {"feature": x}
        for y in ERR:
            ok = np.isfinite(G[x]) & np.isfinite(G[y])
            row[f"{y}_pooled"] = spearmanr(G.loc[ok, x], G.loc[ok, y]).statistic
            w = [spearmanr(g[x], g[y]).statistic for _, g in G[ok].groupby(["element", "percent"]) if g[x].nunique() > 1]
            row[f"{y}_within"] = np.nanmean(w)
        rows.append(row)
    A = pd.DataFrame(rows).set_index("feature")
    P = per_cut(T, feats, low)
    B = P.groupby(["feature", "error"]).rho.mean().unstack()[ERR].add_suffix("_percut")
    R = A.join(B)
    R.to_csv(out / "correlations.csv")
    P.to_csv(out / "percut_rho.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"median-level points: {len(G)}")
    print(R.round(2).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
