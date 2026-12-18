import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
O = Path(sys.argv[1])
G = pd.read_csv(O / "table_median_level.csv")
G["sampler"] = G.method.str.split("-").str[0]; G["space"] = G.method.str.split("-").str[1]
ERR = ["E_MAE", "F_MAE", "C_err"]
X = ["fill_soap_mean", "fill_soap_q95", "fill_behler_mean", "fill_behler_q95", "fill_bispectrum_mean", "fill_bispectrum_q95",
     "fill_quests_mean", "fill_quests_q95", "H_rel", "D_rel", "coverage"]
rho = lambda g, x, y: spearmanr(g[x], g[y]).statistic
pd.set_option("display.width", 250)
for by in ["percent", "sampler", "space", "element"]:
    print(f"\n== Spearman by {by} (median-level)")
    for y in ERR:
        print(y); print(pd.DataFrame({x: G.groupby(by).apply(lambda g: rho(g, x, y)) for x in X}).round(2).T.to_string())
print("\n== median ratio to random (exp of log-ratio) by sampler and retention")
for x in ["fill_soap_mean", "fill_soap_q95", "fill_quests_mean", "fill_quests_q95"]:
    print(x); print(np.exp(G.groupby(["sampler", "percent"])[x].median()).unstack().round(2).to_string())
print(np.exp(G.groupby(["sampler", "percent"])[ERR].median()).round(2).to_string())
# two-predictor models, leave-one-element-out, on ranks within the pooled set -> report R2 on log error ratio
def loo(cols, y):
    pred = np.empty(len(G))
    for e in G.element.unique():
        tr, te = G.element != e, G.element == e
        A = np.c_[np.ones(tr.sum()), G.loc[tr, cols].values]; b = np.linalg.lstsq(A, G.loc[tr, y].values, rcond=None)[0]
        pred[te.values] = np.c_[np.ones(te.sum()), G.loc[te, cols].values] @ b
    return 1 - ((G[y] - pred) ** 2).sum() / ((G[y] - G[y].mean()) ** 2).sum(), spearmanr(pred, G[y]).statistic
print("\n== leave-one-element-out linear models of log error ratio: R2, Spearman")
sets = {"H_rel": ["H_rel"], "coverage": ["coverage"], "H_rel+coverage": ["H_rel", "coverage"], "H+D+cov": ["H_rel", "D_rel", "coverage"]}
for d in ["soap", "behler", "bispectrum", "quests"]:
    sets[f"fill_{d} mean"] = [f"fill_{d}_mean"]; sets[f"fill_{d} q95"] = [f"fill_{d}_q95"]
    sets[f"fill_{d} mean+q95"] = [f"fill_{d}_mean", f"fill_{d}_q95"]
rows = {k: sum(([round(v, 2) for v in loo(c, y)] for y in ERR), []) for k, c in sets.items()}
print(pd.DataFrame(rows, index=[f"{y}_{s}" for y in ERR for s in ("R2", "rho")]).T.to_string())
# matching: per-cut rho by model and descriptor
P = pd.read_csv(O / "percut_rho.csv")
for stat in ["mean", "q95"]:
    for y in ERR:
        t = P[(P.error == y) & P.feature.isin([f"fill_{d}_{stat}" for d in ["soap", "behler", "bispectrum", "quests"]])]
        print(f"\n== per-cut rho, {y}, fill {stat}: model x descriptor"); print(t.groupby(["model", "feature"]).rho.mean().unstack().round(2).to_string())
t = P[P.feature.isin(["fill_soap_mean", "fill_soap_q95", "H_rel", "D_rel", "coverage"])]
print("\n== per-cut rho by retention"); print(t.groupby(["error", "feature", "percent"]).rho.mean().unstack().round(2).to_string())
