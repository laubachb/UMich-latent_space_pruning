#!/usr/bin/env python3
"""Spearman correlation between the normalized frame mean fill distance and the model errors (Table S4).

Error = geometric mean over the four models of the median over ten replicates; fill = median over replicates of the
frame mean fill distance measured in one latent space, divided by the mean pairwise frame distance in that space.
Pooled: all 756 combinations of element, sampler, selection latent space and retention (1-75 %).
Within: median over the 42 element x retention groups of the correlation over their 18 subsets.

    python frame_fill_rho.py <export csv dir> <out csv>
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "plotting"))
from rev15_figures import fill_table  # noqa: E402

NAMES = {"ffill_soap_mean": "SOAP", "ffill_behler_mean": "ACSF", "ffill_bispectrum_mean": "Bispectrum",
         "ffill_chimes": "ChIMES A-matrix", "ffill_chimes_fingerprint": "ChIMES fingerprint", "ffill_euler": "Euler characteristic"}
ERR = {"E_MAE": "Energy", "F_MAE": "Force", "C_err": "Elastic"}


def main(csvdir, out):
    G = fill_table(csvdir, HERE / "out" / "frame_fill_per_cut.csv", HERE / "out" / "frame_fill_scales.csv")
    rows = []
    for sp, g in G.groupby("space", sort=False):
        row = {"latent_space": NAMES[sp], "n_pooled": len(g)}
        for y, name in ERR.items():
            row[f"pooled_{name}"] = spearmanr(g.fill, g[y], nan_policy="omit").statistic
            within = [spearmanr(t.fill, t[y], nan_policy="omit").statistic for _, t in g.groupby(["element", "percent"])]
            row[f"within_{name}"] = pd.Series(within).median()
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(out, index=False)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
