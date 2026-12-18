#!/usr/bin/env python3
"""Mean fill distance of the pruned subsets, relative to random subsets of the same size, against retention.

Reads the per-replicate features written by analysis/exploratory_predictors/features.py
(features_<El>.csv). For each element, latent space, sampler and retention, the median mean fill
distance over the replicates is divided by that of the random subsets. Lines are the median over
the six elements and six latent spaces, and bands span the interquartile range.

    python plotting/fig_fill_vs_retention.py analysis/exploratory_predictors out.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SAMPLERS = [("fps", "FPS", "#2A78D6"), ("kmedoids", "k-medoids", "#EB6834"), ("leverage", "Leverage", "#1BAF7A")]


def main(src, out):
    F = pd.concat(pd.read_csv(f) for f in sorted(Path(src).glob("features_*.csv")))
    M = F.groupby(["element", "method", "percent"]).fill_soap_mean.median().reset_index()
    rnd = M[M.method == "random"].set_index(["element", "percent"]).fill_soap_mean
    M = M[M.method != "random"].copy()
    M["ratio"] = M.fill_soap_mean / rnd.reindex(pd.MultiIndex.from_frame(M[["element", "percent"]])).to_numpy()
    M["sampler"] = M.method.str.split("-").str[0]
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for s, name, col in SAMPLERS:
        q = M[M.sampler == s].groupby("percent").ratio.quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=col, alpha=0.18, lw=0)
        ax.plot(q.index, q[0.5], color=col, lw=2, marker="o", ms=5, label=name)
    ax.axhline(1, color="0.3", ls="--", lw=1.5, label="Random")
    ax.set_xscale("log")
    ax.set_xticks(sorted(M.percent.unique()))
    ax.set_xticklabels([str(p) for p in sorted(M.percent.unique())])
    ax.minorticks_off()
    ax.set_xlabel("% retained")
    ax.set_ylabel("Mean fill distance / random")
    ax.legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print(M.groupby(["sampler", "percent"]).ratio.median().unstack().round(2))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
