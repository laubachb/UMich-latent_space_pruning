#!/usr/bin/env python3
"""Exploratory counterpart of fig_error_vs_quests: error ratio against the fill distance of the subset.

    python fig_error_vs_fill.py out/table_median_level.csv out.pdf [descriptor]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

SAMPLERS = [("fps", "FPS", "#2A78D6", "o"), ("kmedoids", "k-medoids", "#EB6834", "s"), ("leverage", "Leverage", "#1BAF7A", "^")]
SIZES = {1: 12, 2: 24, 5: 42, 10: 66}
YS = [("E_MAE", "Energy error / random"), ("F_MAE", "Force error / random"), ("C_err", "Elastic error / random")]

G = pd.read_csv(sys.argv[1]); out = Path(sys.argv[2]); d = sys.argv[3] if len(sys.argv) > 3 else "soap"
G["sampler"] = G.method.str.split("-").str[0]
XS = [(f"fill_{d}_mean", "Mean fill distance / random"), (f"fill_{d}_q95", "95th-percentile fill distance / random")]
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(3, 2, figsize=(8.6, 10.2), sharex="col", sharey="row")
letters = iter("abcdef")
for r, (y, yl) in enumerate(YS):
    for c, (x, xl) in enumerate(XS):
        ax = axes[r, c]
        for s, name, col, mk in SAMPLERS:
            t = G[G.sampler == s]
            ax.scatter(np.exp(t[x]), np.exp(t[y]), s=t.percent.map(SIZES), marker=mk, color=col, alpha=0.5, lw=0)
        ax.axhline(1, color="black", ls=":", lw=1.0); ax.axvline(1, color="black", ls=":", lw=1.0)
        ax.set_yscale("log"); ax.set_xscale("log")
        ax.set_xticks([0.7, 1, 1.5, 2.2]); ax.set_xticklabels(["0.7", "1", "1.5", "2.2"]); ax.minorticks_off()
        ax.text(0.03, 0.95, f"ρ = {spearmanr(G[x], G[y]).statistic:+.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=12)
        ax.set_title(f"({next(letters)})", loc="left", fontsize=13)
        if r == 2:
            ax.set_xlabel(xl)
    axes[r, 0].set_ylabel(yl)
hs = [Line2D([], [], ls="", marker=mk, color=col, ms=8, label=name) for _, name, col, mk in SAMPLERS]
hr = [Line2D([], [], ls="", marker="o", color="0.45", ms=np.sqrt(sz), label=f"{p}%") for p, sz in SIZES.items()]
fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.035))
fig.legend(handles=hr, loc="lower center", ncol=4, frameon=False, title="Retention", bbox_to_anchor=(0.5, -0.012),
           title_fontsize=12, columnspacing=1.2, handletextpad=0.2)
fig.tight_layout(rect=(0, 0.085, 1, 1))
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=130)
