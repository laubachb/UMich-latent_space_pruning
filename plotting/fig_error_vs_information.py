#!/usr/bin/env python3
"""Model error against the information content of the training subsets.

Each point is one combination of element, latent space, sampler and retention.
x: QUESTS diversity, entropy or coverage of the sampler's subsets minus that of random
subsets of the same size (medians over 25 replicates, as in fig_information).
y: median error of the models trained on the sampler's subsets divided by the median
error for random subsets, as the geometric mean over the four MLIP families.
The Spearman correlation over all points is given in each panel.

    python plotting/fig_error_vs_information.py summary_medians.csv out.pdf [--by-model | --main]

--main gives the manuscript figure: entropy and coverage only, marker size by retention.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from fig_information_by_space import ELEMENTS, differences  # noqa: E402

SAMPLERS = [("fps", "FPS", "#2A78D6", "o"), ("kmedoids", "k-medoids", "#EB6834", "s"),
            ("leverage", "Leverage", "#1BAF7A", "^")]
SAMPLER_KEY = {"FPS": "fps", "k-medoids": "kmedoids", "Leverage": "leverage"}
SPACE_KEY = {"SOAP": "soap_mean", "ACSF": "behler_mean", "Bispectrum": "bispectrum_mean",
             "ChIMES A-matrix": "chimes", "ChIMES fingerprint": "chimes_fingerprint",
             "Euler characteristic": "euler"}
XS = [("D_rel", "Δ Diversity vs random"), ("H_rel", "Δ Entropy vs random"), ("coverage", "Δ Coverage vs random")]
YS = [("E_MAE_median", "Energy error / random"), ("F_MAE_median", "Force error / random"),
      ("C_err_pct_median", "Elastic error / random")]
RETENTIONS = [1, 2, 5, 10]
MODELS = ["SNAP", "ChIMES", "NNP", "GAP"]


def error_ratios(path) -> pd.DataFrame:
    s = pd.read_csv(path)
    cols = [y for y, _ in YS]
    key = ["element", "model", "retention_pct"]
    rnd = s[s.sampler == "Random"].set_index(key)[cols]
    sel = s[s.sampler != "Random"].copy()
    sel[cols] = sel[cols].values / rnd.reindex(pd.MultiIndex.from_frame(sel[key])).values
    sel["sampler"], sel["space"] = sel.sampler.map(SAMPLER_KEY), sel.latent_space.map(SPACE_KEY)
    return sel.rename(columns={"retention_pct": "percent"})[["element", "model", "sampler", "space", "percent"] + cols]


def table(path) -> pd.DataFrame:
    D, _ = differences(ELEMENTS)
    E = error_ratios(path)
    E = E[E.percent.isin(RETENTIONS)]
    return E.merge(D, on=["element", "sampler", "space", "percent"], how="inner")


SIZES = {1: 12, 2: 24, 5: 42, 10: 66}


def panel(ax, T, x, y, by_retention=False):
    for s, name, col, mk in SAMPLERS:
        t = T[T.sampler == s]
        size = t.percent.map(SIZES) if by_retention else 22
        ax.scatter(t[x], t[y], s=size, marker=mk, color=col, alpha=0.5, lw=0, label=name)
    ax.axhline(1, color="black", ls=":", lw=1.0)
    ax.axvline(0, color="black", ls=":", lw=1.0)
    ax.set_yscale("log")
    rho = spearmanr(T[x], T[y]).statistic
    ax.text(0.97, 0.95, f"ρ = {rho:+.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=12)


def main_figure(path, out):
    """3 x 2 manuscript figure: error ratio against entropy and coverage differences."""
    from matplotlib.lines import Line2D
    T = table(path)
    ycols = [y for y, _ in YS]
    xs = [x for x in XS if x[0] != "D_rel"]
    G = T.groupby(["element", "sampler", "space", "percent"]).agg(
        {**{y: lambda v: np.exp(np.log(v).mean()) for y in ycols}, **{x: "first" for x, _ in XS}}).reset_index()
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(8.6, 10.2), sharex="col", sharey="row")
    letters = iter("abcdef")
    for r, (y, yl) in enumerate(YS):
        for c, (x, xl) in enumerate(xs):
            panel(axes[r, c], G, x, y, by_retention=True)
            axes[r, c].set_title(f"({next(letters)})", loc="left", fontsize=13)
            if r == 2:
                axes[r, c].set_xlabel(xl)
        axes[r, 0].set_ylabel(yl)
    hs = [Line2D([], [], ls="", marker=mk, color=col, ms=8, label=name) for _, name, col, mk in SAMPLERS]
    hr = [Line2D([], [], ls="", marker="o", color="0.45", ms=np.sqrt(sz), label=f"{p}%") for p, sz in SIZES.items()]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.legend(handles=hr, loc="lower center", ncol=4, frameon=False, title="Retention", bbox_to_anchor=(0.5, -0.012),
               title_fontsize=12, columnspacing=1.2, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=170)
    G.to_csv(out.with_suffix(".csv"), index=False)


def main(path, out, by_model=False):
    T = table(path)
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    ycols = [y for y, _ in YS]
    if by_model:
        fig, axes = plt.subplots(4, 3, figsize=(12.5, 13.0), sharex="col", sharey="row")
        for r, m in enumerate(MODELS):
            for c, (x, xl) in enumerate(XS):
                panel(axes[r, c], T[T.model == m], x, "E_MAE_median")
                if r == 3:
                    axes[r, c].set_xlabel(xl)
            axes[r, 0].set_ylabel(f"{m} energy error / random")
    else:
        G = T.groupby(["element", "sampler", "space", "percent"]).agg(
            {**{y: lambda v: np.exp(np.log(v).mean()) for y in ycols}, **{x: "first" for x, _ in XS}}).reset_index()
        fig, axes = plt.subplots(3, 3, figsize=(12.5, 10.5), sharex="col", sharey="row")
        letters = iter("abcdefghi")
        for r, (y, yl) in enumerate(YS):
            for c, (x, xl) in enumerate(XS):
                panel(axes[r, c], G, x, y)
                axes[r, c].set_title(f"({next(letters)})", loc="left", fontsize=13)
                if r == 2:
                    axes[r, c].set_xlabel(xl)
            axes[r, 0].set_ylabel(yl)
        G.to_csv(out.with_suffix(".csv"), index=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, markerscale=1.6)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=170)


if __name__ == "__main__":
    if "--main" in sys.argv:
        main_figure(sys.argv[1], Path(sys.argv[2]))
    else:
        main(sys.argv[1], Path(sys.argv[2]), "--by-model" in sys.argv)
