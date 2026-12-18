#!/usr/bin/env python3
"""Model error against the mean fill distance of the training subsets (and the QUESTS comparison).

Each point is one combination of element, latent space, sampler and retention (1, 2, 5, 10 %),
from the table written by analysis/exploratory_predictors/correlate.py (medians over the ten
fitted replicates, relative to random selection, error as geometric mean over the four models).

    python plotting/fig_error_vs_fill.py table_median_level.csv out.pdf            # 1 x 3, mean fill distance (SOAP), one marker size
    python plotting/fig_error_vs_fill.py table_median_level.csv out.pdf --quests   # 3 x 2, QUESTS entropy and coverage
    python plotting/fig_error_vs_fill.py table_median_level.csv out.pdf --retention shade   # sampler = color/marker, retention = shade (dark = 1%)
    python plotting/fig_error_vs_fill.py table_median_level.csv out.pdf --retention shape   # sampler = color, retention = marker shape
    python plotting/fig_error_vs_fill.py table_frame_fill_1to25.csv out.pdf --retention shade --x ffill_soap_mean "Label"
                                                       # frame-level fill distance (analysis/exploratory_predictors/frame_fill.py)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

SAMPLERS = [("fps", "FPS", "#2A78D6", "o"), ("kmedoids", "k-medoids", "#EB6834", "s"), ("leverage", "Leverage", "#1BAF7A", "^")]
SIZES = {1: 12, 2: 24, 5: 42, 10: 66}
RETENTIONS = [1, 2, 5, 10, 25]
SHADE = {1: -0.45, 2: -0.2, 5: 0.0, 10: 0.35, 25: 0.62}   # <0 mixes toward black, >0 toward white
SHAPES = {1: "o", 2: "s", 5: "^", 10: "D", 25: "v"}
YS = [("E_MAE", "Energy error / random"), ("F_MAE", "Force error / random"), ("C_err", "Elastic error / random")]


def panel(ax, G, x, y, ratio, sized=True):
    for s, _, col, mk in SAMPLERS:
        t = G[G.sampler == s]
        ax.scatter(np.exp(t[x]) if ratio else t[x], np.exp(t[y]), s=t.percent.map(SIZES) if sized else 30, marker=mk, color=col, alpha=0.5, lw=0)
    ax.axhline(1, color="black", ls=":", lw=1.0)
    ax.axvline(1 if ratio else 0, color="black", ls=":", lw=1.0)
    ax.set_yscale("log")
    if ratio:
        ax.set_xscale("log")
        ax.set_xticks([0.7, 1, 1.5, 2.2])
        ax.set_xticklabels(["0.7", "1", "1.5", "2.2"])
        ax.minorticks_off()
    ax.text(0.97, 0.05 if ratio else 0.95, f"ρ = {spearmanr(G[x], G[y]).statistic:+.2f}", transform=ax.transAxes,
            ha="right", va="bottom" if ratio else "top", fontsize=12)


def shade(col, f):
    c = np.array(matplotlib.colors.to_rgb(col))
    return tuple(c * (1 + f) if f < 0 else c + (1 - c) * f)


def panel_retention(ax, G, x, y, mode):
    for p in RETENTIONS[::-1]:          # small subsets drawn last, on top
        for s, _, col, mk in SAMPLERS:
            t = G[(G.sampler == s) & (G.percent == p)]
            if mode == "shade":
                ax.scatter(np.exp(t[x]), np.exp(t[y]), s=30, marker=mk, color=shade(col, SHADE[p]), alpha=0.85, lw=0.3, edgecolor="white")
            else:
                ax.scatter(np.exp(t[x]), np.exp(t[y]), s=30, marker=SHAPES[p], color=col, alpha=0.55, lw=0)
    ax.axhline(1, color="black", ls=":", lw=1.0)
    ax.axvline(1, color="black", ls=":", lw=1.0)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ticks = [0.5, 0.7, 1, 1.5, 2.2] if np.exp(G[x]).min() < 0.65 else [0.7, 1, 1.5, 2.2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.text(0.97, 0.05, f"ρ = {spearmanr(G[x], G[y]).statistic:+.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=12)


def legends(fig, y0, y1):
    hs = [Line2D([], [], ls="", marker=mk, color=col, ms=8, label=name) for _, name, col, mk in SAMPLERS]
    hr = [Line2D([], [], ls="", marker="o", color="0.45", ms=np.sqrt(sz), label=f"{p}%") for p, sz in SIZES.items()]
    return hs, hr


def main_retention(path, out, mode, x="fill_soap_mean", xlabel="Mean fill distance / random"):
    G = pd.read_csv(path)
    G["sampler"] = G.method.str.split("-").str[0]
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.0))
    for ax, (y, yl), letter in zip(axes, YS, "abc"):
        panel_retention(ax, G, x, y, mode)
        ax.set_title(f"({letter})", loc="left", fontsize=13)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(yl)
    if mode == "shade":
        hs = [Line2D([], [], ls="", marker=mk, color=col, ms=8, label=name) for _, name, col, mk in SAMPLERS]
        hr = [Line2D([], [], ls="", marker="o", color=shade("0.45", SHADE[p] * 0.9), ms=8, label=f"{p}%") for p in RETENTIONS]
    else:
        hs = [Line2D([], [], ls="", marker="o", color=col, ms=8, label=name) for _, name, col, _ in SAMPLERS]
        hr = [Line2D([], [], ls="", marker=SHAPES[p], color="0.4", ms=8, label=f"{p}%") for p in RETENTIONS]
    fig.legend(handles=hs, loc="lower left", ncol=3, frameon=False, bbox_to_anchor=(0.06, -0.01), columnspacing=1.4, handletextpad=0.2)
    fig.legend(handles=[Line2D([], [], ls="", label="Retention:")] + hr, loc="lower right", ncol=6, frameon=False,
               bbox_to_anchor=(0.97, -0.01), columnspacing=1.0, handletextpad=0.1)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=130)


def main(path, out, quests=False):
    G = pd.read_csv(path)
    G["sampler"] = G.method.str.split("-").str[0]
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    hs, hr = legends(None, 0, 0)
    if quests:
        xs = [("H_rel", "Δ Entropy vs random"), ("coverage", "Δ Coverage vs random")]
        fig, axes = plt.subplots(3, 2, figsize=(8.6, 10.2), sharex="col", sharey="row")
        letters = iter("abcdef")
        for r, (y, yl) in enumerate(YS):
            for c, (x, xl) in enumerate(xs):
                panel(axes[r, c], G, x, y, ratio=False)
                axes[r, c].set_title(f"({next(letters)})", loc="left", fontsize=13)
                if r == 2:
                    axes[r, c].set_xlabel(xl)
            axes[r, 0].set_ylabel(yl)
        fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.035))
        fig.legend(handles=hr, loc="lower center", ncol=4, frameon=False, title="Retention", bbox_to_anchor=(0.5, -0.012),
                   title_fontsize=12, columnspacing=1.2, handletextpad=0.2)
        fig.tight_layout(rect=(0, 0.085, 1, 1))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7))
        for ax, (y, yl), letter in zip(axes, YS, "abc"):
            panel(ax, G, "fill_soap_mean", y, ratio=True, sized=False)
            ax.set_title(f"({letter})", loc="left", fontsize=13)
            ax.set_xlabel("Mean fill distance / random")
            ax.set_ylabel(yl)
        fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), columnspacing=1.6, handletextpad=0.2)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    if "--retention" in sys.argv:
        kw = {}
        if "--x" in sys.argv:            # e.g. --x ffill_soap_mean "Frame mean fill distance / random"
            i = sys.argv.index("--x")
            kw = dict(x=sys.argv[i + 1], xlabel=sys.argv[i + 2])
        main_retention(sys.argv[1], Path(sys.argv[2]), sys.argv[sys.argv.index("--retention") + 1], **kw)
    else:
        main(sys.argv[1], Path(sys.argv[2]), "--quests" in sys.argv)
