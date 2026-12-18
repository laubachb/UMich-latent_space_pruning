#!/usr/bin/env python3
"""Manuscript information figure: QUESTS entropy and coverage relative to random selection.

Two panels: (a) entropy H(S)/H(full) and (b) coverage, each as the difference from random
subsets of the same size. Lines are the median over the 36 combinations of element and
latent space and bands their interquartile range; the per-combination difference is defined
in fig_information_by_space.differences.

    python plotting/fig_information_main.py [output.pdf]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fig_information_by_space import ELEMENTS, ROOT, differences  # noqa: E402

SAMPLERS = [("fps", "FPS", "#2A78D6"), ("kmedoids", "k-medoids", "#EB6834"), ("leverage", "Leverage", "#1BAF7A")]
METRICS = [("H_rel", "Δ Entropy vs random"), ("coverage", "Δ Coverage vs random")]
TICKS = [1, 2, 5, 10, 20, 50, 90]


def main(out: Path):
    D, _ = differences(ELEMENTS)
    plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, (m, label), letter in zip(axes, METRICS, "ab"):
        for s, name, col in SAMPLERS:
            g = D[D.sampler == s].groupby("percent")[m]
            ax.fill_between(g.median().index, g.quantile(0.25), g.quantile(0.75), color=col, alpha=0.15, lw=0)
            ax.plot(g.median().index, g.median().values, color=col, lw=2.6, label=name)
        ax.axhline(0, color="black", ls=":", lw=1.2, label="Parity with random")
        ax.set_xscale("log")
        ax.set_xticks(TICKS, [str(t) for t in TICKS])
        ax.minorticks_off()
        ax.set_xlabel("% retained")
        ax.set_ylabel(label)
        ax.set_title(f"({letter})", loc="left", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures" / "information" / "fig_information.pdf")
