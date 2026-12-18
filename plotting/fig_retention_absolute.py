#!/usr/bin/env python3
"""Absolute test errors and elastic-constant error against retention for one element.

Reads the results export (subset_results.csv, fullset_models.csv, dft_elastic_refs.csv). Colored lines are the
median over the six latent spaces of the replicate medians for each sampler, with the range over latent spaces
shaded. The dashed line is random selection with the interquartile range over replicates shaded, and the dotted
line is the model trained on the full training set. Each row shares one y axis unless --free-y is given.

    python plotting/fig_retention_absolute.py <export csv dir> Si out.pdf [--free-y]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

MODELS = ["GAP", "NNP", "SNAP", "ChIMES"]
SAMPLERS = [("FPS", "#2A78D6"), ("k-medoids", "#EB6834"), ("Leverage", "#1BAF7A")]
ROWS = [("E_MAE", "Energy MAE\n(meV/atom)"), ("F_MAE", "Force MAE\n(eV/Å)"), ("C_err", "Elastic error\n(% of DFT)")]
C = ["C11", "C12", "C44"]


def main(csvdir, element, out, free_y=False):
    r = pd.read_csv(csvdir / "subset_results.csv")
    r = r[r.element == element].copy()
    ref = pd.read_csv(csvdir / "dft_elastic_refs.csv").set_index("element").loc[element, C].to_numpy(float)
    r["C_err"] = (np.abs(r[C].to_numpy() - ref) / ref).mean(axis=1) * 100
    full = pd.read_csv(csvdir / "fullset_models.csv")
    full = full[full.element == element].set_index("model")
    full["C_err"] = (np.abs(full[C].to_numpy() - ref) / ref).mean(axis=1) * 100
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.6), sharex=True, sharey=False if free_y else "row")
    for i, (y, ylabel) in enumerate(ROWS):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            g = r[r.model == model]
            rnd = g[g.sampler == "Random"].groupby("retention_pct")[y].quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(rnd.index, rnd[0.25], rnd[0.75], color="0.5", alpha=0.2, lw=0)
            ax.plot(rnd.index, rnd[0.5], color="0.25", ls="--", lw=2)
            for s, col in SAMPLERS:
                m = g[g.sampler == s].groupby(["latent_space", "retention_pct"])[y].median().unstack(0)
                ax.fill_between(m.index, m.min(axis=1), m.max(axis=1), color=col, alpha=0.15, lw=0)
                ax.plot(m.index, m.median(axis=1), color=col, lw=2)
            ax.axhline(full.loc[model, y], color="black", ls=":", lw=1.2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1, 2, 5, 10, 25, 50, 75])
            ax.set_xticklabels(["1", "2", "5", "10", "25", "50", "75"])
            ax.minorticks_off()
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            if i == 0:
                ax.set_title(model, fontweight="bold")
            if i == 2:
                ax.set_xlabel("% retained")
            if j == 0:
                ax.set_ylabel(ylabel)
    fig.suptitle(element, x=0.02, ha="left", fontweight="bold")
    h = [Line2D([], [], color=c, lw=2, label=s) for s, c in SAMPLERS]
    h += [Line2D([], [], color="0.25", ls="--", lw=2, label="Random"),
          Patch(color="0.5", alpha=0.25, label="Range over latent spaces / random IQR"),
          Line2D([], [], color="black", ls=":", lw=1.2, label="Full training set")]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), "--free-y" in sys.argv)
