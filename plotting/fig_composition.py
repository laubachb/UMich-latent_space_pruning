#!/usr/bin/env python3
"""Class composition of the pruned subsets against retention for one element (rows: latent spaces, columns: samplers).

Reads composition.csv of the results export (shares pooled over the replicates of each subset).

    python plotting/fig_composition.py <export csv dir> Ni out.pdf
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SAMPLERS = ["FPS", "k-medoids", "Leverage"]
SPACES = [("SOAP", "SOAP"), ("ACSF", "ACSF"), ("Bispectrum", "Bispectrum"), ("ChIMES A-matrix", "ChIMES\nA-matrix"),
          ("ChIMES fingerprint", "ChIMES\nfingerprint"), ("Euler characteristic", "Euler")]
BULK = ["#FCE2A9", "#F7B26B", "#EE7B4E", "#D0463F", "#8A1E3A"]


def temperature(name):
    return int(re.search(r"(\d+) K", name).group(1))


def main(csvdir, element, out):
    c = pd.read_csv(csvdir / "composition.csv")
    c = c[(c.element == element) & (c.percent < 100)]
    classes = list(c.frame_class.unique())
    vac = sorted([k for k in classes if k.startswith("Vacancy")], key=temperature)
    bulk = sorted([k for k in classes if k.startswith("Bulk")], key=temperature)
    order = ["Surface", "Strained"] + vac + bulk
    ramp = BULK if len(bulk) == 5 else [BULK[0], BULK[1], BULK[3], BULK[4]] if len(bulk) == 4 else [BULK[0], BULK[2], BULK[4]]
    color = {"Surface": "#3F5FA8", "Strained": "#B3BDD1", vac[0]: "#A6DBCF", vac[-1]: "#1F6B62", **dict(zip(bulk, ramp))}
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(6, 3, figsize=(8.2, 10.4), sharex=True, sharey=True)
    for i, (space, label) in enumerate(SPACES):
        for j, sampler in enumerate(SAMPLERS):
            ax = axes[i, j]
            t = c[(c.sampler == sampler) & (c.latent_space == space)].pivot_table(index="percent", columns="frame_class", values="share_pct").reindex(columns=order).fillna(0)
            ax.stackplot(t.index, t.to_numpy().T, colors=[color[k] for k in order], edgecolor="white", linewidth=0.4)
            ax.set_xscale("log")
            ax.set_xlim(1, 90)
            ax.set_ylim(0, 100)
            ax.set_xticks([1, 10, 90])
            ax.set_xticklabels(["1", "10", "90"])
            ax.minorticks_off()
            ax.set_yticks([0, 50, 100])
            if i == 0:
                ax.set_title(sampler, fontweight="bold")
            if j == 2:
                ax.text(1.06, 0.5, label, transform=ax.transAxes, rotation=270, va="center", ha="left")
    fig.supxlabel("% retained", y=0.115)
    fig.supylabel("Share of frames (%)")
    fig.legend(handles=[Patch(color=color[k], label=k) for k in order], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 0.97, 1))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=90)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
