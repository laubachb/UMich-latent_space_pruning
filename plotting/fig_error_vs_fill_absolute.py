#!/usr/bin/env python3
"""Absolute model error against the absolute frame-level mean fill distance (no division by random).

Each point is one combination of element, selection method (sampler x latent space, or random) and retention
(1, 2, 5, 10, 25 %): fill distance = median over the ten fitted replicates; error = median over the replicates
for each model, then geometric mean over the four models. Sampler = color/marker, retention = shade
(dark = 1 %), random selection in gray.

    python plotting/fig_error_vs_fill_absolute.py <export csv dir> <frame_fill_per_cut.csv> out.pdf [fill column] [--all]
    (--all: retentions 1-75 % instead of 1-25 %; points with fill < 0.01 are drawn as open markers at x = 0.01)
    python plotting/fig_error_vs_fill_absolute.py <csv dir> <frame_fill_per_cut.csv> out.pdf --grid Si [--no-random] [--linear-x] [--transpose]
    python plotting/fig_error_vs_fill_absolute.py <csv dir> <frame_fill_per_cut.csv> out.pdf --grid-spaces Si [--scale frame_fill_scales.csv]   (six descriptor spaces, marker = space)
    python plotting/fig_error_vs_fill_absolute.py <csv dir> <frame_fill_per_cut.csv> out.pdf --fill-vs-retention Si [--random] [--violin | --summary]
    python plotting/fig_error_vs_fill_absolute.py <csv dir> <frame_fill_per_cut.csv> out.pdf --fill-vs-retention-elements [--random] [--band] [--optimal optimal_fill_curve.csv]   (--grid all: every element, colored by element)
    (3 x 3: rows = FPS / k-medoids / leverage, columns = energy / force / elastic; one element, retentions 1-75 %)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

SAMPLERS = [("random", "Random", "#8C8C8C", "D"), ("fps", "FPS", "#2A78D6", "o"), ("kmedoids", "k-medoids", "#EB6834", "s"),
            ("leverage", "Leverage", "#1BAF7A", "^")]
RETENTIONS = [1, 2, 5, 10, 25]
SHADE = {1: -0.45, 2: -0.2, 5: 0.0, 10: 0.35, 25: 0.62}
RETENTIONS_ALL = [1, 2, 5, 10, 25, 50, 75]
SHADE_ALL = {1: -0.5, 2: -0.32, 5: -0.15, 10: 0.05, 25: 0.25, 50: 0.45, 75: 0.64}
SHADE_ELEMENT = {1: -0.3, 2: -0.2, 5: -0.08, 10: 0.06, 25: 0.22, 50: 0.38, 75: 0.52}   # milder: color = element
X_FLOOR = 0.01      # with --all: frame fill below this (Cu/Ni FPS at 75 %, twin strained cells) drawn at the axis edge
YS = [("E_MAE", "Energy MAE (meV/atom)"), ("F_MAE", "Force MAE (eV/Å)"), ("C_err", "Elastic-constant error (%)")]
ELEMENT_COLORS = {"Ni": "#0072B2", "Cu": "#D55E00", "Li": "#009E73", "Mo": "#CC79A7", "Si": "#E69F00", "Ge": "#56B4E9"}  # Okabe-Ito
SAMPLER = {"FPS": "fps", "k-medoids": "kmedoids", "Leverage": "leverage"}
SPACE = {"SOAP": "soap_mean", "ACSF": "behler_mean", "Bispectrum": "bispectrum_mean", "ChIMES A-matrix": "chimes",
         "ChIMES fingerprint": "chimes_fingerprint", "Euler characteristic": "euler"}


def shade(col, f):
    c = np.array(matplotlib.colors.to_rgb(col))
    return tuple(c * (1 + f) if f < 0 else c + (1 - c) * f)


def table(csvdir, fill_csv, x, rets=RETENTIONS):
    r = pd.read_csv(csvdir / "subset_results.csv")
    ref = pd.read_csv(csvdir / "dft_elastic_refs.csv").set_index("element")
    c = [f"C{k}" for k in (11, 12, 44)]
    refv = ref.loc[r.element, [k for k in ref.columns if k.startswith("C")][:3]].values
    r["C_err"] = (np.abs(r[c].values - refv) / np.abs(refv)).mean(axis=1) * 100
    r["method"] = np.where(r.sampler == "Random", "random",
                           r.sampler.map(SAMPLER).fillna("") + "-" + r.latent_space.map(SPACE).fillna(""))
    r = r.rename(columns={"retention_pct": "percent"})
    r = r[r.percent.isin(rets)]
    err = [y for y, _ in YS]
    M = r.groupby(["element", "model", "method", "percent"])[err].median().reset_index()
    for y in err:
        M[y] = np.log(M[y])
    E = M.groupby(["element", "method", "percent"])[err].mean().apply(np.exp).reset_index()
    F = pd.read_csv(fill_csv)
    F = F[F.percent.isin(rets) & (F.replicate <= 10)].groupby(["element", "method", "percent"])[x].median().reset_index()
    G = E.merge(F, on=["element", "method", "percent"])
    G["sampler"] = G.method.str.split("-").str[0]
    return G


def main(csvdir, fill_csv, out, x="ffill_soap_mean", all_ret=False):
    rets, shd = (RETENTIONS_ALL, SHADE_ALL) if all_ret else (RETENTIONS, SHADE)
    G = table(csvdir, fill_csv, x, rets)
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.4 if all_ret else 5.0))
    for ax, (y, yl), letter in zip(axes, YS, "abc"):
        for p in rets[::-1]:
            for s, _, col, mk in SAMPLERS:
                t = G[(G.sampler == s) & (G.percent == p)]
                low = t[x] < X_FLOOR if all_ret else np.zeros(len(t), bool)
                ax.scatter(t[x][~low], t[y][~low], s=34 if s == "random" else 30, marker=mk, color=shade(col, shd[p]),
                           alpha=0.85, lw=0.3, edgecolor="white", zorder=3 if s == "random" else 2)
                if low.any():
                    ax.scatter(np.full(low.sum(), X_FLOOR), t[y][low], s=30, marker=mk, facecolor="none",
                               edgecolor=shade(col, shd[p] * 0.5), lw=0.9, zorder=2, clip_on=False)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ok = G[x].notna() & G[y].notna()
        if all_ret:
            ax.text(0.04, 0.96, f"ρ = {spearmanr(G.loc[ok, x], G.loc[ok, y]).statistic:+.2f}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=12)
            ax.set_xticks([X_FLOOR, 0.1, 1, 10])
            ax.set_xticklabels(["≤0.01", "0.1", "1", "10"])
            ax.minorticks_off()
        else:
            ax.text(0.97, 0.05, f"ρ = {spearmanr(G.loc[ok, x], G.loc[ok, y]).statistic:+.2f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=12)
        ax.set_title(f"({letter})", loc="left", fontsize=13)
        ax.set_xlabel("Frame mean fill distance")
        ax.set_ylabel(yl)
    hs = [Line2D([], [], ls="", marker=mk, color=col, ms=8, label=name) for _, name, col, mk in SAMPLERS]
    hr = [Line2D([], [], ls="", marker="o", color=shade("0.45", shd[p] * 0.9), ms=8, label=f"{p}%") for p in rets]
    if all_ret:                          # two legend rows: samplers above, retentions below
        fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.045), columnspacing=1.6, handletextpad=0.2)
        fig.legend(handles=[Line2D([], [], ls="", label="Retention:")] + hr, loc="lower center", ncol=len(hr) + 1, frameon=False,
                   bbox_to_anchor=(0.5, -0.01), columnspacing=1.0, handletextpad=0.1)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
    else:
        fig.legend(handles=hs, loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0.03, -0.01), columnspacing=1.2, handletextpad=0.2)
        fig.legend(handles=[Line2D([], [], ls="", label="Retention:")] + hr, loc="lower right", ncol=len(hr) + 1, frameon=False,
                   bbox_to_anchor=(0.98, -0.01), columnspacing=1.0, handletextpad=0.1)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=130)
    G.to_csv(out.with_suffix(".csv"), index=False)


SPACE_NAMES = {"ffill_soap_mean": "SOAP", "ffill_behler_mean": "ACSF", "ffill_bispectrum_mean": "Bispectrum",
               "ffill_chimes": "ChIMES A-matrix", "ffill_chimes_fingerprint": "ChIMES fingerprint", "ffill_euler": "Euler"}


def main_grid(csvdir, fill_csv, out, element, x="ffill_soap_mean", show_random=True, linear_x=False, transpose=False):
    """3 x 3 grid for one element: rows = sampler, columns = energy / force / elastic error; retentions 1-75 %."""
    G = table(csvdir, fill_csv, x, RETENTIONS_ALL)
    every = element == "all"
    if not every:
        G = G[G.element == element]
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 11.4), sharex=True, sharey="row" if transpose else "col")
    letters = iter("abcdefghi")
    for r, (s, name, col, mk) in enumerate(SAMPLERS[1:]):
        for c, (y, yl) in enumerate(YS):
            pr, pc = (c, r) if transpose else (r, c)     # position in the figure (transpose: rows = errors)
            ax = axes[pr, pc]
            if show_random:
                t = G[(G.sampler == "random") & ((G[x] >= X_FLOOR) | linear_x)]
                ax.scatter(t[x], t[y], s=30, marker="D", color="0.75", alpha=0.7, lw=0, zorder=1)
            for p in RETENTIONS_ALL[::-1]:
                for el, ecol in (ELEMENT_COLORS.items() if every else [(element, col)]):
                    t = G[(G.sampler == s) & (G.percent == p) & (G.element == el)]
                    f = SHADE_ELEMENT[p] if every else SHADE_ALL[p]
                    low = (t[x] < X_FLOOR).values & (not linear_x)
                    ax.scatter(t[x][~low], t[y][~low], s=26 if every else 40, marker=mk, color=shade(ecol, f),
                               alpha=0.85 if every else 0.9, lw=0.3, edgecolor="white", zorder=2)
                    if low.any():
                        ax.scatter(np.full(low.sum(), X_FLOOR), t[y][low], s=26, marker=mk, facecolor="none",
                                   edgecolor=shade(ecol, f * 0.5), lw=0.9, zorder=2, clip_on=False)
            t = G[G.sampler == s]
            ax.text(0.04, 0.96, f"ρ = {spearmanr(t[x], t[y]).statistic:+.2f}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=12)
            ax.set_xscale("linear" if linear_x else "log")
            ax.set_yscale("log")
            if linear_x:
                ax.set_xlim(0, 1.05 * G[x].max())
            elif (G[x] < X_FLOOR).any():
                ax.set_xticks([X_FLOOR, 0.1, 1, 10])
            if transpose:                        # sampler as a column header, panel letter only
                ax.set_title(f"({'abcdefghi'[3 * pr + pc]})", loc="left", fontsize=13)
                if pr == 0:
                    ax.annotate(name, xy=(0.5, 1.09), xycoords="axes fraction", ha="center", va="bottom",
                                fontsize=15, fontweight="bold")
            else:
                ax.set_title(f"({'abcdefghi'[3 * pr + pc]}) {name}", loc="left", fontsize=13)
            plain = matplotlib.ticker.FuncFormatter(lambda v, _: "≤0.01" if abs(v - X_FLOOR) < 1e-9 and (G[x] < X_FLOOR).any() else f"{v:g}")
            for a in ((ax.yaxis,) if linear_x else (ax.xaxis, ax.yaxis)):
                a.set_major_formatter(plain)
                a.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if pr == 2 and (not transpose or pc == 1):    # transpose: one shared label under the middle column
                ax.set_xlabel("Frame mean fill distance" + ("" if x == "ffill_soap_mean" else f" ({SPACE_NAMES[x]})"))
            if not transpose or pc == 0:
                ax.set_ylabel(yl)
    for ax in axes.ravel():               # short log axes (< 2 decades): label 1, 2, 5 x 10^k
        lo, hi = ax.get_ylim()
        if np.log10(hi / lo) < 2:
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    hr = [Line2D([], [], ls="", marker="o", color=shade("0.45", (SHADE_ELEMENT if every else SHADE_ALL)[p] * 0.9), ms=8, label=f"{p}%") for p in RETENTIONS_ALL]
    extra = [Line2D([], [], ls="", marker="D", color="0.75", ms=7, label="Random")] if show_random else []
    if every:
        he = [Line2D([], [], ls="", marker="o", color=c, ms=8, label=el) for el, c in ELEMENT_COLORS.items()]
        fig.legend(handles=[Line2D([], [], ls="", label="Element:")] + he, loc="lower center", ncol=len(he) + 1,
                   frameon=False, bbox_to_anchor=(0.5, 0.025), columnspacing=1.4, handletextpad=0.1)
    fig.legend(handles=[Line2D([], [], ls="", label="Retention:")] + hr + extra, loc="lower center", ncol=len(hr) + 1 + len(extra),
               frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=1.0, handletextpad=0.1)
    fig.tight_layout(rect=(0, 0.07 if every else 0.04, 1, 1))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=130)
    G.to_csv(out.with_suffix(".csv"), index=False)


def violins_vs_retention(ax, G, x, samplers):
    """One violin per sampler and retention over the latent spaces; retentions evenly spaced as categories,
    samplers side by side within each."""
    w = 0.26
    off = dict(zip([s for s, *_ in samplers], (np.arange(len(samplers)) - (len(samplers) - 1) / 2) * w * 1.05))
    for s, name, col, mk in samplers:
        for p in RETENTIONS_ALL:
            v = G[(G.sampler == s) & (G.percent == p)][x].dropna().values
            if len(v) < 2:
                continue
            c = shade(col, SHADE_ALL[p]) if s != "random" else "0.7"
            vp = ax.violinplot([v], positions=[RETENTIONS_ALL.index(p) + off[s]], widths=w, showextrema=False, showmedians=True)
            for b in vp["bodies"]:
                b.set_facecolor(c)
                b.set_edgecolor(shade(col, -0.3) if s != "random" else "0.4")
                b.set_linewidth(0.6)
                b.set_alpha(0.9)
            vp["cmedians"].set_color("black")
            vp["cmedians"].set_linewidth(1.0)
    ax.set_xticks(range(len(RETENTIONS_ALL)))
    ax.set_xticklabels([f"{p:g}" for p in RETENTIONS_ALL])
    ax.set_xlim(-0.6, len(RETENTIONS_ALL) - 0.4)


def summary_panel(ax, G, x, samplers, logx=False, band=False):
    """Median over the latent spaces per sampler and retention; spread over the spaces as min-max error bars or, with
    band=True, an interquartile shading. Random selection has one value per retention (no latent space): line only."""
    for s, name, col, mk in samplers:
        g = G[G.sampler == s].groupby("percent")[x]
        st = pd.DataFrame({"median": g.median(), "min": g.min(), "max": g.max(),
                           "q1": g.quantile(0.25), "q3": g.quantile(0.75)}).reindex(RETENTIONS_ALL)
        c = col if s != "random" else "0.45"
        if band:
            if s != "random":
                ax.fill_between(st.index.values, st["q1"], st["q3"], color=col, alpha=0.2, lw=0, zorder=1)
            ax.plot(st.index.values, st["median"], color=c, lw=1.4, ls="--" if s == "random" else "-", marker=mk,
                    ms=6, mec="white", mew=0.4, zorder=3 if s != "random" else 4)
            continue
        ax.plot(st.index.values, st["median"], color=c, lw=1.2, alpha=0.7, zorder=2)
        ax.errorbar(st.index.values, st["median"], yerr=[st["median"] - st["min"], st["max"] - st["median"]], fmt=mk,
                    ms=7, color=c, ecolor=c, elinewidth=1.2, capsize=3, mec="white", mew=0.4, ls="none", zorder=3)
    if logx:
        ax.set_xscale("log")
        ax.set_xlim(0.8, 95)
        ax.set_xticks(RETENTIONS_ALL)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    else:
        ax.set_xlim(-1.5, 78)
        ax.set_xticks([0, 10, 25, 50, 75])
    ax.set_ylim(bottom=0)


def main_fill_vs_retention_elements(csvdir, fill_csv, out, x="ffill_soap_mean", show_random=False, band=False,
                                    optimal_csv=None):
    """2 x 3 grid, one panel per element, of the summary plot (median and min-max over the latent spaces), log retention."""
    G = table(csvdir, fill_csv, x, RETENTIONS_ALL)
    samplers = SAMPLERS if show_random else SAMPLERS[1:]
    opt = pd.read_csv(optimal_csv) if optimal_csv else None
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.2), sharex=True)
    for i, (ax, el) in enumerate(zip(axes.ravel(), ["Ni", "Cu", "Li", "Mo", "Si", "Ge"])):
        summary_panel(ax, G[G.element == el], x, samplers, logx=True, band=band)
        if opt is not None:                  # exact minimum of the frame mean fill distance (k-median optimum)
            o = opt[opt.element == el].sort_values("percent")
            ax.plot(o.percent, o.fill_opt, color="black", lw=1.2, ls=":", marker="*", ms=10, mec="white", mew=0.4, zorder=5)
        ax.set_title(f"({'abcdef'[i]}) {el}", loc="left", fontsize=13)
    hs = [Line2D([], [], ls="--" if s == "random" else "-", lw=1.4, marker=mk, color=col if s != "random" else "0.45",
                 ms=7, label=name) for s, name, col, mk in samplers]
    if opt is not None:
        hs.append(Line2D([], [], ls=":", lw=1.2, marker="*", color="black", ms=10, label="Minimum possible"))
    if band:
        hs.append(matplotlib.patches.Patch(facecolor="0.5", alpha=0.25, label="Interquartile range over latent spaces"))
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False, bbox_to_anchor=(0.5, -0.005),
               columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0.03, 0.09, 1, 1))
    lo = min(a.get_position().y0 for a in axes[-1])                   # one shared label per axis, just outside the
    left = min(a.get_position().x0 for a in axes[:, 0])               # tick labels of the outer panels
    mid_y = (axes[0, 0].get_position().y1 + axes[-1, 0].get_position().y0) / 2
    mid_x = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
    fig.text(mid_x, lo - 0.055, "Retention (%)", ha="center", va="top", fontsize=14)
    fig.text(left - 0.045, mid_y, "Frame mean fill distance", ha="right", va="center", rotation=90, fontsize=14)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    G[G.sampler.isin([s for s, *_ in samplers])].to_csv(out.with_suffix(".csv"), index=False)


def main_fill_vs_retention(csvdir, fill_csv, out, element, x="ffill_soap_mean", show_random=False, violin=False,
                           summary=False):
    """Frame mean fill distance against retention for one element: one point per latent space, sampler and retention
    (median over the ten fitted replicates), samplers offset slightly along x; lines join the medians over spaces."""
    G = table(csvdir, fill_csv, x, RETENTIONS_ALL)
    G = G[G.element == element]
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.6, 4.8) if violin else (6.4, 4.8))
    samplers = SAMPLERS if show_random else SAMPLERS[1:]
    offset = dict(zip([s for s, *_ in samplers], np.linspace(-0.06, 0.06, len(samplers))))
    if summary:
        summary_panel(ax, G, x, samplers)
    for s, name, col, mk in ([] if (violin or summary) else samplers):
        t = G[G.sampler == s]
        k = 10 ** offset[s]
        for p in RETENTIONS_ALL:
            u = t[t.percent == p]
            ax.scatter(u.percent * k, u[x], s=40, marker=mk, color=shade(col, SHADE_ALL[p]) if s != "random" else "0.7",
                       alpha=0.9, lw=0.3, edgecolor="white", zorder=3)
        m = t.groupby("percent")[x].median()
        ax.plot(m.index * k, m.values, color=col, lw=1.4, alpha=0.8, zorder=2)
    if violin:
        violins_vs_retention(ax, G, x, samplers)
    elif summary:
        pass
    else:
        ax.set_xscale("log")
        ax.set_xticks(RETENTIONS_ALL)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Retention (%)")
    ax.set_ylabel("Frame mean fill distance")
    if violin:
        hs = [matplotlib.patches.Patch(facecolor=col if s != "random" else "0.7", edgecolor=shade(col, -0.3), label=name)
              for s, name, col, mk in samplers]
    else:
        hs = [Line2D([], [], ls="-", lw=1.4, marker=mk, color=col if s != "random" else "0.6", ms=7, label=name)
              for s, name, col, mk in samplers]
    ax.legend(handles=hs, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    G[G.sampler.isin([s for s, *_ in samplers])].to_csv(out.with_suffix(".csv"), index=False)


SPACE_MARKERS = [("ffill_soap_mean", "o"), ("ffill_behler_mean", "s"), ("ffill_bispectrum_mean", "^"),
                 ("ffill_chimes", "D"), ("ffill_chimes_fingerprint", "v"), ("ffill_euler", "P")]


def main_grid_spaces(csvdir, fill_csv, out, element, scale_csv=None):
    """Transposed 3 x 3 grid for one element (rows = energy / force / elastic error, columns = FPS / k-medoids /
    leverage) with the frame fill distance of all six descriptor spaces overlaid; marker = descriptor space used
    to measure the fill distance, shade = retention. No random points. With scale_csv (frame_scales.py output),
    each fill distance is divided by the mean pairwise frame distance of its descriptor space for that element."""
    G = pd.concat([table(csvdir, fill_csv, x, RETENTIONS_ALL).rename(columns={x: "fill"}).assign(space=x)
                   for x, _ in SPACE_MARKERS])
    G = G[(G.element == element) & (G.sampler != "random")]
    if scale_csv:
        sc = pd.read_csv(scale_csv).set_index(["element", "space"]).mean_pair_dist
        G["fill_raw"] = G.fill
        G["fill"] = G.fill / sc.reindex(pd.MultiIndex.from_frame(G[["element", "space"]])).values
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 11.8), sharex=True, sharey="row")
    for pc, (s, name, col, _) in enumerate(SAMPLERS[1:]):
        for pr, (y, yl) in enumerate(YS):
            ax = axes[pr, pc]
            for p in RETENTIONS_ALL[::-1]:
                for x, mk in SPACE_MARKERS:
                    t = G[(G.sampler == s) & (G.percent == p) & (G.space == x)]
                    ax.scatter(t.fill, t[y], s=26, marker=mk, color=shade(col, SHADE_ALL[p]), alpha=0.8, lw=0.3,
                               edgecolor="white", zorder=2)
            rho = [spearmanr(t.fill, t[y], nan_policy="omit").statistic
                   for _, t in G[G.sampler == s].groupby("space")]
            ax.text(0.97, 0.05, "ρ = " + (f"{min(rho):.2f}" if f"{min(rho):.2f}" == f"{max(rho):.2f}" else f"{min(rho):.2f}–{max(rho):.2f}"), transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=12)
            ax.set_yscale("log")
            ax.set_xlim(0, 1.05 * G.fill.max())
            ax.set_title(f"({'abcdefghi'[3 * pr + pc]})", loc="left", fontsize=13)
            if pr == 0:
                ax.annotate(name, xy=(0.5, 1.09), xycoords="axes fraction", ha="center", va="bottom", fontsize=15,
                            fontweight="bold")
            plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if pr == 2 and pc == 1:
                ax.set_xlabel("Frame mean fill distance / mean frame-pair distance" if scale_csv
                              else "Frame mean fill distance")
            if pc == 0:
                ax.set_ylabel(yl)
    for ax in axes.ravel():
        lo, hi = ax.get_ylim()
        if np.log10(hi / lo) < 2:
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    hm = [Line2D([], [], ls="", marker=mk, color="0.35", ms=8, label=SPACE_NAMES[x]) for x, mk in SPACE_MARKERS]
    hr = [Line2D([], [], ls="", marker="o", color=shade("0.45", SHADE_ALL[p] * 0.9), ms=8, label=f"{p}%")
          for p in RETENTIONS_ALL]
    fig.legend(handles=[Line2D([], [], ls="", label="Descriptor:")] + hm, loc="lower center", ncol=len(hm) + 1,
               frameon=False, bbox_to_anchor=(0.5, 0.03), columnspacing=1.2, handletextpad=0.1)
    fig.legend(handles=[Line2D([], [], ls="", label="Retention:")] + hr, loc="lower center", ncol=len(hr) + 1,
               frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=1.0, handletextpad=0.1)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    G.to_csv(out.with_suffix(".csv"), index=False)



if __name__ == "__main__":
    if "--fill-vs-retention-elements" in sys.argv:    # 3 x 2 summary grid over the six elements [--random]
        oc = sys.argv[sys.argv.index("--optimal") + 1] if "--optimal" in sys.argv else None
        args = [a for a in sys.argv[1:] if a not in ("--fill-vs-retention-elements", "--random", "--band", "--optimal", oc)]
        main_fill_vs_retention_elements(Path(args[0]), Path(args[1]), Path(args[2]), *args[3:4], show_random="--random" in sys.argv,
                                        band="--band" in sys.argv, optimal_csv=oc)
        sys.exit()
    if "--fill-vs-retention" in sys.argv:    # --fill-vs-retention <element> [--random]
        el = sys.argv[sys.argv.index("--fill-vs-retention") + 1]
        args = [a for a in sys.argv[1:] if a not in ("--fill-vs-retention", el, "--random", "--violin", "--summary")]
        main_fill_vs_retention(Path(args[0]), Path(args[1]), Path(args[2]), el, *args[3:4], show_random="--random" in sys.argv,
                               violin="--violin" in sys.argv, summary="--summary" in sys.argv)
        sys.exit()
    if "--grid-spaces" in sys.argv:      # --grid-spaces <element>: all six descriptor spaces, marker = space
        el = sys.argv[sys.argv.index("--grid-spaces") + 1]
        sc = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else None
        args = [a for a in sys.argv[1:] if a not in ("--grid-spaces", el, "--scale", sc)]
        main_grid_spaces(Path(args[0]), Path(args[1]), Path(args[2]), el, scale_csv=sc)
        sys.exit()
    if "--grid" in sys.argv:             # --grid <element> [--no-random]
        el = sys.argv[sys.argv.index("--grid") + 1]
        args = [a for a in sys.argv[1:] if a not in ("--grid", el, "--no-random", "--linear-x", "--transpose")]
        main_grid(Path(args[0]), Path(args[1]), Path(args[2]), el, *args[3:4], show_random="--no-random" not in sys.argv,
                  linear_x="--linear-x" in sys.argv, transpose="--transpose" in sys.argv)
        sys.exit()
    args = [a for a in sys.argv[1:] if a != "--all"]
    main(Path(args[0]), Path(args[1]), Path(args[2]), *args[3:4], all_ret="--all" in sys.argv)
