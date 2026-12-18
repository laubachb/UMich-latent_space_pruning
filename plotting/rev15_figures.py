#!/usr/bin/env python3
"""Manuscript and SI figures of rev15 at their printed size (JCIM: text width 7.0 in), with one shared style.

Every figure is drawn at the width it is printed at, so the .tex includes them without a width argument and all
figures share the same font sizes (7-8 pt). Colors follow the main-text figures: samplers FPS / k-medoids /
leverage = blue / orange / green, the per-temperature class palette of the composition figure, and the seven-class
palette of the overview figure (UMAP).

    python plotting/rev15_figures.py <export csv dir> <frame_fill_per_cut.csv> <out dir> [figure ...]

figure names: heatmap, composition, retention_abs, retention_rel, distances, histogram, umap, fill_grid,
fill_retention (default: all). Elements: Ni Cu Li Mo Si Ge.
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "plotting"))

W = 6.98                                   # JCIM text width (504.47 TeX pt = 6.98 in)
ELEMENTS = ["Ni", "Cu", "Li", "Mo", "Si", "Ge"]
MODELS = ["GAP", "NNP", "SNAP", "ChIMES"]  # order of the main-text figures
SAMPLERS = [("FPS", "#2A78D6"), ("k-medoids", "#EB6834"), ("Leverage", "#1BAF7A")]
SPACES = ["SOAP", "ACSF", "Bispectrum", "ChIMES A-matrix", "ChIMES fingerprint", "Euler characteristic"]
MATCHED = {"GAP": ["SOAP"], "NNP": ["ACSF"], "SNAP": ["Bispectrum"], "ChIMES": ["ChIMES A-matrix", "ChIMES fingerprint"]}
METRICS = [("E", "E_MAE_median"), ("F", "F_MAE_median"), ("C", "C_err_pct_median")]
FIT_RET = [1, 2, 5, 10, 25]
ALL_RET = [1, 2, 5, 10, 25, 50, 75]
BULK = ["#FCE2A9", "#F7B26B", "#EE7B4E", "#D0463F", "#8A1E3A"]
STYLE = {"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
         "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "lines.linewidth": 1.0, "axes.spines.top": False,
         "axes.spines.right": False, "pdf.fonttype": 42, "legend.handlelength": 1.6, "legend.columnspacing": 1.2}
plt.rcParams.update(STYLE)


def save(fig, out):
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print("wrote", out)


def temperature(name):
    return int(re.search(r"(\d+) K", name).group(1))


def class_palette(classes):
    """Per-temperature class order and colors of the composition figure."""
    vac = sorted([k for k in classes if k.startswith("Vacancy")], key=temperature)
    bulk = sorted([k for k in classes if k.startswith("Bulk")], key=temperature)
    order = ["Surface", "Strained"] + vac + bulk
    ramp = BULK if len(bulk) == 5 else [BULK[0], BULK[1], BULK[3], BULK[4]] if len(bulk) == 4 else [BULK[0], BULK[2], BULK[4]]
    return order, {"Surface": "#3F5FA8", "Strained": "#B3BDD1", vac[0]: "#A6DBCF", vac[-1]: "#1F6B62", **dict(zip(bulk, ramp))}


def plain(v, _=None):
    return f"{v:g}"


# ------------------------------------------------------------------------------------------- error ratios
def log_ratios(csv, rets=FIT_RET):
    """log(median error / median random error) per element, model, sampler, latent space, retention, metric."""
    s = pd.read_csv(csv / "summary_medians.csv")
    s = s[s.retention_pct.isin(rets)]
    r = s[s.sampler == "Random"].set_index(["element", "model", "retention_pct"])
    x = s[s.sampler != "Random"].copy()
    idx = pd.MultiIndex.from_frame(x[["element", "model", "retention_pct"]])
    for m, c in METRICS:
        x[m] = np.log(x[c].to_numpy() / r.loc[idx, c].to_numpy())
    return x[["element", "model", "sampler", "latent_space", "retention_pct", "E", "F", "C"]]


CMAP = LinearSegmentedColormap.from_list("ratio", ["#1B58A6", "#4E8FD8", "#A9C9EE", "#ECEAE6", "#F2B79C", "#E3835B", "#A63C17"])
NORM = LogNorm(2 ** -1.5, 2 ** 1.5)


def heatmap(csv, out, element=None):
    """Error relative to random (sampler x latent space rows, model x metric columns), as Figure relative_error."""
    x = log_ratios(csv)
    if element is None:     # geometric mean over elements; SEM over the six elements (delta method)
        e = x.groupby(["element", "model", "sampler", "latent_space"])[["E", "F", "C"]].mean().reset_index()
        g = e.groupby(["model", "sampler", "latent_space"])[["E", "F", "C"]]
        n = 6
    else:                   # one element: geometric mean over 1-25 % retention; SEM over the five retentions
        g = x[x.element == element].groupby(["model", "sampler", "latent_space"])[["E", "F", "C"]]
        n = len(FIT_RET)
    mu, sd = g.mean(), g.std()
    val, err = np.exp(mu), np.exp(mu) * sd / np.sqrt(n)
    fig = plt.figure(figsize=(W, 5.25))
    ax = fig.add_axes([0.185, 0.01, 0.70, 0.9])
    cg, rg = 0.12, 0.15            # gaps between model column groups and sampler row groups
    xs = [j * 3 + k + j * cg for j in range(4) for k in range(3)]
    ys = [i * 6 + k + i * rg for i in range(3) for k in range(6)]
    for i, (smp, scol) in enumerate(SAMPLERS):
        for k, sp in enumerate(SPACES):
            y = ys[i * 6 + k]
            for j, mod in enumerate(MODELS):
                for m, (met, _) in enumerate(METRICS):
                    v, e_ = val.loc[(mod, smp, sp), met], err.loc[(mod, smp, sp), met]
                    xx = xs[j * 3 + m]
                    ax.add_patch(Rectangle((xx, y), 1, 1, color=CMAP(NORM(v)), lw=0))
                    tc = "white" if (v < 0.6 or v > 1.75) else "#1d2129"
                    ax.text(xx + 0.5, y + 0.4, f"{v:.2f}", ha="center", va="center", fontsize=6.3, color=tc)
                    ax.text(xx + 0.5, y + 0.76, f"±{e_:.2f}", ha="center", va="center", fontsize=4.6, color=tc)
            ax.text(-0.15, y + 0.5, sp, ha="right", va="center", fontsize=7)
        ax.text(0.012, ys[i * 6] + 3, smp, ha="center", va="center", rotation=90, fontsize=8.5, fontweight="bold", color=scol,
                transform=blended_transform_factory(fig.transFigure, ax.transData))
        for j, mod in enumerate(MODELS):        # outline the matched latent spaces
            rows = [ys[i * 6 + SPACES.index(sp)] for sp in MATCHED[mod]]
            ax.add_patch(Rectangle((xs[j * 3], min(rows)), 3, max(rows) + 1 - min(rows), fill=False, ec="black", lw=1.3,
                                   zorder=5))
    for j, mod in enumerate(MODELS):
        ax.text(xs[j * 3] + 1.5, -1.35, mod, ha="center", va="center", fontsize=8.5, fontweight="bold")
        for m, (met, _) in enumerate(METRICS):
            ax.text(xs[j * 3 + m] + 0.5, -0.45, met, ha="center", va="center", fontsize=7)
    ax.set_xlim(-0.05, xs[-1] + 1.05)
    ax.set_ylim(ys[-1] + 1.05, -0.05)
    ax.set_axis_off()
    cax = fig.add_axes([0.9, 0.2, 0.018, 0.6])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, extend="neither" if element is None else "both")
    t = [2 ** (k / 2) for k in range(-3, 4)]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{v:.2f}".rstrip("0").rstrip(".") for v in t])
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.5)
    cb.set_label("Error relative to random")
    save(fig, out)


# ------------------------------------------------------------------------------------------- composition
def composition(csv, element, out):
    c = pd.read_csv(csv / "composition.csv")
    c = c[(c.element == element) & (c.percent < 100)]
    order, color = class_palette(list(c.frame_class.unique()))
    labels = [("SOAP", "SOAP"), ("ACSF", "ACSF"), ("Bispectrum", "Bispectrum"), ("ChIMES A-matrix", "ChIMES\nA-matrix"),
              ("ChIMES fingerprint", "ChIMES\nfingerprint"), ("Euler characteristic", "Euler")]
    fig, axes = plt.subplots(6, 3, figsize=(5.0, 6.3), sharex=True, sharey=True)
    for i, (space, label) in enumerate(labels):
        for j, (sampler, _) in enumerate(SAMPLERS):
            ax = axes[i, j]
            t = c[(c.sampler == sampler) & (c.latent_space == space)].pivot_table(
                index="percent", columns="frame_class", values="share_pct").reindex(columns=order).fillna(0)
            ax.stackplot(t.index, t.to_numpy().T, colors=[color[k] for k in order], edgecolor="white", linewidth=0.25)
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
                ax.text(1.05, 0.5, label, transform=ax.transAxes, rotation=270, va="center", ha="left")
    fig.legend(handles=[Patch(color=color[k], label=k) for k in order], loc="lower center", ncol=3, frameon=False,
               handlelength=1.2)
    fig.tight_layout(rect=(0.03, 0.12, 0.95, 1), h_pad=0.6, w_pad=0.6)
    fig.text(0.5 * (axes[-1, 0].get_position().x0 + axes[-1, -1].get_position().x1), axes[-1, 0].get_position().y0 - 0.045,
             "Retention (%)", ha="center", va="top")
    fig.text(0.012, 0.5 * (axes[0, 0].get_position().y1 + axes[-1, 0].get_position().y0), "Share of frames (%)",
             rotation=90, ha="left", va="center")
    save(fig, out)


# ------------------------------------------------------------------------------------------- retention
def elastic_err(df, ref):
    c = ["C11", "C12", "C44"]
    return (np.abs(df[c].to_numpy() - ref) / ref).mean(axis=1) * 100


def retention_abs(csv, element, out):
    """Absolute errors against retention (moved from the main text; one figure per element)."""
    r = pd.read_csv(csv / "subset_results.csv")
    r = r[r.element == element].copy()
    ref = pd.read_csv(csv / "dft_elastic_refs.csv").set_index("element").loc[element, ["C11", "C12", "C44"]].to_numpy(float)
    r["C_err"] = elastic_err(r, ref)
    full = pd.read_csv(csv / "fullset_models.csv")
    full = full[full.element == element].set_index("model")
    full["C_err"] = elastic_err(full, ref)
    rows = [("E_MAE", "Energy MAE\n(meV/atom)"), ("F_MAE", "Force MAE\n(eV/Å)"), ("C_err", "Elastic-constant\nerror (%)")]
    fig, axes = plt.subplots(3, 4, figsize=(W, 4.3), sharex=True, sharey="row")
    for i, (y, ylabel) in enumerate(rows):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            g = r[r.model == model]
            rnd = g[g.sampler == "Random"].groupby("retention_pct")[y].quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(rnd.index, rnd[0.25], rnd[0.75], color="0.55", alpha=0.25, lw=0)
            ax.plot(rnd.index, rnd[0.5], color="0.3", ls="--", lw=1.1)
            for s, col in SAMPLERS:
                m = g[g.sampler == s].groupby(["latent_space", "retention_pct"])[y].median().unstack(0)
                ax.fill_between(m.index, m.min(axis=1), m.max(axis=1), color=col, alpha=0.15, lw=0)
                ax.plot(m.index, m.median(axis=1), color=col, lw=1.1)
            ax.axhline(full.loc[model, y], color="black", ls=":", lw=0.9)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(ALL_RET)
            ax.set_xticklabels(["" if p == 50 else str(p) for p in ALL_RET])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", which="minor", bottom=False)
            ax.yaxis.set_major_formatter(FuncFormatter(plain))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if i == 0:
                ax.set_title(model, fontweight="bold")
            if j == 0:
                ax.set_ylabel(ylabel)
    h = [Line2D([], [], color=c, lw=1.4, label=s) for s, c in SAMPLERS]
    h += [Line2D([], [], color="0.3", ls="--", lw=1.1, label="Random"),
          Patch(color="0.55", alpha=0.3, label="Range over latent spaces / random IQR"),
          Line2D([], [], color="black", ls=":", lw=0.9, label="Full training set")]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.8)
    fig.text(0.5 * (axes[-1, 0].get_position().x0 + axes[-1, -1].get_position().x1), axes[-1, 0].get_position().y0 - 0.045,
             "Retention (%)", ha="center", va="top")
    save(fig, out)


def retention_rel(csv, out, element=None):
    """Error relative to random against retention; median and IQR over latent spaces (and elements if pooled)."""
    x = log_ratios(csv, ALL_RET)
    if element is not None:
        x = x[x.element == element]
    rows = [("E", "Energy error / random"), ("F", "Force error / random"), ("C", "Elastic error / random")]
    fig, axes = plt.subplots(3, 4, figsize=(W, 4.3), sharex=True, sharey=True)
    for i, (met, ylabel) in enumerate(rows):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            for s, col in SAMPLERS:
                q = np.exp(x[(x.model == model) & (x.sampler == s)].groupby("retention_pct")[met].quantile([0.25, 0.5, 0.75]).unstack())
                ax.fill_between(q.index, q[0.25], q[0.75], color=col, alpha=0.15, lw=0)
                ax.plot(q.index, q[0.5], color=col, lw=1.1)
            ax.axhline(1, color="black", ls=":", lw=0.9)
            ax.set_xscale("log")
            ax.set_yscale("log", base=2)
            ax.set_ylim(1 / 8, 4)
            ax.set_yticks([1 / 8, 1 / 4, 1 / 2, 1, 2, 4])
            ax.set_yticklabels(["1/8", "1/4", "1/2", "1", "2", "4"])
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(ALL_RET)
            ax.set_xticklabels(["" if p == 50 else str(p) for p in ALL_RET])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", which="minor", bottom=False)
            if i == 0:
                ax.set_title(model, fontweight="bold")
            if j == 0:
                ax.set_ylabel(ylabel)
    h = [Line2D([], [], color=c, lw=1.4, label=s) for s, c in SAMPLERS]
    h += [Patch(color="0.55", alpha=0.3, label="Interquartile range"), Line2D([], [], color="black", ls=":", lw=0.9, label="Parity with random")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.8)
    fig.text(0.5 * (axes[-1, 0].get_position().x0 + axes[-1, -1].get_position().x1), axes[-1, 0].get_position().y0 - 0.045,
             "Retention (%)", ha="center", va="top")
    save(fig, out)


# ------------------------------------------------------------------------------------------- geometry
SHORT = {"Surface": "Surface", "Strained": "Strained"}


def short(k):
    return SHORT.get(k, k.replace("Vacancy", "Vac.").replace(" K", "K"))


def distances(csv, element, out):
    """Mean normalized distance between frame classes (top) and separation ratio (bottom) in each latent space."""
    d = pd.read_csv(csv / "class_distances.csv")
    d = d[d.element == element]
    order, _ = class_palette(list(d.class_a.unique()))
    fig, axes = plt.subplots(2, 6, figsize=(W, 2.9))
    cm1 = LinearSegmentedColormap.from_list("d", ["#F4F7FB", "#A9C9EE", "#4E8FD8", "#1B58A6", "#0E2F5E"])
    cm2 = LinearSegmentedColormap.from_list("r", ["#FBF1EA", "#F2B79C", "#E3835B", "#A63C17", "#5E1F08"])
    ims = []
    for j, sp in enumerate(SPACES):
        t = d[d.latent_space == sp]
        for i, (col, cmap, norm) in enumerate([("mean_normalised_distance", cm1, plt.Normalize(0, 0.85)),
                                                ("separation_ratio", cm2, LogNorm(1, 8))]):
            M = t.pivot_table(index="class_a", columns="class_b", values=col).reindex(index=order, columns=order)
            ax = axes[i, j]
            ims.append(ax.imshow(M.to_numpy(), cmap=cmap, norm=norm, interpolation="nearest"))
            ax.set_xticks(range(len(order)))
            ax.set_yticks(range(len(order)))
            ax.set_xticklabels([short(k) for k in order] if i == 1 else [], rotation=90, fontsize=5.2)
            ax.set_yticklabels([short(k) for k in order] if j == 0 else [], fontsize=5.2)
            ax.tick_params(length=1.5, width=0.4, pad=1)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(sp.replace("Euler characteristic", "Euler").replace("ChIMES ", "ChIMES\n"), fontsize=7.5,
                             fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.885, 1), w_pad=0.3, h_pad=0.5)
    for i, (lab, k) in enumerate([("Mean normalized\ndistance", 0), ("Separation ratio", 1)]):
        p = axes[i, -1].get_position()
        cax = fig.add_axes([0.9, p.y0 + 0.1 * p.height, 0.012, 0.8 * p.height])
        cb = fig.colorbar(ims[k], cax=cax, extend="max" if k else "neither")
        if k:
            cb.set_ticks([1, 2, 4, 8])
            cb.set_ticklabels(["1", "2", "4", "8"])
            cb.ax.minorticks_off()
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=6, length=1.5, width=0.4)
        cb.set_label(lab, fontsize=6.5)
    save(fig, out)


def histogram(csv, element, out):
    """Pairwise frame-distance distribution in each latent space, stacked by the class of one frame of each pair."""
    h = pd.read_csv(csv / "distance_histograms.csv")
    h = h[h.element == element]
    order, color = class_palette(list(h.frame_class.unique()))
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.9), sharex=True)
    for ax, sp in zip(axes.ravel(), SPACES):
        t = h[h.latent_space == sp].pivot_table(index="bin_left", columns="frame_class", values="density").reindex(columns=order).fillna(0)
        w = np.diff(t.index.to_numpy()).min()
        bottom = np.zeros(len(t))
        for k in order:
            ax.bar(t.index, t[k], width=w, bottom=bottom, align="edge", color=color[k], lw=0)
            bottom += t[k].to_numpy()
        ax.set_title(sp, fontweight="bold")
        ax.set_xlim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Probability density")
    fig.legend(handles=[Patch(color=color[k], label=k) for k in order], loc="lower center", ncol=5, frameon=False,
               handlelength=1.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=0.8)
    fig.text(0.5 * (axes[-1, 0].get_position().x0 + axes[-1, -1].get_position().x1), axes[-1, 0].get_position().y0 - 0.06,
             "Normalized pairwise distance", ha="center", va="top")
    save(fig, out)


# ------------------------------------------------------------------------------------------- UMAP
def umap_fig(element, out):
    import umap
    from fig_overview import CLASS_COLOR, CLASSES, frame_classes
    from lsp import descriptors, paths
    cls = frame_classes(element)
    names = [("soap_mean", "SOAP"), ("behler_mean", "ACSF"), ("bispectrum_mean", "Bispectrum"),
             ("chimes", "ChIMES A-matrix"), ("chimes_fingerprint", "ChIMES fingerprint"), ("euler", "Euler characteristic")]
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.0))
    for ax, (name, label) in zip(axes.ravel(), names):
        X = np.load(paths.results_dir(element, "descriptors") / f"{name}.npy")
        ok = np.isfinite(X).all(axis=1)
        Z = descriptors.standardize(X[ok])
        E = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Z)
        for c in CLASSES:
            m = cls[ok] == c
            ax.scatter(E[m, 0], E[m, 1], s=5, color=CLASS_COLOR[c], lw=0, alpha=0.9)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#9aa0a8")
            s.set_linewidth(0.6)
        ax.set_title(label, fontweight="bold")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, color=CLASS_COLOR[c], label=c) for c in CLASSES],
               loc="lower center", ncol=7, frameon=False, handletextpad=0.1, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.8, w_pad=0.8)
    save(fig, out)


# ------------------------------------------------------------------------------------------- coverage
SPACE_MARKERS = [("ffill_soap_mean", "o", "SOAP"), ("ffill_behler_mean", "s", "ACSF"), ("ffill_bispectrum_mean", "^", "Bispectrum"),
                 ("ffill_chimes", "D", "ChIMES A-matrix"), ("ffill_chimes_fingerprint", "v", "ChIMES fingerprint"),
                 ("ffill_euler", "P", "Euler")]
SHADE_ALL = {1: -0.5, 2: -0.32, 5: -0.15, 10: 0.05, 25: 0.25, 50: 0.45, 75: 0.64}
YS = [("E_MAE", "Energy MAE (meV/atom)"), ("F_MAE", "Force MAE (eV/Å)"), ("C_err", "Elastic-constant error (%)")]


def fill_table(csv, fill_csv, scale_csv):
    from fig_error_vs_fill_absolute import table
    G = pd.concat([table(csv, fill_csv, x, ALL_RET).rename(columns={x: "fill"}).assign(space=x) for x, _, _ in SPACE_MARKERS])
    G = G[G.sampler != "random"]
    sc = pd.read_csv(scale_csv).set_index(["element", "space"]).mean_pair_dist
    G["fill"] = G.fill / sc.reindex(pd.MultiIndex.from_frame(G[["element", "space"]])).to_numpy()
    return G


def fill_grid(G, element, out):
    """Model error against normalized frame mean fill distance for one element (Figure mean_fill_distance)."""
    from fig_error_vs_fill_absolute import shade
    G = G[G.element == element]
    samplers = [("fps", "FPS", "#2A78D6"), ("kmedoids", "k-medoids", "#EB6834"), ("leverage", "Leverage", "#1BAF7A")]
    fig, axes = plt.subplots(3, 3, figsize=(W, 6.2), sharex=True, sharey="row")
    for pc, (s, name, col) in enumerate(samplers):
        for pr, (y, yl) in enumerate(YS):
            ax = axes[pr, pc]
            for p in ALL_RET[::-1]:
                for x, mk, _ in SPACE_MARKERS:
                    t = G[(G.sampler == s) & (G.percent == p) & (G.space == x)]
                    ax.scatter(t.fill, t[y], s=9, marker=mk, color=shade(col, SHADE_ALL[p]), alpha=0.8, lw=0.2, edgecolor="white")
            rho = [spearmanr(t.fill, t[y], nan_policy="omit").statistic for _, t in G[G.sampler == s].groupby("space")]
            lo, hi = f"{min(rho):.2f}", f"{max(rho):.2f}"
            ax.text(0.97, 0.05, "ρ = " + (lo if lo == hi else f"{lo}–{hi}"), transform=ax.transAxes, ha="right", va="bottom")
            ax.set_yscale("log")
            ax.set_xlim(0, 1.05 * G.fill.max())
            ax.yaxis.set_major_formatter(FuncFormatter(plain))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f"({'abcdefghi'[3 * pr + pc]})", loc="left", fontsize=7.5)
            if pr == 0:
                ax.annotate(name, xy=(0.5, 1.1), xycoords="axes fraction", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            if pc == 0:
                ax.set_ylabel(yl)
    for ax in axes.ravel():
        lo, hi = ax.get_ylim()
        if np.log10(hi / lo) < 2:
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    hm = [Line2D([], [], ls="", marker=mk, color="0.35", ms=4, label=lab) for _, mk, lab in SPACE_MARKERS]
    hr = [Line2D([], [], ls="", marker="o", color=shade("0.45", SHADE_ALL[p] * 0.9), ms=4, label=f"{p}%") for p in ALL_RET]
    fig.legend(handles=[Line2D([], [], ls="", label="Descriptor:")] + hm, loc="lower center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, 0.025), handletextpad=0.1)
    fig.legend(handles=[Line2D([], [], ls="", label="Retention:")] + hr, loc="lower center", ncol=8, frameon=False,
               bbox_to_anchor=(0.5, -0.008), handletextpad=0.1)
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=1.0)
    fig.text(0.5 * (axes[-1, 0].get_position().x0 + axes[-1, -1].get_position().x1), axes[-1, 0].get_position().y0 - 0.04,
             "Frame mean fill distance / mean frame-pair distance", ha="center", va="top")
    save(fig, out)


def fill_retention(csv, fill_csv, optimal_csv, out):
    """Frame mean fill distance (SOAP) against retention for each element, with the minimum possible value
    (same content as fig_error_vs_fill_absolute.main_fill_vs_retention_elements --random --band --optimal)."""
    from fig_error_vs_fill_absolute import table
    G = table(csv, fill_csv, "ffill_soap_mean", ALL_RET)
    opt = pd.read_csv(optimal_csv)
    samplers = [("random", "Random", "0.45", "D"), ("fps", "FPS", "#2A78D6", "o"), ("kmedoids", "k-medoids", "#EB6834", "s"),
                ("leverage", "Leverage", "#1BAF7A", "^")]
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.3), sharex=True)
    for i, (ax, el) in enumerate(zip(axes.ravel(), ELEMENTS)):
        g = G[G.element == el]
        for s, name, col, mk in samplers:
            q = g[g.sampler == s].groupby("percent")["ffill_soap_mean"].quantile([0.25, 0.5, 0.75]).unstack().reindex(ALL_RET)
            if s != "random":
                ax.fill_between(q.index, q[0.25], q[0.75], color=col, alpha=0.2, lw=0, zorder=1)
            ax.plot(q.index, q[0.5], color=col, lw=1.0, ls="--" if s == "random" else "-", marker=mk, ms=3.2, mec="white",
                    mew=0.3, zorder=4 if s == "random" else 3)
        o = opt[opt.element == el].sort_values("percent")
        ax.plot(o.percent, o.fill_opt, color="black", ls=":", lw=1.0, marker="*", ms=5, mec="white", mew=0.3, zorder=5)
        ax.set_xscale("log")
        ax.set_xticks(ALL_RET)
        ax.set_xticklabels([str(p) for p in ALL_RET])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.set_xlim(0.8, 95)
        ax.set_ylim(bottom=0)
        ax.set_title(f"({'abcdef'[i]}) {el}", loc="left")
    h = [Line2D([], [], color=c, lw=1.0, ls="--" if s == "random" else "-", marker=mk, ms=3.2, label=n)
         for s, n, c, mk in samplers]
    h += [Line2D([], [], color="black", ls=":", lw=1.0, marker="*", ms=5, label="Minimum possible"),
          Patch(color="0.55", alpha=0.3, label="Interquartile range over latent spaces")]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0.03, 0.08, 1, 1), h_pad=0.8)
    fig.text(0.5 * (axes[-1, 0].get_position().x0 + axes[-1, -1].get_position().x1), axes[-1, 0].get_position().y0 - 0.06,
             "Retention (%)", ha="center", va="top")
    fig.text(axes[0, 0].get_position().x0 - 0.055, 0.5 * (axes[0, 0].get_position().y1 + axes[-1, 0].get_position().y0),
             "Frame mean fill distance", rotation=90, ha="right", va="center")
    save(fig, out)


def main(csv, fill_csv, outdir, which):
    main_dir, si_dir = outdir / "main", outdir / "si"
    main_dir.mkdir(parents=True, exist_ok=True)
    si_dir.mkdir(parents=True, exist_ok=True)
    an = ROOT / "analysis"
    if "heatmap" in which:
        heatmap(csv, main_dir / "fig_relative_error.pdf")
        for el in ELEMENTS:
            heatmap(csv, si_dir / f"fig_si_relative_error_{el}.pdf", el)
    if "composition" in which:
        composition(csv, "Si", main_dir / "fig_composition_Si.pdf")
        for el in ELEMENTS:
            if el != "Si":
                composition(csv, el, si_dir / f"fig_si_composition_{el}.pdf")
    if "retention_abs" in which:
        for el in ELEMENTS:
            retention_abs(csv, el, si_dir / f"fig_si_retention_absolute_{el}.pdf")
    if "retention_rel" in which:
        retention_rel(csv, si_dir / "fig_si_retention_relative.pdf")
        for el in ELEMENTS:
            retention_rel(csv, si_dir / f"fig_si_retention_relative_{el}.pdf", el)
    if "distances" in which:
        for el in ELEMENTS:
            distances(csv, el, si_dir / f"fig_si_distances_{el}.pdf")
    if "histogram" in which:
        histogram(csv, "Si", si_dir / "fig_si_distance_histogram_Si.pdf")
    if "umap" in which:
        for el in ELEMENTS:
            umap_fig(el, si_dir / f"fig_si_umap_{el}.pdf")
    if "fill_grid" in which:
        G = fill_table(csv, fill_csv, an / "exploratory_predictors" / "out" / "frame_fill_scales.csv")
        fill_grid(G, "Si", main_dir / "fig_mean_fill_distance_Si.pdf")
        for el in ELEMENTS:
            if el != "Si":
                fill_grid(G, el, si_dir / f"fig_si_mean_fill_distance_{el}.pdf")
    if "fill_retention" in which:
        fill_retention(csv, fill_csv, an / "fill_optimal" / "optimal_fill_curve.csv", main_dir / "fig_fill_vs_retention.pdf")


if __name__ == "__main__":
    ALL = ["heatmap", "composition", "retention_abs", "retention_rel", "distances", "histogram", "umap", "fill_grid", "fill_retention"]
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:] or ALL)
