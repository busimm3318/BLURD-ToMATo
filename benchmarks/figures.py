"""The README figures, in a light and a dark version each.

    pip install "blurd-tomato[bench]" pandas matplotlib
    python -m benchmarks.figures            # writes docs/figures/*.png

overview     every test at once: where BLURD ToMATo is ahead, level and behind (all result files below)
blur_rings   two rings in 32 dimensions (30 of them noise), clustered by ToMATo and by BLURD ToMATo
rounds       accuracy and time against the number of blur rounds (benchmarks/results/rounds_sweep.csv)
methods      accuracy against time for six methods (benchmarks/results/confirmation_methods.csv)
groups       accuracy of the six methods by data group (the same file)
denoisers    BLURD ToMATo against kNN-smoothing -> ToMATo in five one-factor sweeps (denoiser_contrast.csv)
time_budget  accuracy reached within a time budget on noisy shapes (confirmation_methods.csv and
             time_budget_large.csv, from benchmarks/time_budget.py)
real_data    the four methods on eight labelled real data sets (real_runs.csv, from benchmarks/real_data.py)
"""
from __future__ import annotations

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(os.path.dirname(HERE), "docs", "figures")

# chart surfaces are GitHub's page colours; series and ink steps from the validated reference palette
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
                  "s1": "#257de0", "s2": "#f47230", "muted": "#b8b8b8"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#262b33", "axis": "#474747",
                 "s1": "#338ced", "s2": "#e76624", "muted": "#5a5f66"},
}
LW = 1.7          # about 2 px at README width
MS = 6.8          # marker diameter, about 8 px
RING = 1.7        # surface ring around markers


def style(t):
    family = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlepad": 22, "text.color": t["ink"], "axes.labelcolor": t["ink2"],
        "xtick.color": t["ink2"], "ytick.color": t["ink2"], "axes.edgecolor": t["axis"],
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "axes.grid": False, "legend.frameon": False, "legend.labelcolor": t["ink2"],
    })


def subtitle(ax, text, t):
    ax.text(0, 1.02, text, transform=ax.transAxes, ha="left", va="bottom", color=t["ink2"], fontsize=10.5)


def frame(ax, t, grid_y=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.8)
    if grid_y:
        ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# --------------------------------------------------------------------------------------------- figure 1

def rings():
    from sklearn.datasets import make_circles
    from sklearn.metrics import adjusted_rand_score

    from blurd_tomato import BlurdToMATo

    X, y = make_circles(1500, noise=0.05, factor=0.5, random_state=0)
    X = np.hstack([X, 0.1 * np.random.default_rng(0).standard_normal((1500, 30))])
    plain = BlurdToMATo(n_clusters=2, rounds=0).fit(X)
    blurd = BlurdToMATo(n_clusters=2).fit(X)
    purity = {name: (y[m.neighbors_[1]] == y[:, None]).mean() for name, m in (("in", plain), ("out", blurd))}
    return {"X": X, "Y": blurd.blurred_, "lab0": plain.labels_, "lab1": blurd.labels_,
                "ari0": adjusted_rand_score(y, plain.labels_), "ari1": adjusted_rand_score(y, blurd.labels_),
                "sd0": X[:, 2:].std(), "sd1": blurd.blurred_[:, 2:].std(), "purity": purity}


def fig_rings(t, r):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), gridspec_kw={"wspace": 0.18})
    lim = 1.3
    for ax, P, lab, title, sub in (
            (axes[0], r["X"], r["lab0"], "ToMATo", f"input, coordinates 1–2 of 32   ARI {r['ari0']:.2f}"),
            (axes[1], r["Y"], r["lab1"], "BLURD ToMATo", f"after 2 blur rounds   ARI {r['ari1']:.2f}")):
        for c, col in ((0, t["s1"]), (1, t["s2"])):
            m = lab == c
            ax.scatter(P[m, 0], P[m, 1], s=3.5, color=col, linewidths=0, label=f"cluster {c + 1}")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        bare(ax)
        ax.set_title(title)
        subtitle(ax, sub, t)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.36, 0.06), ncol=2, handletextpad=0.2,
               columnspacing=1.2, markerscale=3, fontsize=10)

    ax = axes[2]
    ax.scatter(r["X"][:, 2], r["X"][:, 3], s=3.5, color=t["muted"], linewidths=0, label="input")
    ax.scatter(r["Y"][:, 2], r["Y"][:, 3], s=3.5, color=t["s1"], linewidths=0, label="after 2 rounds")
    ax.set_xlim(-0.42, 0.42)
    ax.set_ylim(-0.42, 0.42)
    ax.set_aspect("equal")
    bare(ax)
    ax.set_title("Two of the 30 noise coordinates")
    subtitle(ax, f"spread {r['sd0']:.3f} → {r['sd1']:.3f}", t)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2, handletextpad=0.2, columnspacing=1.2,
              markerscale=3, fontsize=10)
    fig.text(0.5, 0.0, "Share of the 48 graph neighbours that lie on the same ring: "
             f"{r['purity']['in']:.1%} in the input graph, {r['purity']['out']:.1%} in the rebuilt graph",
             ha="center", color=t["ink2"], fontsize=10.5)
    return fig


# --------------------------------------------------------------------------------------------- figure 2

def end_labels(ax, x_end, ys, names, t, x_text, gap):
    """Labels at the right end, pushed apart by at least gap, each with a leader line to its line end."""
    order = np.argsort(ys)
    pos = np.array(ys, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos -= max(0.0, (pos.mean() - np.mean(np.array(ys)[order])))
    for k, i in enumerate(order):
        y0, y1 = ys[i], pos[k]
        ax.plot([x_end + 0.12, x_text - 0.08], [y0, y1], color=t["axis"], linewidth=0.8, clip_on=False)
        ax.text(x_text, y1, names[i], va="center", ha="left", color=t["ink2"], fontsize=10, clip_on=False)


def fig_rounds(t, d):
    d = d[d.part == "confirmation"].copy()
    base = d[d.rounds == 0].set_index("data").sec
    d["ratio"] = d.sec / d.data.map(base)
    R = np.array(sorted(d.rounds.unique()))
    allm = d.groupby("rounds").ari.mean().reindex(R)
    kinds = d.groupby(["kind", "rounds"]).ari.mean().unstack()
    time = d.groupby("rounds").ratio.median().reindex(R)
    wide = d.pivot(index="data", columns="rounds", values="sec")
    per_round = float(np.median((wide[R[-1]] - wide[1]) / (R[-1] - 1) / wide[0]))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.62})
    names = {"shapes": "shapes (24)", "blobs": "blobs (16)", "real": "real (14)", "large": "large (6)"}
    for kind in ("shapes", "blobs", "real", "large"):
        a1.plot(R, kinds.loc[kind].reindex(R), color=t["muted"], linewidth=1.2, solid_capstyle="round")
    a1.axvline(2, color=t["ink2"], linewidth=1.2, linestyle=(0, (5, 3.5)), zorder=1)
    a1.text(2.12, 0.985, "default: 2 rounds", color=t["ink2"], fontsize=10, va="top")
    a1.plot(R, allm, color=t["s1"], linewidth=LW, marker="o", markersize=MS, markeredgecolor=t["surface"],
            markeredgewidth=RING, solid_capstyle="round", zorder=3)
    g1, g2 = allm[1] - allm[0], allm[2] - allm[1]
    a1.annotate(f"+{g1:.2f}", (0.5, (allm[0] + allm[1]) / 2), xytext=(6, -12), textcoords="offset points",
                color=t["ink"], fontsize=10.5, fontweight="semibold")
    a1.annotate(f"+{g2:.2f}", (1.5, (allm[1] + allm[2]) / 2), xytext=(-2, -15), textcoords="offset points",
                color=t["ink"], fontsize=10.5, fontweight="semibold")
    ys = [kinds.loc[k].reindex(R).iloc[-1] for k in names] + [allm.iloc[-1]]
    end_labels(a1, R[-1], ys, list(names.values()) + ["all 60 sets"], t, R[-1] + 0.55, 0.05)
    a1.set_xticks(R)
    a1.set_xlim(-0.3, R[-1] + 0.3)
    a1.set_ylim(0.3, 1.0)
    a1.set_xlabel("blur rounds (0 = plain ToMATo)")
    a1.set_ylabel("mean ARI")
    frame(a1, t)
    a1.set_title("Accuracy")
    subtitle(a1, "60 confirmation sets; the first round gives most of the gain", t)

    a2.axhline(1, color=t["axis"], linewidth=0.8)
    a2.plot(R, time, color=t["s1"], linewidth=LW, marker="o", markersize=MS, markeredgecolor=t["surface"],
            markeredgewidth=RING, solid_capstyle="round", zorder=3)
    a2.text(1.25, 1.5, "first round:\nblur + a rebuilt graph", color=t["ink"], fontsize=10, va="center")
    a2.text(2.2, 2.52, f"each further round:\n+{per_round:.1%} of ToMATo's time", color=t["ink2"], fontsize=10,
            va="top")
    a2.set_xticks(R)
    a2.set_xlim(-0.3, R[-1] + 0.3)
    a2.set_ylim(0, 2.6)
    a2.set_yticks([0, 0.5, 1, 1.5, 2, 2.5])
    a2.set_yticklabels(["0", "0.5×", "1×", "1.5×", "2×", "2.5×"])
    a2.set_xlabel("blur rounds")
    a2.set_ylabel("time, × plain ToMATo (median)")
    frame(a2, t)
    a2.set_title("Time")
    subtitle(a2, "the cost is the second graph, not the rounds", t)
    return fig


# --------------------------------------------------------------------------------------------- figure 3

LABEL_OFFSETS = {   # (dx, dy) in points, per panel, to keep the direct labels clear of each other
    "all": {"BLURD ToMATo": (9, 4), "kNN-smoothing + ToMATo": (-9, 0), "spectral": (9, -6),
            "ToMATo": (9, -2), "HDBSCAN": (-10, -12), "k-means": (9, -2)},
    "large": {"BLURD ToMATo": (9, 8), "kNN-smoothing + ToMATo": (-4, -24), "spectral": (-10, -12),
              "ToMATo": (9, -2), "HDBSCAN": (-10, 8), "k-means": (9, -2)},
}
LEFT = {"all": {"kNN-smoothing + ToMATo", "HDBSCAN"}, "large": {"spectral", "HDBSCAN"}}
CENTRE = {"all": set(), "large": {"kNN-smoothing + ToMATo"}}


def fig_methods(t, c):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"wspace": 0.3})
    panels = (("all", c, "All 60 confirmation sets", "1,500 to 100,000 points"),
              ("large", c[c.kind == "large"], "The 6 large sets", "20,000 to 100,000 points"))
    for ax, (key, sub, title, note) in zip(axes, panels):
        g = sub.groupby("method").agg(ari=("ari", "mean"), sec=("sec", "median"))
        for name, row in g.iterrows():
            me = name == "BLURD ToMATo"
            ax.plot(row.sec, row.ari, "o", color=t["s1"] if me else t["muted"], markersize=MS + (1.5 if me else 0),
                    markeredgecolor=t["surface"], markeredgewidth=RING, zorder=3 if me else 2)
            dx, dy = LABEL_OFFSETS[key][name]
            ax.annotate(name.replace("smoothing + ", "smoothing\n+ "), (row.sec, row.ari), xytext=(dx, dy), textcoords="offset points", va="center",
                        ha="right" if name in LEFT[key] else ("center" if name in CENTRE[key] else "left"), fontsize=10.5 if me else 10,
                        color=t["ink"] if me else t["ink2"], fontweight="semibold" if me else "normal")
        ax.set_xscale("log")
        lo, hi = g.sec.min(), g.sec.max()
        ax.set_xlim(lo / 2.5, hi * 2.5)
        ax.set_ylim(0.38, 0.95)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} s"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("median time per data set (log scale)")
        ax.set_ylabel("mean ARI")
        frame(ax, t)
        ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
        ax.set_title(title)
        subtitle(ax, note + "; up and to the left is better", t)
    return fig


# --------------------------------------------------------------------------------------------- figure 4

ORDER = ["BLURD ToMATo", "kNN-smoothing + ToMATo", "spectral", "ToMATo", "HDBSCAN", "k-means"]


def fig_groups(t, c):
    groups = (("shapes", "Shapes (24)"), ("blobs", "Blobs (16)"), ("real", "Real (14)"), ("large", "Large (6)"),
              (None, "All 60"))
    fig, axes = plt.subplots(1, 5, figsize=(10.4, 3.3), sharey=True, gridspec_kw={"wspace": 0.12})
    ypos = np.arange(len(ORDER))[::-1]
    for ax, (kind, title) in zip(axes, groups):
        sub = c if kind is None else c[c.kind == kind]
        g = sub.groupby("method").ari.mean().reindex(ORDER)
        best = g.max()
        for yp, (name, v) in zip(ypos, g.items()):
            me = name == "BLURD ToMATo"
            ax.barh(yp, max(v, 0), height=0.62, color=t["s1"] if me else t["muted"], linewidth=0)
            ax.text(max(v, 0) + 0.03, yp, f"{v:.2f}", va="center", fontsize=9.5,
                    color=t["ink"] if v == best else t["ink2"], fontweight="semibold" if v == best else "normal")
        ax.set_xlim(0, 1.22)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(length=0, pad=5)
        ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11.5, pad=8)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(ORDER)
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == "BLURD ToMATo":
            lab.set_color(t["ink"])
            lab.set_fontweight("semibold")
    fig.text(0.5, -0.04, "mean ARI over the confirmation sets of each group; the best value in each group is in bold",
             ha="center", color=t["ink2"], fontsize=10)
    return fig


# --------------------------------------------------------------------------------------------- figure 5

def _curve(df, grid):
    """{method: mean over data sets of ARI if the run finished within the budget, else 0}."""
    n_sets = df.data.nunique()
    out = {}
    for m, g in df.groupby("method"):
        done = g[g.finished.astype(bool)]
        sec, ari = done.sec.to_numpy(float), done.ari.to_numpy(float)
        out[m] = np.array([ari[sec <= T].sum() / n_sets for T in grid])
    return out


def _end_labels(ax, ys, names, t, strong, top=None):
    """Labels beyond the right edge, pushed apart downwards from the highest, with leader lines."""
    from matplotlib.transforms import blended_transform_factory

    tr = blended_transform_factory(ax.transAxes, ax.transData)
    lo, hi = ax.get_ylim()
    gap = 0.075 * (hi - lo)
    order = np.argsort(ys)[::-1]
    pos = np.array(ys, dtype=float)[order]
    pos[0] = min(pos[0], hi if top is None else top)
    for i in range(1, len(pos)):
        pos[i] = min(pos[i], pos[i - 1] - gap)
    for k, i in enumerate(order):
        ax.plot([1.0, 1.035], [ys[i], pos[k]], transform=tr, color=t["axis"], linewidth=0.8, clip_on=False)
        me = names[i] == strong
        ax.text(1.045, pos[k], names[i], transform=tr, va="center", fontsize=10 if me else 9.5,
                color=t["ink"] if me else t["ink2"], fontweight="semibold" if me else "normal")


ESTABLISHED = ("ToMATo", "spectral", "HDBSCAN", "k-means")


def fig_budget(t, small, large):
    panels = [("small", small, "1,500 points, 2 to 64 dimensions", "24 confirmation sets of the record")]
    if large is not None:
        panels.append(("large", large, "20,000 to 100,000 points, 32 or 64 dimensions",
                       f"{large.data.nunique()} new sets of the same kind"))
    fig, axes = plt.subplots(1, len(panels), figsize=(11.2, 4.6), gridspec_kw={"wspace": 0.95})
    axes = np.atleast_1d(axes)
    for ax, (key, df, title, note) in zip(axes, panels):
        done = df[df.finished.astype(bool)]
        lo, hi = done.sec.min() / 1.6, done.sec.max() * 1.6
        grid = np.geomspace(lo, hi, 1500)
        cur = _curve(df, grid)
        ahead = cur["BLURD ToMATo"] > np.max([cur[m] for m in ESTABLISHED if m in cur], axis=0) + 0.005
        stays = np.flip(np.logical_and.accumulate(np.flip(ahead)))       # ahead from here to the right edge
        if stays.any():
            start = grid[np.argmax(stays)]
            ax.axvspan(start, hi, color=t["s1"], alpha=0.08, linewidth=0, zorder=0)
            ax.text(start * 1.1, 1.13, f"from {start:.2g} s: BLURD ToMATo ahead of\nToMATo, spectral, HDBSCAN, k-means",
                    color=t["ink"], fontsize=9.5, va="top")
        for m in ORDER[::-1]:
            if m not in cur:
                continue
            me = m == "BLURD ToMATo"
            ax.plot(grid, cur[m], color=t["s1"] if me else t["muted"], linewidth=LW + (0.4 if me else -0.5),
                    linestyle=(0, (4, 2.5)) if m == "kNN-smoothing + ToMATo" else "-", zorder=3 if me else 2)
        names = [m for m in ORDER if m in cur]
        shown = [("kNN-smoothing → ToMATo\n(other denoiser)" if m == "kNN-smoothing + ToMATo" else m) for m in names]
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        _end_labels(ax, [cur[m][-1] for m in names], shown, t, "BLURD ToMATo", top=1.04)
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} s"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("time allowed per data set (log scale)")
        ax.set_ylabel("mean ARI within the time")
        frame(ax, t)
        ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
        ax.set_title(title, fontsize=12.5)
        subtitle(ax, note + "; an unfinished run scores 0", t)
    return fig


# --------------------------------------------------------------------------------------------- figure 6

CONTRAST = (   # sweep, title, x label, x scale, level the subtitle reports
    ("A gap", "Clusters closer together", "distance between centres (cluster sds)", "reverse", 4),
    ("B sizes", "Cluster sizes more unequal", "size ratio, largest to smaller", "log2", 16),
    ("C spreads", "Cluster spreads more unequal", "spread ratio, widest to narrowest", "linear", 4),
    ("D moons", "Two moons, more noise", "sd of the 62 noise coordinates", "linear", 0.25),
    ("E circles", "Two circles, more noise", "sd of the 62 noise coordinates", "linear", 0.1),
)


def _band(x, rng):
    bs = rng.choice(x, (2000, len(x))).mean(1)
    return np.percentile(bs, [2.5, 97.5])


def fig_contrast(t, d):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.0), gridspec_kw={"wspace": 0.36, "hspace": 0.75})
    colours = {"BLURD ToMATo": t["s1"], "kNN-smoothing + ToMATo": t["s2"], "ToMATo": t["muted"]}
    for ax, (sweep, title, xlabel, scale, named) in zip(axes.flat, CONTRAST):
        sub = d[d.sweep == sweep]
        levels = np.array(sorted(sub.level.unique()))
        for m in ("ToMATo", "kNN-smoothing + ToMATo", "BLURD ToMATo"):
            g = sub[sub.method == m].groupby("level").ari
            mean = g.mean().reindex(levels).to_numpy()
            if m != "ToMATo":
                band = np.array([_band(sub[(sub.method == m) & (sub.level == v)].ari.to_numpy(), rng) for v in levels])
                ax.fill_between(levels, band[:, 0], band[:, 1], color=colours[m], alpha=0.12, linewidth=0)
            ax.plot(levels, mean, color=colours[m], linewidth=LW if m != "ToMATo" else 1.2, marker="o",
                    markersize=MS - 1 if m != "ToMATo" else 0, markeredgecolor=t["surface"], markeredgewidth=RING,
                    zorder=3 if m == "BLURD ToMATo" else 2)
        w = sub.pivot_table(index=["level", "seed"], columns="method", values="ari").reset_index()
        x = (w["BLURD ToMATo"] - w["kNN-smoothing + ToMATo"])[w.level == named].to_numpy()
        lead = "BLURD" if x.mean() > 0 else "kNN-smoothing"
        lab = {"A gap": f"distance {named:g}", "B sizes": f"ratio {named:g}", "C spreads": f"ratio {named:g}"}.get(
            sweep, f"sd {named:g}")
        if scale == "reverse":
            ax.invert_xaxis()
        if scale == "log2":
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xticks(levels)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel(xlabel, fontsize=10)
        frame(ax, t)
        ax.set_title(title, fontsize=12)
        subtitle(ax, f"{lead} better by {abs(x.mean()):.2f} at {lab}", t)
    axes[0, 0].set_ylabel("mean ARI (20 data sets)")
    axes[1, 0].set_ylabel("mean ARI (20 data sets)")
    key = axes[1, 2]
    key.axis("off")
    for i, (m, txt) in enumerate((
            ("BLURD ToMATo", "BLURD ToMATo: mean of the neighbours\nwithin one radius r, 2 rounds"),
            ("kNN-smoothing + ToMATo", "kNN-smoothing → ToMATo: mean of the\nk nearest, at any distance"),
            ("ToMATo", "plain ToMATo, no denoising"))):
        y0 = 0.95 - i * 0.25
        key.plot([0.0, 0.12], [y0, y0], color=colours[m], linewidth=LW if m != "ToMATo" else 1.2,
                 transform=key.transAxes, clip_on=False)
        key.text(0.16, y0, txt, transform=key.transAxes, va="center", fontsize=10, color=t["ink2"])
    key.text(0.0, 0.12, "Bands: 95 % bootstrap intervals.\nThe ARI at each point is the mean over\n20 data sets with new seeds.",
             transform=key.transAxes, va="center", fontsize=9.5, color=t["ink2"])
    return fig


# --------------------------------------------------------------------------------------------- figure 7

REAL_ROWS = (   # (data, part, label); a None part is a group heading
    ("All five conditions", None, None),
    ("kmnist", "sub", "KMNIST, 14,000 ×5"), ("kmnist", "whole", "KMNIST, 70,000"),
    ("All but the noise coordinates", None, None),
    ("mnist", "sub", "MNIST, 14,000 ×5"), ("mnist", "whole", "MNIST, 70,000"),
    ("emnist_digits", "sub", "EMNIST digits, 14,000 ×5"), ("emnist_digits", "whole", "EMNIST digits, 280,000 *"),
    ("Conditions broken", None, None),
    ("fashion", "sub", "Fashion-MNIST, 14,000 ×5"), ("fashion", "whole", "Fashion-MNIST, 70,000"),
    ("emnist_letters", "sub", "EMNIST letters, 14,000 ×5"), ("emnist_letters", "whole", "EMNIST letters, 145,600 *"),
    ("coil100", "whole", "COIL-100, 7,200"), ("pendigits", "whole", "Pendigits, 10,992"),
    ("letter", "whole", "Letter, 20,000"),
)


def fig_real(t, d):
    marks = {   # method: (marker, face, edge, size, z, vertical dodge so that equal values stay visible)
        "ToMATo": ("s", t["muted"], t["surface"], MS - 0.5, 3, -0.08),
        "HDBSCAN": ("^", "none", t["ink2"], MS, 2, -0.24),
        "kNN-smoothing + ToMATo": ("D", t["s2"], t["surface"], MS - 1, 5, 0.08),
        "BLURD ToMATo": ("o", t["s1"], t["surface"], MS + 1, 4, 0.24),
    }
    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    y = len(REAL_ROWS)
    ticks, labels = [], []
    for data, part, label in REAL_ROWS:
        y -= 1
        if part is None:
            ax.text(-0.01, y - 0.05, data, ha="left", va="center", fontsize=10.5, fontweight="semibold", color=t["ink"])
            continue
        ticks.append(y)
        labels.append(label)
        rows = d[(d.data == data) & ((d.part == "whole") if part == "whole" else (d.part != "whole"))]
        ax.axhline(y, color=t["grid"], linewidth=0.8, zorder=0)
        for m, (mk, face, edge, size, z, dy) in marks.items():
            v = rows[rows.method == m].ari
            if v.notna().sum() == 0:
                continue
            ax.plot(v.mean(), y + dy, mk, markersize=size, markerfacecolor=face, markeredgecolor=edge,
                    markeredgewidth=RING if face != "none" else 1.4, zorder=z, clip_on=False)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(REAL_ROWS) - 0.4)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("ARI with the true number of classes (HDBSCAN finds its own)", fontsize=10)
    ax.set_title("Eight labelled real data sets, chosen by measured conditions")
    handles = [matplotlib.lines.Line2D([], [], linestyle="none", marker=mk, markersize=size, markerfacecolor=face,
                                       markeredgecolor=t["ink2"] if face == "none" else face,
                                       markeredgewidth=1.4 if face == "none" else 0)
               for mk, face, edge, size, z, dy in marks.values()]
    order = [3, 2, 0, 1]
    ax.legend([handles[i] for i in order], [list(marks)[i].replace(" + ", " → ") for i in order], ncol=4,
              loc="lower left", bbox_to_anchor=(-0.02, 0.995), fontsize=10, handletextpad=0.3, columnspacing=1.4)
    fig.text(0.0, -0.13, "×5: mean of five disjoint random subsets.   * HDBSCAN did not finish within 600 s "
             "per setting.\nHDBSCAN is the better of two settings, picked by ARI.", ha="left", va="top",
             color=t["ink2"], fontsize=9.5, transform=ax.transAxes)
    return fig


# --------------------------------------------------------------------------------------------- overview

ESTABLISHED_ALL = ("ToMATo", "k-means", "spectral", "HDBSCAN")
SIBLING = "kNN-smoothing + ToMATo"
MARGIN = 0.05     # ahead / level / behind: more than MARGIN above, within MARGIN of, more than MARGIN below


def _confirmation_situation(row):
    if row.kind == "shapes":
        i = int(row.data.split("-")[1]) - 70000           # the order of experiments/fast_plain.py in the record
        moons, d, sd = i < 12, (2, 8, 32, 64)[(i % 12) // 3], (0.0, 0.1, 0.2)[i % 3]
        if sd == 0 or d == 2:
            return "Moons and circles, 2-D or without noise"
        return "Two moons with noise coordinates, 8–64-D" if moons else "Two circles with noise coordinates, 8–64-D"
    if row.kind == "blobs":
        family = ("plain", "varied", "aniso", "classification")[(int(row.data.split("-")[1]) - 71000) // 4]
        return {"aniso": "Stretched Gaussian blobs", "classification": "scikit-learn make_classification"}.get(
            family, "Gaussian blobs, 465 to 100,000 points")
    if row.kind == "real":
        return "Object photos: COIL-20, COIL-100" if row.data == "COIL20" else "Single-cell RNA-seq"
    return "Gaussian blobs, 465 to 100,000 points" if int(row.data.split("-")[1]) >= 62003 else None


REAL_SITUATION = {"mnist": "Handwritten digits: MNIST, EMNIST", "emnist_digits": "Handwritten digits: MNIST, EMNIST",
                  "fashion": "Clothing photos: Fashion-MNIST", "emnist_letters": "Handwritten letters: EMNIST",
                  "kmnist": "Cursive Japanese: KMNIST", "coil100": "Object photos: COIL-20, COIL-100",
                  "pendigits": "Pen and letter features: Pendigits, Letter",
                  "letter": "Pen and letter features: Pendigits, Letter"}
SWEEP_SITUATION = {"A gap": "Gaussian clusters close together (4 sd)",
                   "B sizes": "Gaussian clusters of unequal size (16 : 1)",
                   "C spreads": "Gaussian clusters of unequal spread (4 : 1)",
                   "D moons": "Two moons, 64-D, strong noise (sd 0.25)",
                   "E circles": "Two circles, 64-D, noise sd 0.1 (inner denser)"}


def overview_rows():
    """One row per situation: mean ARI of every method over the situation's data sets, and its group."""
    parts = []
    c = pd.read_csv(os.path.join(RESULTS, "confirmation_methods.csv"))
    c["situation"] = c.apply(_confirmation_situation, axis=1)
    parts.append(c.dropna(subset=["situation"]).assign(test="confirmation")[["situation", "test", "data", "method", "ari"]])
    s = pd.read_csv(os.path.join(RESULTS, "denoiser_contrast.csv"))
    named = {sweep: level for sweep, _, _, _, level in CONTRAST}
    s = s[s.level == s.sweep.map(named)]
    parts.append(s.assign(situation=s.sweep.map(SWEEP_SITUATION), test="sweeps",
                          data=s.sweep + "-" + s.seed.astype(str))[["situation", "test", "data", "method", "ari"]])
    r = pd.read_csv(os.path.join(RESULTS, "real_runs.csv"))
    has_subsets = r.groupby("data").part.transform(lambda p: (p != "whole").any())
    r = r[(r.part != "whole") | ~has_subsets]
    parts.append(r.assign(situation=r.data.map(REAL_SITUATION), test="real data",
                          data=r.data + "-" + r.part)[["situation", "test", "data", "method", "ari"]])
    path = os.path.join(RESULTS, "time_budget_large.csv")
    if os.path.exists(path):
        b = pd.read_csv(path)
        b["ari"] = b.ari.where(b.finished == 1, 0.0)       # HDBSCAN stopped after 100 s scores 0
        parts.append(b.assign(situation="Moons and circles with noise, 20,000 to 100,000 points", test="time limit")[
            ["situation", "test", "data", "method", "ari"]])
    long = pd.concat(parts, ignore_index=True)
    rows = []
    for situation, g in long.groupby("situation", sort=False):
        w = g.pivot_table(index="data", columns="method", values="ari").dropna(axis=1)
        mean = w.mean()
        others = mean.drop("BLURD ToMATo")
        established = others[[m for m in ESTABLISHED_ALL if m in others]]
        diff = mean["BLURD ToMATo"] - others.max()
        rows.append({"situation": situation, "sets": len(w), "tests": ", ".join(sorted(g.test.unique())),
                     "blurd": mean["BLURD ToMATo"], "sibling": mean.get(SIBLING, np.nan),
                     "established": established.max(), "established_name": established.idxmax(),
                     "best_other": others.idxmax(), "diff": diff,
                     "group": "ahead" if diff > MARGIN else "behind" if diff < -MARGIN else "level"})
    out = pd.DataFrame(rows)
    out["order"] = out.group.map({"ahead": 0, "level": 1, "behind": 2})
    return out.sort_values(["order", "diff"], ascending=[True, False]).drop(columns="order").reset_index(drop=True)


SHORT = {"kNN-smoothing + ToMATo": "kNN-smoothing", "spectral": "spectral"}
GROUP_TITLES = {"ahead": "Ahead: more than 0.05 above every other method",
                "level": "Level: within 0.05 of the best other method",
                "behind": "Behind: another method more than 0.05 above"}
LABEL = {   # shorter row labels for the figure
    "Two moons, 64-D, strong noise (sd 0.25)": "Two moons, 64-D, strong noise",
    "Gaussian clusters close together (4 sd)": "Clusters close together",
    "Gaussian clusters of unequal size (16 : 1)": "Cluster sizes 16 : 1",
    "Two moons with noise coordinates, 8–64-D": "Two moons + noise coordinates",
    "Handwritten digits: MNIST, EMNIST": "Handwritten digits",
    "Handwritten letters: EMNIST": "Handwritten letters",
    "Clothing photos: Fashion-MNIST": "Clothing photos",
    "Cursive Japanese: KMNIST": "Cursive Japanese characters",
    "Two circles with noise coordinates, 8–64-D": "Two circles + noise coordinates",
    "Moons and circles with noise, 20,000 to 100,000 points": "Noisy shapes, 20k–100k points",
    "Moons and circles, 2-D or without noise": "Shapes, 2-D or no noise",
    "Pen and letter features: Pendigits, Letter": "Pen and letter features",
    "scikit-learn make_classification": "make_classification",
    "Single-cell RNA-seq": "Single-cell RNA-seq",
    "Gaussian clusters of unequal spread (4 : 1)": "Cluster spreads 4 : 1",
    "Object photos: COIL-20, COIL-100": "Turning-object photos",
    "Gaussian blobs, 465 to 100,000 points": "Gaussian blobs",
    "Two circles, 64-D, noise sd 0.1 (inner denser)": "Two circles, inner one denser",
}


def fig_overview(t, rows):
    marks = (   # column, marker, face, size, z: the larger marks lie below, so that equal values stay visible
        ("blurd", "o", t["s1"], MS + 2, 3),
        ("established", "s", t["muted"], MS - 0.5, 4),
        ("sibling", "D", t["s2"], MS - 1.5, 5),
    )
    lines = []
    for group in ("ahead", "level", "behind"):
        lines.append(("head", group))
        lines += [("row", r) for r in rows[rows.group == group].itertuples()]
    fig, ax = plt.subplots(figsize=(5.6, 0.34 * len(lines) + 1.0))
    y = len(lines)
    ticks, labels = [], []
    for kind, item in lines:
        y -= 1
        if kind == "head":
            ax.text(-0.01, y - 0.1, GROUP_TITLES[item], ha="left", va="center", fontsize=10.5,
                    fontweight="semibold", color=t["ink"])
            continue
        r = item
        ticks.append(y)
        labels.append(f"{LABEL.get(r.situation, r.situation)} ({r.sets})")
        ax.axhline(y, color=t["grid"], linewidth=0.8, zorder=0)
        best = max(r.established, r.sibling if not np.isnan(r.sibling) else -1)
        ax.plot([r.blurd, best], [y, y], color=t["axis"], linewidth=2.2, zorder=1, solid_capstyle="round")
        for col, mk, face, size, z in marks:
            v = getattr(r, col)
            if np.isnan(v):
                continue
            ax.plot(max(v, 0), y, mk, markersize=size, markerfacecolor=face, markeredgecolor=t["surface"],
                    markeredgewidth=RING, zorder=z, clip_on=False)
        strong = r.group != "level"
        ax.text(1.04, y, f"{r.diff:+.2f}".replace("-", "−"), ha="left", va="center", fontsize=10.5,
                color=t["ink"], fontweight="semibold" if strong else "normal", transform=ax.get_yaxis_transform())
        ax.text(1.16, y, SHORT.get(r.best_other, r.best_other), ha="left", va="center", fontsize=10,
                color=t["ink2"], transform=ax.get_yaxis_transform())
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(lines) - 0.4)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("mean ARI (1 = the true clusters); in brackets: number of data sets", fontsize=10)
    ax.set_title("Where BLURD ToMATo is ahead, level and behind", pad=34)
    handles = [matplotlib.lines.Line2D([], [], linestyle="none", marker=mk, markersize=size, markerfacecolor=face,
                                       markeredgewidth=0) for _, mk, face, size, _ in marks]
    ax.legend(handles, ["BLURD ToMATo", "best established method", "kNN-smoothing → ToMATo"], ncol=3,
              loc="lower left", bbox_to_anchor=(-0.02, 0.995), fontsize=10, handletextpad=0.3, columnspacing=1.2)
    ax.text(1.04, len(lines) - 1 - 0.1, "BLURD minus the best other", ha="left", va="center", fontsize=9.5,
            color=t["ink2"], transform=ax.get_yaxis_transform())
    return fig


def main():
    warnings.simplefilter("ignore")
    os.makedirs(OUT, exist_ok=True)
    r = rings()
    sweep = pd.read_csv(os.path.join(RESULTS, "rounds_sweep.csv"))
    methods = pd.read_csv(os.path.join(RESULTS, "confirmation_methods.csv"))
    small = methods[methods.kind == "shapes"].assign(finished=1)
    contrast = pd.read_csv(os.path.join(RESULTS, "denoiser_contrast.csv"))
    path = os.path.join(RESULTS, "time_budget_large.csv")
    large = pd.read_csv(path) if os.path.exists(path) else None
    real = pd.read_csv(os.path.join(RESULTS, "real_runs.csv"))
    overview = overview_rows()
    for mode, t in THEMES.items():
        style(t)
        for name, fig in (("overview", fig_overview(t, overview)), ("blur_rings", fig_rings(t, r)), ("rounds", fig_rounds(t, sweep)),
                          ("methods", fig_methods(t, methods)), ("groups", fig_groups(t, methods)),
                          ("time_budget", fig_budget(t, small, large)), ("denoisers", fig_contrast(t, contrast)),
                          ("real_data", fig_real(t, real))):
            fig.savefig(os.path.join(OUT, f"{name}-{mode}.png"), dpi=200, bbox_inches="tight", pad_inches=0.15)
            plt.close(fig)
    print("written to", OUT)


if __name__ == "__main__":
    main()
