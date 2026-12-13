"""How the best number of lifting steps T and of neighbours m change with the dimension, at three levels of difficulty,
and a function d -> (T, m) (the author's request; pre-registered).

Sections 12 and 14.2 suggested that both grow with the dimension: m = 64 helped the 8-D mixture (0.32 -> 0.52) and
hurt digits; T did not matter in 2-D and was best at 20-40 in high dimensions. Here this is measured on purpose-made
data where only the dimension and the difficulty change.

Data (`make`): isotropic Gaussian mixtures, n = 20,000, k = 10 equal-weight components with unit variance, means
s * N(0, I_d). Difficulty is fixed by the Bayes limit, not by s: s is set by bisection so that assigning every point to
its nearest true mean (the Bayes rule here) gives ARI = 0.99 (easy), 0.90 (medium) or 0.75 (hard). The difficulty is
then the same in every dimension for an ideal method (a smoke test of the generator: s = 42.6 / 13.8 / 7.3 in 2-D and
0.40 / 0.30 / 0.25 in 128-D).

LiftClust as defined (`core.py`): m-NN exact graph used for the heights and the downhill, r = median distance to the
(m/2)-th neighbour, eta = 0.05, merge to the true k; and the same with the curved blade (lambda = 0.5, section 14.3).
Grid: m in {8, 16, 32, 64, 128} x T in {1, 2, 3, 5, 10, 20, 40, 80}. k-means (sklearn, 10 starts) is reported for
reference.

Fit set: d in {2, 4, 8, 16, 32, 64, 128} x 3 levels x seeds 0-4. For each variant (plain, blade) and each (d, level):
    A(m, T) = mean ARI over the seeds; range = max A - min A. Cells with range < 0.02 are reported as "T and m do not
    matter" and left out of the fit. Otherwise the best region is every (m, T) with A >= max A - 0.01, and the cell's
    point is the mean of log2 m and of log2 T over that region (weight = range).
    The function: weighted least squares log2 m* = a + b log2 d and log2 T* = c + e log2 d over the cells of all three
    levels (a level term is fitted alongside only to report how much the difficulty shifts the optimum; it is not part
    of the function, since the difficulty is unknown without labels). Used as m(d) = round(2^(a + b log2 d)) clipped
    to [8, 128] and T(d) = round(2^(c + e log2 d)) clipped to [1, 80] (no extrapolation beyond the grid).
Checks (the function fixed by the fit above; nothing is re-chosen):
    F1 held-out synthetic: d in {3, 6, 12, 24, 48, 96} x 3 levels x seeds 100-102. Criterion per variant: mean ARI of
       the function's (m, T) >= that of the default (32, 20) + 0.02, and >= that of the best grid configuration
       (chosen on these same data: an optimistic upper bound) - 0.03.
    F2 real data: the 7 evaluation sets of section 3 (d = 2, 2, 2, 2, 8, 64, 50). Criterion per variant: mean ARI of
       the function's (m, T) >= the default's - 0.005 (the function does no harm off the synthetic family).
Expected: b > 0 and e > 0 (both grow with d); in 2-D T and m hardly matter; harder levels want larger m. F1 should
pass (same family of data); F2 is uncertain: a larger m helped the 8-D mixture and hurt digits in section 12.
Limits fixed in advance: n and k are not varied (n / k = 2,000 points per cluster bounds a sensible m), eta stays 0.05
(T and eta act together through eta T).

    python -m experiments.lift_dim fit | check | real | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments.lift_blade_grid import bladed
from experiments.lift_downhill import lift_path

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_dim_{t}.csv") for t in ("fit", "check", "real")}
N, K = 20_000, 10
LEVELS = {"easy": 0.99, "medium": 0.90, "hard": 0.75}
MS = (8, 16, 32, 64, 128)
TS = (1, 2, 3, 5, 10, 20, 40, 80)
D_FIT, SEEDS_FIT = (2, 4, 8, 16, 32, 64, 128), range(5)
D_CHECK, SEEDS_CHECK = (3, 6, 12, 24, 48, 96), range(100, 103)
DEFAULT = (32, 20)


def make(d, level, seed, n=N, k=K):
    """Mixture whose Bayes (nearest true mean) ARI is LEVELS[level]. Returns (X, y, s, bayes ARI)."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng([d, seed])
    M = rng.normal(size=(k, d))
    y = rng.integers(k, size=n)
    E = rng.normal(size=(n, d))

    def bayes(s):
        X, C = s * M[y] + E, s * M
        return adjusted_rand_score(y, np.argmin((C * C).sum(1)[None] - 2 * X @ C.T, 1))

    lo, hi = 0.0, 50.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bayes(mid) < LEVELS[level] else (lo, mid)
    s = (lo + hi) / 2
    return s * M[y] + E, y, s, bayes(s)


def kmeans_ari(X, y, k):
    from sklearn.cluster import KMeans

    return lc.scores(y, KMeans(k, n_init=10, random_state=0).fit_predict(X))[0]


def run_configs(X, y, k, configs, G=None):
    """ARI of plain and blade LiftClust for every (m, T) in configs. G: a precomputed exact graph with >= max m."""
    ms = sorted({m for m, _ in configs})
    if G is None:
        G = lc.knn_graph(X, max(ms))
    rows = []
    for m in ms:
        D, I = np.ascontiguousarray(G[0][:, :m]), np.ascontiguousarray(G[1][:, :m])
        r, tie = lc.reference_radius(D), D.mean(1)
        Tm = sorted(T for mm, T in configs if mm == m)
        path = lift_path(D, I, r, lc.DEFAULTS["eta"], steps=max(Tm))
        for T in Tm:
            (lab0, _), (lab, _), _ = bladed(X, path[T - 1], I, k, tie, r)
            rows.append(dict(m=m, T=T, plain=lc.scores(y, lab0)[0], blade=lc.scores(y, lab)[0],
                             clusters=int(lab0.max() + 1)))
    return rows


def _synthetic(ds, seeds, out, configs_for):
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(zip(old.d, old.level, old.seed)) if old is not None else set()
    rows = old.to_dict("records") if old is not None else []
    for d in ds:
        for level in LEVELS:
            for seed in seeds:
                if (d, level, seed) in done:
                    continue
                t0 = time.perf_counter()
                X, y, s, b = make(d, level, seed)
                km = kmeans_ari(X, y, K)
                for q in run_configs(X, y, K, configs_for(d)):
                    rows.append(dict(d=d, level=level, seed=seed, scale=s, bayes=b, kmeans=km, **q))
                print(f"d {d:3d} {level:6s} seed {seed}: {time.perf_counter() - t0:5.1f}s, k-means {km:.3f}", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    return rows


GRID = [(m, T) for m in MS for T in TS]


def fit_run(out=OUT["fit"]):
    return _synthetic(D_FIT, SEEDS_FIT, out, lambda d: GRID)


def cells(df, variant):
    """Per (d, level): best region of the mean-ARI surface, its log-centre, the range, the best and default ARI."""
    res = []
    for (d, level), g in df.groupby(["d", "level"]):
        A = g.groupby(["m", "T"])[variant].mean()
        best, rng_ = A.max(), A.max() - A.min()
        near = A[A >= best - 0.01].index
        res.append(dict(d=d, level=level, best=best, range=rng_, default=A.get(DEFAULT, np.nan),
                        m_best=A.idxmax()[0], T_best=A.idxmax()[1], n_near=len(near),
                        lm=np.mean([np.log2(m) for m, _ in near]), lT=np.mean([np.log2(T) for _, T in near]),
                        kmeans=g.kmeans.mean(), bayes=g.bayes.mean()))
    return pd.DataFrame(res)


def _wls(x, y, w, extra=None):
    """Weighted least squares; returns (coefficients, standard errors)."""
    A = np.column_stack([np.ones_like(x), x] + ([] if extra is None else [extra]))
    W = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
    res = (y - A @ coef) * W
    dof = max(len(y) - A.shape[1], 1)
    cov = np.linalg.inv((A * W[:, None]).T @ (A * W[:, None])) * (res @ res) / dof
    return coef, np.sqrt(np.diag(cov))


def function(variant, out=OUT["fit"]):
    """Fitted d -> (m, T) for a variant, from the fit set. Returns (callable, info)."""
    c = cells(pd.read_csv(out), variant)
    use = c[c.range >= 0.02]
    x, w = np.log2(use.d.to_numpy(float)), use.range.to_numpy()
    (a, b), se_m = _wls(x, use.lm.to_numpy(), w)
    (cc, e), se_t = _wls(x, use.lT.to_numpy(), w)
    lvl = use.level.map({"easy": 0.0, "medium": 1.0, "hard": 2.0}).to_numpy()
    coef_ml, _ = _wls(x, use.lm.to_numpy(), w, lvl)
    coef_tl, _ = _wls(x, use.lT.to_numpy(), w, lvl)

    def f(d):
        m = int(np.clip(round(2 ** (a + b * np.log2(d))), 8, 128))
        T = int(np.clip(round(2 ** (cc + e * np.log2(d))), 1, 80))
        return m, T

    info = dict(a=a, b=b, se_b=se_m[1], c=cc, e=e, se_e=se_t[1], cells_used=len(use), cells_flat=int((c.range < 0.02).sum()),
                level_shift_log2m=coef_ml[2], level_shift_log2T=coef_tl[2])
    return f, info


def check_run(out=OUT["check"]):
    fns = {v: function(v)[0] for v in ("plain", "blade")}

    def configs(d):
        return sorted(set(GRID) | {fns["plain"](d), fns["blade"](d), DEFAULT})

    return _synthetic(D_CHECK, SEEDS_CHECK, out, configs)


def real_run(out=OUT["real"]):
    fns = {v: function(v)[0] for v in ("plain", "blade")}
    rows = []
    for name in lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k, d = len(np.unique(y)), X.shape[1]
        configs = sorted({fns["plain"](d), fns["blade"](d), DEFAULT})
        for q in run_configs(X, y, k, configs):
            rows.append(dict(data=name, d=d, **q))
        print(name, d, configs, {(q["m"], q["T"]): (round(q["plain"], 3), round(q["blade"], 3)) for q in rows
                                 if q["data"] == name}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def report():
    pd.set_option("display.width", 250)
    if not os.path.exists(OUT["fit"]):
        return
    df = pd.read_csv(OUT["fit"])
    for v in ("plain", "blade"):
        c = cells(df, v)
        print(f"--- {v}: best region per (d, level); range < 0.02 = T and m do not matter")
        print(c.round(3).to_string(index=False))
        f, info = function(v)
        print(v, {k_: round(x, 3) if isinstance(x, float) else x for k_, x in info.items()})
        print(v, "function:", {d: f(d) for d in D_FIT + D_CHECK})
    if os.path.exists(OUT["check"]):
        ch = pd.read_csv(OUT["check"])
        for v in ("plain", "blade"):
            f = function(v)[0]
            got = []
            for (d, level), g in ch.groupby(["d", "level"]):
                A = g.groupby(["m", "T"])[v].mean()
                grid = A[A.index.isin(GRID)]
                got.append(dict(d=d, level=level, function=A.loc[f(d)], default=A.loc[DEFAULT], oracle=grid.max(),
                                fm=f(d), kmeans=g.kmeans.mean()))
            got = pd.DataFrame(got)
            print(f"--- F1 {v}")
            print(got.round(3).to_string(index=False))
            mf, md_, mo = got.function.mean(), got.default.mean(), got.oracle.mean()
            print(f"F1 {v}: function {mf:.3f}, default {md_:.3f}, grid oracle {mo:.3f} -> "
                  f"{mf >= md_ + 0.02 and mf >= mo - 0.03}")
    if os.path.exists(OUT["real"]):
        re_ = pd.read_csv(OUT["real"])
        for v in ("plain", "blade"):
            f = function(v)[0]
            rows = []
            for name, g in re_.groupby("data", sort=False):
                d = int(g.d.iloc[0])
                A = g.set_index(["m", "T"])[v]
                rows.append(dict(data=name, d=d, fm=f(d), function=A.loc[f(d)], default=A.loc[DEFAULT]))
            rows = pd.DataFrame(rows)
            print(f"--- F2 {v}")
            print(rows.round(3).to_string(index=False))
            print(f"F2 {v}: function {rows.function.mean():.3f} vs default {rows.default.mean():.3f} -> "
                  f"{rows.function.mean() >= rows.default.mean() - 0.005}")


def figure():
    """Figure 26: the best T and m by dimension with the fitted functions, and the best attainable ARI by dimension."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from experiments.common import FIG, GRID as GRIDLINE, INK, INK2, SERIES, SURFACE, korean_font

    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    df = pd.read_csv(OUT["fit"])
    var = {"plain": ("LiftClust", SERIES[0], "-"), "blade": ("LiftClust + 곡면 칼날", SERIES[1], "--")}
    lev = {"easy": ("쉬움 (이론 최선 ARI 0.99)", "o"), "medium": ("보통 (0.90)", "s"), "hard": ("어려움 (0.75)", "^")}
    fig = plt.figure(figsize=(12.5, 8.6))
    gs = fig.add_gridspec(2, 6, hspace=0.42, wspace=0.9)
    top = [fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6])]
    bottom = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(3)]

    def style(ax, title):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRIDLINE, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks(D_FIT, [str(d) for d in D_FIT])
        ax.set_xlabel("차원 d", fontsize=9.5, color=INK2)

    dd = np.geomspace(2, 128, 50)
    for ax, key, title, ticks, default in ((top[0], "lT", "가장 좋은 갱신 횟수 T*", TS, 20),
                                           (top[1], "lm", "가장 좋은 이웃 수 m*", MS, 32)):
        style(ax, title)
        ax.set_yscale("log", base=2)
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.axhline(default, color=INK2, lw=1, ls=":")
        ax.text(150, default, f"기본값\n{default}", fontsize=8.5, color=INK2, va="center")
        for v, (vname, col, ls) in var.items():
            c = cells(df, v)
            _, info = function(v)
            off = 0.94 if v == "plain" else 1.06
            for level, (lname, mk) in lev.items():
                q = c[c.level == level]
                used = q.range >= 0.02
                ax.scatter(q.d[used] * off, 2 ** q[key][used], marker=mk, s=46, color=col, edgecolor=SURFACE, lw=1.5,
                           zorder=3)
                ax.scatter(q.d[~used] * off, 2 ** q[key][~used], marker=mk, s=46, facecolor="none", edgecolor=col,
                           lw=1.2, zorder=3)
            a, b = (info["c"], info["e"]) if key == "lT" else (info["a"], info["b"])
            ax.plot(dd, 2 ** (a + b * np.log2(dd)), color=col, lw=2, ls=ls)

    for ax, (level, (lname, mk)) in zip(bottom, lev.items()):
        style(ax, f"얻을 수 있는 최고 ARI: {lname.split(' ')[0]}")
        ax.set_ylim(-0.03, 1.03)
        q = df[df.level == level]
        km = q.groupby("d").kmeans.mean()
        ax.plot(km.index, km.values, color=SERIES[2], lw=2, marker="D", ms=5, label="k-means")
        dflt = q[(q.m == DEFAULT[0]) & (q["T"] == DEFAULT[1])].groupby("d").plain.mean()
        ax.plot(dflt.index, dflt.values, color=INK2, lw=1.5, ls=":", marker="x", ms=6, label="LiftClust 기본 (32, 20)")
        for v, (vname, col, ls) in var.items():
            best = cells(df, v).query("level == @level").set_index("d").best
            ax.plot(best.index, best.values, color=col, lw=2, ls=ls, marker=mk, ms=5, label=f"{vname}, 격자 최고")
        ax.set_ylabel("ARI" if level == "easy" else "", fontsize=9.5, color=INK2)
    from matplotlib.lines import Line2D

    fits = {v: function(v)[1] for v in var}
    handles = [Line2D([], [], color=col, lw=2, ls=ls, label=f"{vname}: T* ≈ {2 ** fits[v]['c']:.0f}·$d^{{{fits[v]['e']:.2f}}}$, "
                      f"m* ≈ {2 ** fits[v]['a']:.0f}·$d^{{{fits[v]['b']:.2f}}}$") for v, (vname, col, ls) in var.items()]
    handles += [Line2D([], [], color=SERIES[2], lw=2, marker="D", ms=5, label="k-means"),
                Line2D([], [], color=INK2, lw=1.5, ls=":", marker="x", ms=6, label="LiftClust 기본 (32, 20)")]
    handles += [Line2D([], [], color=INK2, lw=0, marker=mk, ms=7, label=lname) for lname, mk in lev.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=9, frameon=False,
               labelcolor=INK2)
    fig.text(0.01, 0.005, "가우스 혼합 2만 개, 군집 10개, 표본 5개 평균. 빈 기호는 조합을 바꿔도 ARI 차이가 0.02 미만이라 맞추기에서 뺀 조건. "
             "T*, m*는 최고 ARI에서 0.01 이내인 조합들의 (로그) 중심.\n아래 그림의 색 선은 격자(m × T 40개)에서 가장 좋은 조합의 ARI (같은 데이터에서 고른 상한).", fontsize=8.5, color=INK2)
    out = os.path.join(FIG, "fig26_dimension.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    {"fit": fit_run, "check": check_run, "real": real_run, "report": report, "figure": figure}[
        sys.argv[1] if len(sys.argv) > 1 else "report"]()
