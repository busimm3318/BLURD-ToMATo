"""Blobs joined by thin necks in low dimensions: does LiftClust beat ToMATo and HDBSCAN there? (pre-registered)

The one kind of data where the final LiftClust came first in section 16 was 2-D blobs touching through narrow
bridges (Aggregation 0.996, flame 0.902; ToMATo 0.666 and 0.707 on the same graph). This tests that niche on data
not seen before, in two arms.

Synthetic arm (`make_neck`; seeds never used before): k Gaussian blobs (sd 0.8-1.2) in a chain, consecutive centres
6 apart in a random direction (any two centres at least 6 apart), each consecutive pair joined by a neck: points
uniform along 70 % of the segment between the two centres with Gaussian jitter of sd 0.3 across it, as many as a
share s of the smaller blob. Neck points take the label of the nearer end. Grid: d in {2, 3} x k in {2, 3, 5} x
s in {0.04 (thin), 0.12 (thick)} x sizes {equal (1,000 each), unequal (geometric from 500 to 2,000, shuffled)} x
seeds {1000, 1001, 1002}: 72 data sets.

Real arm: the 50 low-dimensional sets of Gagolewski's clustering benchmark (github.com/gagolews/clustering-data-v1,
batteries fcps, graves, other, wut, and sipu/worms_2) that were never used here, reduced by a rule that uses only the
data and the reference labels (labels0), fixed before any method was run on them (`select`):
    d <= 3, no noise points (label 0), k >= 2, and the true clusters touch thinly with a valley between them:
    in the symmetrised 10-NN graph the share c of edges that join different true clusters is in (0, 0.05], and the
    median kNN density (1 / mean distance to the 10 neighbours) of the points on those edges is at most 0.8 x the
    median density of all points.
The selected sets are listed in the "Selected" section below (computed before the runs).

Methods (k = the true number of clusters for those that take it):
    LiftClust          the final design (estimator defaults)
    ToMATo             the same 48-NN graph and merge, height = log mean neighbour distance (LiftClust without
                       lifting and blade)
    HDBSCAN            scikit-learn, min_cluster_size 5 (default) and max(5, n / 2k); noise points are given the
                       label of their nearest non-noise point; the better of the two settings per data set counts
                       (an oracle choice, in HDBSCAN's favour)
    reported only      k-means (10 starts), LiftClust development version (m 32, T 20, no blade)
Measure: ARI on all points.

Criterion, for each opponent O (ToMATo; HDBSCAN): LiftClust beats O if
    (a) over all data sets of both arms, the mean paired ARI difference LiftClust - O has a 95 % bootstrap confidence
        interval (10,000 resamples of the data sets, seed 0) whose lower end is above 0, and
    (b) in each arm separately, wins > losses (a win or loss is a difference beyond 0.02).
The niche holds if LiftClust beats both.
Expected: against ToMATo, a win in the synthetic arm (the lifting fills hollows along a neck before the merge) and
uncertain in the real arm; against HDBSCAN (mutual reachability is built to cut thin bridges, and it gets its better
setting), a loss or a tie, so the niche should not hold as a whole.

Selected (by `select`, before any method was run on them; 14 of 50):
    fcps/target, fcps/twodiamonds, fcps/wingnut, graves/parabolic, graves/ring_outliers, wut/labirynth, wut/mk1,
    wut/mk2, wut/mk4, wut/smile, wut/twosplashes, wut/x1, wut/z2, wut/z3
    (left out: 14 with no edge between true clusters, 8 with noise points, 2 four-dimensional, 12 that touch too much
    or without a valley). The synthetic sets are all used; 67 of the 72 also pass the same rule (the other 5 are
    3-D thick necks whose boundary density is above 0.8).

    python -m experiments.neck fetch | select | run | report
"""
from __future__ import annotations

import gzip
import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"neck_{t}.csv") for t in ("select", "runs")}
DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "bench", "cdv1")
URL = "https://raw.githubusercontent.com/gagolews/clustering-data-v1/master/{}.{}.gz"
POOL = tuple(f"fcps/{n}" for n in ("atom", "chainlink", "engytime", "hepta", "lsun", "target", "tetra",
                                   "twodiamonds", "wingnut")) + \
    tuple(f"graves/{n}" for n in ("dense", "fuzzyx", "line", "parabolic", "ring", "ring_noisy", "ring_outliers",
                                  "zigzag", "zigzag_noisy", "zigzag_outliers")) + \
    tuple(f"other/{n}" for n in ("chameleon_t4_8k", "chameleon_t5_8k", "chameleon_t7_10k", "chameleon_t8_8k",
                                 "hdbscan", "iris", "iris5", "square")) + ("sipu/worms_2",) + \
    tuple(f"wut/{n}" for n in ("circles", "cross", "graph", "isolation", "labirynth", "mk1", "mk2", "mk3", "mk4",
                               "olympic", "smile", "stripes", "trajectories", "trapped_lovers", "twosplashes",
                               "windows", "x1", "x2", "x3", "z1", "z2", "z3"))
GRID = [(d, k, s, u, seed) for d in (2, 3) for k in (2, 3, 5) for s in (0.04, 0.12) for u in (False, True)
        for seed in (1000, 1001, 1002)]


def fetch():
    import shutil
    import urllib.request

    for p in POOL:
        os.makedirs(os.path.join(DATA, os.path.dirname(p)), exist_ok=True)
        for e in ("data", "labels0"):
            path = os.path.join(DATA, f"{p}.{e}.gz")
            if not os.path.exists(path):
                with urllib.request.urlopen(URL.format(p, e)) as r, open(path, "wb") as fh:
                    shutil.copyfileobj(r, fh)


def load_real(p):
    with gzip.open(os.path.join(DATA, f"{p}.data.gz"), "rt") as f:
        X = np.loadtxt(f, ndmin=2)
    with gzip.open(os.path.join(DATA, f"{p}.labels0.gz"), "rt") as f:
        y = np.loadtxt(f, dtype=int).ravel()
    return np.ascontiguousarray(X, dtype=np.float64), y


def make_neck(d, k, s, unequal, seed, base=1000, gap=6.0, jitter=0.3):
    """Chain of k Gaussian blobs joined by necks. Returns (X, y)."""
    rng = np.random.default_rng(seed * 1000 + d * 100 + k * 10 + int(s * 100) % 10 + int(unequal))
    centres = [np.zeros(d)]
    for _ in range(1, k):
        for _ in range(10_000):
            u = rng.normal(size=d)
            c = centres[-1] + gap * u / np.linalg.norm(u)
            if all(np.linalg.norm(c - q) >= gap - 1e-9 for q in centres):
                break
        centres.append(c)
    sizes = (np.geomspace(500, 2000, k)[rng.permutation(k)] if unequal else np.full(k, base)).round().astype(int)
    sds = rng.uniform(0.8, 1.2, k)
    X = [centres[i] + sds[i] * rng.normal(size=(sizes[i], d)) for i in range(k)]
    y = [np.full(sizes[i], i) for i in range(k)]
    for i in range(1, k):
        a, b = centres[i - 1], centres[i]
        m = int(round(s * min(sizes[i - 1], sizes[i])))
        t = rng.uniform(0.15, 0.85, m)
        pts = a + t[:, None] * (b - a) + jitter * rng.normal(size=(m, d))
        X.append(pts)
        y.append(np.where(t < 0.5, i - 1, i))
    return np.vstack(X), np.concatenate(y)


def neck_stats(X, y, m=10):
    """(share of 10-NN edges joining different true clusters, boundary / overall median kNN density)."""
    D, I = lc.knn_graph(X, m, method="kdtree" if X.shape[1] <= 3 else "exact")
    dens = 1.0 / (D.mean(1) + 1e-300)
    cross = y[I] != y[:, None]
    c = float(cross.mean())
    on = cross.any(1) | np.isin(np.arange(len(X)), I[cross])
    ratio = float(np.median(dens[on]) / np.median(dens)) if on.any() else np.nan
    return c, ratio


def select(out=OUT["select"]):
    rows = []
    for p in POOL:
        X, y = load_real(p)
        n, d = X.shape
        noise = int((y == 0).sum())
        k = len(np.unique(y[y > 0]))
        c, ratio = neck_stats(X, y) if d <= 3 and noise == 0 else (np.nan, np.nan)
        ok = bool(d <= 3 and noise == 0 and k >= 2 and 0 < c <= 0.05 and ratio <= 0.8)
        rows.append(dict(data=p, n=n, d=d, k=k, noise=noise, cross=c, boundary_density=ratio, selected=ok))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def _hdbscan(X, mcs):
    from scipy.spatial import cKDTree
    from sklearn.cluster import HDBSCAN

    lab = HDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(X)
    noise = lab < 0
    if noise.all():
        return np.zeros(len(X), dtype=int)
    if noise.any():
        _, j = cKDTree(X[~noise]).query(X[noise])
        lab[noise] = lab[~noise][j]
    return lab


def methods(X, k):
    from sklearn.cluster import KMeans

    from liftclust import LiftClust

    out = {}
    est = LiftClust(move=0, n_clusters=k).fit(X)
    out["LiftClust"] = est.labels_
    D, I = est.neighbors_
    out["ToMATo"] = lc.merge(np.log(D.mean(1) + 1e-300), I, k)[0]
    out["HDBSCAN (5)"] = _hdbscan(X, 5)
    out["HDBSCAN (n/2k)"] = _hdbscan(X, max(5, len(X) // (2 * k)))
    out["k-means"] = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    out["LiftClust (development)"] = LiftClust(move=0, n_clusters=k, n_neighbors=32, n_steps=20, blade=0).fit(X).labels_
    return out


def run(out=OUT["runs"]):
    rows = []
    sel = pd.read_csv(OUT["select"])
    real = sel[sel.selected].data.tolist()
    sets = [("synthetic", f"d{d}-k{k}-s{s}-{'uneq' if u else 'eq'}-{seed}", (d, k, s, u, seed))
            for d, k, s, u, seed in GRID] + [("real", p, None) for p in real]
    for arm, name, spec in sets:
        t0 = time.perf_counter()
        if arm == "synthetic":
            X, y = make_neck(*spec)
        else:
            X, y = load_real(name)
        k = len(np.unique(y))
        for method, lab in methods(X, k).items():
            rows.append(dict(arm=arm, data=name, n=len(X), d=X.shape[1], k=k, method=method,
                             ari=lc.scores(y, lab)[0], clusters=len(np.unique(lab))))
        print(arm, name, f"{time.perf_counter() - t0:.1f}s",
              {r["method"]: round(r["ari"], 3) for r in rows if r["data"] == name}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def table(df):
    A = df.pivot_table(index=["arm", "data"], columns="method", values="ari")
    A["HDBSCAN"] = A[["HDBSCAN (5)", "HDBSCAN (n/2k)"]].max(axis=1)
    return A


def report():
    pd.set_option("display.width", 250)
    if os.path.exists(OUT["select"]):
        s = pd.read_csv(OUT["select"])
        print(s.round(3).to_string(index=False))
        print("selected:", s[s.selected].data.tolist())
    if not os.path.exists(OUT["runs"]):
        return
    A = table(pd.read_csv(OUT["runs"]))
    cols = ["LiftClust", "ToMATo", "HDBSCAN", "k-means", "LiftClust (development)", "HDBSCAN (5)", "HDBSCAN (n/2k)"]
    print(A.groupby(level="arm")[cols].mean().round(3).to_string())
    print(A.loc["real", cols].round(3).to_string())
    rng = np.random.default_rng(0)
    verdict = {}
    for opp in ("ToMATo", "HDBSCAN"):
        diff = (A["LiftClust"] - A[opp]).to_numpy()
        boot = rng.choice(diff, size=(10_000, len(diff)), replace=True).mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        arms = {}
        for arm in ("synthetic", "real"):
            dd = (A.loc[arm, "LiftClust"] - A.loc[arm, opp])
            arms[arm] = (int((dd > 0.02).sum()), int((dd.abs() <= 0.02).sum()), int((dd < -0.02).sum()))
        ok = lo > 0 and all(w > l for w, _, l in arms.values())
        verdict[opp] = ok
        print(f"vs {opp}: mean diff {diff.mean():+.3f} (95% CI {lo:+.3f} .. {hi:+.3f}); win/tie/loss {arms} -> {ok}")
    print("niche holds (beats both):", all(verdict.values()))



def figure(names=("wut/labirynth", "wut/z2", "graves/parabolic", "fcps/target", "wut/smile", "graves/ring_outliers")):
    """Figure 29: six real neck sets, true labels against LiftClust, ToMATo and HDBSCAN (its better setting)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.optimize import linear_sum_assignment

    from experiments.common import FIG, INK, INK2, SERIES, SURFACE, korean_font

    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    A = table(pd.read_csv(OUT["runs"])).loc["real"]
    cols = ["정답", "LiftClust", "ToMATo", "HDBSCAN (나은 설정)"]
    fig, axes = plt.subplots(len(names), 4, figsize=(11.5, 2.75 * len(names)))
    gray = "#b9b8b3"

    def colours(y, lab):
        """Colour each found cluster as the true cluster it overlaps most (one to one); the rest grey."""
        ty, tl = np.unique(y), np.unique(lab)
        M = np.array([[np.sum((y == a) & (lab == b)) for b in tl] for a in ty])
        r, c = linear_sum_assignment(-M)
        cmap = {tl[j]: SERIES[i % len(SERIES)] for i, j in zip(r, c)}
        return [cmap.get(v, gray) for v in lab]

    for row, name in enumerate(names):
        X, y = load_real(name)
        k = len(np.unique(y))
        found = methods(X, k)
        h = max(("HDBSCAN (5)", "HDBSCAN (n/2k)"), key=lambda m: A.loc[name, m])
        for col, (title, lab) in enumerate(zip(cols, (y, found["LiftClust"], found["ToMATo"], found[h]))):
            ax = axes[row, col]
            truth = [SERIES[i % len(SERIES)] for i in np.searchsorted(np.unique(y), y)]   # same order as colours()
            ax.scatter(X[:, 0], X[:, 1], s=4, c=colours(y, lab) if col else truth, linewidths=0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor(SURFACE)
            for sp in ax.spines.values():
                sp.set_color("#e4e3df")
            if col == 0:
                ax.set_ylabel(f"{name.split('/')[1]}\nn {len(X):,}, k {k}", fontsize=9.5, color=INK2)
            ari = "" if col == 0 else f"  ARI {lc.scores(y, lab)[0]:.2f}"
            ax.set_title(f"{title}{ari}" if row == 0 else ari.strip(), fontsize=10, color=INK, loc="left")
    fig.text(0.01, 0.005, "색: 찾은 군집마다 가장 많이 겹치는 정답 군집의 색(일대일), 남는 군집은 회색. 위 세 줄은 LiftClust가 "
             "앞선 곳, 아래 세 줄은 HDBSCAN이 앞선 곳.", fontsize=9, color=INK2)
    fig.subplots_adjust(bottom=0.03)
    out = os.path.join(FIG, "fig29_necks.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    {"fetch": fetch, "select": select, "run": run, "report": report, "figure": figure}[
        sys.argv[1] if len(sys.argv) > 1 else "report"]()
