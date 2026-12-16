"""Lift-filtered contraction, decoupled from T(d), against plain mean shift (the author's go-ahead; pre-registered).

Section 15.4 (seen after the run, so a hypothesis here): moving every point towards its lifted-near neighbours before
clustering raised the high-dimensional sets a lot (synthetic 96-D 0.16 -> 0.67, digits 0.58 -> 0.75) and wrecked
2-D ones, where the contraction ran T(d) = 80 times. Two open questions: does it help once the number of
contraction steps is its own (small) number, and is it the lift that helps, or would plain mean shift do the same?

Method ("lift-filtered contraction"): the final design's heights z (48-NN graph, r, T(d) steps of eta 0.05, one axis)
are computed on the original points; then M times, every point moves a share alpha of the way to the mean position
of its graph neighbours that are near in the lifted space, |x_i - x_j|^2 + (z_i - z_j)^2 < r^2 (itself included; the
distances follow the moving points, the neighbour lists and r stay); then the final LiftClust runs on the moved
points (a new 48-NN graph).
Control ("mean shift, no lift"): the same with the height term removed, |x_i - x_j|^2 < r^2: a flat-kernel blurring
mean shift of bandwidth r on the same graph (Fukunaga & Hostetler 1975; Cheng 1995). It isolates what the lift adds.

Step 1, development data only (section 15's: S1 = 54 held-out synthetic sets of section 12.1, S2 = the 10 sets of
section 3): for each of the two methods, the grid M in {1, 2, 3, 5, 10} x alpha in {0.5, 1}; the configuration with
the best (S1 + S2) / 2 among those that lose at most 0.10 ARI on every set of S2 against the final design is chosen
(none if none qualifies).
Step 2, data never used here: (a) 40 sets of Gagolewski's benchmark (uci: ecoli, glass, ionosphere, sonar, statlog,
wdbc, wine, yeast; g2mg and h2mg with d in {2, 8, 32, 128} x s in {10, 30, 50, 70}; sets with noise points dropped),
(b) 54 new synthetic sets of section 12.1's generator (d in {3, 6, 12, 24, 48, 96} x 3 levels x seeds 200-202).
Criteria (pooled over (a) and (b); a win or loss is an ARI difference beyond 0.02; bootstrap over data sets, 10,000
resamples, seed 0):
    H1 the contraction helps: chosen lift-filtered contraction vs the final design: mean difference >= +0.02 with the
       95 % interval's lower end above 0, and wins > losses
    H2 the lift is what helps: chosen lift-filtered contraction vs the chosen mean shift: mean difference with the 95 %
       interval's lower end above 0, and wins > losses
k-means (10 starts) is reported for reference.
Expected: H1 holds, carried by the higher-dimensional sets; H2 fails, plain mean shift with its own best setting
doing about as well (it is a known way to sharpen clusters), so the improvement would not be the lift's.

    python -m experiments.lift_contract dev | fresh | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments import lift_dim as ld
from experiments import lift_eta as le
from liftclust import LiftClust, steps_for
from liftclust.core import lift, reference_radius

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_contract_{t}.csv") for t in ("dev", "fresh")}
GRID = [(M, a) for M in (1, 2, 3, 5, 10) for a in (0.5, 1.0)]
METHODS = ("lift-filtered", "mean shift")
SEEDS_FRESH = (200, 201, 202)


from numba import njit, prange  # noqa: E402


@njit(cache=True, parallel=True)
def _step(x, I, z, r2, alpha, out):
    """One contraction step (all points move from the same old positions)."""
    n, m = I.shape
    d = x.shape[1]
    for i in prange(n):
        acc = x[i].copy()
        cnt = 1
        for jj in range(m):
            j = I[i, jj]
            d2 = (z[i] - z[j]) ** 2
            for c in range(d):
                diff = x[i, c] - x[j, c]
                d2 += diff * diff
            if d2 < r2:
                for c in range(d):
                    acc[c] += x[j, c]
                cnt += 1
        for c in range(d):
            out[i, c] = x[i, c] + alpha * (acc[c] / cnt - x[i, c])


def contract(X, G, M, alpha, use_lift):
    D, I = G
    r = reference_radius(D)
    z = lift(D, I, r, steps_for(X.shape[1]), 0.05) if use_lift else np.zeros(len(X))
    x = np.ascontiguousarray(X, dtype=np.float64).copy()
    I = np.ascontiguousarray(I)
    out = np.empty_like(x)
    for _ in range(M):
        _step(x, I, z, r * r, alpha, out)
        x, out = out, x
    return x


def clustered(X, k, G=None):
    G = lc.knn_graph(X, min(48, len(X) - 1)) if G is None else G
    return LiftClust(move=0, n_clusters=k).fit(X, neighbors=G).labels_


def run_set(X, y, configs):
    """ARI of the final design and of every (method, M, alpha) in configs."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    k = len(np.unique(y))
    G = lc.knn_graph(X, min(48, len(X) - 1))
    out = {"final": lc.scores(y, clustered(X, k, G))[0]}
    for method, M, a in configs:
        Xm = np.ascontiguousarray(contract(X, G, M, a, method == "lift-filtered"))
        out[f"{method} M{M} a{a:g}"] = lc.scores(y, clustered(Xm, k))[0]
    return out


def dev(out=None):
    out = out or OUT["dev"]
    configs = [(m, M, a) for m in METHODS for M, a in GRID]
    rows = []
    for d in ld.D_CHECK:
        for level in ld.LEVELS:
            for seed in ld.SEEDS_CHECK:
                X, y, *_ = ld.make(d, level, seed)
                for c, v in run_set(X, y, configs).items():
                    rows.append(dict(part="S1", data=f"d{d}-{level}-{seed}", d=d, config=c, ari=v))
        print("S1", d, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    for name in lc.DEV_SETS + lc.EVAL_SETS:
        X, y = lc.dataset(name)
        for c, v in run_set(X, y, configs).items():
            rows.append(dict(part="S2", data=name, d=np.shape(X)[1], config=c, ari=v))
        print("S2", name, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def choose():
    df = pd.read_csv(OUT["dev"])
    A = df.pivot_table(index=["part", "data"], columns="config", values="ari")
    res = []
    for c in A.columns:
        s1, s2 = A.loc["S1", c].mean(), A.loc["S2", c].mean()
        res.append(dict(config=c, S1=s1, S2=s2, score=(s1 + s2) / 2, worst_loss=(A.loc["S2", "final"] - A.loc["S2", c]).max()))
    t = pd.DataFrame(res).set_index("config")
    chosen = {}
    for m in METHODS:
        ok = t[t.index.str.startswith(m) & (t.worst_loss <= 0.10)]
        chosen[m] = ok.score.idxmax() if len(ok) else None
    return t, chosen, A


def _parse(c):
    method, rest = c.rsplit(" M", 1)
    M, a = rest.split(" a")
    return method, int(M), float(a)


def fresh(out=None):
    from sklearn.cluster import KMeans

    out = out or OUT["fresh"]
    _, chosen, _ = choose()
    configs = [_parse(c) for c in chosen.values() if c is not None]
    rows = []

    def add(arm, name, X, y):
        X = np.ascontiguousarray(X, dtype=np.float64)
        res = run_set(X, y, configs)
        res["k-means"] = lc.scores(y, KMeans(len(np.unique(y)), n_init=10, random_state=0).fit_predict(X))[0]
        for c, v in res.items():
            rows.append(dict(arm=arm, data=name, d=X.shape[1], config=c, ari=v))
        print(arm, name, {c: round(v, 3) for c, v in res.items()}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

    for p in le.STAGE2:
        X, y = le._load(p)
        if (y == 0).any():
            print(p, "has noise points: dropped")
            continue
        add("benchmark", p, X, y)
    for d in ld.D_CHECK:
        for level in ld.LEVELS:
            for seed in SEEDS_FRESH:
                X, y, *_ = ld.make(d, level, seed)
                add("synthetic", f"d{d}-{level}-{seed}", X, y)
    return rows


def fresh_control(out=os.path.join(RESULTS, "lift_contract_fresh_meanshift.csv")):
    """Post hoc, not pre-registered: no mean-shift setting passed the development guard (every one lost more than
    0.10 on varied), so H2 could not be run as planned. The two best-scoring mean-shift settings on the development
    data are run on the same unused data to see what the lift adds there."""
    configs = [("mean shift", 5, 0.5), ("mean shift", 2, 1.0)]
    rows = []
    for p in le.STAGE2:
        X, y = le._load(p)
        if (y == 0).any():
            continue
        for c, v in run_set(X, y, configs).items():
            rows.append(dict(arm="benchmark", data=p, config=c, ari=v))
        pd.DataFrame(rows).to_csv(out, index=False)
    for d in ld.D_CHECK:
        for level in ld.LEVELS:
            for seed in SEEDS_FRESH:
                X, y, *_ = ld.make(d, level, seed)
                for c, v in run_set(X, y, configs).items():
                    rows.append(dict(arm="synthetic", data=f"d{d}-{level}-{seed}", config=c, ari=v))
        print("control", d, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def _versus(A, a, b, rng):
    diff = (A[a] - A[b]).to_numpy()
    boot = rng.choice(diff, size=(10_000, len(diff)), replace=True).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return diff.mean(), lo, hi, int((diff > 0.02).sum()), int((np.abs(diff) <= 0.02).sum()), int((diff < -0.02).sum())


def report():
    pd.set_option("display.width", 220)
    if not os.path.exists(OUT["dev"]):
        return
    t, chosen, A = choose()
    print(t.sort_values("score", ascending=False).round(3).to_string())
    print("chosen:", chosen)
    df = pd.read_csv(OUT["dev"])
    cols = ["final"] + [c for c in chosen.values() if c]
    print(df[df.part == "S1"].pivot_table(index="d", columns="config", values="ari")[cols].round(3).to_string())
    print(A.loc["S2", cols].round(3).to_string())
    if not os.path.exists(OUT["fresh"]):
        return
    F = pd.read_csv(OUT["fresh"]).pivot_table(index=["arm", "data"], columns="config", values="ari")
    lf, ms = chosen["lift-filtered"], chosen["mean shift"]
    print(F.groupby(level="arm")[["final", lf, "k-means"]].mean().round(3).to_string())
    rng = np.random.default_rng(0)
    m, lo, hi, w, ti, l_ = _versus(F, lf, "final", rng)
    print(f"H1 {lf} vs final: {m:+.3f} ({lo:+.3f} .. {hi:+.3f}); win/tie/loss {w}/{ti}/{l_} -> "
          f"{m >= 0.02 and lo > 0 and w > l_}")
    if ms is None:
        print("H2: no mean-shift setting passed the development guard, so H2 cannot be run as pre-registered")
    else:
        m, lo, hi, w, ti, l_ = _versus(F, lf, ms, rng)
        print(f"H2 {lf} vs {ms}: {m:+.3f} ({lo:+.3f} .. {hi:+.3f}); win/tie/loss {w}/{ti}/{l_} -> {lo > 0 and w > l_}")
    s = F.loc["synthetic"].copy()
    s["d"] = s.index.str.extract(r"d(\d+)-", expand=False).astype(int).values
    print(s.groupby("d")[["final", lf, "k-means"]].mean().round(3).to_string())
    pc = os.path.join(RESULTS, "lift_contract_fresh_meanshift.csv")
    if os.path.exists(pc):
        C = pd.read_csv(pc).pivot_table(index=["arm", "data"], columns="config", values="ari")
        J = F[[lf, "final", "k-means"]].join(C.drop(columns="final"), how="inner")
        print("post hoc (not pre-registered):")
        print(J.groupby(level="arm").mean().round(3).to_string())
        for c in C.columns.drop("final"):
            m, lo, hi, w, ti, l_ = _versus(J, lf, c, rng)
            print(f"  {lf} vs {c}: {m:+.3f} ({lo:+.3f} .. {hi:+.3f}); win/tie/loss {w}/{ti}/{l_}")


if __name__ == "__main__":
    {"dev": dev, "fresh": fresh, "fresh_control": fresh_control, "report": report}[
        sys.argv[1] if len(sys.argv) > 1 else "report"]()
