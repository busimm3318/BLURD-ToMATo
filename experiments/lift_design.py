"""Fixing the final design: one neighbour count m, T as a function of the dimension, with or without the curved blade
(the author's request; the decision rule is pre-registered, and it uses development data only).

Section 12.1 fitted both T and m and found m* = 60-100 whatever the dimension and T* ~ 100 / d^0.8; with m free the
function hurt digits (about 180 points per cluster; m = 63-78 is 35-43 % of a cluster). Here m is fixed and T(d) is
refitted for that m.

Candidates: m in {32, 48, 64, 96} x {plain, blade (lambda = 0.5)}. The fit set of section 12.1 holds m = 32 and 64;
m = 48 and 96 are added on the same data (same generator, seeds, grid of T, exact graph).
T_m(d) for a candidate: as in section 12.1 but over T alone at that m. For each (d, level) of the fit set,
A(T) = mean ARI over the seeds; cells with max A - min A < 0.02 are left out; the cell's point is the mean of log2 T
over every T with A >= max A - 0.01 (weight max A - min A); weighted least squares log2 T = c + e log2 d;
T_m(d) = round(2^(c + e log2 d)) clipped to [1, 80].
Scores (all of it is development data; none of it will be in the benchmark):
    S1 = mean ARI on the held-out synthetic set of section 12.1 (d 3-96, 3 levels, seeds 100-102; 54 data sets)
    S2 = mean ARI on the 10 sets of section 3 (3 development mixtures and 7 evaluation sets)
    Guard (small clusters): on none of the 10 sets of S2 may the candidate lose more than 0.10 ARI against the current
    default (m 32, T 20, plain).
Decision: among the candidates that pass the guard, the one with the largest (S1 + S2) / 2. If none passes, the
current m = 32 with its T_32(d), and the variant with the larger score. eta = 0.05, the r rule, the merge and the
graph are not changed.
Expected: m = 32 or 48 (64 and 96 fail the guard on digits, as in sections 12 and 12.1); the blade (better on the
held-out synthetic data in section 12.1 and on the evaluation sets in section 14.3).

    python -m experiments.lift_design extend | score | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments import lift_dim as ld

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_design_{t}.csv") for t in ("fit", "score")}
MS = (32, 48, 64, 96)
VARIANTS = ("plain", "blade")
CURRENT = (32, 20)


def extend(out=OUT["fit"]):
    """m = 48 and 96 on the fit set of section 12.1 (grid of T)."""
    rows = []
    for d in ld.D_FIT:
        for level in ld.LEVELS:
            for seed in ld.SEEDS_FIT:
                t0 = time.perf_counter()
                X, y, s, b = ld.make(d, level, seed)
                for q in ld.run_configs(X, y, ld.K, [(m, T) for m in (48, 96) for T in ld.TS]):
                    rows.append(dict(d=d, level=level, seed=seed, scale=s, bayes=b, **q))
                print(f"d {d:3d} {level:6s} seed {seed}: {time.perf_counter() - t0:5.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def fit_data():
    a = pd.read_csv(ld.OUT["fit"])
    a = a[a.m.isin(MS)]
    b = pd.read_csv(OUT["fit"]) if os.path.exists(OUT["fit"]) else a.iloc[:0]
    return pd.concat([a, b], ignore_index=True)


def t_function(m, variant, df=None):
    """Fitted T_m(d) for one candidate. Returns (callable, (c, e, se_e, cells used))."""
    df = fit_data() if df is None else df
    pts = []
    for (d, level), g in df[df.m == m].groupby(["d", "level"]):
        A = g.groupby("T")[variant].mean()
        rng_ = A.max() - A.min()
        if rng_ < 0.02:
            continue
        near = A[A >= A.max() - 0.01].index
        pts.append((np.log2(d), np.mean(np.log2(near)), rng_))
    x, y, w = (np.array(v) for v in zip(*pts))
    (c, e), se = ld._wls(x, y, w)

    def f(d):
        return int(np.clip(round(2 ** (c + e * np.log2(d))), 1, 80))

    return f, (c, e, se[1], len(pts))


def score(out=OUT["score"]):
    fns = {(m, v): t_function(m, v)[0] for m in MS for v in VARIANTS}
    rows = []

    def configs(d):
        return sorted({(m, fns[(m, v)](d)) for m in MS for v in VARIANTS} | {CURRENT})

    for d in ld.D_CHECK:                                          # S1: the held-out synthetic set of section 12.1
        for level in ld.LEVELS:
            for seed in ld.SEEDS_CHECK:
                X, y, *_ = ld.make(d, level, seed)
                for q in ld.run_configs(X, y, ld.K, configs(d)):
                    rows.append(dict(part="S1", data=f"d{d}-{level}-{seed}", d=d, **q))
                print("S1", d, level, seed, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    for name in lc.DEV_SETS + lc.EVAL_SETS:                       # S2: the 10 sets of section 3
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k, d = len(np.unique(y)), X.shape[1]
        for q in ld.run_configs(X, y, k, configs(d)):
            rows.append(dict(part="S2", data=name, d=d, **q))
        print("S2", name, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def table():
    sc = pd.read_csv(OUT["score"])
    res = []
    cur = sc[(sc.m == CURRENT[0]) & (sc["T"] == CURRENT[1])].groupby("data").plain.first()
    for m in MS:
        for v in VARIANTS:
            f, (c, e, se, used) = t_function(m, v)
            vals = sc.apply(lambda r: r[v] if (r.m == m and r["T"] == f(r.d)) else np.nan, axis=1)
            got = sc.assign(val=vals).dropna(subset=["val"]).groupby(["part", "data"]).val.first()
            s1, s2 = got.loc["S1"].mean(), got.loc["S2"].mean()
            loss = (cur - got.loc["S2"]).reindex(cur.index)
            res.append(dict(m=m, variant=v, T_formula=f"{2 ** c:.0f} * d^{e:+.2f} (+-{se:.2f})", cells=used,
                            T2=f(2), T8=f(8), T32=f(32), T128=f(128), S1=s1, S2=s2, score=(s1 + s2) / 2,
                            worst_loss=loss.max(), worst_set=loss.idxmax()))
    return pd.DataFrame(res)


def decide():
    t = table()
    ok = t[t.worst_loss <= 0.10]
    if len(ok):
        best = ok.loc[ok.score.idxmax()]
    else:
        t32 = t[t.m == 32]
        best = t32.loc[t32.score.idxmax()]
    return t, best


def report():
    pd.set_option("display.width", 250)
    t, best = decide()
    sc = pd.read_csv(OUT["score"])
    cur = sc[(sc.m == CURRENT[0]) & (sc["T"] == CURRENT[1])].groupby(["part", "data"]).plain.first()
    print(t.round(3).to_string(index=False))
    print(f"current default (32, 20, plain): S1 {cur.loc['S1'].mean():.3f}, S2 {cur.loc['S2'].mean():.3f}")
    print("decision:", dict(best))
    m, v = int(best.m), best.variant
    f = t_function(m, v)[0]
    rows = []
    for name in lc.DEV_SETS + lc.EVAL_SETS:
        g = sc[(sc.part == "S2") & (sc.data == name)]
        d = int(g.d.iloc[0])
        rows.append(dict(data=name, d=d, T=f(d), chosen=g[(g.m == m) & (g["T"] == f(d))][v].iloc[0],
                         current=cur.loc[("S2", name)]))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    {"extend": extend, "score": score, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
