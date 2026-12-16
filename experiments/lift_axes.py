"""A new axis for every lifting step (the author's proposal; pre-registered).

Now every step adds its increment d_t,i = eta r (1 - 2 f_t,i) to one height, z_i = sum_t d_t,i, and two elements are
near in the lifted space when |x_i - x_j|^2 + (z_i - z_j)^2 < r^2. With an axis per step the element sits at
(x_i, d_1,i, ..., d_t,i) and the test becomes |x_i - x_j|^2 + sum_t (d_t,i - d_t,j)^2 < r^2. What changes is only
how the step differences add up:
    one axis     (sum_t (d_t,i - d_t,j))^2   differences of opposite sign cancel; same-sign ones grow as t^2
    an axis each sum_t (d_t,i - d_t,j)^2     nothing cancels; same-sign differences grow only as t
So two elements that once moved differently stay apart, but a steady difference (a denser element sinking step after
step) separates them more slowly (by sqrt(t) instead of t). The first step is the same in both (all z = 0), so with
T = 1 (d >= 100 in the final design) nothing changes. The downhill, the merge and the blade still need one height:
they use the summed z, as now. Cost: one running sum per graph edge, as now.

Candidates (the final design otherwise: m = 48, T(d), blade 0.5; exact graph): axis per step with eta 0.05, and with
eta 0.1 (the slower separation may want a larger step).
Stage 1 and stage 2 as in lift_eta.py (section 15.1): on the development data a candidate must score at least the
final's + 0.01 and lose at most 0.10 on every set of section 3; stage 2, only then, on the 40 unused sets, needs a mean
ARI >= the final's + 0.01 and wins > losses.
Expected: stage 1 stops them. Changes to the lifting rule so far (eta 0.0125-0.4, exponential, multiplicative) moved
the development score by at most 0.015, and the slower separation acts like a smaller total lift, which scored lower.

    python -m experiments.lift_axes stage1 | stage2 | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments import lift_dim as ld
from experiments import lift_eta as le
from liftclust import steps_for
from liftclust.core import _near_share, blade, merge, reference_radius

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_axes_{t}.csv") for t in ("stage1", "stage2")}
CANDIDATES = {"final": None, "axis per step, eta 0.05": 0.05, "axis per step, eta 0.1": 0.1}
FINAL = "final"


def lift_axes(D, I, r, T, eta):
    """Summed heights after T steps, with the near test on the per-step axes."""
    n = len(D)
    D2, r2 = D * D, r * r
    E = np.zeros_like(D2)                      # sum over steps of (d_t,i - d_t,j)^2, per graph edge
    z = np.zeros(n)
    for _ in range(T):
        f = ((D2 + E) < r2).mean(1)
        d = eta * r * (1.0 - 2.0 * f)
        E += (d[:, None] - d[I]) ** 2
        z += d
    return z - z.mean()


def cluster(X, k, cand, G):
    """Labels of the final design with the given lifting (None = the estimator's own)."""
    from liftclust import LiftClust

    D, I = G
    if CANDIDATES[cand] is None:
        return LiftClust(move=0, n_clusters=k).fit(X, neighbors=G).labels_
    r, tie = reference_radius(D), D.mean(1)
    z = lift_axes(D, I, r, steps_for(X.shape[1]), CANDIDATES[cand])
    lab, rep = merge(z, I, k, tie=tie)
    u = blade(X, z, lab, rep, r)
    return merge(z - 0.5 * u, I, k, tie=tie)[0]


def stage1(out=None):
    out = out or OUT["stage1"]
    rows = []
    for d in ld.D_CHECK:
        for level in ld.LEVELS:
            for seed in ld.SEEDS_CHECK:
                X, y, *_ = ld.make(d, level, seed)
                G = lc.knn_graph(X, 48)
                for c in CANDIDATES:
                    rows.append(dict(part="S1", data=f"d{d}-{level}-{seed}", d=d, candidate=c,
                                     ari=lc.scores(y, cluster(X, ld.K, c, G))[0]))
        print("S1", d, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    for name in lc.DEV_SETS + lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        G = lc.knn_graph(X, 48)
        for c in CANDIDATES:
            rows.append(dict(part="S2", data=name, d=X.shape[1], candidate=c,
                             ari=lc.scores(y, cluster(X, len(np.unique(y)), c, G))[0]))
        print("S2", name, {q["candidate"]: round(q["ari"], 3) for q in rows if q["data"] == name}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def decide1():
    df = pd.read_csv(OUT["stage1"])
    A = df.pivot_table(index=["part", "data"], columns="candidate", values="ari")
    res = []
    for c in CANDIDATES:
        s1, s2 = A.loc["S1", c].mean(), A.loc["S2", c].mean()
        res.append(dict(candidate=c, S1=s1, S2=s2, score=(s1 + s2) / 2,
                        worst_loss=(A.loc["S2", FINAL] - A.loc["S2", c]).max()))
    t = pd.DataFrame(res).set_index("candidate")
    go = t[(t.index != FINAL) & (t.score >= t.loc[FINAL, "score"] + 0.01) & (t.worst_loss <= 0.10)]
    return t, (go.score.idxmax() if len(go) else None), A


def stage2(out=None):
    out = out or OUT["stage2"]
    _, cand, _ = decide1()
    if cand is None:
        print("stage 1 stopped every candidate; stage 2 not run")
        return []
    rows = []
    for p in le.STAGE2:
        X, y = le._load(p)
        if (y == 0).any():
            continue
        G = lc.knn_graph(X, min(48, len(X) - 1))
        k = len(np.unique(y))
        for c in (FINAL, cand):
            rows.append(dict(data=p, d=X.shape[1], candidate=c, ari=lc.scores(y, cluster(X, k, c, G))[0]))
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def report():
    pd.set_option("display.width", 200)
    if not os.path.exists(OUT["stage1"]):
        return
    t, cand, A = decide1()
    print(t.round(3).to_string())
    print(A.loc["S2"].round(3).to_string())
    df = pd.read_csv(OUT["stage1"])
    print(df[df.part == "S1"].groupby(["d", "candidate"]).ari.mean().unstack().round(3).to_string())
    print("goes on to stage 2:", cand)
    if cand and os.path.exists(OUT["stage2"]):
        B = pd.read_csv(OUT["stage2"]).pivot(index="data", columns="candidate", values="ari")
        diff = B[cand] - B[FINAL]
        ok = B[cand].mean() >= B[FINAL].mean() + 0.01 and (diff > 0.02).sum() > (diff < -0.02).sum()
        print(f"stage 2: {B[cand].mean():.3f} vs {B[FINAL].mean():.3f}; wins {(diff > 0.02).sum()}, "
              f"losses {(diff < -0.02).sum()} -> {ok}")


if __name__ == "__main__":
    {"stage1": stage1, "stage2": stage2, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
