"""Lift into more dimensions, then project back to the original dimension (the author's proposal; pre-registered).

The elements never move in x; only their heights change. So projecting the lifted points orthogonally onto the
original coordinate axes returns x unchanged. Two readings make the projection do something:
    PCA projection   the lifted points (x, d_1, ..., d_T) (one axis per step, section 15.3) are projected onto
                     their best-fitting d-dimensional subspace (principal components), which mixes the lift into
                     the coordinates; the final LiftClust then runs on the projected points
    move, then project (bilateral contraction)  at every step, after the height update, every element moves in x
                     towards the mean x of the neighbours that are near in the lifted space (itself included):
                     x_i += eta (mean - x_i), eta = 0.05 as for the heights. Neighbours across a ridge have a
                     different height (history) and stop pulling, so clusters contract while the gaps between
                     them stay; the lifted coordinates are then dropped (the projection) and the final LiftClust
                     runs on the moved points. Forms: one-axis heights or one axis per step, x moved by a share
                     alpha = 0.05 (the height step) or 0.5 of the way to the mean.
The neighbour lists stay those of the original points (48-NN); their distances follow the moving points; r is that of
the original points; T = T(d). Checks before any run on the development data (a toy Gaussian mixture, 4,000 points,
5 clusters): the PCA projection differs from x by 0.0000 (2-D, T 80) and 0.0009 (8-D, T 26) of its norm after the best
rotation, because the lift axes carry little variance next to x (the steps are 0.05 r); it is kept to show that it
changes nothing. With alpha = 0.05 the clusters' spread only shrank to x0.97 in 2-D (the pull reaches about 2 r in
80 steps) and x0.62 in 8-D; alpha = 0.5 was added for that reason.

Candidates: "PCA projection" and "move + project ({one axis, axis per step}, alpha {0.05, 0.5})", against the final
design.
Stage 1 and stage 2 as in section 15.1 (development data: score >= final + 0.01 and no loss above 0.10 on a set of
section 3; then the 40 unused sets: mean >= final + 0.01 and wins > losses).
Expected: the PCA projection ties the final design; the contraction helps where clusters touch through necks and
hurts where a cluster is a thin ring or a long curve (it shrinks along the curve too and can break it), so on balance
stage 1 is uncertain, with a lean to stopping.

    python -m experiments.lift_project stage1 | stage2 | report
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
from liftclust.core import reference_radius

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_project_{t}.csv") for t in ("stage1", "stage2")}
CANDIDATES = ("final", "PCA projection") + tuple(f"move + project ({a}, alpha {al})" for a in ("one axis", "axis per step")
                                                  for al in (0.05, 0.5))
FINAL = "final"
ETA = 0.05


def pca_project(X, D, I, r, T):
    """Axis-per-step lift on fixed x, then the projection onto the top d principal components of (x, d_1..d_T)."""
    n, d = X.shape
    D2, r2 = D * D, r * r
    E = np.zeros_like(D2)
    cols = []
    for _ in range(T):
        f = ((D2 + E) < r2).mean(1)
        step = ETA * r * (1.0 - 2.0 * f)
        E += (step[:, None] - step[I]) ** 2
        cols.append(step)
    L = np.column_stack([X - X.mean(0)] + cols)
    L -= L.mean(0)
    _, _, Vt = np.linalg.svd(L, full_matrices=False)
    return L @ Vt[:d].T


def move_project(X, D, I, r, T, per_step, alpha=ETA):
    """Heights and positions evolve together; returns the moved positions (the lift dropped)."""
    x = X.copy()
    n = len(x)
    r2 = r * r
    E = np.zeros_like(D)
    z = np.zeros(n)
    for _ in range(T):
        D2 = ((x[:, None, :] - x[I]) ** 2).sum(-1)
        lift2 = E if per_step else (z[:, None] - z[I]) ** 2
        near = D2 + lift2 < r2
        f = near.mean(1)
        step = ETA * r * (1.0 - 2.0 * f)
        if per_step:
            E += (step[:, None] - step[I]) ** 2
        z += step
        z -= z.mean()
        near = D2 + (E if per_step else (z[:, None] - z[I]) ** 2) < r2          # with the updated heights
        mean = (x + (x[I] * near[..., None]).sum(1)) / (1 + near.sum(1))[:, None]
        x += alpha * (mean - x)
    return x


def cluster(X, k, cand, G):
    if cand == FINAL:
        return LiftClust(move=0, n_clusters=k).fit(X, neighbors=G).labels_
    D, I = G
    r, T = reference_radius(D), steps_for(X.shape[1])
    if cand == "PCA projection":
        Xp = pca_project(X, D, I, r, T)
    else:
        Xp = move_project(X, D, I, r, T, per_step="axis per step" in cand, alpha=float(cand.split("alpha ")[1][:-1]))
    Xp = np.ascontiguousarray(Xp, dtype=np.float64)
    return LiftClust(move=0, n_clusters=k).fit(Xp, neighbors=lc.knn_graph(Xp, min(48, len(Xp) - 1))).labels_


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
        print(p, {q["candidate"]: round(q["ari"], 3) for q in rows if q["data"] == p}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def report():
    pd.set_option("display.width", 220)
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
        print(B.round(3).to_string())
        print(f"stage 2: {B[cand].mean():.3f} vs {B[FINAL].mean():.3f}; wins {(diff > 0.02).sum()}, "
              f"losses {(diff < -0.02).sum()} -> {ok}")


if __name__ == "__main__":
    {"stage1": stage1, "stage2": stage2, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
