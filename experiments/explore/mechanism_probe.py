"""Exploration (no criterion): why does the official LiftClust keep two moons / two circles in 32 dimensions with noisy
extra coordinates, where density methods fail?

Scenes: `noise_probe.scene` (1,500 points, shape noise 0.08, 30 extra Gaussian coordinates of sd 0.1 or 0.2), new
seeds 30000 ..., 4 per shape and sd (16 scenes). For each scene:
    purity          share of the 48 nearest neighbours with the same true label, before and after moving
    extra sd        sd of the 30 extra coordinates, before and after moving
    gap / ring      for circles: the gap between the rings (inner ring's 95th radius percentile to the outer ring's
                    5th) in the first two coordinates, before and after
    ARI             official LiftClust; version 1 on the original points; HDBSCAN (better of two settings) and
                    ToMATo on the original and on the moved points; ablations of the move stage (then version 1):
                    flat mean shift (the same rounds, share and radius, every neighbour within r pulls, no heights),
                    and the official move with 80 rounds instead of T(32) = 5

    python experiments/explore/mechanism_probe.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments import lift_cluster as lc  # noqa: E402
from experiments import neck  # noqa: E402
from experiments.explore import noise_probe  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "explore_mechanism_probe.csv")


def flat_move(X, I, r, T, alpha=0.5):
    x = X.copy()
    for _ in range(T):
        near = ((x[:, None, :] - x[I]) ** 2).sum(-1) < r * r
        mean = (x + (x[I] * near[..., None]).sum(1)) / (1 + near.sum(1))[:, None]
        x = x + alpha * (mean - x)
    return x


def gap(X, y):
    rad = np.linalg.norm(X[:, :2] - X[:, :2].mean(0), axis=1)
    inner, outer = (0, 1) if rad[y == 0].mean() < rad[y == 1].mean() else (1, 0)
    return float(np.quantile(rad[y == outer], 0.05) - np.quantile(rad[y == inner], 0.95))


def main():
    from liftclust import LiftClust, knn_graph, move_project, reference_radius, steps_for
    from liftclust.core import auto_graph

    rows, s = [], 30000
    for shape in ("moons", "circles"):
        for sd in (0.1, 0.2):
            for _ in range(4):
                X, y, _ = noise_probe.scene(s, shape, sd)
                s += 1
                n, d = X.shape
                G = knn_graph(X, 48, method=auto_graph(n, d))
                D, I = G
                r, T = reference_radius(D), steps_for(d)
                est = LiftClust(n_clusters=2).fit(X, neighbors=G)
                Xm = est.moved_
                Gm = knn_graph(Xm, 48, method=auto_graph(n, d))

                def v1(Z):
                    return lc.scores(y, LiftClust(move=0, n_clusters=2).fit_predict(Z))[0]

                def hdb(Z):
                    return max(lc.scores(y, neck._hdbscan(Z, m))[0] for m in (5, n // 4))

                def tomato(Z, H):
                    return lc.scores(y, lc.merge(np.log(H[0].mean(1) + 1e-300), H[1], 2)[0])[0]

                row = dict(data=f"mech-{s - 1}", shape=shape, sd=sd,
                           purity_before=float((y[I] == y[:, None]).mean()),
                           purity_after=float((y[Gm[1]] == y[:, None]).mean()),
                           extra_sd_before=float(X[:, 2:].std()), extra_sd_after=float(Xm[:, 2:].std()),
                           official=lc.scores(y, est.labels_)[0], v1=v1(X),
                           hdbscan=hdb(X), hdbscan_moved=hdb(Xm), tomato=tomato(X, G), tomato_moved=tomato(Xm, Gm),
                           flat_move=v1(flat_move(X, I, r, T)), move_80=v1(move_project(X, I, r, 80)))
                if shape == "circles":
                    row.update(gap_before=gap(X, y), gap_after=gap(Xm, y))
                rows.append(row)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df.drop(columns="data").groupby(["shape", "sd"]).mean().round(3).T.to_string())


if __name__ == "__main__":
    main()
