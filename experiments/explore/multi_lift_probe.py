"""Exploration (not pre-registered; data already seen): lifting along p extra axes instead of one height.

With one height the update can only say "up" or "down", so it ranks points by density. With p axes an update needs a
direction. The rule tried here: every point carries a vector z in R^p (small random start); each step it takes the
mean z of the graph neighbours that are near in the lifted space (|x_i - x_j|^2 + |z_i - z_j|^2 < r^2, itself
included), and z is re-standardised to a spread that grows linearly to tau = r / sqrt(p) per axis over T steps.
Inside a well-connected cluster z reaches consensus; across a thin neck it mixes slowly, and once the two sides
differ by more than r the neck edges stop counting as near and the split freezes. Clusters: k-means on z.
Relatives: power iteration clustering (Lin & Cohen 2010), spectral clustering, bounded-confidence opinion dynamics
(Hegselmann & Krause 2002), anisotropic diffusion (Perona & Malik 1990).

    python experiments/explore/multi_lift_probe.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments import lift_cluster as lc  # noqa: E402
from experiments import neck  # noqa: E402


def multi_lift(X, k, p, T=30, m=48, seed=0):
    from sklearn.cluster import KMeans

    D, I = lc.knn_graph(X, min(m, len(X) - 1), method="kdtree" if X.shape[1] <= 3 else "exact")
    r = lc.reference_radius(D)
    D2, r2 = D * D, r * r
    tau = r / np.sqrt(p)
    z = np.random.default_rng(seed).normal(size=(len(X), p)) * 0.01 * tau
    for t in range(1, T + 1):
        near = D2 + ((z[:, None, :] - z[I]) ** 2).sum(-1) < r2
        z = (z + (z[I] * near[..., None]).sum(1)) / (1 + near.sum(1))[:, None]
        z = (z - z.mean(0)) / (z.std(0) + 1e-300) * tau * t / T
    return KMeans(k, n_init=10, random_state=0).fit_predict(z)


def main():
    from sklearn.cluster import SpectralClustering

    from liftclust import LiftClust

    sets = [("dev", n) for n in ("moons", "circles", "aniso", "varied", "gmm-10000-8-20-1.5-3")] + \
           [("neck", n) for n in ("fcps/target", "wut/smile", "graves/ring_outliers", "wut/z2", "wut/labirynth",
                                  "graves/parabolic", "fcps/twodiamonds", "wut/x1")]
    rows = []
    for src, name in sets:
        X, y = lc.dataset(name) if src == "dev" else neck.load_real(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        res = {"LiftClust": lc.scores(y, LiftClust(move=0, n_clusters=k).fit_predict(X))[0],
               "spectral": lc.scores(y, SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                           assign_labels="cluster_qr", random_state=0)
                                     .fit_predict(X))[0]}
        for p in (1, 2, 4, 8, 16):
            res[f"p={p}"] = np.mean([lc.scores(y, multi_lift(X, k, p, seed=s))[0] for s in range(3)])
        rows.append(dict(data=name, n=len(X), d=X.shape[1], k=k, **res))
        print({q: (round(v, 3) if isinstance(v, float) else v) for q, v in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(os.path.dirname(__file__), "out"), exist_ok=True)
    df.to_csv(os.path.join(os.path.dirname(__file__), "out", "multi_lift_probe.csv"), index=False)
    print(df.drop(columns=["n", "d", "k"]).set_index("data").round(3).to_string())
    print("mean:", df.drop(columns=["data", "n", "d", "k"]).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
