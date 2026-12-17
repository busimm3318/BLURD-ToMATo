"""A small benchmark you can run in a minute: BLURD ToMATo against plain ToMATo and three scikit-learn methods.

    pip install "blurd-tomato[bench]"
    python benchmarks/benchmark.py

Data: two moons and two circles (1,500 points) with d - 2 extra coordinates of Gaussian noise (sd 0.1), and
Gaussian blobs. Every method is given the true number of clusters except HDBSCAN, which finds its own; it gets the
better of min_cluster_size 5 and n / 2k by ARI (an oracle choice in its favour; noise points go to the nearest
cluster). Scores are the adjusted Rand index (ARI); times include the graph builds.
This is a smoke test, not the evaluation reported in the README.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score

from blurd_tomato import BlurdToMATo


def shape(kind, d, sd=0.1, n=1500, seed=0):
    make = make_moons if kind == "moons" else lambda n, noise, random_state: make_circles(
        n, noise=noise, factor=0.5, random_state=random_state)
    X, y = make(n, noise=0.05, random_state=seed)
    extra = sd * np.random.default_rng(seed).standard_normal((n, d - 2))
    return np.hstack([X, extra]), y


def hdbscan(X, mcs):
    lab = HDBSCAN(min_cluster_size=mcs).fit_predict(X)
    noise = lab < 0
    if noise.all():
        return np.zeros(len(X), dtype=int)
    if noise.any():
        lab[noise] = lab[~noise][cKDTree(X[~noise]).query(X[noise])[1]]
    return lab


METHODS = {
    "BLURD ToMATo": lambda X, k: BlurdToMATo(n_clusters=k).fit_predict(X),
    "ToMATo": lambda X, k: BlurdToMATo(n_clusters=k, rounds=0).fit_predict(X),
    "k-means": lambda X, k: KMeans(k, n_init=10, random_state=0).fit_predict(X),
    "spectral": lambda X, k: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                assign_labels="cluster_qr", random_state=0).fit_predict(X),
    "HDBSCAN": None,                                                    # see run()
}


def run(method, X, y, k):
    """(ARI, seconds)."""
    if method == "HDBSCAN":
        runs = [run_one(lambda X, k, m=m: hdbscan(X, m), X, y, k) for m in (5, max(len(X) // (2 * k), 5))]
        return max(runs)
    return run_one(METHODS[method], X, y, k)


def run_one(f, X, y, k):
    t0 = time.perf_counter()
    lab = f(X, k)
    return adjusted_rand_score(y, lab), time.perf_counter() - t0


def scenes():
    for kind in ("moons", "circles"):
        for d in (2, 8, 32):
            yield f"{kind} {d}-D", *shape(kind, d)
    X, y = make_blobs(3000, n_features=16, centers=6, cluster_std=2.0, random_state=1)
    yield "blobs 16-D", X, y


def main():
    BlurdToMATo(n_clusters=2).fit(make_moons(200, random_state=0)[0])     # compile the numba kernels first
    warnings.simplefilter("ignore")
    names = list(METHODS)
    print(f"{'data':<14}" + "".join(f"{m:>14}" for m in names))
    total = {m: [] for m in names}
    for label, X, y in scenes():
        k = len(np.unique(y))
        row = f"{label:<14}"
        for m in names:
            a, sec = run(m, X, y, k)
            total[m].append(a)
            row += f"{a:>8.3f} {sec:4.2f}s"
        print(row)
    print(f"{'mean ARI':<14}" + "".join(f"{np.mean(total[m]):>14.3f}" for m in names))


if __name__ == "__main__":
    main()
