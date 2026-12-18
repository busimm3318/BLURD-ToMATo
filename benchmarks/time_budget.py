"""Accuracy within a time budget on large noisy shapes, the kind of data BLURD ToMATo does best on.

    pip install "blurd-tomato[bench]" pandas
    python -m benchmarks.time_budget benchmarks/results/time_budget_large.csv

Data (chosen from the research record, where BLURD ToMATo did best on shapes with extra noise coordinates):
two moons or two circles (scikit-learn, shape noise 0.08) with n in {20,000, 50,000, 100,000} points, embedded in
D in {32, 64} dimensions whose D - 2 extra coordinates are Gaussian noise with sd 0.1. 12 sets, the generator of
the record's large confirmation sets with new seeds (64000-64011).

Methods, with the settings of the record's large sets (true k given except to HDBSCAN):
    BLURD ToMATo            this package, defaults (NN-descent graphs from 20,000 points)
    ToMATo                  this package, rounds=0
    kNN-smoothing + ToMATo  kNN-smoothing (Wagner et al. 2017; 1, 3, 7, 15 neighbours) instead of the blur
    k-means                 scikit-learn, n_init=10
    spectral                scikit-learn, 10-NN affinity, cluster_qr, LOBPCG eigensolver
    HDBSCAN                 scikit-learn, the better by ARI of min_cluster_size 5 and n / 2k, min_samples at
                            most 48, noise to the nearest cluster; each setting is stopped after 100 s
All runs in one process, one after another, with nothing else running; HDBSCAN runs in a child process so that
it can be stopped, and only its fit is timed. A run that is stopped counts as unfinished.

This is a descriptive benchmark, not a pre-registered one.
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import sys
import time
import warnings

import numpy as np

CAP = 100.0                       # seconds per HDBSCAN setting
SIZES = (20_000, 50_000, 100_000)
DIMS = (32, 64)


def big_shape(seed, shape, d, n, sd=0.1):
    from sklearn import datasets as skd

    rng = np.random.default_rng([333, seed])
    rs = int(rng.integers(2**31 - 1))
    X, y = (skd.make_moons(n, noise=0.08, random_state=rs) if shape == "moons"
            else skd.make_circles(n, noise=0.08, factor=0.5, random_state=rs))
    return np.ascontiguousarray(np.hstack([X, sd * rng.normal(size=(n, d - 2))])), y


def scenes():
    seed = 64000
    for n in SIZES:
        for d in DIMS:
            for shape in ("moons", "circles"):
                yield f"{shape}-{d}d-{n // 1000}k", seed, shape, d, n
                seed += 1


def knn_smoothing_tomato(X, k):
    from blurd_tomato import knn_graph, merge
    from blurd_tomato.core import auto_graph

    n, d = X.shape
    meth = auto_graph(n, d)
    Y = X.copy()
    for ks in (1, 3, 7, 15):
        _, I = knn_graph(Y, ks, method=meth)
        Y = (X + X[I].sum(1)) / (ks + 1)
    D, I = knn_graph(Y, min(48, n - 1), method=meth)
    return merge(np.log(D.mean(1) + 1e-300), I, k)[0]


def _hdbscan_child(X, mcs, conn):
    from scipy.spatial import cKDTree
    from sklearn.cluster import HDBSCAN

    t0 = time.perf_counter()
    lab = HDBSCAN(min_cluster_size=mcs, min_samples=min(mcs, 48), copy=True).fit_predict(X)
    noise = lab < 0
    if noise.all():
        lab = np.zeros(len(X), dtype=int)
    elif noise.any():
        lab[noise] = lab[~noise][cKDTree(X[~noise]).query(X[noise])[1]]
    conn.send((lab, time.perf_counter() - t0))


def hdbscan_capped(X, mcs):
    """(labels, seconds), or (None, None) if the fit did not finish within CAP seconds."""
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_hdbscan_child, args=(X, mcs, child))
    p.start()
    deadline = time.perf_counter() + CAP + 30           # the child's own start-up is not part of its fit time
    while time.perf_counter() < deadline and not parent.poll(1.0):
        if not p.is_alive():
            break
    if parent.poll():
        lab, sec = parent.recv()
        p.join()
        return (lab, sec) if sec <= CAP else (None, None)
    p.kill()
    p.join()
    return None, None


def main(out):
    from sklearn.cluster import KMeans, SpectralClustering
    from sklearn.metrics import adjusted_rand_score

    from blurd_tomato import BlurdToMATo

    warnings.simplefilter("ignore")
    BlurdToMATo(n_clusters=2).fit(np.random.default_rng(0).standard_normal((300, 5)))     # compile first
    knn_smoothing_tomato(np.random.default_rng(0).standard_normal((300, 5)), 2)
    methods = {
        "BLURD ToMATo": lambda X, k: BlurdToMATo(n_clusters=k).fit_predict(X),
        "ToMATo": lambda X, k: BlurdToMATo(n_clusters=k, rounds=0).fit_predict(X),
        "kNN-smoothing + ToMATo": knn_smoothing_tomato,
        "k-means": lambda X, k: KMeans(k, n_init=10, random_state=0).fit_predict(X),
        "spectral": lambda X, k: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                    eigen_solver="lobpcg", assign_labels="cluster_qr",
                                                    random_state=0).fit_predict(X),
    }
    rows = []
    for name, seed, shape, d, n in scenes():
        X, y = big_shape(seed, shape, d, n)
        k = 2
        for meth, f in methods.items():
            t0 = time.perf_counter()
            lab = f(X, k)
            sec = time.perf_counter() - t0
            rows.append({"data": name, "shape": shape, "n": n, "d": d, "method": meth, "finished": 1,
                         "ari": round(adjusted_rand_score(y, lab), 6), "sec": round(sec, 4)})
        best = None
        for mcs in (5, max(5, n // (2 * k))):
            lab, sec = hdbscan_capped(X, mcs)
            if lab is not None:
                a = adjusted_rand_score(y, lab)
                if best is None or a > best[0]:
                    best = (a, sec)
        rows.append({"data": name, "shape": shape, "n": n, "d": d, "method": "HDBSCAN", "finished": int(best is not None),
                     "ari": round(best[0], 6) if best else "", "sec": round(best[1], 4) if best else ""})
        print(name, {r["method"]: (r["ari"], r["sec"]) for r in rows[-6:]}, flush=True)
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
