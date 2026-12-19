"""Where BLURD ToMATo and kNN-smoothing -> ToMATo differ: five sweeps, one factor at a time.

    pip install "blurd-tomato[bench]"
    python -m benchmarks.denoiser_contrast benchmarks/results/denoiser_contrast.csv

The two pipelines differ only in the denoiser before the rebuilt graph:
    BLURD ToMATo            each point moves to the mean of itself and its listed neighbours closer than r, one
                            radius r for the whole data set (the median distance to the 24th neighbour); 2 rounds
    kNN-smoothing -> ToMATo each point is replaced by the mean of its k nearest neighbours, whatever their distance
                            (k = 1, 3, 7, 15; Wagner et al. 2017)
So BLURD does not average across a gap wider than r but barely moves points of a spread-out cluster, while
kNN-smoothing smooths every cluster alike but averages across gaps and into neighbouring clusters.

Sweeps (true k given; mean adjusted Rand index over 20 seeds per level; plain ToMATo for reference):
    A gap       4 Gaussian clusters of 750 points in 16 dimensions, sd 1, centre distance 3.5 to 7
    B sizes     as A with centre distance 5; one cluster of 1,500 points, three of 1,500 / ratio, ratio 1 to 32
    C spreads   4 clusters of 750 points, sds spaced geometrically from 1 to rho (1 to 4), centre distance
                8 * sqrt(rho)
    D moons     two moons (1,500 points, shape noise 0.08) in 64 dimensions, 62 noise coordinates with sd 0 to 0.25
    E circles   as D with two circles (factor 0.5): the inner circle is denser than the outer one

Written down before the main runs (seeds 0-19). Pilot runs on seeds 900-903 set the levels and informed these
expectations, so this checks that the pilot's directions hold on new data:
    A BLURD ahead, most where the clusters are closest (pilot, distance 4: 0.83 against 0.49)
    B BLURD ahead, more as the sizes grow unequal (pilot, ratio 16: 0.92 against 0.79)
    C kNN-smoothing ahead, more as the spreads grow unequal (pilot, rho 4: 0.69 against 0.93)
    D BLURD ahead at strong noise (pilot, sd 0.25: 0.79 against 0.28)
    E kNN-smoothing ahead at moderate noise (pilot, sd 0.1: 0.32 against 0.88); both fail from sd 0.15
A direction counts as confirmed if, at the level named, the mean paired difference has a 95 % bootstrap interval
(10,000 resamples, seed 0) that excludes 0.
"""
from __future__ import annotations

import csv
import sys
import time
import warnings

import numpy as np

SEEDS = range(20)


def blobs(seed, sizes, sds, distance, d=16):
    """Gaussian clusters whose centres are all `distance` apart (on random orthogonal directions)."""
    rng = np.random.default_rng([555, seed])
    k = len(sizes)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    centres = distance / np.sqrt(2) * Q[:, :k].T
    X = np.vstack([centres[i] + sds[i] * rng.normal(size=(sizes[i], d)) for i in range(k)])
    return X, np.repeat(np.arange(k), sizes)


def shape(seed, kind, sd, d=64, n=1500):
    from sklearn import datasets as skd

    rng = np.random.default_rng([777, seed])
    rs = int(rng.integers(2**31 - 1))
    X, y = (skd.make_moons(n, noise=0.08, random_state=rs) if kind == "moons"
            else skd.make_circles(n, noise=0.08, factor=0.5, random_state=rs))
    return np.hstack([X, sd * rng.normal(size=(n, d - 2))]), y


SWEEPS = {
    "A gap": ([3.5, 4, 4.5, 5, 6, 7], lambda s, v: blobs(s, [750] * 4, [1.0] * 4, v)),
    "B sizes": ([1, 2, 4, 8, 16, 32], lambda s, v: blobs(s, [1500] + [max(20, round(1500 / v))] * 3, [1.0] * 4, 5.0)),
    "C spreads": ([1, 1.5, 2, 3, 4], lambda s, v: blobs(s, [750] * 4, list(np.geomspace(1, v, 4)), 8 * np.sqrt(v))),
    "D moons": ([0, 0.05, 0.1, 0.15, 0.2, 0.25], lambda s, v: shape(s, "moons", v)),
    "E circles": ([0, 0.05, 0.1, 0.15, 0.2, 0.25], lambda s, v: shape(s, "circles", v)),
}


def main(out):
    from sklearn.metrics import adjusted_rand_score

    from benchmarks.time_budget import knn_smoothing_tomato
    from blurd_tomato import BlurdToMATo

    warnings.simplefilter("ignore")
    methods = {
        "BLURD ToMATo": lambda X, k: BlurdToMATo(n_clusters=k).fit_predict(X),
        "kNN-smoothing + ToMATo": knn_smoothing_tomato,
        "ToMATo": lambda X, k: BlurdToMATo(n_clusters=k, rounds=0).fit_predict(X),
    }
    rows = []
    for sweep, (levels, make) in SWEEPS.items():
        for v in levels:
            for seed in SEEDS:
                X, y = make(seed, v)
                k = len(np.unique(y))
                for m, f in methods.items():
                    t0 = time.perf_counter()
                    lab = f(X, k)
                    rows.append({"sweep": sweep, "level": v, "seed": seed, "n": len(X), "method": m,
                                 "ari": round(adjusted_rand_score(y, lab), 6),
                                 "sec": round(time.perf_counter() - t0, 4)})
            print(sweep, v, {m: round(np.mean([r["ari"] for r in rows if r["sweep"] == sweep and r["level"] == v
                                              and r["method"] == m]), 3) for m in methods}, flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
