"""Accuracy when the number of clusters is not given, on the research sets below 20,000 points.

The README's evaluation always gave the true k. Here k is withheld:

    BLURD ToMATo, automatic k   the largest-gap rule of this package
    ToMATo, automatic k         the same rule without the blur (rounds=0)
    HDBSCAN, best setting       the best by ARI of min_cluster_size 5, 15, 50 and n/100 (noise to the nearest
                                cluster). Choosing by ARI needs the true labels, so this favours HDBSCAN
    BLURD ToMATo, true k        for reference

Sets: the 34 development and 60 confirmation sets of the research record. HDBSCAN is left out on the 6 sets of
20,000 points or more, where it takes up to 12 minutes per run. Descriptive, not pre-registered.

The data loaders live in the research record, so this runs like benchmarks/rounds_sweep.py:

    PYTHONPATH=.:../research python -m benchmarks.unknown_k ../research benchmarks/results/unknown_k.csv
"""
from __future__ import annotations

import csv
import os
import sys
import warnings

import numpy as np


def hdbscan_best(X, y):
    from scipy.spatial import cKDTree
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score

    best = None
    for mcs in sorted({5, 15, 50, max(5, len(X) // 100)}):
        lab = HDBSCAN(min_cluster_size=mcs, copy=True).fit_predict(X)
        noise = lab < 0
        if noise.all():
            lab = np.zeros(len(X), dtype=int)
        elif noise.any():
            lab[noise] = lab[~noise][cKDTree(X[~noise]).query(X[noise])[1]]
        a = adjusted_rand_score(y, lab)
        if best is None or a > best[0]:
            best = (a, lab)
    return best[1]


def main(research, out):
    sys.path.insert(0, os.path.abspath(research))
    os.chdir(research)
    from experiments import denoise as dn
    from experiments.fast_plain import _scenes
    from sklearn.metrics import adjusted_rand_score

    from blurd_tomato import BlurdToMATo

    warnings.simplefilter("ignore")
    parts = [("development", s) for s in dn.scenes("dev")] + [("confirmation", s) for s in _scenes()]
    rows = []
    for part, (name, kind, get) in parts:
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        results = {
            "BLURD ToMATo, automatic k": BlurdToMATo().fit_predict(X),
            "ToMATo, automatic k": BlurdToMATo(rounds=0).fit_predict(X),
            "BLURD ToMATo, true k": BlurdToMATo(n_clusters=k).fit_predict(X),
        }
        if len(X) < 20_000:
            results["HDBSCAN, best setting"] = hdbscan_best(X, y)
        for method, lab in results.items():
            rows.append({"part": part, "data": name, "kind": kind, "n": len(X), "d": X.shape[1], "k": k,
                         "method": method, "k_found": len(np.unique(lab)),
                         "ari": round(adjusted_rand_score(y, lab), 6)})
        print(part, name, kind, [(r["k_found"], r["ari"]) for r in rows[-len(results):]], flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:3])
