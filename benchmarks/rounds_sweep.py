"""Accuracy and time against the number of blur rounds, on the 94 data sets of the research record.

Rounds R in {0, 1, 2, 3, 4, 5, 6, 8} with the default full step; R = 0 is plain ToMATo on the 48-NN graph (no
second graph). Each run is timed from the array in memory to the labels (graphs, blur and merge), as the median of
3 runs below 20,000 points and 1 run above; nothing else runs at the same time. The scores are adjusted Rand
indices against the true labels, with the true k given.

The data loaders live in the research record, so this runs from a checkout of commit e8abbd5 (with its data/
folder) and this package on the path:

    git worktree add ../research e8abbd5        # then put the downloaded data in ../research/data
    PYTHONPATH=.:../research python -m benchmarks.rounds_sweep ../research benchmarks/results/rounds_sweep.csv

Development sets: the 34 sets the settings were chosen on. Confirmation sets: the 60 sets of the pre-registered
confirmation. This sweep itself was not pre-registered; it describes how accuracy and time change with R.
"""
from __future__ import annotations

import csv
import os
import sys
import time
import warnings

import numpy as np

from blurd_tomato import BlurdToMATo

ROUNDS = (0, 1, 2, 3, 4, 5, 6, 8)


def main(research, out):
    sys.path.insert(0, os.path.abspath(research))
    os.chdir(research)
    from experiments import denoise as dn
    from experiments.fast_plain import _scenes
    from sklearn.metrics import adjusted_rand_score

    warnings.simplefilter("ignore")
    BlurdToMATo(n_clusters=2).fit(np.random.default_rng(0).standard_normal((300, 5)))     # compile first
    parts = [("development", s) for s in dn.scenes("dev")] + [("confirmation", s) for s in _scenes()]
    rows = []
    for part, (name, kind, get) in parts:
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        reps = 3 if len(X) < 20_000 else 1
        for R in ROUNDS:
            secs = []
            for _ in range(reps):
                t0 = time.perf_counter()
                lab = BlurdToMATo(n_clusters=k, rounds=R).fit_predict(X)
                secs.append(time.perf_counter() - t0)
            rows.append({"part": part, "data": name, "kind": kind, "n": len(X), "d": X.shape[1], "k": k, "rounds": R,
                             "ari": round(adjusted_rand_score(y, lab), 6), "sec": round(float(np.median(secs)), 6)})
        print(part, name, kind, [r["ari"] for r in rows[-len(ROUNDS):]], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:3])
