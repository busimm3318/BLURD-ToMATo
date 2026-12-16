"""Post-hoc look at the benchmark (exploration, not pre-registered; written after the results of section 16 were seen):
which of the final design's changes helped or hurt on the benchmark sets. Each change is undone on its own, and the
development version is run too. ARI only (no timing). Nothing here changes the final design: choosing again on these
sets would make them development data.

    final           m 48, T(d) = round(266.7 d^-1.125), blade 0.5 (the estimator's defaults)
    m 32            m 32 with its own T(d) of section 15 (round(301.4 d^-1.08)), blade 0.5
    T 20            m 48, T = 20, blade 0.5
    no blade        m 48, T(d), no blade
    development     m 32, T 20, no blade (sections 2-14)

    python -m experiments.bench_ablation run | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import bench
from experiments import lift_cluster as lc
from liftclust import LiftClust, steps_for

OUT = os.path.join(bench.RESULTS, "bench_ablation.csv")


def _t32(d):
    from experiments.lift_design import t_function

    return t_function(32, "blade")[0](d)


VARIANTS = {
    "final": lambda d: dict(),
    "m 32": lambda d: dict(n_neighbors=32, n_steps=_t32(d)),
    "T 20": lambda d: dict(n_steps=20),
    "no blade": lambda d: dict(blade=0),
    "development": lambda d: dict(n_neighbors=32, n_steps=20, blade=0),
}


def run(out=OUT):
    rows = []
    for name in bench.ALL:
        X, y = bench.load(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k, d = len(np.unique(y)), X.shape[1]
        for v, kw in VARIANTS.items():
            est = LiftClust(move=0, n_clusters=k, **kw(d)).fit(X)
            rows.append(dict(data=name, family=bench.FAMILY[name], n=len(X), d=d, k=k, variant=v,
                             m=est.n_neighbors_, T=est.n_steps_, ari=lc.scores(y, est.labels_)[0]))
        print(name, {r["variant"]: round(r["ari"], 3) for r in rows if r["data"] == name}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def report(out=OUT):
    pd.set_option("display.width", 250)
    df = pd.read_csv(out)
    A = df.pivot(index="data", columns="variant", values="ari").reindex(columns=list(VARIANTS))
    km = pd.read_csv(bench.OUT["cluster"]).pivot(index="data", columns="method", values="ari")["k-means"]
    print(df.groupby(["family", "variant"]).ari.mean().unstack().reindex(columns=list(VARIANTS)).round(3).to_string())
    print("mean over the 46 sets:", A.mean().round(3).to_dict())
    for v in VARIANTS:
        diff = A[v] - km.reindex(A.index)
        print(f"{v:12s} vs k-means: wins {(diff > 0.02).sum()}, ties {(diff.abs() <= 0.02).sum()}, losses {(diff < -0.02).sum()}")
    print(A.loc[[n for n in bench.ALL if n in A.index]].round(3).to_string())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
