"""Exploration (no criterion): how does the official LiftClust's lead in section 16.6 change with the noise in the
extra dimensions?

Two moons or two circles (scikit-learn, 1,500 points, shape noise 0.08, circles factor 0.5) embedded in 32 dimensions;
the 30 extra coordinates are Gaussian with sd in {0, 0.05, 0.1, 0.2, 0.3, 0.5}. Seeds 20000 ... (never used), 8 per
shape and sd: 96 scenes. Methods as in section 16.6.

    python experiments/explore/noise_probe.py run | report
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.explore import sk_region as ex  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "explore_noise_probe.csv")
SDS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


def scene(seed, shape, sd, d=32):
    from sklearn import datasets as skd

    rng = np.random.default_rng([222, seed])
    rs = int(rng.integers(2**31 - 1))
    X, y = (skd.make_moons(1500, noise=0.08, random_state=rs) if shape == "moons"
            else skd.make_circles(1500, noise=0.08, factor=0.5, random_state=rs))
    X = np.hstack([X, sd * rng.normal(size=(len(X), d - 2))])
    return np.ascontiguousarray(X, dtype=np.float64), y, dict(family="shapes", d=d, shape=shape, extra_sd=sd)


def run():
    rows, s = [], 20000
    for shape in ("moons", "circles"):
        for sd in SDS:
            for _ in range(8):
                X, y, par = scene(s, shape, sd)
                rows.append(dict(data=f"noise-{s}", **ex.score(X, y, par)))
                s += 1
            print(shape, sd, flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)


def report():
    df = pd.read_csv(OUT)
    cols = ["LiftClust", "LiftClust v1", "HDBSCAN", "spectral", "ToMATo", "k-means", "GMM"]
    print(df.groupby(["shape", "extra_sd"])[cols].mean().round(2).to_string())
    df["best"] = df[list(ex.RIVALS)].max(axis=1)
    for sd, g in df.groupby("extra_sd"):
        m = g.LiftClust - g.best
        print(f"sd {sd}: against the best other method {(m > 0.02).sum()}/{(m.abs() <= 0.02).sum()}/{(m < -0.02).sum()}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
