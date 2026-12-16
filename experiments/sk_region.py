"""Does the official LiftClust (2.0, move then project) beat every other method on two-dimensional shapes embedded in
32 or 64 dimensions? (pre-registered)

Question (author): find, with widely used generators, the kind of data where the official LiftClust wins outright.

Exploration (`experiments/explore/sk_region.py`, `explore_sk_region.csv`): 300 scenes from scikit-learn's
make_blobs (equal or varied spread), anisotropic blobs, make_classification and make_moons / make_circles, in 2-64
dimensions, against the eight methods of section 16.4.
  * Against the best other method on each scene LiftClust won 9, tied 68 and lost 223.
  * Head to head (mean difference above 0 and more wins than losses against each of the eight), it beat all eight in
    only two of the 30 cells (generator family x dimension): moons and circles embedded in 32 dimensions (10 scenes)
    and in 64 dimensions (5 scenes), the two shape coordinates followed by d - 2 Gaussian noise coordinates of sd 0,
    0.05 or 0.1. Its closest rivals there were spectral clustering (+0.13 at 32-D with 3 wins, 0 losses; +0.31 at
    64-D, 3 / 0), HDBSCAN (+0.11, 3 / 0; +0.10, 2 / 1) and ToMATo (+0.24, 4 / 0; +0.31, 5 / 0); most other scenes
    were ties near ARI 1. The wins came mostly from two circles, which the others split badly.
  * Not so at 16 dimensions (ToMATo 4 wins / 6 losses, HDBSCAN 1 / 6) or below; in two dimensions the official design
    collapses. A likely reason, not tested: T(d) counts the embedding dimension, so at 32 and 64 dimensions there are
    only 5 and 2 move rounds and the 2-D shapes do not shrink to points as with 80 rounds in 2-D.

Region (the exploration's generator, `explore.sk_region.scene(seed, family="shapes", d=...)`): make_moons or
make_circles (factor 0.5), equally likely, 600-3,000 points, noise 0.03-0.12, embedded in d = 32 or 64 dimensions with
extra Gaussian coordinates of sd 0, 0.05 or 0.1. Seeds 10000-10119 (never used): even seeds at 32 dimensions, odd
seeds at 64, 120 scenes. Reported without a criterion: seeds 10120-10149 at 128 dimensions (just outside the region).
Methods and measure as in section 16.4 (GMM full up to 50 dimensions, diagonal above; HDBSCAN the better of its two
settings; ARI on all points); the version-1 LiftClust (move=0) is reported, not a rival.

Criterion: for each of the eight other methods O, the mean paired ARI difference LiftClust - O over the 120 scenes
has a 95 % bootstrap confidence interval (10,000 resamples, seed 0) whose lower end is above 0, and wins > losses
(a win or loss is a difference beyond 0.02). LiftClust wins outright in the region if it beats all eight.

Expected: clear wins over k-means, GMM, Ward, average and single linkage (they cannot follow the shapes); against
spectral clustering, HDBSCAN and ToMATo mostly ties near 1 with the wins on two circles, so the criterion is expected
to hold but may fail on wins > losses against spectral clustering or HDBSCAN. Probability of holding, about one half.

    python -m experiments.sk_region run | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments.explore import sk_region as ex

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "sk_region_runs.csv")
SEEDS = range(10000, 10120)
OUTSIDE = range(10120, 10150)
RIVALS = ex.RIVALS


def run(out=OUT):
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for s in list(SEEDS) + list(OUTSIDE):
        name = f"sk-{s}"
        if name in done:
            continue
        d = 128 if s in OUTSIDE else (32 if s % 2 == 0 else 64)
        X, y, par = ex.scene(s, family="shapes", d=d)
        r = ex.score(X, y, par)
        rows.append(dict(data=name, part="outside" if s in OUTSIDE else "region", **r))
        best = max(RIVALS, key=lambda c: r[c])
        print(f"{name} d={d} {par['shape']:7s} sd={par['extra_sd']} LiftClust {r['LiftClust']:.3f} "
              f"(v1 {r['LiftClust v1']:.3f}) best other {best} {r[best]:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def report():
    df = pd.read_csv(OUT)
    for part in ("region", "outside"):
        g = df[df.part == part]
        if g.empty:
            continue
        rng = np.random.default_rng(0)
        print(f"== {part}: {len(g)} scenes; mean ARI", g[["LiftClust", "LiftClust v1", *RIVALS]].mean().round(3).to_dict())
        verdict = True
        for o in RIVALS:
            diff = (g.LiftClust - g[o]).to_numpy()
            boot = rng.choice(diff, size=(10_000, len(diff))).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            w, t, l_ = int((diff > 0.02).sum()), int((np.abs(diff) <= 0.02).sum()), int((diff < -0.02).sum())
            ok = bool(lo > 0 and w > l_)
            verdict &= ok
            per = " | ".join(f"{d}-D {(h.LiftClust - h[o]).mean():+.3f}" for d, h in g.groupby("d"))
            print(f"   {o:9s} {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  {w}/{t}/{l_}  ({per})  -> "
                  f"{'beats' if ok else 'does not beat'}")
        m = g.LiftClust - g[list(RIVALS)].max(axis=1)
        print(f"   against the best other method on each scene: {(m > 0.02).sum()}/{(m.abs() <= 0.02).sum()}/"
              f"{(m < -0.02).sum()}")
        for (shape, d), h in g.groupby(["shape", "d"]):
            print(f"   {shape:7s} {d}-D n={len(h):3d} LiftClust {h.LiftClust.mean():.3f} v1 {h['LiftClust v1'].mean():.3f} "
                  f"best other {h[list(RIVALS)].max(axis=1).mean():.3f}")
        if part == "region":
            print("LiftClust wins outright in the region:", verdict)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
