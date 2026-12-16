"""Is there a region where LiftClust beats every other method? (pre-registered)

Question (author): find the kind of data where LiftClust wins outright.

What "wins outright" means here. Exploration (`experiments/explore/win_region.py`, results
`explore_win_region_seen.csv` and `explore_win_region_synth.csv`) compared the final LiftClust with eight methods on
34 low-dimensional sets used before and on 400 random synthetic scenes (2-8 dimensions):
  * Against the best other method on each data set (an oracle no user has), LiftClust seldom wins: by more than
    0.02 on 1 of 34 seen sets and 37 of 400 scenes, and behind on 19 and 122.
  * Head to head, against each method a user could pick in advance, it was ahead of all eight in the synthetic
    scenes: mean difference above 0 and more wins than losses against each of them. This held where clusters
    touch and have unequal sizes (165 scenes; closest rival spectral clustering, +0.08 with 96 wins and 29 losses).
    It did not hold on the 34 seen real sets (spectral -0.07, HDBSCAN -0.03), but only 2-7 of them fall in the
    region (depending on the thresholds), mostly nested rings that single linkage and HDBSCAN solve exactly.
So "wins outright" is tested head to head: LiftClust must beat each method separately.

Region R, a rule on the data and its true labels only (`describe`; 10-NN graph, density = 1 / mean neighbour
distance):
    2 <= d <= 8, n <= 20,000, k >= 2, no noise points,
    clusters touch:        share of 10-NN edges joining different true clusters > 0.001,
    unequal sizes:         largest / smallest cluster >= 2.5,
    compact clusters:      share of points nearer to their own cluster mean than to any other cluster mean >= 0.9.
The thresholds were set on the exploration data (where every scene had purity >= 0.83 and the head-to-head result
held for imbalance 2, 2.5 and 3 and cross > 0, 0.001 and 0.005); none of the data below was looked at.

Arms (all data never used for any choice in this project):
    A  same generator   `scene(seed, dims=(2, 3, 4, 5, 6, 8))` of the exploration, seeds 5000, 5001, ...; the first
                        120 scenes that fall in R. Tests only that the exploration result replicates.
    B  other generator  `ellipsoids(seed)`, a standard Gaussian generator not built around LiftClust: k = 2-8
                        ellipsoidal Gaussian clusters with random rotations, axis ratios up to 3, sizes 150-1,000,
                        densities up to 8x apart, each centred next to an earlier one at 1.2-3.0 x the sum of their
                        largest standard deviations; d in {2, 3, 4, 5, 6, 8}; seeds 7000, 7001, ...; the first 120 in R.
    C  real             the artificial sets of github.com/deric/clustering-benchmark (122 sets) without the ones this
                        project used or that duplicate another source (listed in BARTON_SKIP), plus the 36 sets of
                        Gagolewski's low-dimensional batteries that section 16.3 screened out and never ran
                        (`neck.POOL` minus its 14); every one of these that falls in R.
Methods (k = the true number of clusters for those that take it), as in the exploration:
    LiftClust (final, estimator defaults); ToMATo (same graph and merge, height = log mean neighbour distance);
    k-means (10 starts); GMM (full); Ward, average and single linkage; spectral (10-NN graph, cluster_qr);
    HDBSCAN with min_cluster_size 5 and max(5, n / 2k), noise given the nearest non-noise label, the better of the
    two on each data set (an oracle choice in HDBSCAN's favour).
Measure: ARI on all points.

Criterion, for each of the eight other methods O: LiftClust beats O if
    (a) over all data sets of the three arms, the mean paired ARI difference LiftClust - O has a 95 % bootstrap
        confidence interval (10,000 resamples of the data sets, seed 0) whose lower end is above 0, and
    (b) in every arm with at least 5 data sets, wins > losses (a win or loss is a difference beyond 0.02).
LiftClust wins outright in R if it beats all eight. Reported without a criterion: each arm on its own, and the
comparison with the best other method on each data set.

Expected:
    arm A: wins > losses against all eight (the exploration replicated);
    arm B: a loss to GMM, which is the right model for Gaussian clusters, and possibly to k-means or Ward;
    arm C: few data sets (most real low-dimensional benchmarks are well-separated shapes or equal-sized blobs) and
           a loss to spectral clustering or single linkage, as on the seen sets;
    overall: R is not a region where LiftClust wins outright; the head-to-head advantage belongs to the generator
    it was found with.

    python -m experiments.win_region fetch | select | run | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments import neck
from experiments.explore import win_region as ex

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"win_region_{t}.csv") for t in ("select", "runs")}
BARTON = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "bench", "barton", "arff")
BARTON_URL = "https://raw.githubusercontent.com/deric/clustering-benchmark/master/src/main/resources/datasets/artificial/"
# used in this project, or the same data as a set of another source that is used or screened here
BARTON_SKIP = ("aggregation", "compound", "D31", "R15", "flame", "jain", "pathbased", "spiral", "3-spiral",
               "s-set1", "s-set2", "s-set3", "s-set4", "atom", "chainlink", "engytime", "hepta", "lsun", "target",
               "tetra", "twodiamonds", "wingnut", "cluto-t4-8k", "cluto-t5-8k", "cluto-t7-10k", "cluto-t8-8k")
NECK_RUN = ("fcps/target", "fcps/twodiamonds", "fcps/wingnut", "graves/parabolic", "graves/ring_outliers",
            "wut/labirynth", "wut/mk1", "wut/mk2", "wut/mk4", "wut/smile", "wut/twosplashes", "wut/x1", "wut/z2",
            "wut/z3")
GAGO = tuple(p for p in neck.POOL if p not in NECK_RUN)
DIMS = (2, 3, 4, 5, 6, 8)
N_SYNTH = 120
RIVALS = ("ToMATo", "k-means", "GMM", "Ward", "average", "single", "spectral", "HDBSCAN")


# --------------------------------------------------------------------------------------------- region

def purity(X, y):
    labs = np.unique(y)
    C = np.array([X[y == a].mean(0) for a in labs])
    d2 = (X * X).sum(1)[:, None] + (C * C).sum(1)[None, :] - 2 * X @ C.T
    return float((labs[d2.argmin(1)] == y).mean())


def describe(X, y):
    return {**ex.describe(X, y), "purity": purity(X, y)}


def in_region(s, noise=0):
    return bool(2 <= s["d"] <= 8 and s["n"] <= 20_000 and s["k"] >= 2 and noise == 0 and s["cross"] > 0.001
                and s["imbalance"] >= 2.5 and s["purity"] >= 0.9)


# --------------------------------------------------------------------------------------------- data

def ellipsoids(seed):
    """Ellipsoidal Gaussian clusters placed next to each other. Returns (X, y, parameters)."""
    rng = np.random.default_rng([88, seed])
    d = int(rng.choice(DIMS))
    k = int(rng.integers(2, 9))
    sizes = np.exp(rng.uniform(np.log(150), np.log(1000), k)).round().astype(int)
    R = float(rng.choice([1.0, 2.0, 4.0, 8.0]))
    dens = np.exp(rng.uniform(-np.log(R) / 2, np.log(R) / 2, k))
    scale = (sizes / dens / 100.0) ** (1 / d)
    pts, sd, cen = [], [], []
    for i in range(k):
        ax = np.exp(rng.uniform(0, np.log(3.0), d))
        ax *= scale[i] / np.exp(np.log(ax).mean()) / 2
        Q = ex._rotation(rng, d)
        P = (rng.normal(size=(sizes[i], d)) * ax) @ Q
        if i == 0:
            c = np.zeros(d)
        else:
            for _ in range(500):
                j = int(rng.integers(i))
                u = rng.normal(size=d)
                u /= np.linalg.norm(u)
                c = cen[j] + u * (sd[j] + ax.max()) * rng.uniform(1.2, 3.0)
                if all(np.linalg.norm(c - cen[q]) >= 1.2 * (sd[q] + ax.max()) for q in range(i) if q != j):
                    break
        pts.append(P + c)
        sd.append(float(ax.max()))
        cen.append(c)
    return np.vstack(pts), np.repeat(np.arange(k), sizes), dict(d=d, k=k, R=R)


def load_barton(name):
    """(X, y, number of noise points) of an ARFF file; the class attribute is the one named class, else the last."""
    attrs, rows, data = [], [], False
    with open(os.path.join(BARTON, f"{name}.arff"), encoding="latin-1") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not data:
                low = s.lower()
                if low.startswith("@attribute"):
                    attrs.append(s.split()[1].strip("'\"").lower())
                elif low.startswith("@data"):
                    data = True
                continue
            rows.append([v.strip().strip("'\"") for v in s.replace("\t", ",").split(",")])
    ci = attrs.index("class") if "class" in attrs else len(attrs) - 1
    cols = [i for i in range(len(attrs)) if i != ci]
    X = np.array([[float(r[i]) for i in cols] for r in rows])
    lab = np.array([r[ci] for r in rows])
    noise = np.isin(np.char.lower(lab.astype(str)), ["noise", "-1"])
    y = pd.factorize(lab)[0]
    return np.ascontiguousarray(X), y, int(noise.sum())


def load_real(src):
    kind, name = src.split(":", 1)
    if kind == "barton":
        return load_barton(name)
    X, y = neck.load_real(name)
    return X, y, int((y == 0).sum())


def real_pool():
    names = sorted(f[:-5] for f in os.listdir(BARTON) if f.endswith(".arff"))
    return [f"barton:{n}" for n in names if n not in BARTON_SKIP] + [f"gago:{p}" for p in GAGO]


def fetch():
    """The ARFF files of the benchmark (listed with `git ls-tree` of a blob-less clone) and Gagolewski's sets."""
    import shutil
    import subprocess
    import tempfile
    import urllib.request

    os.makedirs(BARTON, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout",
                        "https://github.com/deric/clustering-benchmark.git", tmp], check=True)
        names = subprocess.run(["git", "-C", tmp, "ls-tree", "--name-only", "HEAD",
                                "src/main/resources/datasets/artificial/"], capture_output=True, text=True,
                               check=True).stdout.split()
    for p in names:
        f = os.path.join(BARTON, os.path.basename(p))
        if not os.path.exists(f):
            with urllib.request.urlopen(BARTON_URL + os.path.basename(p)) as r, open(f, "wb") as fh:
                shutil.copyfileobj(r, fh)
    neck.fetch()


# --------------------------------------------------------------------------------------------- runs

def select(out=OUT["select"]):
    """Fix the data of every arm before any method runs on it."""
    rows = []
    for arm, gen, start in (("A", lambda s: ex.scene(s, dims=DIMS), 5000), ("B", ellipsoids, 7000)):
        got, s = 0, start
        while got < N_SYNTH:
            X, y, _ = gen(s)
            desc = describe(X, y)
            ok = in_region(desc)
            rows.append(dict(arm=arm, data=f"{arm}-{s}", noise=0, **desc, selected=ok))
            got += ok
            s += 1
        print(arm, "scenes generated", s - start, "selected", got, flush=True)
    for src in real_pool():
        try:
            X, y, noise = load_real(src)
        except (OSError, ValueError, IndexError) as e:     # unreadable file: recorded, not used
            rows.append(dict(arm="C", data=src, selected=False, error=str(e)[:80]))
            continue
        desc = describe(X, y) if 2 <= X.shape[1] <= 8 and len(X) <= 20_000 else dict(n=len(X), d=X.shape[1])
        ok = in_region(desc, noise) if "cross" in desc else False
        rows.append(dict(arm="C", data=src, noise=noise, **desc, selected=ok))
        print(src, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in desc.items()}, noise, ok, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def _data(arm, name):
    if arm == "A":
        X, y, _ = ex.scene(int(name.split("-")[1]), dims=DIMS)
    elif arm == "B":
        X, y, _ = ellipsoids(int(name.split("-")[1]))
    else:
        X, y, _ = load_real(name)
    return X, y


def run(out=OUT["runs"]):
    sel = pd.read_csv(OUT["select"])
    sel = sel[sel.selected]
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for arm, name in zip(sel.arm, sel.data):
        if name in done:
            continue
        X, y = _data(arm, name)
        res = {c: lc.scores(y, lab)[0] for c, lab in ex.methods(X, len(np.unique(y))).items()}
        res["HDBSCAN"] = max(res["HDBSCAN (5)"], res["HDBSCAN (n/2k)"])
        rows.append(dict(arm=arm, data=name, n=len(X), d=X.shape[1], k=len(np.unique(y)), **res))
        print(arm, name, {c: round(v, 3) for c, v in res.items()}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def report():
    df = pd.read_csv(OUT["runs"])
    rng = np.random.default_rng(0)
    print(f"data sets: {len(df)} ({df.groupby('arm').size().to_dict()})")
    verdict = True
    for o in RIVALS:
        diff = (df.LiftClust - df[o]).to_numpy()
        boot = rng.choice(diff, size=(10_000, len(diff))).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        per = []
        ok_b = True
        for arm, g in df.groupby("arm"):
            dd = g.LiftClust - g[o]
            w, t, l_ = int((dd > 0.02).sum()), int((dd.abs() <= 0.02).sum()), int((dd < -0.02).sum())
            per.append(f"{arm} {dd.mean():+.3f} {w}/{t}/{l_}")
            if len(g) >= 5 and not w > l_:
                ok_b = False
        ok = bool(lo > 0 and ok_b)
        verdict &= ok
        print(f"{o:9s} mean {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  {' | '.join(per)}  -> "
              f"{'beats' if ok else 'does not beat'}")
    print("LiftClust wins outright in R:", verdict)
    best = df[list(RIVALS)].max(axis=1)
    for arm, g in df.assign(m=df.LiftClust - best).groupby("arm"):
        print(f"arm {arm}: mean ARI LiftClust {g.LiftClust.mean():.3f}; against the best other method on each set "
              f"{(g.m > 0.02).sum()}/{(g.m.abs() <= 0.02).sum()}/{(g.m < -0.02).sum()} (win/tie/loss)")
        print("   mean ARI:", g[["LiftClust", *RIVALS]].mean().round(3).to_dict())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
