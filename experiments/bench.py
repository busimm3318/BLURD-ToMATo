"""Benchmark of the final LiftClust on data not used in development (pre-registered; see docs/results.md, section 16).

Part A, clustering (k = the number of true classes for every method that takes k). Data (none was used during
development; downloaded from the clustering benchmark collection of the University of Eastern Finland and OpenML):
    shape   Aggregation, Compound, pathbased, spiral, D31, R15, jain, flame (2-D, 240-3,100 points)
    basic   S1-S4 (overlap grows), A1-A3 (20-50 clusters), Unbalance (Franti & Sieranoja 2018)
    dim     DIM032 ... DIM1024 (1,024 points, 16 well separated clusters, 32-1,024 dimensions)
    g2      G2 with d in {2, 16, 128, 1024} x sd in {20, 40, 60} (2 Gaussian clusters; overlap grows with sd)
    birch   Birch1, Birch2 (100,000 points, 100 clusters)
    real    pendigits, letter, satimage, segment, USPS, HAR, isolet (features z-scored); USPS, HAR and isolet also
            after PCA to 50 dimensions (fitted on the data, applied for every method alike)
Methods: LiftClust (the final design, estimator defaults), k-means (scikit-learn, k-means++, 10 starts), Gaussian
mixture (full covariance up to 50 dimensions, diagonal above), Ward (scikit-learn; n <= 20,000), spectral clustering
(10-NN affinity, cluster_qr; n <= 20,000), ToMATo (the same graph and merge as LiftClust, height = log of the mean
neighbour distance: what LiftClust is without lifting), HDBSCAN (defaults; it does not take k, noise counts as one
more cluster). Measures: ARI (primary), NMI, wall time of the whole fit (graph included), clusters returned.
One run each on 4 threads, one method after another, nothing else running.

Part B, IVF (section 5's protocol: k = 1,024, training sample of 262,144, recall@10 0.90 / 0.95, seeds 0 and 1):
FAISS k-means (25 iterations) against LiftClust (final design, NN-descent graph) on NYTimes-256 (fresh; 290,000
vectors) and, for reference, SIFT1M and GloVe-1.2M (used in development).

Criteria and expectations (fixed before the run)
    A1 head to head with k-means over the 46 sets: win / tie / loss by an ARI margin of 0.02. LiftClust counts as
       competitive with k-means if wins >= losses. Expected: wins on the non-convex shape sets and Unbalance, ties on
       well separated blobs (S1, S2, A, R15, D31, DIM), losses on overlapping sets (S3, S4, G2 with sd 40-60) and on
       the high-dimensional real sets; overall wins < losses (not competitive).
    A2 head to head with ToMATo (does lifting + blade add anything to the same graph's density): wins >= losses
       expected (sections 14.3 and 15 found the blade helps in 8-50 dimensions).
    A3 mean ARI rank among the six methods that take k, on the sets where all six ran: reported; expected in the
       middle (3-4).
    A4 time: the median over the sets of LiftClust's seconds / k-means's; expected > 1 (T = 80 steps in 2-D and
       scikit-learn's k-means is fast on small sets).
    B  IVF, NYTimes: LiftClust's cost at recall 0.90 and 0.95 at most 1.01x k-means's (means over the seeds);
       expected to fail (about 1.5x, as the blade gave in section 14.1).

Amendment (before the NYTimes rows were re-run; the first NYTimes rows are kept in bench_ivf_nytimes_invalid.csv)
    The first run gave recall@10 that fell as more cells were probed (k-means 0.68 at nprobe 8, 0.40 at 256), which a
    correct setup cannot do. NYTimes holds 239 all-zero base vectors and 9 all-zero queries; unit-normalised they stay
    at the origin, at L2 distance 1 from every query, nearer than most true neighbours (median cosine of the 10th
    neighbour 0.39), so they crowd the results. They are now removed (the file's ground truth never lists them; it is
    renumbered). With the remaining duplicates, 13.5 % of the queries have a tie at the 10th place, so index-based
    recall tops out near 0.99; nprobe 512 and 1024 are added for NYTimes so that recall 0.95 can be reached. SIFT and
    GloVe are unchanged.

    python -m experiments.bench fetch | cluster | ivf [datasets...] | report
"""
from __future__ import annotations

import io
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"bench_{t}.csv") for t in ("cluster", "ivf")}
DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
SIPU = os.path.join(DATA, "bench", "sipu")
BIG = 20_000                                   # Ward and spectral clustering only up to this size

SHAPE = ("Aggregation", "Compound", "pathbased", "spiral", "D31", "R15", "jain", "flame")
BASIC = ("s1", "s2", "s3", "s4", "a1", "a2", "a3", "unbalance")
DIMS = ("dim032", "dim064", "dim128", "dim256", "dim512", "dim1024")
G2 = tuple(f"g2-{d}-{sd}" for d in (2, 16, 128, 1024) for sd in (20, 40, 60))
BIRCH = ("birch1", "birch2")
REAL = ("pendigits", "letter", "satimage", "segment", "usps", "har", "isolet", "usps-pca50", "har-pca50",
        "isolet-pca50")
OPENML = {"pendigits": 1, "letter": 1, "satimage": 1, "segment": 1, "usps": 2, "har": 1, "isolet": 1}
FAMILY = {**{n: "shape" for n in SHAPE}, **{n: "basic" for n in BASIC}, **{n: "dim" for n in DIMS},
          **{n: "g2" for n in G2}, **{n: "birch" for n in BIRCH}, **{n: "real" for n in REAL}}
ALL = SHAPE + BASIC + DIMS + G2 + BIRCH + REAL


def _pa(text):
    """Labels of a VQ partition file (.pa): the lines after the dashed separator."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("---")) + 1
    return np.array([int(l) for l in lines[start:] if l.strip()])


def _zip(name, member):
    with zipfile.ZipFile(os.path.join(SIPU, name)) as z:
        return z.read(member).decode()


def _txt(path_or_text):
    return np.loadtxt(io.StringIO(path_or_text) if "\n" in path_or_text else path_or_text)


def load(name):
    """(X float64, y int) of a benchmark set."""
    if name in SHAPE:
        a = _txt(os.path.join(SIPU, f"{name}.txt"))
        return a[:, :-1], a[:, -1].astype(int)
    if name in BASIC:
        X = _txt(os.path.join(SIPU, f"{name}.txt"))
        if name.startswith("s"):
            y = _pa(_zip("s-originals.zip", f"{name}-label.pa"))
        elif name.startswith("a"):
            y = _pa(_zip("a-gt-pa.zip", f"{name}-ga.pa"))
        else:
            y = _pa(_zip("unbalance-gt-pa.zip", "unbalance-gt.pa"))
        return X, y
    if name in DIMS:
        return _txt(os.path.join(SIPU, f"{name}.txt")), _pa(open(os.path.join(SIPU, f"{name}.pa")).read())
    if name in G2:
        return _txt(_zip("g2-txt.zip", f"{name}.txt")), _pa(_zip("g2-gt-pa.zip", f"{name}-gt.pa"))
    if name in BIRCH:
        return _txt(os.path.join(SIPU, f"{name}.txt")), _pa(open(os.path.join(SIPU, f"b{name[-1]}-gt.pa")).read())
    if name in REAL:
        from sklearn.datasets import fetch_openml

        base = name.replace("-pca50", "")
        b = fetch_openml(base, version=OPENML[base], data_home=os.path.join(DATA, "sklearn"), as_frame=True,
                         parser="liac-arff")
        X = b.data.to_numpy(dtype=np.float64)
        y = pd.factorize(np.asarray(b.target).astype(str))[0]
        X = X[:, X.std(0) > 0]
        X = (X - X.mean(0)) / X.std(0)
        if name.endswith("-pca50"):
            from sklearn.decomposition import PCA

            X = PCA(50, random_state=0).fit_transform(X)
        return np.ascontiguousarray(X), y
    raise ValueError(name)


def methods(X, k):
    """[(method, labels, seconds)] for every method that applies to this size."""
    from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
    from sklearn.mixture import GaussianMixture

    from liftclust import LiftClust

    n, d = X.shape
    out = []

    def timed(name, f):
        t0 = time.perf_counter()
        lab = f()
        out.append((name, np.asarray(lab), time.perf_counter() - t0))

    est = LiftClust(move=0, n_clusters=k)
    timed("LiftClust", lambda: est.fit_predict(X))

    def tomato():                                 # same graph and merge; height = log mean neighbour distance
        D, I = lc.knn_graph(X, est.n_neighbors_, method=est.graph_)
        return lc.merge(np.log(D.mean(1) + 1e-300), I, k)[0]

    timed("ToMATo", tomato)
    timed("k-means", lambda: KMeans(k, n_init=10, random_state=0).fit_predict(X))
    timed("GMM", lambda: GaussianMixture(k, covariance_type="full" if d <= 50 else "diag", random_state=0)
          .fit(X).predict(X))
    if n <= BIG:
        timed("Ward", lambda: AgglomerativeClustering(k, linkage="ward").fit_predict(X))
        timed("spectral", lambda: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                     assign_labels="cluster_qr", random_state=0).fit_predict(X))
    timed("HDBSCAN", lambda: HDBSCAN().fit_predict(X))
    return out


def cluster(out=OUT["cluster"], names=ALL):
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(old.data) if old is not None else set()
    rows = old.to_dict("records") if old is not None else []
    X = np.random.default_rng(0).normal(size=(2000, 3))          # compile the kernels before any timing
    from liftclust import LiftClust
    LiftClust(move=0, n_clusters=3).fit(X)
    for name in names:
        if name in done:
            continue
        X, y = load(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        for method, lab, secs in methods(X, k):
            a, nmi = lc.scores(y, lab)
            rows.append(dict(data=name, family=FAMILY[name], n=len(X), d=X.shape[1], k=k, method=method, ari=a,
                             nmi=nmi, seconds=secs, clusters=len(np.unique(lab))))
        print(name, len(X), X.shape[1], k, {r["method"]: round(r["ari"], 3) for r in rows if r["data"] == name},
              flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


SIPU_URL = "https://cs.uef.fi/sipu/datasets/{}"
SIPU_FILES = [f"{n}.txt" for n in SHAPE + BASIC[:-1] + DIMS + ("birch1", "birch2", "unbalance")] + \
    [f"{n}.pa" for n in DIMS] + ["s-originals.zip", "a-gt-pa.zip", "unbalance-gt-pa.zip", "g2-txt.zip", "g2-gt-pa.zip",
                                  "b1-gt.pa", "b2-gt.pa"]


def fetch():
    """The benchmark collection files into data/bench/sipu and NYTimes-256 into data/ann (OpenML sets load on use)."""
    import shutil
    import urllib.request

    from experiments.common import ANN_URL

    os.makedirs(SIPU, exist_ok=True)
    for f in SIPU_FILES:
        path = os.path.join(SIPU, f)
        if not os.path.exists(path):
            with urllib.request.urlopen(SIPU_URL.format(f)) as r, open(path, "wb") as fh:
                shutil.copyfileobj(r, fh)
    path = os.path.join(DATA, "ann", "nytimes-256-angular.hdf5")
    if not os.path.exists(path):
        with urllib.request.urlopen(ANN_URL.format("nytimes-256-angular")) as r, open(path + ".part", "wb") as fh:
            shutil.copyfileobj(r, fh)
        os.replace(path + ".part", path)


def ivf(out=OUT["ivf"], datasets=("nytimes", "sift", "glove")):
    """Part B; resumable: (dataset, seed, method) rows already in `out` are kept."""
    import faiss

    from experiments.common import NLIST, NPROBES, evaluate, load, prefix
    from liftclust import LiftClust

    LiftClust(move=0, n_clusters=3).fit(np.random.default_rng(0).normal(size=(3000, 8)))
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(zip(old.dataset, old.seed, old.method)) if old is not None else set()
    rows = old.to_dict("records") if old is not None else []
    for name in datasets:
        xb, xq, gt = load(name)
        for seed in (0, 1):
            todo = [m for m in ("k-means", "LiftClust") if (name, seed, m) not in done]
            if not todo:
                continue
            p = prefix(name, seed)
            xt, C0 = np.load(p + "-xt.npy"), np.load(p + "-C0.npy").astype(np.float32)
            for method in todo:
                t0 = time.perf_counter()
                if method == "k-means":
                    km = faiss.Kmeans(xt.shape[1], NLIST, niter=25, seed=seed, max_points_per_centroid=10 ** 9,
                                      verbose=False)
                    km.train(xt, init_centroids=C0)
                    C, info = km.centroids, {}
                else:
                    X64 = np.ascontiguousarray(xt, dtype=np.float64)
                    est = LiftClust(move=0, n_clusters=NLIST).fit(X64)
                    C = est.cluster_centers(X64).astype(np.float32)
                    info = dict(graph=est.graph_, m=est.n_neighbors_, T=est.n_steps_)
                secs = time.perf_counter() - t0
                probes = NPROBES + ((512, 1024) if name == "nytimes" else ())
                for row in evaluate(xb, xq, gt, np.ascontiguousarray(C, dtype=np.float32), nprobes=probes):
                    rows.append(dict(dataset=name, seed=seed, method=method, train_seconds=secs, lists=len(C),
                                     **info, **row))
                print(name, seed, f"{method:10s} {secs:6.1f}s, {len(C)} lists {info}", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def report():
    pd.set_option("display.width", 250)
    if os.path.exists(OUT["cluster"]):
        df = pd.read_csv(OUT["cluster"])
        order = ["LiftClust", "ToMATo", "k-means", "GMM", "Ward", "spectral", "HDBSCAN"]
        A = df.pivot(index="data", columns="method", values="ari").reindex(columns=order)
        A = A.reindex([n for n in ALL if n in A.index])
        print(A.round(3).to_string())
        fam = df.groupby(["family", "method"]).ari.mean().unstack().reindex(columns=order)
        print(fam.round(3).to_string())
        withk = ["LiftClust", "ToMATo", "k-means", "GMM", "Ward", "spectral"]
        R = A[withk].dropna().rank(axis=1, ascending=False)
        print("mean rank (sets where all six ran):", R.mean().round(2).to_dict(), len(R))
        for other in ("k-means", "ToMATo"):
            diff = A["LiftClust"] - A[other]
            print(f"LiftClust vs {other}: wins {(diff > 0.02).sum()}, ties {(diff.abs() <= 0.02).sum()}, "
                  f"losses {(diff < -0.02).sum()}")
        T = df.pivot(index="data", columns="method", values="seconds")
        print("median time ratio LiftClust / k-means:", round(float((T["LiftClust"] / T["k-means"]).median()), 2))
        print(T.reindex(columns=order).round(2).to_string())
    if os.path.exists(OUT["ivf"]):
        from experiments.common import cost_at

        v = pd.read_csv(OUT["ivf"])
        res = []
        for (name, m), g in v.groupby(["dataset", "method"]):
            c = [np.mean([cost_at(h, t) for _, h in g.groupby("seed")]) for t in (0.90, 0.95)]
            first = g.groupby("seed").first()
            res.append(dict(dataset=name, method=m, build=first.train_seconds.mean(), lists=first.lists.mean(),
                            max_list=first.max_list.mean(), imbalance=first.imbalance.mean(), cost90=c[0], cost95=c[1]))
        r = pd.DataFrame(res).set_index(["dataset", "method"])
        ds = r.index.get_level_values("dataset")
        for t in ("90", "95"):
            r[f"x k-means 0.{t}"] = r[f"cost{t}"].values / r[f"cost{t}"].xs("k-means", level="method").reindex(ds).values
        print(r.round(3).to_string())
        if ("nytimes", "LiftClust") in r.index:
            ok = all(r.loc[("nytimes", "LiftClust"), f"x k-means 0.{t}"] <= 1.01 for t in ("90", "95"))
            print(f"B (NYTimes, LiftClust <= 1.01x k-means): {ok}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "ivf" and len(sys.argv) > 2:
        ivf(datasets=tuple(sys.argv[2:]))
    else:
        {"fetch": fetch, "cluster": cluster, "ivf": ivf, "report": report}[cmd]()
