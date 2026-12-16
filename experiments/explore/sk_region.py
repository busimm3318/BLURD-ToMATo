"""Exploration (no criterion): where does the official LiftClust (version 2.0, move then project) beat every other
method, on data from scikit-learn's generators?

Scenes (`scene(seed)`, seeds 0 ...), all from scikit-learn's widely used generators:
    blobs           make_blobs, isotropic Gaussian clusters, one cluster_std s = u sqrt(d / 2), u in [1, 4] (centre box
                    +-10; random centres move apart as sqrt(d), so the scaling keeps the overlap comparable across d)
    varied          make_blobs with a cluster_std per cluster, s x [1/2, 2]
    aniso           make_blobs followed by a random linear map (the scikit-learn example "anisotropic blobs"):
                    X @ (I + 0.6 G / sqrt(d)), G standard normal
    classification  make_classification with one cluster per class (Gaussian clusters at hypercube vertices),
                    class_sep in [0.8, 3], informative features a share of d in [0.3, 1], the rest pure noise
    shapes          make_moons or make_circles (noise 0.03-0.12, 2 clusters), with d - 2 extra Gaussian noise
                    dimensions of sd in {0, 0.05, 0.1}
d in {2, 4, 8, 16, 32, 64}; k in 2-10 (2 for shapes); cluster sizes geometric from b to b x imbalance (imbalance
in {1, 2, 4, 8}, b in [150, 600], at most 6,000 points), shuffled.
Methods: the official LiftClust, the version-1 LiftClust (move=0, reported only), and the eight other methods of
section 16.4 (GMM full up to 50 dimensions, diagonal above, as in section 16).

    python experiments/explore/sk_region.py run [N] | analyse
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments import lift_cluster as lc  # noqa: E402
from experiments import neck  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT = os.path.join(RESULTS, "explore_sk_region.csv")
FAMILIES = ("blobs", "varied", "aniso", "classification", "shapes")
DIMS = (2, 4, 8, 16, 32, 64)
RIVALS = ("ToMATo", "k-means", "GMM", "Ward", "average", "single", "spectral", "HDBSCAN")


def _sizes(rng, k):
    imb = float(rng.choice([1.0, 2.0, 4.0, 8.0]))
    b = rng.uniform(150, 600)
    s = np.geomspace(b, b * imb, k) if k > 1 else np.array([b])
    s = s * min(1.0, 6000 / s.sum())
    return np.maximum(s.round().astype(int), 20)[rng.permutation(k)], imb


def scene(seed, family=None, d=None):
    """(X, y, parameters) of one scene."""
    from sklearn import datasets as skd

    rng = np.random.default_rng([111, seed])
    family = family or str(rng.choice(FAMILIES))
    d = int(d or rng.choice(DIMS))
    rs = int(rng.integers(2**31 - 1))
    par = dict(family=family, d=d)
    if family == "shapes":
        shape = str(rng.choice(["moons", "circles"]))
        n = int(rng.integers(600, 3001))
        noise = float(rng.uniform(0.03, 0.12))
        X, y = (skd.make_moons(n, noise=noise, random_state=rs) if shape == "moons"
                else skd.make_circles(n, noise=noise, factor=0.5, random_state=rs))
        extra = float(rng.choice([0.0, 0.05, 0.1]))
        if d > 2:
            X = np.hstack([X, extra * rng.normal(size=(n, d - 2))])
        par.update(k=2, shape=shape, noise=round(noise, 3), extra_sd=extra, imbalance=1.0, sep=np.nan)
        return np.ascontiguousarray(X, dtype=np.float64), y, par
    k = int(rng.integers(2, 11))
    sizes, imb = _sizes(rng, k)
    if family in ("blobs", "varied", "aniso"):
        u = float(rng.uniform(1.0, 4.0))
        s = u * np.sqrt(d / 2)
        std = s * np.exp(rng.uniform(-np.log(2), np.log(2), k)) if family == "varied" else s
        X, y = skd.make_blobs(n_samples=list(sizes), n_features=d, cluster_std=std, random_state=rs)
        if family == "aniso":
            X = X @ (np.eye(d) + 0.6 * rng.normal(size=(d, d)) / np.sqrt(d))
        par.update(k=k, imbalance=imb, sep=round(u, 3))
    else:
        info = max(int(np.ceil(np.log2(k))) + 1 if d > 2 else 2, int(round(d * rng.uniform(0.3, 1.0))))
        info = min(info, d)
        while k > 2 ** info:
            k -= 1
        sizes = sizes[:k]
        csep = float(rng.uniform(0.8, 3.0))
        X, y = skd.make_classification(n_samples=int(sizes.sum()), n_features=d, n_informative=info, n_redundant=0,
                                       n_repeated=0, n_classes=k, n_clusters_per_class=1,
                                       weights=list(sizes / sizes.sum()), flip_y=0.0, class_sep=csep,
                                       random_state=rs)
        par.update(k=k, imbalance=imb, sep=round(csep, 3), informative=info)
    return np.ascontiguousarray(X, dtype=np.float64), y, par


def methods(X, k):
    from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
    from sklearn.mixture import GaussianMixture

    from liftclust import LiftClust, knn_graph
    from liftclust.core import auto_graph

    n, d = X.shape
    out, sec = {}, {}

    def timed(name, f):
        t0 = time.perf_counter()
        out[name] = np.asarray(f())
        sec[name] = time.perf_counter() - t0

    G = knn_graph(X, min(48, n - 1), method=auto_graph(n, d))
    timed("LiftClust", lambda: LiftClust(n_clusters=k).fit_predict(X, neighbors=G))
    timed("LiftClust v1", lambda: LiftClust(move=0, n_clusters=k).fit_predict(X, neighbors=G))
    timed("ToMATo", lambda: lc.merge(np.log(G[0].mean(1) + 1e-300), G[1], k)[0])
    timed("k-means", lambda: KMeans(k, n_init=10, random_state=0).fit_predict(X))
    timed("GMM", lambda: GaussianMixture(k, covariance_type="full" if d <= 50 else "diag", random_state=0)
          .fit(X).predict(X))
    for link in ("ward", "average", "single"):
        timed("Ward" if link == "ward" else link, lambda link=link: AgglomerativeClustering(k, linkage=link)
              .fit_predict(X))
    timed("spectral", lambda: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                 assign_labels="cluster_qr", random_state=0).fit_predict(X))
    timed("HDBSCAN (5)", lambda: neck._hdbscan(X, 5))
    timed("HDBSCAN (n/2k)", lambda: neck._hdbscan(X, max(5, n // (2 * k))))
    return out, sec


def score(X, y, par):
    k = len(np.unique(y))
    labs, sec = methods(X, k)
    res = {c: lc.scores(y, lab)[0] for c, lab in labs.items()}
    res["HDBSCAN"] = max(res["HDBSCAN (5)"], res["HDBSCAN (n/2k)"])
    return dict(n=len(X), **par, **res, sec_lift=sec["LiftClust"], sec_total=sum(sec.values()))


def run(N=300, out=OUT, start=0):
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for s in range(start, start + N):
        name = f"sk-{s}"
        if name in done:
            continue
        X, y, par = scene(s)
        r = score(X, y, par)
        rows.append(dict(data=name, **r))
        best = max(RIVALS, key=lambda c: r[c])
        print(f"{name} {par['family']:14s} d={par['d']:2d} k={r['k']:2d} n={r['n']:5d} {r['sec_total']:5.1f}s "
              f"LiftClust {r['LiftClust']:.3f} (v1 {r['LiftClust v1']:.3f}) best other {best} {r[best]:.3f}",
              flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def head_to_head(g, rivals=RIVALS, a="LiftClust"):
    """{rival: (mean difference, wins, ties, losses)} and whether a beats every rival (mean > 0 and wins > losses)."""
    res, ok = {}, True
    for o in rivals:
        dd = (g[a] - g[o]).to_numpy()
        w, t, l_ = int((dd > 0.02).sum()), int((np.abs(dd) <= 0.02).sum()), int((dd < -0.02).sum())
        res[o] = (dd.mean(), w, t, l_)
        ok &= bool(dd.mean() > 0 and w > l_)
    return res, ok


def analyse():
    df = pd.read_csv(OUT)
    best = df[list(RIVALS)].max(axis=1)
    m = df.LiftClust - best
    print(f"{len(df)} scenes; against the best other method on each: {(m > 0.02).sum()}/{(m.abs() <= 0.02).sum()}/"
          f"{(m < -0.02).sum()}")
    for keys in (["family"], ["d"], ["family", "d"]):
        print("== by", keys)
        for key, g in df.groupby(keys):
            res, ok = head_to_head(g)
            mm = g.LiftClust - g[list(RIVALS)].max(axis=1)
            print(f"{str(key):28s} n={len(g):3d} LiftClust {g.LiftClust.mean():.3f} v1 {g['LiftClust v1'].mean():.3f} "
                  f"{'ALL' if ok else '-  '} oracle {(mm > 0.02).sum()}/{(mm.abs() <= 0.02).sum()}/{(mm < -0.02).sum()}  "
                  + " ".join(f"{o} {v[0]:+.2f}({v[1]}/{v[3]})" for o, v in res.items()))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run" and len(sys.argv) > 2:
        run(int(sys.argv[2]))
    else:
        globals()[cmd]()
