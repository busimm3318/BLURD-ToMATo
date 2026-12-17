"""A fast pipeline: one neighbour graph, a few lift moves on it, then a merge on the same lists. (development, then
pre-registered confirmation; the criteria are written below before the confirmation runs)

Question (author): compete on speed. The official LiftClust builds the neighbour graph twice (on the input and on the
moved points), and the graph is about 95 % of the time (section 11). Here the graph is built once:
    1. graph     48-NN of X: KD-tree up to 3 dimensions, FAISS exact below 20,000 points, NN-descent from 20,000
                 (the library switches to NN-descent only at 200,000; section 11.1 measured it 4.5x faster than exact
                 search on 100,000 8-D points)
    2. move      R rounds of the lift move of LiftClust 2.0 on those fixed lists (no noise measurement)
    3. distances the 48 distances of every point to its listed neighbours, recomputed on the moved positions
    4. merge     "ToMATo": persistence merge of the height log(mean distance) to k clusters; or "v1": LiftClust
                 version 1 (lifting T(d) steps, merge, curved blade) on the moved points with these lists
R in {0, 1, 2, 3, 5, 8} and the merge are chosen on the development data (R = 0 with "ToMATo" is ToMATo itself).
Opponents (true k): ToMATo on the same graph (graph time counted); k-means (scikit-learn, 10 starts); spectral
clustering (10-NN, cluster_qr); HDBSCAN (the better of min_cluster_size 5 and n / 2k by ARI, the time of that run);
reported: the official LiftClust (its own graphs), kNN-smoothing + ToMATo (below 20,000 points).
Times: wall clock in one process, nothing else running; the pipeline's time includes its graph.

Development (`dev`, the 34 sets of section 16.7; `fast_lift_dev.csv`): reusing the first graph made the moves
harmful (shapes, v1 merge: R = 0 0.638, R = 2 0.464, R = 5 0.281; 32-D R = 5 0.143 where the official LiftClust, which
rebuilds the graph, has 0.664): the noisy graph's cross-cluster edges stay in the lists and join the clusters in the
merge. Added after seeing that (`dev_rebuilt`, `fast_lift_dev_rebuilt.csv`): a second graph on the moved points.
Mean ARI over the 34 sets (blobs / real / shapes; median seconds):
    rebuilt R = 3, ToMATo   0.790 (0.731 / 0.599 / 0.825; 0.025 s)   <- chosen (best mean)
    rebuilt R = 5, ToMATo   0.786;  rebuilt R = 2, v1 0.783;  rebuilt R = 2, ToMATo 0.779
    kNN-smoothing + ToMATo  0.760 (0.671 / 0.363 / 0.823; 0.025 s)
    HDBSCAN 0.636 (0.034 s); ToMATo 0.630 (0.010 s); spectral 0.562 (0.030 s); official LiftClust 0.524 (0.051 s);
    k-means 0.307 (0.013 s)

Confirmation (pre-registered). Pipeline P = graph -> 3 lift moves on its lists -> second graph on the moved points ->
ToMATo merge to k (both graphs: KD-tree up to 3 dimensions, exact below 20,000 points, NN-descent from 20,000).
Data (never used, except the real sets, which sections 16.7 and 16.8 used):
    shapes  moons and circles (1,500 points) at d in {2, 8, 32, 64} x extra sd {0, 0.1, 0.2}, seeds 60000-60023
    blobs   blobs, varied, aniso, classification, 4 each, seeds 61000-61015
    real    the 14 real sets of section 16.7
    large   seeds 62000-62005: moons 32-D sd 0.1 n 20,000; circles 32-D sd 0.1 n 50,000; moons 64-D sd 0.1
            n 100,000; varied blobs (8 clusters, sizes 1:4) 16-D n 20,000 and 50,000, 32-D n 100,000
Opponents as in development; kNN-smoothing + ToMATo uses the same graph builder as P. HDBSCAN on the large sets:
min_samples capped at 48 (the default, min_samples = min_cluster_size = n / 2k, would need tens of thousands of
neighbours per point).
Criteria (mean paired ARI difference with a 95 % bootstrap interval, 10,000 resamples, seed 0; wins / losses
beyond 0.02; time ratio = median over the 60 sets of P's time / the opponent's time):
    C1 against ToMATo        interval above 0 and wins > losses, and time ratio <= 3 (P builds two graphs)
    C2 against spectral      interval lower end above -0.05, and time ratio <= 0.5
    C3 against HDBSCAN       interval lower end above -0.05, and time ratio <= 0.5
    C4 against kNN-smoothing + ToMATo (does LiftClust's move add anything over the published smoother?):
                             interval above 0 and wins > losses
    G  NN-descent from 20,000 points (the 6 large sets): median 48-NN recall >= 0.98, median ARI between P's labels
       with exact and NN-descent graphs >= 0.95, and median time ratio NN-descent / exact <= 0.5
Deviation during the confirmation (committed before the rerun): on the 50,000-point set scikit-learn's default
eigen solver for spectral clustering (ARPACK in shift-invert mode, a sparse LU of the graph Laplacian) was still running
after 16 minutes with 6 GB of memory, and would not finish on 100,000 points. The run was stopped; from 20,000 points
spectral clustering now uses eigen_solver="lobpcg" (the large-graph solver of scikit-learn that needs no extra package;
pyamg is not installed), which is the fair setting for it. The 20,000-point set had finished with ARPACK (its results
were seen: P 0.999 in 1.2 s, ToMATo 0.993 in 0.46 s); it is rerun with the new setting. The 54 smaller sets keep the
default solver.
Expected: C1 holds (accuracy clearly; time about 2.5x); C2 and C3 hold on accuracy but are uncertain on time (on
1,500-point sets spectral clustering and HDBSCAN took 0.03 s against P's 0.025 s; they fall behind on the large
sets); C4 uncertain (development +0.030, mostly from blobs and the two real sets); G holds.

    python -m experiments.fast_lift dev | dev_report | dev_rebuilt | confirm | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit, prange

from experiments import denoise as dn
from experiments import lift_cluster as lc
from experiments import neck
from experiments.explore import noise_probe
from experiments.explore import sk_region as skr

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {p: os.path.join(RESULTS, f"fast_lift_{p}.csv") for p in ("dev", "confirm", "graph")}
RS = (0, 1, 2, 3, 5, 8)
MERGES = ("ToMATo", "v1")
M = 48
NND_FROM = 20_000


def builder(n, d):
    return "kdtree" if d <= 3 else ("exact" if n < NND_FROM else "nndescent")


@njit(cache=True, parallel=True)
def _dist_fixed(x, I, out):
    n, m = I.shape
    d = x.shape[1]
    for i in prange(n):
        for j in range(m):
            q = I[i, j]
            s = 0.0
            for a in range(d):
                t = x[i, a] - x[q, a]
                s += t * t
            out[i, j] = np.sqrt(s)


def moved_lists(Xm, I):
    """(distances, indices) of the fixed lists on the moved points, each row sorted by distance."""
    D = np.empty(I.shape)
    _dist_fixed(Xm, I, D)
    o = np.argsort(D, axis=1)
    return np.take_along_axis(D, o, 1), np.ascontiguousarray(np.take_along_axis(I, o, 1))


def trajectory(X, D, I, rounds):
    """{R: moved points} for R in rounds (lift move on the fixed lists)."""
    from liftclust import reference_radius
    from liftclust.core import _move_round

    x = np.ascontiguousarray(X, dtype=np.float64).copy()
    I = np.ascontiguousarray(I)
    r = reference_radius(D)
    E, buf = np.zeros(I.shape), np.empty_like(x)
    out = {0: x.copy()}
    for t in range(1, max(rounds) + 1):
        _move_round(x, I, E, r * r, 0.05 * r, 0.5, buf)
        x, buf = buf, x
        if t in rounds:
            out[t] = x.copy()
    return out


def merge_on(Xm, D, I, k, how):
    from liftclust import LiftClust

    if how == "ToMATo":
        return lc.merge(np.log(D.mean(1) + 1e-300), I, k)[0]
    return LiftClust(move=0, n_clusters=k).fit(Xm, neighbors=(D, I)).labels_


def fast_lift(X, G, k, R, how):
    D, I = G
    Xm = trajectory(X, D, I, (R,))[R] if R > 0 else np.ascontiguousarray(X, dtype=np.float64)
    Dm, Im = moved_lists(Xm, I) if R > 0 else (D, I)
    return merge_on(Xm, Dm, Im, k, how)


def graph(X):
    from liftclust import knn_graph

    t0 = time.perf_counter()
    G = knn_graph(X, min(M, len(X) - 1), method=builder(*X.shape))
    return G, time.perf_counter() - t0


def timed(f):
    t0 = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t0


def opponents(X, y, k, G, tg, full=True):
    from sklearn.cluster import KMeans, SpectralClustering

    from liftclust import LiftClust

    res = {}
    lab, t = timed(lambda: lc.merge(np.log(G[0].mean(1) + 1e-300), G[1], k)[0])
    res["ToMATo"] = (lc.scores(y, lab)[0], tg + t)
    lab, t = timed(lambda: KMeans(k, n_init=10, random_state=0).fit_predict(X))
    res["k-means"] = (lc.scores(y, lab)[0], t)
    lab, t = timed(lambda: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                              assign_labels="cluster_qr", random_state=0).fit_predict(X))
    res["spectral"] = (lc.scores(y, lab)[0], t)
    best = None
    for mcs in (5, max(5, len(X) // (2 * k))):
        lab, t = timed(lambda mcs=mcs: neck._hdbscan(X, mcs))
        a = lc.scores(y, lab)[0]
        if best is None or a > best[0]:
            best = (a, t)
    res["HDBSCAN"] = best
    if full:
        lab, t = timed(lambda: LiftClust(n_clusters=k).fit_predict(X))
        res["LiftClust (official)"] = (lc.scores(y, lab)[0], t)
        if len(X) < NND_FROM:
            def ks():
                Z = dn.knn_smoothing(X)
                Gz = graph(Z)[0]
                return lc.merge(np.log(Gz[0].mean(1) + 1e-300), Gz[1], k)[0]
            lab, t = timed(ks)
            res["kNN-smoothing + ToMATo"] = (lc.scores(y, lab)[0], t)
    return res


def dev(out=OUT["dev"]):
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for name, kind, get in dn.scenes("dev"):
        if name in done:
            continue
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        G, tg = graph(X)
        (traj, tt) = timed(lambda: trajectory(X, G[0], G[1], tuple(r for r in RS if r > 0)))
        for R in RS:
            Xm = traj[R]
            (lists, tl) = timed(lambda: moved_lists(Xm, G[1]) if R > 0 else G)
            for how in MERGES:
                lab, tm = timed(lambda: merge_on(Xm, lists[0], lists[1], k, how))
                rows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], method=f"fast R={R} {how}",
                                 ari=lc.scores(y, lab)[0], sec=tg + tm + tl + (tt * R / max(RS))))
        for meth, (a, t) in opponents(X, y, k, G, tg).items():
            rows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], method=meth, ari=a, sec=t))
        print(name, kind, {r["method"]: round(r["ari"], 3) for r in rows if r["data"] == name}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def dev_rebuilt(out=os.path.join(RESULTS, "fast_lift_dev_rebuilt.csv")):
    """Added after `dev`: R moves on the first graph, then a second graph on the moved points (same builder), then
    the merge. (Reusing the first graph lost the benefit of the moves: its cross-cluster edges stay in the lists.)"""
    rows = []
    for name, kind, get in dn.scenes("dev"):
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        G, tg = graph(X)
        traj, tt = timed(lambda: trajectory(X, G[0], G[1], (1, 2, 3, 5)))
        for R in (1, 2, 3, 5):
            G2, tg2 = graph(traj[R])
            for how in MERGES:
                lab, tm = timed(lambda: merge_on(traj[R], G2[0], np.ascontiguousarray(G2[1]), k, how))
                rows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], method=f"rebuilt R={R} {how}",
                                 ari=lc.scores(y, lab)[0], sec=tg + tt * R / 5 + tg2 + tm))
        print(name, kind, {r["method"]: round(r["ari"], 3) for r in rows if r["data"] == name}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def pipeline(X, k, R=3, how="ToMATo", method=None):
    """P: (labels, seconds, first graph)."""
    from liftclust import knn_graph

    t0 = time.perf_counter()
    meth = method or builder(*X.shape)
    G = knn_graph(X, min(M, len(X) - 1), method=meth)
    Xm = trajectory(X, G[0], G[1], (R,))[R]
    G2 = knn_graph(Xm, min(M, len(X) - 1), method=meth)
    lab = merge_on(Xm, G2[0], np.ascontiguousarray(G2[1]), k, how)
    return lab, time.perf_counter() - t0, G


def _hdbscan_capped(X, mcs, ms):
    from scipy.spatial import cKDTree
    from sklearn.cluster import HDBSCAN

    lab = HDBSCAN(min_cluster_size=mcs, min_samples=ms, copy=True).fit_predict(X)
    noise = lab < 0
    if noise.all():
        return np.zeros(len(X), dtype=int)
    if noise.any():
        _, j = cKDTree(X[~noise]).query(X[noise])
        lab[noise] = lab[~noise][j]
    return lab


def _big_shape(seed, shape, sd, d, n):
    from sklearn import datasets as skd

    rng = np.random.default_rng([333, seed])
    rs = int(rng.integers(2**31 - 1))
    X, y = (skd.make_moons(n, noise=0.08, random_state=rs) if shape == "moons"
            else skd.make_circles(n, noise=0.08, factor=0.5, random_state=rs))
    return np.ascontiguousarray(np.hstack([X, sd * rng.normal(size=(n, d - 2))])), y


def _big_blobs(seed, d, n, k=8):
    from sklearn import datasets as skd

    rng = np.random.default_rng([334, seed])
    sizes = np.geomspace(1, 4, k)[rng.permutation(k)]
    sizes = np.maximum((sizes / sizes.sum() * n).round().astype(int), 1)
    std = rng.uniform(1.5, 3.0) * np.sqrt(d / 2) * np.exp(rng.uniform(-np.log(2), np.log(2), k))
    return skd.make_blobs(n_samples=list(sizes), n_features=d, cluster_std=std,
                          random_state=int(rng.integers(2**31 - 1)))


def confirm_scenes():
    out, s = [], 60000
    for shape in ("moons", "circles"):
        for d in (2, 8, 32, 64):
            for sd in (0.0, 0.1, 0.2):
                out.append((f"shape-{s}", "shapes", lambda s=s, shape=shape, sd=sd, d=d:
                            noise_probe.scene(s, shape, sd, d)[:2]))
                s += 1
    for i, fam in enumerate(("blobs", "varied", "aniso", "classification")):
        for j in range(4):
            seed = 61000 + 4 * i + j
            out.append((f"blob-{seed}", "blobs", lambda seed=seed, fam=fam: skr.scene(seed, family=fam)[:2]))
    for name in dn.SIMLR[2:] + dn.SCZI + ("COIL20",):
        out.append((name, "real", lambda name=name: dn.load_real(name)))
    large = [("shape", "moons", 32, 20_000), ("shape", "circles", 32, 50_000), ("shape", "moons", 64, 100_000),
             ("blobs", None, 16, 20_000), ("blobs", None, 16, 50_000), ("blobs", None, 32, 100_000)]
    for i, (t, shape, d, n) in enumerate(large):
        seed = 62000 + i
        get = ((lambda seed=seed, shape=shape, d=d, n=n: _big_shape(seed, shape, 0.1, d, n)) if t == "shape"
               else (lambda seed=seed, d=d, n=n: _big_blobs(seed, d, n)))
        out.append((f"large-{seed}", "large", get))
    return out


def confirm(out=OUT["confirm"], gout=OUT["graph"]):
    from sklearn.cluster import KMeans, SpectralClustering

    from liftclust import LiftClust, knn_graph

    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    grows = pd.read_csv(gout).to_dict("records") if os.path.exists(gout) else []
    for name, kind, get in confirm_scenes():
        if name in done:
            continue
        t_set = time.time()
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, d = X.shape
        k = len(np.unique(y))
        res = {}
        lab_p, t, G = pipeline(X, k)
        res["P"] = (lc.scores(y, lab_p)[0], t)
        tg0 = time.perf_counter()
        G0 = knn_graph(X, min(M, n - 1), method=builder(n, d))
        tg = time.perf_counter() - tg0
        lab, t = timed(lambda: lc.merge(np.log(G0[0].mean(1) + 1e-300), G0[1], k)[0])
        res["ToMATo"] = (lc.scores(y, lab)[0], tg + t)

        def smooth_tomato():
            Y, s_, Xc = X.copy(), 1, X
            while True:
                ks = min(2 ** s_ - 1, 15)
                _, I = knn_graph(Y, ks, method=builder(n, d))
                Y = (Xc + Xc[I].sum(1)) / (ks + 1)
                if ks == 15:
                    break
                s_ += 1
            Gz = knn_graph(Y, min(M, n - 1), method=builder(n, d))
            return lc.merge(np.log(Gz[0].mean(1) + 1e-300), Gz[1], k)[0]
        lab, t = timed(smooth_tomato)
        res["kNN-smoothing + ToMATo"] = (lc.scores(y, lab)[0], t)
        lab, t = timed(lambda: KMeans(k, n_init=10, random_state=0).fit_predict(X))
        res["k-means"] = (lc.scores(y, lab)[0], t)
        solver = "lobpcg" if n >= NND_FROM else None          # see "Deviation" in the module docstring
        lab, t = timed(lambda: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, eigen_solver=solver,
                                                  assign_labels="cluster_qr", random_state=0).fit_predict(X))
        res["spectral"] = (lc.scores(y, lab)[0], t)
        best = None
        for mcs in (5, max(5, n // (2 * k))):
            if n >= NND_FROM:
                lab, t = timed(lambda mcs=mcs: _hdbscan_capped(X, mcs, min(mcs, 48)))
            else:
                lab, t = timed(lambda mcs=mcs: neck._hdbscan(X, mcs))
            a = lc.scores(y, lab)[0]
            if best is None or a > best[0]:
                best = (a, t)
        res["HDBSCAN"] = best
        lab, t = timed(lambda: LiftClust(n_clusters=k).fit_predict(X))
        res["LiftClust (official)"] = (lc.scores(y, lab)[0], t)
        for meth, (a, t) in res.items():
            rows.append(dict(data=name, kind=kind, n=n, d=d, k=k, method=meth, ari=a, sec=t))
        if kind == "large":
            te0 = time.perf_counter()
            Ge = knn_graph(X, M, method="exact")
            te = time.perf_counter() - te0
            rec = float(np.mean([len(np.intersect1d(G[1][i], Ge[1][i])) for i in range(0, n, max(1, n // 5000))]) / M)
            lab_e, _, _ = pipeline(X, k, method="exact")
            grows.append(dict(data=name, n=n, d=d, recall=rec, ari_exact_vs_nnd=lc.scores(lab_e, lab_p)[0],
                              sec_exact=te, sec_nnd=tg, ari_exact=lc.scores(y, lab_e)[0]))
            pd.DataFrame(grows).to_csv(gout, index=False)
        print(f"{name} {kind} n={n} d={d} {time.time() - t_set:.0f}s",
              {m: (round(a, 3), round(t, 3)) for m, (a, t) in res.items()}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def report():
    df = pd.read_csv(OUT["confirm"])
    a = df.pivot_table(index="data", columns="method", values="ari")
    t = df.pivot_table(index="data", columns="method", values="sec")
    kind = df.groupby("data").kind.first()
    pd.set_option("display.width", 250)
    print(f"sets: {len(a)} ({kind.value_counts().to_dict()})")
    print("mean ARI by part:")
    print(df.pivot_table(index="method", columns="kind", values="ari").assign(all=a.mean()).round(3)
          .sort_values("all", ascending=False).to_string())
    print("median seconds by part:")
    print(df.pivot_table(index="method", columns="kind", values="sec", aggfunc="median").round(3).to_string())
    crit = {"ToMATo": ("above0", 3.0), "spectral": ("ni", 0.5), "HDBSCAN": ("ni", 0.5),
            "kNN-smoothing + ToMATo": ("above0", None)}
    for o, (kind_c, tmax) in crit.items():
        m, lo, hi, w, ti, l_, ok = dn._test(a["P"], a[o])
        acc_ok = ok if kind_c == "above0" else bool(lo > -0.05)
        ratio = float((t["P"] / t[o]).median())
        time_ok = True if tmax is None else ratio <= tmax
        per = " | ".join(f"{q} {(a['P'] - a[o])[kind == q].mean():+.3f}" for q in ("shapes", "blobs", "real", "large"))
        print(f"P vs {o:24s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {w}/{ti}/{l_} ({per}); time ratio {ratio:.2f} "
              f"-> accuracy {'ok' if acc_ok else 'fails'}, time {'ok' if time_ok else 'fails'}")
    if os.path.exists(OUT["graph"]):
        g = pd.read_csv(OUT["graph"])
        print(g.round(3).to_string())
        r = (g.sec_nnd / g.sec_exact).median()
        ok = g.recall.median() >= 0.98 and g.ari_exact_vs_nnd.median() >= 0.95 and r <= 0.5
        print(f"G: recall {g.recall.median():.3f}, ARI exact vs NN-descent {g.ari_exact_vs_nnd.median():.3f}, "
              f"time ratio {r:.2f} -> {'holds' if ok else 'fails'}")


def dev_report():
    df = pd.read_csv(OUT["dev"])
    reb = os.path.join(RESULTS, "fast_lift_dev_rebuilt.csv")
    if os.path.exists(reb):
        df = pd.concat([df, pd.read_csv(reb)])
    pd.set_option("display.width", 250)
    a = df.pivot_table(index="method", columns="kind", values="ari")
    a["all"] = df.groupby("method").ari.mean()
    a["sec (median)"] = df.groupby("method").sec.median()
    print(a.round(3).sort_values("all", ascending=False).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
