"""The fast pipeline of section 16.9 without the height filter: graph -> R plain moves -> second graph -> ToMATo.
(development, then pre-registered confirmation; criteria below are written before the confirmation runs)

Question (author): is the height filter needed? Keep only what section 16.9 found to matter: a few moves that average
the noise away, and a new graph before the merge.

Plain move: the lift move of LiftClust 2.0 with the height step set to zero (`_move_round` with eta = 0), so no
height differences arise and "near" is just |x_i - x_j| < r on the fixed 48-NN lists of the input (r = median distance
to the 24th neighbour of the input): every point moves the share alpha of the way to the mean of itself and its
neighbours within r. This is a flat-kernel blurring mean shift on fixed lists, stopped after R rounds.
Pipeline P0 = 48-NN graph -> R plain moves -> 48-NN graph of the moved points -> ToMATo merge to k (graph builders as in
section 16.9: KD-tree up to 3-D, exact below 20,000 points, NN-descent from 20,000).
Development (the 34 sets of section 16.7): R in {1, 2, 3, 5, 8} x alpha in {0.5, 1}; the best mean ARI is chosen.

Development result (`fast_plain_dev.csv`; mean ARI over the 34 sets, blobs / real / shapes, median seconds):
    plain R = 2, alpha = 1      0.801 (0.747 / 0.606 / 0.835; 0.019 s)   <- chosen (best mean)
    plain R = 3, alpha = 0.5    0.791 (0.731 / 0.601 / 0.827; 0.023 s)   the 16.9 setting without the height filter
    P of section 16.9           0.790 (0.731 / 0.599 / 0.825; 0.025 s)   with the height filter
    kNN-smoothing + ToMATo      0.760;  HDBSCAN 0.636;  ToMATo 0.630;  spectral 0.562
    More moving collapses the 2-D shapes (R = 5, alpha = 1: 2-D 0.315; R = 8, alpha = 0.5: 0.288).

Confirmation (pre-registered). P0 = 48-NN graph -> 2 plain moves with alpha = 1 (every point to the mean of itself and
its listed neighbours within r) -> 48-NN graph of the moved points -> ToMATo merge to k.
Data:
    new     shapes (moons and circles, 1,500 points, d in {2, 8, 32, 64} x extra sd {0, 0.1, 0.2}), seeds
            70000-70023; blobs (4 families x 4), seeds 71000-71015. Every method is run on them.
    reused  the 14 real and 6 large sets of section 16.9: only P0 is run; the other methods' results are those of
            `fast_lift_confirm.csv` (same data, same code, one process with nothing else running). P0's setting was
            chosen on the development data only, but these sets have been seen.
Methods on the new sets: P0; P (section 16.9); kNN-smoothing + ToMATo; ToMATo; spectral; HDBSCAN; k-means; the official
LiftClust, with the code of section 16.9.
Criteria (all 60 sets; mean paired ARI difference with a 95 % bootstrap interval, 10,000 resamples, seed 0; wins /
losses beyond 0.02):
    H1 the height filter is not needed: P0 - P has an interval lower end above -0.02
    H2 the plain move beats kNN-smoothing in the same pipeline: P0 - (kNN-smoothing + ToMATo) has an interval above 0
       and wins > losses
    H3 P0 beats ToMATo: interval above 0, wins > losses, and median time ratio P0 / ToMATo <= 3
Reported: the comparison with spectral clustering, HDBSCAN and k-means, and the time on the large sets.
Expected: H1 holds (development +0.011); H2 uncertain (development +0.041, mostly from the real and blob sets); H3
holds.

    python -m experiments.fast_plain dev | dev_report | confirm | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import denoise as dn
from experiments import fast_lift as fl
from experiments import lift_cluster as lc

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {p: os.path.join(RESULTS, f"fast_plain_{p}.csv") for p in ("dev", "confirm")}
RS = (1, 2, 3, 5, 8)
ALPHAS = (0.5, 1.0)


def plain_trajectory(X, D, I, rounds, alpha, eta=0.0):
    """{R: points} after R moves on the fixed lists (eta = 0: no height filter; eta = 0.05: the lift move)."""
    from liftclust import reference_radius
    from liftclust.core import _move_round

    x = np.ascontiguousarray(X, dtype=np.float64).copy()
    I = np.ascontiguousarray(I)
    r = reference_radius(D)
    E, buf = np.zeros(I.shape), np.empty_like(x)
    out = {}
    for t in range(1, max(rounds) + 1):
        _move_round(x, I, E, r * r, eta * r, alpha, buf)
        x, buf = buf, x
        if t in rounds:
            out[t] = x.copy()
    return out


def pipeline(X, k, R, alpha, eta=0.0, method=None):
    """(labels, seconds)."""
    from liftclust import knn_graph

    t0 = time.perf_counter()
    meth = method or fl.builder(*X.shape)
    m = min(fl.M, len(X) - 1)
    G = knn_graph(X, m, method=meth)
    Xm = plain_trajectory(X, G[0], G[1], (R,), alpha, eta)[R]
    G2 = knn_graph(Xm, m, method=meth)
    lab = lc.merge(np.log(G2[0].mean(1) + 1e-300), np.ascontiguousarray(G2[1]), k)[0]
    return lab, time.perf_counter() - t0


def dev(out=OUT["dev"]):
    from liftclust import knn_graph

    rows = []
    for name, kind, get in dn.scenes("dev"):
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        meth = fl.builder(*X.shape)
        m = min(fl.M, len(X) - 1)
        t0 = time.perf_counter()
        G = knn_graph(X, m, method=meth)
        tg = time.perf_counter() - t0
        for alpha in ALPHAS:
            t0 = time.perf_counter()
            traj = plain_trajectory(X, G[0], G[1], RS, alpha)
            tt = time.perf_counter() - t0
            for R in RS:
                t0 = time.perf_counter()
                G2 = knn_graph(traj[R], m, method=meth)
                lab = lc.merge(np.log(G2[0].mean(1) + 1e-300), np.ascontiguousarray(G2[1]), k)[0]
                rows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], method=f"plain R={R} a={alpha}",
                                 ari=lc.scores(y, lab)[0], sec=tg + tt * R / max(RS) + time.perf_counter() - t0))
        print(name, kind, {r["method"]: round(r["ari"], 3) for r in rows if r["data"] == name}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def _scenes():
    from experiments.explore import noise_probe
    from experiments.explore import sk_region as skr

    out, s = [], 70000
    for shape in ("moons", "circles"):
        for d in (2, 8, 32, 64):
            for sd in (0.0, 0.1, 0.2):
                out.append((f"shape-{s}", "shapes", lambda s=s, shape=shape, sd=sd, d=d:
                            noise_probe.scene(s, shape, sd, d)[:2]))
                s += 1
    for i, fam in enumerate(("blobs", "varied", "aniso", "classification")):
        for j in range(4):
            seed = 71000 + 4 * i + j
            out.append((f"blob-{seed}", "blobs", lambda seed=seed, fam=fam: skr.scene(seed, family=fam)[:2]))
    out += [sc for sc in fl.confirm_scenes() if sc[1] in ("real", "large")]
    return out


def _others(X, y, k):
    """The methods of section 16.9 (same code)."""
    from sklearn.cluster import KMeans, SpectralClustering

    from liftclust import LiftClust, knn_graph

    n, d = X.shape
    res = {}
    lab, t, _ = fl.pipeline(X, k)
    res["P"] = (lc.scores(y, lab)[0], t)
    t0 = time.perf_counter()
    G0 = knn_graph(X, min(fl.M, n - 1), method=fl.builder(n, d))
    tg = time.perf_counter() - t0
    lab, t = fl.timed(lambda: lc.merge(np.log(G0[0].mean(1) + 1e-300), G0[1], k)[0])
    res["ToMATo"] = (lc.scores(y, lab)[0], tg + t)

    def smooth_tomato():
        Y, s_ = X.copy(), 1
        while True:
            ks = min(2 ** s_ - 1, 15)
            _, I = knn_graph(Y, ks, method=fl.builder(n, d))
            Y = (X + X[I].sum(1)) / (ks + 1)
            if ks == 15:
                break
            s_ += 1
        Gz = knn_graph(Y, min(fl.M, n - 1), method=fl.builder(n, d))
        return lc.merge(np.log(Gz[0].mean(1) + 1e-300), Gz[1], k)[0]
    lab, t = fl.timed(smooth_tomato)
    res["kNN-smoothing + ToMATo"] = (lc.scores(y, lab)[0], t)
    lab, t = fl.timed(lambda: KMeans(k, n_init=10, random_state=0).fit_predict(X))
    res["k-means"] = (lc.scores(y, lab)[0], t)
    lab, t = fl.timed(lambda: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                 assign_labels="cluster_qr", random_state=0).fit_predict(X))
    res["spectral"] = (lc.scores(y, lab)[0], t)
    best = None
    for mcs in (5, max(5, n // (2 * k))):
        lab, t = fl.timed(lambda mcs=mcs: fl.neck._hdbscan(X, mcs))
        a = lc.scores(y, lab)[0]
        if best is None or a > best[0]:
            best = (a, t)
    res["HDBSCAN"] = best
    lab, t = fl.timed(lambda: LiftClust(n_clusters=k).fit_predict(X))
    res["LiftClust (official)"] = (lc.scores(y, lab)[0], t)
    return res


def confirm(out=OUT["confirm"]):
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for name, kind, get in _scenes():
        if name in done:
            continue
        t_set = time.time()
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        lab, t = pipeline(X, k, 2, 1.0)
        res = {"P0": (lc.scores(y, lab)[0], t)}
        if kind in ("shapes", "blobs"):
            res.update(_others(X, y, k))
        for meth, (a, t) in res.items():
            rows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], k=k, method=meth, ari=a, sec=t))
        print(f"{name} {kind} n={len(X)} d={X.shape[1]} {time.time() - t_set:.0f}s",
              {m: (round(a, 3), round(t, 3)) for m, (a, t) in res.items()}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def report():
    new = pd.read_csv(OUT["confirm"])
    old = pd.read_csv(fl.OUT["confirm"])
    old = old[old.kind.isin(["real", "large"])]
    df = pd.concat([new, old])
    a = df.pivot_table(index="data", columns="method", values="ari")
    t = df.pivot_table(index="data", columns="method", values="sec")
    kind = df.groupby("data").kind.first()
    pd.set_option("display.width", 250)
    print(f"sets: {len(a)} ({kind.value_counts().to_dict()})")
    print(df.pivot_table(index="method", columns="kind", values="ari").assign(all=a.mean()).round(3)
          .sort_values("all", ascending=False).to_string())
    print(df.pivot_table(index="method", columns="kind", values="sec", aggfunc="median").round(3).to_string())
    for o, rule in (("P", "H1"), ("kNN-smoothing + ToMATo", "H2"), ("ToMATo", "H3"), ("spectral", "-"),
                    ("HDBSCAN", "-"), ("k-means", "-")):
        m, lo, hi, w, ti, l_, ok = dn._test(a["P0"], a[o])
        ratio = float((t["P0"] / t[o]).median())
        per = " | ".join(f"{q} {(a['P0'] - a[o])[kind == q].mean():+.3f}" for q in ("shapes", "blobs", "real", "large"))
        verdict = {"H1": lo > -0.02, "H2": ok, "H3": ok and ratio <= 3}.get(rule)
        print(f"{rule:3s} P0 vs {o:24s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {w}/{ti}/{l_} ({per}); time ratio {ratio:.2f}"
              + ("" if verdict is None else f" -> {'holds' if verdict else 'fails'}"))
    lg = kind[kind == "large"].index
    print("large sets: median time ratio P0 /", {o: round(float((t.loc[lg, 'P0'] / t.loc[lg, o]).median()), 3)
                                                 for o in ("spectral", "HDBSCAN", "ToMATo", "P")})


def dev_report():
    df = pd.concat([pd.read_csv(OUT["dev"]), pd.read_csv(os.path.join(RESULTS, "fast_lift_dev_rebuilt.csv")),
                    pd.read_csv(fl.OUT["dev"])])
    keep = df.method.str.startswith("plain") | df.method.isin(["rebuilt R=3 ToMATo", "kNN-smoothing + ToMATo",
                                                               "ToMATo", "spectral", "HDBSCAN"])
    df = df[keep]
    pd.set_option("display.width", 250)
    a = df.pivot_table(index="method", columns="kind", values="ari")
    a["all"] = df.groupby("method").ari.mean()
    a["sec (median)"] = df.groupby("method").sec.median()
    print(a.round(3).sort_values("all", ascending=False).to_string())
    sh = df[df.kind == "shapes"]
    print(sh.pivot_table(index="method", columns="d", values="ari").round(3).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
