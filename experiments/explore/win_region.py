"""Exploration (no criterion): where does the final LiftClust beat every other method?

Two pools, both development data for the later pre-registered test (`experiments/win_region.py`):
    seen        the 30 low-dimensional sets this project already ran LiftClust on: the 8 shape sets of section 16,
                the 14 real sets of section 16.3, the 2-D g2mg / h2mg sets of section 15.5 and scikit-learn's
                moons, circles, aniso and varied (section 3)
    synth       random scenes from `scene(seed)`, seeds 0 ...: k = 2-8 clusters in 2-D or 3-D, each a Gaussian,
                a uniform ball, a uniform ellipsoid, a uniform box or a uniform arc (tube), 150-1,000 points,
                densities up to 8x apart, each placed next to an earlier one with a random contact (overlap to gap)
Each data set gets descriptors computed from the data and its true labels only (`describe`) and the ARI of every
method (`methods`); the margin of LiftClust over the best other method is then related to the descriptors.

    python experiments/explore/win_region.py seen | synth [N] | synth_hd [N] | analyse
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments import bench  # noqa: E402
from experiments import lift_cluster as lc  # noqa: E402
from experiments import neck  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT = {p: os.path.join(RESULTS, f"explore_win_region_{p}.csv") for p in ("seen", "synth")}
SEEN = tuple(f"sipu:{n}" for n in bench.SHAPE) + \
    tuple(f"cdv1:{n}" for n in ("fcps/target", "fcps/twodiamonds", "fcps/wingnut", "graves/parabolic",
                                "graves/ring_outliers", "wut/labirynth", "wut/mk1", "wut/mk2", "wut/mk4",
                                "wut/smile", "wut/twosplashes", "wut/x1", "wut/z2", "wut/z3")) + \
    tuple(f"cdv1:{f}/{f}_2_{s}" for f in ("g2mg", "h2mg") for s in (10, 30, 50, 70)) + \
    tuple(f"sk:{n}" for n in ("moons", "circles", "aniso", "varied"))
OTHERS = ("ToMATo", "k-means", "GMM", "Ward", "average", "single", "spectral", "HDBSCAN (5)", "HDBSCAN (n/2k)")


# --------------------------------------------------------------------------------------------- data

def load_seen(name):
    src, n = name.split(":", 1)
    if src == "sipu":
        X, y = bench.load(n)
    elif src == "cdv1":
        X, y = neck.load_real(n)
    else:
        X, y = lc.dataset(n)
    return np.ascontiguousarray(X, dtype=np.float64), np.asarray(y)


def _rotation(rng, d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q * np.sign(np.diag(r))


def _shape(rng, kind, n, d, rad):
    """n points of one cluster centred at 0 with typical radius rad; returns (points, bounding radius)."""
    if kind == "gauss":
        return rng.normal(scale=rad / 2, size=(n, d)), rad
    if kind == "ball":
        u = rng.normal(size=(n, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        return rad * u * rng.uniform(size=(n, 1)) ** (1 / d), rad
    if kind in ("ellipse", "box"):
        a = rng.uniform(1.0, 3.0)
        ax = np.r_[a, np.full(d - 1, a ** (-1 / (d - 1)))] * rad
        if kind == "ellipse":
            u = rng.normal(size=(n, d))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            P = u * rng.uniform(size=(n, 1)) ** (1 / d) * ax
        else:
            P = rng.uniform(-1, 1, size=(n, d)) * ax * 0.85
        return P @ _rotation(rng, d), float(ax.max())
    if kind == "arc":                                   # a tube of radius t along an arc of angle phi, radius R
        phi = rng.uniform(np.pi / 2, 1.5 * np.pi)
        t = rad / 3
        R = rad ** d / (phi * t ** (d - 1)) / (2 if d == 2 else np.pi / 2)
        th = rng.uniform(-phi / 2, phi / 2, n)
        base = np.zeros((n, d))
        base[:, 0], base[:, 1] = R * np.cos(th) - R, R * np.sin(th)
        off = rng.normal(size=(n, d))
        off /= np.linalg.norm(off, axis=1, keepdims=True)
        P = base + t * off * rng.uniform(size=(n, 1)) ** (1 / d)
        P -= P.mean(0)
        return P @ _rotation(rng, d), float(np.linalg.norm(P, axis=1).max())
    raise ValueError(kind)


def scene(seed, dims=(2, 2, 3)):
    """A random scene of touching clusters. Returns (X, y, parameters)."""
    rng = np.random.default_rng([77, seed])
    d = int(rng.choice(dims))
    k = int(rng.integers(2, 9))
    kinds = rng.choice(["gauss", "ball", "ellipse", "box", "arc"], k)
    sizes = np.exp(rng.uniform(np.log(150), np.log(1000), k)).round().astype(int)
    R = float(rng.choice([1.0, 2.0, 4.0, 8.0]))
    dens = np.exp(rng.uniform(-np.log(R) / 2, np.log(R) / 2, k))
    rad = (sizes / dens / 100.0) ** (1 / d)              # volume proportional to size / density
    g_lo, g_hi = sorted(rng.uniform(-0.35, 0.4, 2))
    pts, ext, cen = [], [], []
    for i in range(k):
        P, e = _shape(rng, kinds[i], sizes[i], d, rad[i])
        if i == 0:
            c = np.zeros(d)
        else:
            for _ in range(500):
                j = int(rng.integers(i))
                u = rng.normal(size=d)
                u /= np.linalg.norm(u)
                g = rng.uniform(g_lo, g_hi)
                c = cen[j] + u * (ext[j] + e) * (1 + g)
                if all(np.linalg.norm(c - cen[q]) >= (ext[q] + e) * (1 + g_lo) - 1e-9 for q in range(i) if q != j):
                    break
        pts.append(P + c)
        ext.append(e)
        cen.append(c)
    X = np.vstack(pts)
    y = np.repeat(np.arange(k), sizes)
    par = dict(d=d, k=k, kinds="+".join(sorted(kinds)), R=R, g_lo=round(g_lo, 3), g_hi=round(g_hi, 3))
    return X, y, par


# --------------------------------------------------------------------------------------------- descriptors

def describe(X, y, m=10):
    """Descriptors from the data and the true labels only (label 0 of Gagolewski's sets is noise and is kept as a
    class here; the seen pool has none)."""
    n, d = X.shape
    labs, cnt = np.unique(y, return_counts=True)
    D, I = lc.knn_graph(X, m, method="kdtree" if d <= 3 else "exact")
    dens = 1.0 / (D.mean(1) + 1e-300)
    cross = y[I] != y[:, None]
    on = cross.any(1) | np.isin(np.arange(n), I[cross])
    med = np.array([np.median(dens[y == a]) for a in labs])
    spread = [np.log(np.quantile(dens[y == a], 0.9) / np.quantile(dens[y == a], 0.1)) for a in labs]
    elong = []
    for a in labs:
        ev = np.linalg.eigvalsh(np.cov(X[y == a].T)) if (y == a).sum() > d else np.ones(d)
        elong.append(float(np.sqrt(max(ev[-1], 1e-300) / max(ev[0], 1e-300))))
    return dict(n=n, d=d, k=len(labs), cross=float(cross.mean()),
                valley=float(np.median(dens[on]) / np.median(dens)) if on.any() else np.nan,
                imbalance=float(cnt.max() / cnt.min()), dens_ratio=float(med.max() / med.min()),
                spread=float(np.median(spread)), elong=float(np.median(elong)))


# --------------------------------------------------------------------------------------------- methods

def methods(X, k):
    from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
    from sklearn.mixture import GaussianMixture

    from liftclust import LiftClust

    out = {}
    est = LiftClust(move=0, n_clusters=k).fit(X)
    out["LiftClust"] = est.labels_
    D, I = est.neighbors_
    out["ToMATo"] = lc.merge(np.log(D.mean(1) + 1e-300), I, k)[0]
    out["k-means"] = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    out["GMM"] = GaussianMixture(k, covariance_type="full", random_state=0).fit(X).predict(X)
    for link in ("ward", "average", "single"):
        out["Ward" if link == "ward" else link] = AgglomerativeClustering(k, linkage=link).fit_predict(X)
    out["spectral"] = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, assign_labels="cluster_qr",
                                         random_state=0).fit_predict(X)
    out["HDBSCAN (5)"] = neck._hdbscan(X, 5)
    out["HDBSCAN (n/2k)"] = neck._hdbscan(X, max(5, len(X) // (2 * k)))
    return out


def _run(items, out):
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for name, get in items:
        if name in done:
            continue
        t0 = time.time()
        X, y, par = get()
        k = len(np.unique(y))
        desc = describe(X, y)
        res = {c: lc.scores(y, lab)[0] for c, lab in methods(X, k).items()}
        rows.append(dict(data=name, **{**par, **desc}, **res))
        best = max(OTHERS, key=lambda c: res[c])
        print(f"{name} {time.time() - t0:.0f}s n={desc['n']} k={k} LiftClust {res['LiftClust']:.3f} "
              f"best other {best} {res[best]:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def seen():
    _run([(n, lambda n=n: (*load_seen(n), {})) for n in SEEN], OUT["seen"])


def synth(N=240):
    _run([(f"scene-{s}", lambda s=s: scene(s)) for s in range(N)], OUT["synth"])


def synth_hd(N=160):
    """Added after seeing `synth`: the same generator in 4-8 dimensions (seeds 1000 ...)."""
    _run([(f"scene-{s}", lambda s=s: scene(s, dims=(4, 5, 6, 8))) for s in range(1000, 1000 + N)], OUT["synth"])


def analyse():
    from sklearn.tree import DecisionTreeRegressor, export_text

    pd.set_option("display.width", 250)
    feats = ["d", "k", "cross", "valley", "imbalance", "dens_ratio", "spread", "elong"]
    for p in ("seen", "synth"):
        if not os.path.exists(OUT[p]):
            continue
        df = pd.read_csv(OUT[p])
        df["best_other"] = df[list(OTHERS)].max(axis=1)
        df["best_name"] = df[list(OTHERS)].idxmax(axis=1)
        df["margin"] = df.LiftClust - df.best_other
        print(f"== {p}: {len(df)} sets; LiftClust beats every other method by > 0.02 on {(df.margin > 0.02).sum()}, "
              f"within 0.02 on {(df.margin.abs() <= 0.02).sum()}, behind on {(df.margin < -0.02).sum()}")
        print(df.sort_values("margin", ascending=False)[["data"] + feats + ["LiftClust", "best_other", "best_name",
                                                                             "margin"]].round(3).head(25).to_string())
        if p == "synth":
            Z = df[feats].fillna(0.0)
            t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=12, random_state=0).fit(Z, df.margin)
            print(export_text(t, feature_names=feats, decimals=3))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("synth", "synth_hd") and len(sys.argv) > 2:
        globals()[cmd](int(sys.argv[2]))
    else:
        globals()[cmd]()
