"""BLURD ToMATo against kNN-smoothing -> ToMATo, HDBSCAN and plain ToMATo on real data of the kind it suits.

    python -m benchmarks.real_data download            # into data/real/ (each source in its own folder)
    python -m benchmarks.real_data criteria            # step 1: measure the conditions, choose the data
    python -m benchmarks.real_data run                 # step 2: the four methods on every candidate

Candidates (real data with known classes):
    mnist, fashion, kmnist  70,000 handwritten digits / clothing photos / cursive Japanese characters, 28 x 28 pixels,
                            10 classes; pixels / 255, then PCA to 50 dimensions
    coil100                 7,200 photos of 100 objects turned on a table (72 views each); grey, 32 x 32 pixels,
                            PCA to 50 dimensions
    pendigits               10,992 pen trajectories of digits, 16 coordinates, 10 classes; standardised
    letter                  20,000 printed letters, 16 features, 26 classes; standardised
    emnist_digits           280,000 handwritten digits (EMNIST), 10 classes; pixels / 255, PCA to 50 dimensions
    emnist_letters          145,600 handwritten letters (EMNIST), 26 classes; pixels / 255, PCA to 50 dimensions
(the two EMNIST parts were added after the first six had been measured, to have more than one candidate with all
five conditions; they are judged by the same, unchanged thresholds)

Step 1 decides which candidates have all five conditions asked for, measured on the labels and the representation
only (no compared method runs before the choice is committed):
    C1 known k             class labels exist (true for all)
    C2 large               n >= 10,000
    C3 enough points       smallest class >= 4 x 48 = 192 points (48 = the neighbour count)
    C4 similar spreads     largest / smallest class RMS radius <= 2 (the contrast sweeps found kNN-smoothing ahead
                           from a spread ratio of 3)
    C5 non-convex          local structure follows the classes but a convex partition does not: share of the 10
                           nearest neighbours in the same class >= 0.85, and k-means (true k) ARI <= 0.6
    C6 noise coordinates   >= 30 % of the variance lies in principal directions that carry almost no class
                           information (between-class share of the variance, eta squared, < 0.05)

Step 1 result (results/real_criteria.csv): only kmnist has all five conditions. mnist and emnist_digits miss only
C6 (noise share 0.25 and 0.24); the others miss more. PCA to 50 dimensions keeps few noise-like directions, so C6 is
the condition real data meet least.

Step 2 (written down before it runs). Groups:
    primary       all five conditions: kmnist
    secondary A   all but C6: mnist, emnist_digits
    secondary B   the rest: fashion, coil100, pendigits, letter, emnist_letters (descriptive: conditions broken)
Each candidate with at least 28,000 points is split into 5 disjoint random subsets of 14,000 points (seed 0), and
every candidate is also run whole. Methods, with the true k (HDBSCAN finds its own): BLURD ToMATo; kNN-smoothing ->
ToMATo; plain ToMATo; HDBSCAN, the better by ARI of min_cluster_size 5 and n / 2k with min_samples at most 48
(noise to the nearest cluster), each setting stopped after 600 s. One run after another, nothing else running.
Predictions:
    P1 primary: BLURD ToMATo has a higher ARI than each of the other three on all 5 kmnist subsets and on the whole
       set
    P2 secondary A: the same holds on mnist and emnist_digits (less certain: fewer noise-like directions)
    P3 secondary B, descriptive: where the class spreads differ most (coil100 29x, pendigits 2.5x) kNN-smoothing
       does at least as well as BLURD ToMATo

Step 2 result (results/real_runs.csv, written after the run):
    P1 failed. Every method scored below 0.19 on kmnist. BLURD ToMATo beat kNN-smoothing on all 5 subsets, but plain
       ToMATo beat it on subsets 3 and 5 (by 0.001 and 0.034) and on the whole set (0.094 against 0.014).
       Examined afterwards: on the whole set one cluster held 91 % of the points and the other nine were small dense
       groups mostly of one class, so the classes do not sit on separate density peaks; C5 does not test for that.
    P2 held. BLURD ToMATo had the highest ARI in all 12 runs on mnist and emnist_digits (whole sets 0.67 and 0.90;
       HDBSCAN did not finish the whole emnist_digits set within 600 s).
    P3 held on coil100 (kNN-smoothing 0.328, BLURD ToMATo 0.327) but not on pendigits (0.52 against 0.71). HDBSCAN
       was best on coil100, pendigits and letter.
"""
from __future__ import annotations

import csv
import gzip
import io
import os
import sys
import time
import warnings
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "real")
RESULTS = os.path.join(ROOT, "benchmarks", "results")
CANDIDATES = ("mnist", "fashion", "kmnist", "coil100", "pendigits", "letter", "emnist_digits", "emnist_letters")
KERAS = "https://storage.googleapis.com/tensorflow/tf-keras-datasets"
SOURCES = {
    "mnist": [f"{KERAS}/mnist.npz"],
    "fashion": [f"{KERAS}/{f}" for f in ("train-labels-idx1-ubyte.gz", "train-images-idx3-ubyte.gz",
                                         "t10k-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz")],
    "kmnist": [f"http://codh.rois.ac.jp/kmnist/dataset/kmnist/kmnist-{p}-{q}.npz"
               for p in ("train", "test") for q in ("imgs", "labels")],
    "coil100": ["https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip"],
    "pendigits": ["https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"],
    "letter": ["https://archive.ics.uci.edu/static/public/59/letter+recognition.zip"],
    "emnist": ["https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"],   # unpack the digits and letters parts
}


def download():
    import urllib.request

    for name, urls in SOURCES.items():
        folder = os.path.join(DATA, name)
        os.makedirs(folder, exist_ok=True)
        for url in urls:
            out = os.path.join(folder, {"pendigits": "pendigits.zip", "letter": "letter.zip"}.get(name, url.split("/")[-1]))
            if not os.path.exists(out):
                urllib.request.urlretrieve(url, out)


# --------------------------------------------------------------------------------------------- loading

def _idx(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def _pca50(X):
    from sklearn.decomposition import PCA

    return PCA(50, random_state=0).fit_transform(X.astype(np.float64))


def _standardise(X):
    X = X.astype(np.float64)
    return (X - X.mean(0)) / X.std(0)


def load(name):
    """(X, y) in the representation the methods get."""
    folder = os.path.join(DATA, name)
    if name == "mnist":
        with np.load(os.path.join(folder, "mnist.npz"), allow_pickle=False) as z:
            X = np.concatenate([z["x_train"], z["x_test"]]).reshape(-1, 784)
            y = np.concatenate([z["y_train"], z["y_test"]])
        return _pca50(X / 255.0), y.astype(int)
    if name == "fashion":
        X = np.concatenate([_idx(os.path.join(folder, f"{p}-images-idx3-ubyte.gz")) for p in ("train", "t10k")])
        y = np.concatenate([_idx(os.path.join(folder, f"{p}-labels-idx1-ubyte.gz")) for p in ("train", "t10k")])
        return _pca50(X.reshape(-1, 784) / 255.0), y.astype(int)
    if name == "kmnist":
        def part(p, q):
            with np.load(os.path.join(folder, f"kmnist-{p}-{q}.npz"), allow_pickle=False) as z:
                return z["arr_0"]
        X = np.concatenate([part("train", "imgs"), part("test", "imgs")]).reshape(-1, 784)
        y = np.concatenate([part("train", "labels"), part("test", "labels")])
        return _pca50(X / 255.0), y.astype(int)
    if name == "coil100":
        from PIL import Image

        X, y = [], []
        with zipfile.ZipFile(os.path.join(folder, "coil-100.zip")) as z:
            for info in sorted(z.infolist(), key=lambda i: i.filename):
                base = os.path.basename(info.filename)
                if not (base.startswith("obj") and base.endswith(".png")):
                    continue
                img = Image.open(io.BytesIO(z.read(info))).convert("L").resize((32, 32), Image.BILINEAR)
                X.append(np.asarray(img, dtype=np.float64).ravel() / 255.0)
                y.append(int(base[3:base.index("__")]) - 1)
        return _pca50(np.array(X)), np.array(y)
    if name == "pendigits":
        rows = []
        with zipfile.ZipFile(os.path.join(folder, "pendigits.zip")) as z:
            for member in ("pendigits.tra", "pendigits.tes"):
                rows.append(np.loadtxt(io.StringIO(z.read(member).decode()), delimiter=","))
        A = np.vstack(rows)
        return _standardise(A[:, :16]), A[:, 16].astype(int)
    if name == "letter":
        with zipfile.ZipFile(os.path.join(folder, "letter.zip")) as z:
            text = z.read("letter-recognition.data").decode()
        lines = [ln.split(",") for ln in text.strip().splitlines()]
        y = np.array([ord(r[0]) - ord("A") for r in lines])
        return _standardise(np.array([[float(v) for v in r[1:]] for r in lines])), y
    if name.startswith("emnist_"):
        part = name.split("_")[1]
        folder = os.path.join(DATA, "emnist")
        X = np.concatenate([_idx(os.path.join(folder, f"emnist-{part}-{p}-images-idx3-ubyte.gz")) for p in ("train", "test")])
        y = np.concatenate([_idx(os.path.join(folder, f"emnist-{part}-{p}-labels-idx1-ubyte.gz")) for p in ("train", "test")])
        return _pca50(X.reshape(len(X), -1) / 255.0), y.astype(int) - y.min()
    raise ValueError(name)


# --------------------------------------------------------------------------------------------- step 1

def conditions(X, y):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    from blurd_tomato import knn_graph

    classes, counts = np.unique(y, return_counts=True)
    radius = np.array([np.sqrt(((X[y == c] - X[y == c].mean(0)) ** 2).sum(1).mean()) for c in classes])
    _, I = knn_graph(X, 10, method="exact" if len(X) < 200_000 else "nndescent")
    purity = float((y[I] == y[:, None]).mean())
    kmeans = adjusted_rand_score(y, KMeans(len(classes), n_init=10, random_state=0).fit_predict(X))
    Z = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    P = Z @ Vt.T                                                     # coordinates on the principal directions
    var = P.var(0)
    between = np.array([sum((y == c).mean() * P[y == c, j].mean() ** 2 for c in classes) for j in range(P.shape[1])])
    eta2 = between / var
    noise_share = float(var[eta2 < 0.05].sum() / var.sum())
    return {"n": len(X), "d": X.shape[1], "k": len(classes), "smallest": int(counts.min()),
            "spread_ratio": round(float(radius.max() / radius.min()), 3), "knn_purity": round(purity, 3),
            "kmeans_ari": round(float(kmeans), 3), "noise_share": round(noise_share, 3)}


def passes(r):
    return {"C2": r["n"] >= 10_000, "C3": r["smallest"] >= 192, "C4": r["spread_ratio"] <= 2.0,
            "C5": r["knn_purity"] >= 0.85 and r["kmeans_ari"] <= 0.6, "C6": r["noise_share"] >= 0.30}


def criteria(names=CANDIDATES):
    out = os.path.join(RESULTS, "real_criteria.csv")
    warnings.simplefilter("ignore")
    rows = []
    if os.path.exists(out):
        with open(out) as fh:
            rows = [r for r in csv.DictReader(fh) if r["data"] not in names]
    for name in names:
        X, y = load(name)
        r = {"data": name, **conditions(X, y)}
        p = passes(r)
        r.update({c: int(v) for c, v in p.items()}, all=int(all(p.values())))
        rows.append(r)
        print(r, flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------------------------- step 2

GROUPS = {"kmnist": "primary", "mnist": "secondary A", "emnist_digits": "secondary A"}
CAP = 600.0
SUBSET = 14_000


def _hdbscan_child(X, mcs, conn):
    from scipy.spatial import cKDTree
    from sklearn.cluster import HDBSCAN

    t0 = time.perf_counter()
    lab = HDBSCAN(min_cluster_size=mcs, min_samples=min(mcs, 48), copy=True).fit_predict(X)
    noise = lab < 0
    if noise.all():
        lab = np.zeros(len(X), dtype=int)
    elif noise.any():
        lab[noise] = lab[~noise][cKDTree(X[~noise]).query(X[noise])[1]]
    conn.send((lab, time.perf_counter() - t0))


def _hdbscan_capped(X, mcs):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_hdbscan_child, args=(X, mcs, child))
    proc.start()
    deadline = time.perf_counter() + CAP + 60
    while time.perf_counter() < deadline and not parent.poll(1.0):
        if not proc.is_alive():
            break
    if parent.poll():
        lab, sec = parent.recv()
        proc.join()
        return (lab, sec) if sec <= CAP else (None, None)
    proc.kill()
    proc.join()
    return None, None


def run():
    from sklearn.metrics import adjusted_rand_score

    from benchmarks.time_budget import knn_smoothing_tomato
    from blurd_tomato import BlurdToMATo

    warnings.simplefilter("ignore")
    out = os.path.join(RESULTS, "real_runs.csv")
    BlurdToMATo(n_clusters=2).fit(np.random.default_rng(0).standard_normal((300, 5)))
    knn_smoothing_tomato(np.random.default_rng(0).standard_normal((300, 5)), 2)
    methods = {
        "BLURD ToMATo": lambda X, k: BlurdToMATo(n_clusters=k).fit_predict(X),
        "kNN-smoothing + ToMATo": knn_smoothing_tomato,
        "ToMATo": lambda X, k: BlurdToMATo(n_clusters=k, rounds=0).fit_predict(X),
    }
    rows = []
    order = ["kmnist", "mnist", "emnist_digits", "fashion", "coil100", "pendigits", "letter", "emnist_letters"]
    for name in order:
        X_all, y_all = load(name)
        k = len(np.unique(y_all))
        parts = []
        if len(X_all) >= 2 * SUBSET:
            perm = np.random.default_rng(0).permutation(len(X_all))
            parts = [(f"subset {i + 1}", perm[i * SUBSET:(i + 1) * SUBSET]) for i in range(5)]
        parts.append(("whole", np.arange(len(X_all))))
        for part, idx in parts:
            X, y = np.ascontiguousarray(X_all[idx]), y_all[idx]
            res = {}
            for m, f in methods.items():
                t0 = time.perf_counter()
                lab = f(X, k)
                res[m] = (lab, time.perf_counter() - t0)
            best = None
            for mcs in (5, max(5, len(X) // (2 * k))):
                lab, sec = _hdbscan_capped(X, mcs)
                if lab is not None:
                    a = adjusted_rand_score(y, lab)
                    if best is None or a > best[0]:
                        best = (a, lab, sec)
            res["HDBSCAN"] = (best[1], best[2]) if best else (None, None)
            for m, (lab, sec) in res.items():
                rows.append({"data": name, "group": GROUPS.get(name, "secondary B"), "part": part, "n": len(X),
                             "k": k, "method": m, "finished": int(lab is not None),
                             "k_found": len(np.unique(lab)) if lab is not None else "",
                             "ari": round(adjusted_rand_score(y, lab), 6) if lab is not None else "",
                             "sec": round(sec, 3) if lab is not None else ""})
            print(name, part, {r["method"]: (r["ari"], r["sec"]) for r in rows[-4:]}, flush=True)
            with open(out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1] == "criteria":
        criteria(tuple(sys.argv[2:]) or CANDIDATES)
    else:
        {"download": download, "run": run}[sys.argv[1]]()
