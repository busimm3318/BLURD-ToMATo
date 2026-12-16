"""When does LiftClust serve as well as k-means for IVF? (follow-up of section 16; pre-registered)

Section 16: the final LiftClust cost 1.43x (SIFT1M) and 1.55x (GloVe-100) k-means's vectors scanned at recall@10 =
0.90, but 1.016x on NYTimes-256. Which property of the data decides this?

Data properties (`properties`; measured on the first 1,000 queries before any IVF run on the new sets):
    RC   relative contrast at 10 (He, Kumar & Chang 2012): mean distance from the query to 1,000 random base vectors
         / distance to its 10th nearest neighbour; the median over the queries (NYTimes has queries whose 10th
         neighbour is an exact duplicate, at distance 0, so the mean is meaningless there)
    LID  local intrinsic dimensionality (maximum likelihood over the 20 nearest neighbours; Amsaleg et al. 2015),
         the median over the queries (Aumuller & Ceccarello 2019 use it to rank ANN difficulty)

             n        d     RC     LID    R (section 16)
    sift     1000000  128   2.318  23.9   1.432
    glove    1183514  100   1.444  36.0   1.545
    nytimes   289761  256   1.276  17.1   1.016
    glove25  1183514   25   2.337  17.3
    glove50  1183514   50   1.716  25.5
    glove200 1183514  200   1.280  47.3
    fashion    60000  784   2.732  16.5
    mnist      60000  784   1.914  15.7

Hypothesis. The first idea (written before the properties were measured) was that a low relative contrast helps
LiftClust. On the three sets already run it does not order them (GloVe-100 has a lower RC than SIFT but a higher R).
The LID does (17.1 < 23.9 < 36.0 and 1.016 < 1.432 < 1.545), and it fits section 12.1: density basins hold up while
the intrinsic dimension is low. So the hypothesis tested here, chosen after seeing those three sets, is: R grows with
the LID. The five new sets are the test.

IVF protocol: section 16's (k = 1,024, training sample of up to 262,144 (59,000 for the 60,000-vector sets), FAISS
k-means 25 iterations from the shared initial centroids against the final LiftClust estimator, seeds 0 and 1, nprobe
1 .. 1,024, stopping once recall 0.95 is passed beyond nprobe 256, which leaves the costs at 0.90 and 0.95 unchanged;
all-zero rows would be removed, none of the new sets has any). Outcome: R = LiftClust's cost at recall 0.90 / k-means's,
R95 the same at 0.95, means over the seeds.

Criteria (fixed before the IVF runs on the new sets)
    W1 on the 5 new sets, Spearman rho(LID, R) >= 0.7
    W2 within the GloVe family (same corpus and size; only the dimension changes): R(25) < R(50) < R(100) = 1.545
       < R(200)
    W3 the three new sets with an LID at or below NYTimes's level (MNIST 15.7, Fashion 16.5, GloVe-25 17.3) have
       R <= 1.10, the other two R >= 1.30
    reported: rho on all 8 sets (the three seen ones included), rho(RC, R), and whether any set has R and R95 <= 1.01
Limits: the 60,000-vector sets train on 59,000 points (58 per cell) against 262,144 for the others.

    python -m experiments.ivf_when fetch | properties | run [sets...] | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"ivf_when_{t}.csv") for t in ("properties", "runs")}
SETS = ("sift", "glove", "nytimes", "glove25", "glove50", "glove200", "fashion", "mnist")
NEW = ("glove25", "glove50", "glove200", "fashion", "mnist")
SEEN = {"sift", "glove", "nytimes"}


def fetch():
    import shutil
    import urllib.request

    from experiments.common import ANN_SETS, ANN_URL, DATA

    for name in SETS:
        path = os.path.join(DATA, "ann", f"{ANN_SETS[name]}.hdf5")
        if not os.path.exists(path):
            with urllib.request.urlopen(ANN_URL.format(ANN_SETS[name])) as r, open(path + ".part", "wb") as fh:
                shutil.copyfileobj(r, fh)
            os.replace(path + ".part", path)


def properties(out=OUT["properties"], nq=1000, n_rand=1000, k_lid=20):
    import h5py

    from experiments.common import ANN_SETS, DATA, load

    rows = []
    for name in SETS:
        xb, xq, gt10 = load(name)
        with h5py.File(os.path.join(DATA, "ann", f"{ANN_SETS[name]}.hdf5")) as h:
            raw_q = np.asarray(h["test"], dtype=np.float32)
            gt = np.asarray(h["neighbors"][:, :k_lid], dtype=np.int64)
            raw_b_norm = np.linalg.norm(np.asarray(h["train"], dtype=np.float32), axis=1)
        if name not in ("sift", "glove"):                        # the same renumbering as load()
            kb, kq = raw_b_norm > 0, np.linalg.norm(raw_q, axis=1) > 0
            gt = (np.cumsum(kb) - 1)[gt[kq]]
        q, g = xq[:nq], gt[:nq]
        dk = np.sqrt(((xb[g] - q[:, None, :]) ** 2).sum(-1))       # distances to the 20 nearest, in order
        dk = np.sort(dk, axis=1)
        rng = np.random.default_rng(0)
        rand = xb[rng.integers(len(xb), size=n_rand)]
        dmean = np.sqrt(np.maximum((q * q).sum(1)[:, None] + (rand * rand).sum(1)[None] - 2 * q @ rand.T, 0)).mean(1)
        rc = dmean / np.maximum(dk[:, 9], 1e-12)
        d20 = np.maximum(dk[:, -1:], 1e-12)
        lid = -1.0 / np.mean(np.log(np.maximum(dk, 1e-12) / d20), axis=1)
        rows.append(dict(data=name, n=len(xb), d=xb.shape[1], seen=name in SEEN, RC=float(np.median(rc)),
                         LID=float(np.median(lid[np.isfinite(lid)]))))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def run(names=SETS, out=OUT["runs"]):
    """IVF runs; resumable. SIFT, GloVe-100 and NYTimes reuse section 16's rows (same protocol)."""
    import faiss

    from experiments.common import NLIST, NPROBES, evaluate, load, prefix
    from liftclust import LiftClust

    LiftClust(move=0, n_clusters=3).fit(np.random.default_rng(0).normal(size=(3000, 8)))
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(zip(old.dataset, old.seed, old.method)) if old is not None else set()
    rows = old.to_dict("records") if old is not None else []
    for name in names:
        if name in SEEN:
            continue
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
                for row in evaluate(xb, xq, gt, np.ascontiguousarray(C, dtype=np.float32),
                                    nprobes=NPROBES + (512, 1024), stop=0.95):
                    rows.append(dict(dataset=name, seed=seed, method=method, train_seconds=secs, lists=len(C),
                                     **info, **row))
                print(name, seed, f"{method:10s} {secs:6.1f}s, {len(C)} lists {info}", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def outcomes():
    from experiments.bench import OUT as BENCH
    from experiments.common import cost_at

    v = pd.concat([pd.read_csv(BENCH["ivf"]), pd.read_csv(OUT["runs"])] if os.path.exists(OUT["runs"])
                  else [pd.read_csv(BENCH["ivf"])], ignore_index=True)
    res = []
    for name, g in v.groupby("dataset"):
        c = {m: [np.mean([cost_at(h, t) for _, h in gm.groupby("seed")]) for t in (0.90, 0.95)]
             for m, gm in g.groupby("method")}
        if "k-means" in c and "LiftClust" in c:
            first = g.groupby(["method", "seed"]).first().groupby("method")
            imb = first.imbalance.mean()
            res.append(dict(data=name, R=c["LiftClust"][0] / c["k-means"][0], R95=c["LiftClust"][1] / c["k-means"][1],
                            imb_kmeans=imb["k-means"], imb_lift=imb["LiftClust"]))
    return pd.DataFrame(res).set_index("data")


def report():
    from scipy.stats import spearmanr

    pd.set_option("display.width", 200)
    p = pd.read_csv(OUT["properties"]).set_index("data")
    t = p.join(outcomes(), how="left")
    print(t.round(3).to_string())
    new = t.loc[[n for n in NEW if n in t.index]].dropna(subset=["R"])
    alls = t.dropna(subset=["R"])
    if len(new) >= 3:
        r1 = spearmanr(new.LID, new.R)[0]
        print(f"W1 (new sets, n={len(new)}): rho(LID, R) = {r1:.2f} -> {r1 >= 0.7}")
    fam = [n for n in ("glove25", "glove50", "glove", "glove200") if n in alls.index]
    if len(fam) == 4:
        r = alls.loc[fam, "R"].to_numpy()
        print(f"W2 (GloVe 25 < 50 < 100 < 200): {np.round(r, 3).tolist()} -> {bool(np.all(np.diff(r) > 0))}")
    low, high = ["mnist", "fashion", "glove25"], ["glove50", "glove200"]
    if all(n in alls.index for n in low + high):
        ok = all(alls.loc[n, "R"] <= 1.10 for n in low) and all(alls.loc[n, "R"] >= 1.30 for n in high)
        print(f"W3 (low-LID sets R <= 1.10, others >= 1.30): {ok}")
    if len(alls) >= 3:
        print(f"all {len(alls)} sets: rho(LID, R) = {spearmanr(alls.LID, alls.R)[0]:.2f}, rho(RC, R) = "
              f"{spearmanr(alls.RC, alls.R)[0]:.2f}, rho(k-means imbalance, R) = {spearmanr(alls.imb_kmeans, alls.R)[0]:.2f}")
    print("as good as k-means (R and R95 <= 1.01):", [n for n in alls.index if alls.loc[n, "R"] <= 1.01 and
                                                       alls.loc[n, "R95"] <= 1.01])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "run" and len(sys.argv) > 2:
        run(tuple(sys.argv[2:]))
    else:
        {"fetch": fetch, "properties": properties, "run": run, "report": report}[cmd]()
