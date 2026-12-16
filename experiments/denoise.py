"""Remove the noise first, then cluster: LiftClust's move against published denoisers, and a stopping rule.
(development, then pre-registered confirmation; the design and the confirmation criterion are below)

Question (author): section 16.6 found that the official LiftClust keeps two moons / two circles in 32-64 dimensions
because its move stage averages away the noise of the extra coordinates (after it, HDBSCAN and ToMATo succeed too).
Compare that move with published denoisers, each followed by the same clustering methods, and stop the iterative ones
when the noise stops decreasing instead of after T(d) rounds.

Denoisers (`DENOISERS`; all on the input points X, n x d):
    none            X itself
    lift move       the official move of LiftClust 2.0 (`liftclust.core._move_round`: one new height axis per round,
                    pull half way to the neighbours nearer than r in the lifted space; 48-NN lists of X kept fixed)
    BMS             Gaussian blurring mean shift (Cheng 1995; Carreira-Perpinan 2006) on the current 48-NN graph:
                    every point moves to the Gaussian-weighted mean of itself and its neighbours, bandwidth = the
                    current median distance to the 24th neighbour
    MBMS            manifold blurring mean shift (Wang & Carreira-Perpinan, CVPR 2010): the BMS step with its
                    component in the local tangent space removed (local PCA of the 48 current neighbours, top L
                    directions); L = the Levina-Bickel / MacKay-Ghahramani intrinsic-dimension estimate of X (20-NN)
    kNN-smoothing   Wagner, Yan & Yanai (2017), continuous form: steps with 1, 3, 7, 15 neighbours found on the
                    partially smoothed points, each point replaced by the mean of itself and those neighbours in X
                    (the original sums counts; the mean is the same after normalisation)
Rounds for the three iterative ones (lift move, BMS, MBMS):
    T(d)            steps_for(d) rounds, as LiftClust 2.0 does
    auto            stop when the noise no longer decreases: noise = rho = median distance from a point to the mean
                    of its 24 nearest neighbours / median distance to the 24th neighbour (scale-free; isotropic
                    noise in extra coordinates raises it, a clean curve or surface keeps it small); after each round
                    rho_t is compared with rho_{t-1}, and at the first round with rho_t > (1 - eps) rho_{t-1} the
                    points of the round before are kept (at most 80 rounds). eps = 0 is the literal rule (stop at
                    the first round that does not lower rho); eps in {0, 0.02, 0.05, 0.1} is chosen on the development
                    data.
Clustering after denoising (true k): LiftClust version 1 (move=0); HDBSCAN, the better of min_cluster_size 5 and
n / 2k (noise to the nearest cluster; an oracle choice as in section 16.4); spectral clustering (10-NN, cluster_qr).
The official LiftClust is "lift move, T(d)" + LiftClust version 1.

Data (`scenes(part)`):
    shapes      two moons or two circles (scikit-learn, 1,500 points, shape noise 0.08) in d dimensions, the d - 2
                extra coordinates Gaussian with sd in {0, 0.1, 0.2} (`explore.noise_probe.scene`)
    blobs       make_blobs (equal / varied spread), anisotropic blobs, make_classification (`explore.sk_region.scene`)
    real        single-cell RNA-seq with published cell types and COIL-20 (images of 20 objects turned through 360
                degrees, 32 x 32 pixels): log-normalised (counts: per-cell total 10^4 then log1p; the SIMLR sets are
                already logged), 2,000 most variable genes, standardised, 50 principal components; COIL-20 centred,
                50 principal components
Development (`dev`): shapes at d in {2, 8, 32, 64} x sd {0, 0.1, 0.2} x {moons, circles}, seeds 40000-40023;
blobs, 2 per family, seeds 41000-41007; real: the SIMLR sets mECS and Kolodziejczyk.

Development result (`denoise_dev.csv`, 34 sets; mean ARI, LiftClust version 1 after the denoiser):
    shapes (24)   none 0.638; lift move T(d) 0.462, auto eps 0 0.752; BMS T(d) 0.661, auto 0 0.891; MBMS T(d) 0.658,
                  auto 0 0.698; kNN-smoothing 0.857. Auto (eps 0) fixes the lift move's collapse in 2-D (0.134 -> 0.993)
                  and helps in 8-D (0.390 -> 0.825) but runs too long in 32-64-D (median 18 rounds; 64-D 0.661 -> 0.544)
    blobs (8)     none 0.600; lift move T(d) 0.697, auto 0 0.673; BMS auto 0 0.581; MBMS auto 0 0.710; kNN 0.715
    real (2)      none 0.265; lift move T(d) 0.572, auto 0 0.546; BMS auto 0 0.535; MBMS auto 0 0.485; kNN 0.398
    eps: 0 was best or near best for all three iterative denoisers (shapes: lift 0.752 vs 0.674 at 0.02; BMS 0.891 vs
    0.850; MBMS 0.698 vs 0.685); eps = 0 (the literal rule) is fixed for the confirmation. HDBSCAN often did worse
    after denoising than without (shapes: none 0.688, BMS auto 0.473).

Confirmation (pre-registered; never-used data; `confirm`):
    shapes   moons and circles at d in {2, 4, 8, 16, 32, 64, 128} x extra sd {0, 0.05, 0.1, 0.2}, seeds 50000-50055
             (56 scenes)
    blobs    blobs, varied, aniso, classification, 6 each, seeds 51000-51023 (24 scenes)
    real     SIMLR Pollen and Usoskin, the 11 scziDesk sets, COIL-20 (14 sets)
    Variants: none; kNN-smoothing; lift move, BMS and MBMS each with T(d) rounds and with auto (eps 0). Clustering
    after each: LiftClust version 1, HDBSCAN, spectral. Wall time of every denoiser is recorded in this single
    process (no other job running).
Criteria (all with LiftClust version 1 as the clustering step; HDBSCAN and spectral reported):
    Q1 (stopping rule), for each of lift move, BMS, MBMS: auto beats T(d) if over all 94 sets the mean paired ARI
       difference has a 95 % bootstrap confidence interval (10,000 resamples, seed 0) above 0 and wins > losses
       (beyond 0.02).
    Q2 (LiftClust's move against published denoisers): lift move (auto) beats D, for each D in {BMS (auto),
       MBMS (auto), kNN-smoothing, none}, by the same test.
Expected:
    Q1: auto beats T(d) for the lift move (the 2-16-D collapse goes away; losses at 32-128-D) and for BMS; MBMS
        uncertain.
    Q2: lift move does not beat BMS (auto) or kNN-smoothing; against MBMS uncertain; it beats none.

    python -m experiments.denoise fetch | dev | dev_report | confirm | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments import neck
from experiments.explore import noise_probe
from experiments.explore import sk_region as skr

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {p: os.path.join(RESULTS, f"denoise_{p}.csv") for p in ("dev", "confirm")}
DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "denoise")
SIMLR = ("Test_1_mECS", "Test_2_Kolod", "Test_3_Pollen", "Test_4_Usoskin")
SCZI = ("Adam", "Muraro", "Quake_10x_Bladder", "Quake_10x_Limb_Muscle", "Quake_10x_Spleen",
        "Quake_Smart-seq2_Diaphragm", "Quake_Smart-seq2_Limb_Muscle", "Quake_Smart-seq2_Lung",
        "Quake_Smart-seq2_Trachea", "Romanov", "Young")
URLS = {**{f"{n}.mat": f"https://raw.githubusercontent.com/BatzoglouLabSU/SIMLR/SIMLR/MATLAB/data/{n}.mat"
           for n in SIMLR},
        "COIL20.mat": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/COIL20.mat",
        **{f"sczi/{n}.h5": f"https://raw.githubusercontent.com/xuebaliang/scziDesk/master/dataset/{n}/data.h5"
           for n in SCZI}}
EPS_GRID = (0.0, 0.02, 0.05, 0.1)
TMAX = 80
M, K_RHO = 48, 24
CLUSTERERS = ("LiftClust v1", "HDBSCAN", "spectral")


# --------------------------------------------------------------------------------------------- data

def fetch():
    import shutil
    import urllib.request

    for rel, url in URLS.items():
        path = os.path.join(DATA, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with urllib.request.urlopen(url) as r, open(path, "wb") as fh:
                shutil.copyfileobj(r, fh)


def _pca50(Z):
    from sklearn.decomposition import PCA

    return np.ascontiguousarray(PCA(min(50, Z.shape[1], Z.shape[0] - 1), random_state=0).fit_transform(Z))


def _scrna(M_, logged):
    """cells x genes (dense) -> 50 principal components of the 2,000 most variable standardised log genes."""
    M_ = np.asarray(M_, dtype=np.float64)
    if not logged:
        M_ = np.log1p(M_ / np.maximum(M_.sum(1, keepdims=True), 1e-12) * 1e4)
    top = np.argsort(M_.var(0))[-2000:]
    M_ = M_[:, top]
    M_ = np.clip((M_ - M_.mean(0)) / np.maximum(M_.std(0), 1e-12), -10, 10)
    return _pca50(M_)


def load_real(name):
    import scipy.io as sio

    if name in SIMLR:
        m = sio.loadmat(os.path.join(DATA, f"{name}.mat"))
        return _scrna(m["in_X"], logged=True), m["true_labs"].ravel().astype(int)
    if name == "COIL20":
        m = sio.loadmat(os.path.join(DATA, "COIL20.mat"))
        X = m["X"].astype(np.float64)
        return _pca50(X - X.mean(0)), m["Y"].ravel().astype(int)
    import h5py
    import scipy.sparse as sp

    with h5py.File(os.path.join(DATA, "sczi", f"{name}.h5"), "r") as h:
        e = h["exprs"]
        shape = tuple(e["shape"][()])
        M_ = sp.csr_matrix((e["data"][()], e["indices"][()], e["indptr"][()]), shape=shape).toarray()
        y = pd.factorize(h["obs/cell_type1"][()])[0]
    return _scrna(M_, logged=False), y


def scenes(part):
    """[(name, kind, loader)] of a part."""
    out = []
    if part == "dev":
        s = 40000
        for shape in ("moons", "circles"):
            for d in (2, 8, 32, 64):
                for sd in (0.0, 0.1, 0.2):
                    out.append((f"shape-{s}", "shapes", lambda s=s, shape=shape, sd=sd, d=d:
                                noise_probe.scene(s, shape, sd, d)[:2]))
                    s += 1
        for i, fam in enumerate(("blobs", "varied", "aniso", "classification")):
            for j in range(2):
                seed = 41000 + 2 * i + j
                out.append((f"blob-{seed}", "blobs", lambda seed=seed, fam=fam: skr.scene(seed, family=fam)[:2]))
        for name in SIMLR[:2]:
            out.append((name, "real", lambda name=name: load_real(name)))
    elif part == "confirm":
        s = 50000
        for shape in ("moons", "circles"):
            for d in (2, 4, 8, 16, 32, 64, 128):
                for sd in (0.0, 0.05, 0.1, 0.2):
                    out.append((f"shape-{s}", "shapes", lambda s=s, shape=shape, sd=sd, d=d:
                                noise_probe.scene(s, shape, sd, d)[:2]))
                    s += 1
        for i, fam in enumerate(("blobs", "varied", "aniso", "classification")):
            for j in range(6):
                seed = 51000 + 6 * i + j
                out.append((f"blob-{seed}", "blobs", lambda seed=seed, fam=fam: skr.scene(seed, family=fam)[:2]))
        for name in SIMLR[2:] + SCZI + ("COIL20",):
            out.append((name, "real", lambda name=name: load_real(name)))
    return out


# --------------------------------------------------------------------------------------------- denoisers

def _knn(X, k):
    from liftclust import knn_graph
    from liftclust.core import auto_graph

    return knn_graph(np.ascontiguousarray(X, dtype=np.float64), min(k, len(X) - 1), method=auto_graph(*X.shape))


def roughness(X):
    """rho: median distance to the mean of the 24 nearest neighbours / median distance to the 24th neighbour."""
    D, I = _knn(X, K_RHO)
    mu = X[I].mean(1)
    return float(np.median(np.linalg.norm(X - mu, axis=1)) / max(np.median(D[:, -1]), 1e-300))


def intrinsic_dim(X, k=20):
    """Levina-Bickel MLE with the MacKay-Ghahramani average of inverses, rounded, in [1, d - 1]."""
    D, _ = _knn(X, k)
    D = np.maximum(D, 1e-12)
    inv = np.log(D[:, -1:] / D[:, :-1]).sum(1) / (D.shape[1] - 1)
    return int(np.clip(round(1.0 / max(inv.mean(), 1e-12)), 1, max(1, X.shape[1] - 1)))


def _bms_step(x, L=None):
    D, I = _knn(x, M)
    sig = max(np.median(D[:, M // 2 - 1]), 1e-9 * (np.abs(x).max() + 1e-300))     # collapsed points: no 0 / 0
    w = np.exp(-np.minimum((D * D) / (2 * sig * sig), 700.0))
    shift = (x + (w[..., None] * x[I]).sum(1)) / (1 + w.sum(1))[:, None] - x
    if L is not None and L < x.shape[1]:
        Nb = x[I] - x[I].mean(1, keepdims=True)
        _, _, Vt = np.linalg.svd(Nb, full_matrices=False)
        U = Vt[:, :L, :]
        shift = shift - np.einsum("nl,nld->nd", np.einsum("nld,nd->nl", U, shift), U)
    return x + shift


def trajectory(kind, X, rounds):
    """Points after 0 ... rounds rounds of an iterative denoiser (list), plus its extra info."""
    from liftclust import reference_radius
    from liftclust.core import _move_round

    x = np.ascontiguousarray(X, dtype=np.float64).copy()
    out, info = [x.copy()], {}
    if kind == "lift move":
        D0, I0 = _knn(X, M)
        I0 = np.ascontiguousarray(I0)
        r = reference_radius(D0)
        E = np.zeros(I0.shape)
        buf = np.empty_like(x)
        for _ in range(rounds):
            _move_round(x, I0, E, r * r, 0.05 * r, 0.5, buf)
            x, buf = buf, x
            out.append(x.copy())
    else:
        L = intrinsic_dim(X) if kind == "MBMS" else None
        info["L"] = L
        for _ in range(rounds):
            nxt = _bms_step(x, L)
            if not np.isfinite(nxt).all():          # numerically degenerate round: keep the last finite points
                nxt = x
            x = nxt
            out.append(x.copy())
    return out, info


def stop_round(rhos, eps):
    """First t with rho_t > (1 - eps) rho_{t-1} -> keep t - 1; else the last round."""
    for t in range(1, len(rhos)):
        if rhos[t] > (1 - eps) * rhos[t - 1]:
            return t - 1
    return len(rhos) - 1


def knn_smoothing(X, k=15):
    Y, s = X.copy(), 1
    while True:
        ks = min(2 ** s - 1, k)
        _, I = _knn(Y, ks)
        Y = (X + X[I].sum(1)) / (ks + 1)
        if ks == k:
            return Y
        s += 1


def denoised(X, eps_list):
    """{(denoiser, rounds label): (points, rounds used)} for every variant."""
    from liftclust import steps_for

    T = steps_for(X.shape[1])
    res = {("none", "-"): (X, 0), ("kNN-smoothing", "-"): (knn_smoothing(X), 4)}
    info = {}
    for kind in ("lift move", "BMS", "MBMS"):
        traj, inf = trajectory(kind, X, TMAX)
        info[kind] = inf
        rhos = [roughness(z) for z in traj]
        res[(kind, "T(d)")] = (traj[T], T)
        for e in eps_list:
            t = stop_round(rhos, e)
            res[(kind, f"auto {e}")] = (traj[t], t)
        info[kind]["rho"] = rhos
    return res, info


def denoised_confirm(X):
    """{(denoiser, rounds label): (points, rounds used)} with eps = 0, stopping each trajectory as soon as both T(d)
    and the auto stop are reached; and the wall times."""
    from liftclust import reference_radius, steps_for
    from liftclust.core import _move_round

    T = steps_for(X.shape[1])
    times = {}
    t0 = time.perf_counter()
    res = {("none", "-"): (X, 0)}
    res[("kNN-smoothing", "-")] = (knn_smoothing(X), 4)
    times["kNN-smoothing"] = dict(sec=time.perf_counter() - t0, rounds=4)
    for kind in ("lift move", "BMS", "MBMS"):
        x = np.ascontiguousarray(X, dtype=np.float64).copy()
        t0 = time.perf_counter()
        if kind == "lift move":
            D0, I0 = _knn(X, M)
            I0 = np.ascontiguousarray(I0)
            r = reference_radius(D0)
            E = np.zeros(I0.shape)
            buf = np.empty_like(x)
        else:
            L = intrinsic_dim(X) if kind == "MBMS" else None
        setup = time.perf_counter() - t0
        move_sec, rho_sec = 0.0, 0.0
        tr = time.perf_counter()
        rho_prev = roughness(x)
        rho_sec += time.perf_counter() - tr
        stop, snaps = None, {0: x.copy()}
        for t in range(1, TMAX + 1):
            tm = time.perf_counter()
            if kind == "lift move":
                _move_round(x, I0, E, r * r, 0.05 * r, 0.5, buf)
                x, buf = buf, x
            else:
                nxt = _bms_step(x, L)
                x = nxt if np.isfinite(nxt).all() else x
            move_sec += time.perf_counter() - tm
            if t == T:
                snaps["T"] = x.copy()
            if stop is None:
                tr = time.perf_counter()
                rho = roughness(x)
                rho_sec += time.perf_counter() - tr
                if rho > rho_prev:
                    stop = t - 1
                else:
                    rho_prev = rho
                    snaps[t] = x.copy()
                    snaps.pop(t - 1, None)
            if stop is not None and t >= T:
                break
        if stop is None:
            stop = TMAX
        res[(kind, "T(d)")] = (snaps["T"], T)
        res[(kind, "auto 0.0")] = (snaps[stop], stop)
        times[kind] = dict(setup=setup, move_sec=move_sec, rounds_run=t, sec_per_round=move_sec / max(t, 1),
                           rho_sec=rho_sec, auto_rounds=stop, L=(L if kind == "MBMS" else np.nan))
    return res, times


def confirm(out=OUT["confirm"]):
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    tout = out.replace(".csv", "_times.csv")
    trows = pd.read_csv(tout).to_dict("records") if os.path.exists(tout) else []
    for name, kind, get in scenes("confirm"):
        if name in done:
            continue
        t0 = time.time()
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        res, times = denoised_confirm(X)
        cache = {}
        for (den, rl), (Z, t) in res.items():
            key = (den, t)
            if key not in cache:
                cache[key] = cluster(Z, y)
            for c, a in cache[key].items():
                rows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], k=len(np.unique(y)), denoiser=den,
                                 rounds=rl, used=t, clusterer=c, ari=a))
        for den, tm in times.items():
            trows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], denoiser=den, **tm))
        print(f"{name} {kind} n={len(X)} d={X.shape[1]} {time.time() - t0:.0f}s  "
              + " ".join(f"{den}/{rl}:{t}" for (den, rl), (_, t) in res.items() if rl.startswith("auto")), flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        pd.DataFrame(trows).to_csv(tout, index=False)


def _test(a, b):
    rng = np.random.default_rng(0)
    diff = (a - b).to_numpy()
    boot = rng.choice(diff, size=(10_000, len(diff))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    w, t, l_ = int((diff > 0.02).sum()), int((np.abs(diff) <= 0.02).sum()), int((diff < -0.02).sum())
    return diff.mean(), lo, hi, w, t, l_, bool(lo > 0 and w > l_)


def report():
    df = pd.read_csv(OUT["confirm"])
    df["variant"] = df.denoiser + " / " + df.rounds
    w = df.pivot_table(index=["data", "kind", "d"], columns=["clusterer", "variant"], values="ari").reset_index()
    v1 = w["LiftClust v1"]
    pd.set_option("display.width", 250)
    print(f"sets: {len(w)} ({w.kind.value_counts().to_dict()})")
    print("Q1: auto (eps 0) vs T(d), LiftClust v1 after the denoiser")
    for kind in ("lift move", "BMS", "MBMS"):
        m, lo, hi, a, t, l_, ok = _test(v1[f"{kind} / auto 0.0"], v1[f"{kind} / T(d)"])
        per = " | ".join(f"{k} {(v1[f'{kind} / auto 0.0'] - v1[f'{kind} / T(d)'])[w.kind == k].mean():+.3f}"
                         for k in ("shapes", "blobs", "real"))
        print(f"   {kind:9s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {a}/{t}/{l_} ({per}) -> {'yes' if ok else 'no'}")
    print("Q2: lift move (auto) vs other denoisers, LiftClust v1 after each")
    for other in ("BMS / auto 0.0", "MBMS / auto 0.0", "kNN-smoothing / -", "none / -"):
        m, lo, hi, a, t, l_, ok = _test(v1["lift move / auto 0.0"], v1[other])
        per = " | ".join(f"{k} {(v1['lift move / auto 0.0'] - v1[other])[w.kind == k].mean():+.3f}"
                         for k in ("shapes", "blobs", "real"))
        print(f"   vs {other:18s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {a}/{t}/{l_} ({per}) -> "
              f"{'beats' if ok else 'does not beat'}")
    print("mean ARI by variant (rows) and clusterer x part (columns)")
    print(df.pivot_table(index="variant", columns=["clusterer", "kind"], values="ari").round(3).to_string())
    print("shapes, LiftClust v1, by dimension")
    sh = df[(df.kind == "shapes") & (df.clusterer == "LiftClust v1")]
    print(sh.pivot_table(index="variant", columns="d", values="ari").round(3).to_string())
    tm = pd.read_csv(OUT["confirm"].replace(".csv", "_times.csv"))
    print("times (median over sets)")
    print(tm.groupby(["denoiser", "kind"])[["sec_per_round", "auto_rounds", "move_sec", "rho_sec", "setup", "sec"]]
          .median().round(4).to_string())


# --------------------------------------------------------------------------------------------- clustering

def cluster(Z, y):
    from sklearn.cluster import SpectralClustering

    from liftclust import LiftClust

    k = len(np.unique(y))
    n = len(Z)
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    out = {"LiftClust v1": lc.scores(y, LiftClust(move=0, n_clusters=k).fit_predict(Z))[0],
           "HDBSCAN": max(lc.scores(y, neck._hdbscan(Z, m))[0] for m in (5, max(5, n // (2 * k))))}
    try:
        out["spectral"] = lc.scores(y, SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                          assign_labels="cluster_qr", random_state=0)
                                    .fit_predict(Z))[0]
    except Exception:                      # noqa: BLE001  (degenerate graph after a collapse)
        out["spectral"] = 0.0
    return out


def _run(items, out, eps_list):
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for name, kind, get in items:
        if name in done:
            continue
        t0 = time.time()
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        res, info = denoised(X, eps_list)
        cache = {}
        for (den, rl), (Z, t) in res.items():
            key = (den, t)
            if key not in cache:
                cache[key] = cluster(Z, y)
            for c, a in cache[key].items():
                rows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], k=len(np.unique(y)), denoiser=den,
                                 rounds=rl, used=t, clusterer=c, ari=a,
                                 L=info.get(den, {}).get("L", np.nan)))
        print(f"{name} {kind} n={len(X)} d={X.shape[1]} {time.time() - t0:.0f}s  "
              + " ".join(f"{den}/{rl}:{t}" for (den, rl), (_, t) in res.items() if rl != "T(d)"), flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def dev():
    _run(scenes("dev"), OUT["dev"], EPS_GRID)


def dev_report():
    df = pd.read_csv(OUT["dev"])
    df["variant"] = df.denoiser + " / " + df.rounds
    pd.set_option("display.width", 250)
    for kind, g in df.groupby("kind"):
        print(f"== {kind} ({g.data.nunique()} sets): mean ARI")
        print(g.pivot_table(index="variant", columns="clusterer", values="ari").round(3).to_string())
    sh = df[df.kind == "shapes"].copy()
    sh["dim"] = sh.d
    print("== shapes by dimension, LiftClust v1 after the denoiser")
    print(sh[sh.clusterer == "LiftClust v1"].pivot_table(index="variant", columns="dim", values="ari").round(3)
          .to_string())
    print("== rounds used (median) by dimension")
    print(df[df.rounds.str.startswith("auto")].pivot_table(index="variant", columns="d", values="used",
                                                             aggfunc="median").to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
