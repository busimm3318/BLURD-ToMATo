"""The stopping rule of section 16.7 with the noise measured on the fixed neighbour lists. (pre-registered)

Question (author): in section 16.7 the move of LiftClust was the cheapest denoiser per round (it never searches for
neighbours again), but its stopping rule searched for the 24 nearest neighbours in every round to measure the noise,
and that took longer than the moves. Measure the noise on the fixed lists instead.

Rule "auto-fixed": with N(i) = the 24 nearest neighbours of i in the input points (the first 24 of the 48-NN graph),
    rho_fixed(x) = median_i |x_i - mean_{j in N(i)} x_j| / median_i max_{j in N(i)} |x_i - x_j|
evaluated on the current positions (O(n 24 d) per round, no search). At round 0 it equals the rho of section 16.7.
Stop as before: at the first round with rho_t > rho_{t-1}, keep the points of the round before (eps = 0, at most 80
rounds). No parameter is chosen on any data.

Data: new seeds for the synthetic parts, the same real sets as section 16.7 (no rule parameter was set on them, but
they are not new):
    shapes   moons and circles, d in {2, 4, 8, 16, 32, 64, 128} x extra sd {0, 0.05, 0.1, 0.2}, seeds 52000-52055
    blobs    blobs, varied, aniso, classification, 6 each, seeds 53000-53023
    real     the 14 real sets of section 16.7
Variants: none; kNN-smoothing; lift move, BMS and MBMS each with T(d), auto (current 24-NN, section 16.7) and
auto-fixed. Clustering: LiftClust version 1 (for the criteria), HDBSCAN and spectral (reported). Times are recorded in
this single process; the moves, the current-graph noise measurement and the fixed-list measurement separately.

Criteria (lift move, LiftClust version 1 after it):
    F1 (no loss of accuracy): the mean paired ARI difference auto-fixed - auto has a 95 % bootstrap confidence
       interval (10,000 resamples, seed 0) whose lower end is above -0.02.
    F2 (still better than T(d)): auto-fixed - T(d) has an interval above 0 and wins > losses (beyond 0.02).
    F3 (cheaper): the median over the 94 sets of (moves + fixed measurement) / (moves + current measurement), each up
       to its own stopping round, is at most 0.5.
Reported without a criterion: the same comparisons for BMS and MBMS, and auto-fixed lift move against
kNN-smoothing in accuracy and time.
Smoke test before this commit (one scene each, seed 39997, not part of any data set below): circles in 32-D with
extra sd 0.1 stopped at round 11 (auto: 12); clean 2-D moons ran 7 rounds where auto stopped at 0, because with fixed
lists the contraction itself lowers rho_fixed. The measurement took 0.10 s against 0.23 s (32-D, 1,500 points);
searching for neighbours is cheap at this size.
Expected: F1 uncertain, with a lean to failing through the low-dimensional shapes (the partial collapse may come
back); F2 holds (the 80-round collapse still goes away); F3 uncertain (ratio about 0.4-0.8, lower for larger n). The
lift move with auto-fixed is still expected to trail kNN-smoothing in accuracy on the shapes.

    python -m experiments.denoise_fixed run | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import denoise as dn
from experiments.explore import noise_probe
from experiments.explore import sk_region as skr

OUT = os.path.join(dn.RESULTS, "denoise_fixed.csv")
TOUT = os.path.join(dn.RESULTS, "denoise_fixed_times.csv")


def scenes():
    out, s = [], 52000
    for shape in ("moons", "circles"):
        for d in (2, 4, 8, 16, 32, 64, 128):
            for sd in (0.0, 0.05, 0.1, 0.2):
                out.append((f"shape-{s}", "shapes", lambda s=s, shape=shape, sd=sd, d=d:
                            noise_probe.scene(s, shape, sd, d)[:2]))
                s += 1
    for i, fam in enumerate(("blobs", "varied", "aniso", "classification")):
        for j in range(6):
            seed = 53000 + 6 * i + j
            out.append((f"blob-{seed}", "blobs", lambda seed=seed, fam=fam: skr.scene(seed, family=fam)[:2]))
    for name in dn.SIMLR[2:] + dn.SCZI + ("COIL20",):
        out.append((name, "real", lambda name=name: dn.load_real(name)))
    return out


def rho_fixed(x, J):
    """Noise on fixed lists J (n x 24)."""
    nb = x[J]
    num = np.linalg.norm(x - nb.mean(1), axis=1)
    den = np.sqrt(((nb - x[:, None, :]) ** 2).sum(-1)).max(1)
    return float(np.median(num) / max(np.median(den), 1e-300))


def denoised(X):
    from liftclust import reference_radius, steps_for
    from liftclust.core import _move_round

    T = steps_for(X.shape[1])
    res, times = {("none", "-"): (X, 0)}, {}
    t0 = time.perf_counter()
    res[("kNN-smoothing", "-")] = (dn.knn_smoothing(X), 4)
    times["kNN-smoothing"] = dict(total=time.perf_counter() - t0)
    for kind in ("lift move", "BMS", "MBMS"):
        x = np.ascontiguousarray(X, dtype=np.float64).copy()
        t0 = time.perf_counter()
        D0, I0 = dn._knn(X, dn.M)
        I0 = np.ascontiguousarray(I0)
        J = np.ascontiguousarray(I0[:, :dn.K_RHO])
        graph = time.perf_counter() - t0
        if kind == "lift move":
            r = reference_radius(D0)
            E = np.zeros(I0.shape)
            buf = np.empty_like(x)
        else:
            L = dn.intrinsic_dim(X) if kind == "MBMS" else None
        stop = {"auto": None, "auto-fixed": None}
        prev = {"auto": dn.roughness(x), "auto-fixed": rho_fixed(x, J)}
        snaps = {"auto": x.copy(), "auto-fixed": x.copy()}
        sec = {"move": 0.0, "auto": 0.0, "auto-fixed": 0.0}
        moves_at = {}
        for t in range(1, dn.TMAX + 1):
            tm = time.perf_counter()
            if kind == "lift move":
                _move_round(x, I0, E, r * r, 0.05 * r, 0.5, buf)
                x, buf = buf, x
            else:
                nxt = dn._bms_step(x, L)
                x = nxt if np.isfinite(nxt).all() else x
            sec["move"] += time.perf_counter() - tm
            moves_at[t] = sec["move"]
            if t == T:
                snaps["T"] = x.copy()
            for rule, f in (("auto", dn.roughness), ("auto-fixed", lambda z: rho_fixed(z, J))):
                if stop[rule] is None:
                    tr = time.perf_counter()
                    rho = f(x)
                    sec[rule] += time.perf_counter() - tr
                    if rho > prev[rule]:
                        stop[rule] = t - 1
                    else:
                        prev[rule] = rho
                        snaps[rule] = x.copy()
            if all(v is not None for v in stop.values()) and t >= T:
                break
        for rule in stop:
            if stop[rule] is None:
                stop[rule] = dn.TMAX
        res[(kind, "T(d)")] = (snaps["T"], T)
        for rule in ("auto", "auto-fixed"):
            res[(kind, rule)] = (snaps[rule], stop[rule])
        # time up to each rule's own stop: graph + moves of the rounds it ran (its stop + 1 tested round) + measurement
        times[kind] = dict(graph=graph, sec_per_round=sec["move"] / max(t, 1),
                           **{f"{rule}_rounds": stop[rule] for rule in stop},
                           **{f"{rule}_total": graph + moves_at.get(min(stop[rule] + 1, t), sec["move"]) + sec[rule]
                              for rule in stop},
                           **{f"{rule}_measure": sec[rule] for rule in stop},
                           L=(L if kind == "MBMS" else np.nan))
    return res, times


def run():
    old = pd.read_csv(OUT) if os.path.exists(OUT) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    trows = pd.read_csv(TOUT).to_dict("records") if os.path.exists(TOUT) else []
    for name, kind, get in scenes():
        if name in done:
            continue
        t0 = time.time()
        X, y = get()
        X = np.ascontiguousarray(X, dtype=np.float64)
        res, times = denoised(X)
        cache = {}
        for (den, rl), (Z, t) in res.items():
            key = (den, t)
            if key not in cache:
                cache[key] = dn.cluster(Z, y)
            for c, a in cache[key].items():
                rows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], k=len(np.unique(y)), denoiser=den,
                                 rounds=rl, used=t, clusterer=c, ari=a))
        for den, tm in times.items():
            trows.append(dict(data=name, kind=kind, n=len(X), d=X.shape[1], denoiser=den, **tm))
        print(f"{name} {kind} n={len(X)} d={X.shape[1]} {time.time() - t0:.0f}s  "
              + " ".join(f"{den}/{rl}:{t}" for (den, rl), (_, t) in res.items() if rl.startswith("auto")), flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
        pd.DataFrame(trows).to_csv(TOUT, index=False)


def report():
    df = pd.read_csv(OUT)
    df["variant"] = df.denoiser + " / " + df.rounds
    w = df.pivot_table(index=["data", "kind", "d"], columns=["clusterer", "variant"], values="ari").reset_index()
    v1 = w["LiftClust v1"]
    pd.set_option("display.width", 250)
    print(f"sets: {len(w)} ({w.kind.value_counts().to_dict()})")
    for kind in ("lift move", "BMS", "MBMS"):
        print(f"== {kind} (LiftClust v1 after it)")
        for a, b, label in ((f"{kind} / auto-fixed", f"{kind} / auto", "auto-fixed - auto"),
                            (f"{kind} / auto-fixed", f"{kind} / T(d)", "auto-fixed - T(d)"),
                            (f"{kind} / auto", f"{kind} / T(d)", "auto - T(d)")):
            m, lo, hi, wi, ti, li, _ = dn._test(v1[a], v1[b])
            per = " | ".join(f"{k} {(v1[a] - v1[b])[w.kind == k].mean():+.3f}" for k in ("shapes", "blobs", "real"))
            print(f"   {label:18s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {wi}/{ti}/{li} ({per})")
    tm = pd.read_csv(TOUT)
    lm = tm[tm.denoiser == "lift move"]
    ratio = (lm["auto-fixed_total"] / lm["auto_total"]).median()
    m, lo, hi, wi, ti, li, _ = dn._test(v1["lift move / auto-fixed"], v1["lift move / auto"])
    m2, lo2, hi2, w2, t2, l2, ok2 = dn._test(v1["lift move / auto-fixed"], v1["lift move / T(d)"])
    print(f"F1 auto-fixed - auto: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'holds' if lo > -0.02 else 'fails'}")
    print(f"F2 auto-fixed - T(d): {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}] {w2}/{t2}/{l2} -> {'holds' if ok2 else 'fails'}")
    print(f"F3 median time ratio (fixed / current): {ratio:.3f} -> {'holds' if ratio <= 0.5 else 'fails'}")
    print("rounds and times (median)")
    cols = ["sec_per_round", "auto_rounds", "auto-fixed_rounds", "auto_measure", "auto-fixed_measure", "auto_total",
            "auto-fixed_total", "total"]
    print(tm.groupby(["denoiser", "kind"])[[c for c in cols if c in tm]].median().round(4).to_string())
    print("mean ARI by variant x clusterer x part")
    print(df.pivot_table(index="variant", columns=["clusterer", "kind"], values="ari").round(3).to_string())
    sh = df[(df.kind == "shapes") & (df.clusterer == "LiftClust v1")]
    print(sh.pivot_table(index="variant", columns="d", values="ari").round(3).to_string())
    m3, lo3, hi3, w3, t3, l3, _ = dn._test(v1["lift move / auto-fixed"], v1["kNN-smoothing / -"])
    print(f"lift move auto-fixed - kNN-smoothing: {m3:+.3f} [{lo3:+.3f}, {hi3:+.3f}] {w3}/{t3}/{l3}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
