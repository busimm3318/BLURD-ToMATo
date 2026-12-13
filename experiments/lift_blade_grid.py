"""LiftClust with the curved blade over combinations of the downhill neighbourhood m_d and the lifting steps T
(the author's request; pre-registered).

Section 14.1 put the curved blade (lambda = 0.5) on the current LiftClust (m_d = 32, T = 20) and filled the 1,024 IVF
cells (search cost 1.5x k-means's). Section 14.2 varied m_d and T without the blade. Here the blade is put on every
combination: the heights are lifted on the 32-NN graph for T steps; the basins on the m_d graph are merged to k; the
blade u (one Gaussian dent through every kept floor; width = the median distance of the basin's members to its floor /
sqrt(2), at least the reference radius r; `lift_ivf_blade.blade`) is flattened by lambda = 0.5 and subtracted; the
basins of h = z - lambda u on the same m_d graph are merged to k again. If the dent system is singular, least squares
is used and the row is flagged (`lstsq`). (m_d = 32, T = 20) is section 14.1's lift + blade (0.5).

Grid: m_d in {4, 8, 16, 32}; T in {1, 2, 3, 5, 7, 10, 15, 20, 30, 40} for clustering, {1, 5, 20, 40} for IVF.

C1 general clustering (k given; exact graph; the 3 development mixtures and 7 evaluation sets of section 3). The plain
    configurations (no blade) are computed in the same run as the control. The blade configuration with the largest mean
    ARI on the development mixtures is chosen; criterion: its mean ARI on the evaluation sets is at least that of the
    current plain LiftClust (32, 20) + 0.02.
C2 IVF (SIFT1M and GloVe-1.2M training samples of section 5, k = 1,024, NN-descent graph). Stage 1 on seed 0: FAISS
    k-means (25 iterations) and the 16 blade configurations. The configuration with the smallest mean of its four cost
    ratios to k-means (2 data sets x recall 0.90, 0.95) is chosen. Stage 2 on seed 1 (not seen in stage 1): k-means,
    the chosen configuration and blade (32, 20). Criteria on seed 1:
    (a) replaces k-means: costs at most 1.01x k-means's at both recalls on both data sets (section 5's criterion);
    (b) improves on section 14.1: costs at most 0.95x blade (32, 20)'s at both recalls on both data sets (fails by
        definition if the chosen configuration is (32, 20)).
    The plain configurations of the IVF grid are in `lift_downhill_ivf.csv` for T in {1, 5, 20} (same graphs, same
    k-means; search cost depends only on the centroids), so they are not run again.

A feasibility probe was run before this was written (SIFT seed 0, the stage-1 selection data; no search): every
combination gave 1,024 cells, the dent systems were solvable (condition numbers 4e1-5e3), and the largest cell after the
blade held this share of the training sample:
    m_d 4: 33-42 %;  m_d 8: 34-39 %;  m_d 16: 24-28 %;  m_d 32: 6.3-7.3 % (T 1 -> 20)
With few neighbours the blade dents many shallow floors and a giant cell is left; with 32 it is not.
Expected: C2 picks m_d = 32 at some T; T moves the largest cell only slightly, so (b) should fail or pass only
narrowly and (a) should fail (the blade reached 1.5x in section 14.1). C1: the blade was designed to split big basins
into many cells; with a small k it should split real clusters rather than help, so C1 should fail, with the blade below
the plain configurations on most sets.

    python -m experiments.lift_blade_grid cluster | ivf sift | ivf glove | confirm | report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments.lift_downhill import MDS, TS, lift_path
from experiments.lift_ivf_blade import _sq, means

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_blade_grid_{t}.csv") for t in ("cluster", "ivf")}
LAM = 0.5
K = 1024
TS_IVF = (1, 5, 20, 40)


def blade(X, z, labels, reps, r, chunk=50_000):
    """`lift_ivf_blade.blade`, with least squares when the dent system is singular. Returns (u, used_lstsq)."""
    F = X[reps]
    s = np.array([np.median(np.sqrt(_sq(X[labels == i], F[i:i + 1])[:, 0])) / np.sqrt(2) for i in range(len(reps))])
    s = np.maximum(s, r)
    A = np.exp(-_sq(F, F) / (2 * s[None, :] ** 2))
    try:
        a, flag = np.linalg.solve(A, z[reps]), False
    except np.linalg.LinAlgError:
        a, flag = np.linalg.lstsq(A, z[reps], rcond=None)[0], True
    u = np.empty(len(X))
    for c0 in range(0, len(X), chunk):
        u[c0:c0 + chunk] = (a[None, :] * np.exp(-_sq(X[c0:c0 + chunk], F) / (2 * s[None, :] ** 2))).sum(1)
    return u, flag


def bladed(X, z, Id, k, tie, r):
    """(plain labels, plain reps), (blade labels, blade reps), lstsq flag."""
    lab0, rep0 = lc.merge(z, Id, k, tie=tie)
    u, flag = blade(X, z, lab0, rep0, r)
    lab, rep = lc.merge(z - LAM * u, Id, k, tie=tie)
    return (lab0, rep0), (lab, rep), flag


def cluster(out=OUT["cluster"]):
    rows = []
    for name in lc.DEV_SETS + lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        k = len(np.unique(y))
        D, I = lc.knn_graph(X)
        r, tie = lc.reference_radius(D), D.mean(1)
        path = lift_path(D, I, r, lc.DEFAULTS["eta"], steps=max(TS))
        for md in MDS:
            Id = np.ascontiguousarray(I[:, :md])
            for T in TS:
                (lab0, rep0), (lab, rep), flag = bladed(X, path[T - 1], Id, k, tie, r)
                for kind, (l_, r_) in (("plain", (lab0, rep0)), ("blade", (lab, rep))):
                    a, nmi = lc.scores(y, l_)
                    rows.append(dict(data=name, n=len(X), d=X.shape[1], k=k, md=md, T=T, kind=kind, clusters=len(r_),
                                     ari=a, nmi=nmi, largest=float(np.bincount(l_).max() / len(l_)),
                                     lstsq=flag if kind == "blade" else False))
            print(name, f"m_d {md:2d} blade ARI", {q["T"]: round(q["ari"], 3) for q in rows
                                                  if q["data"] == name and q["md"] == md and q["kind"] == "blade"},
                  flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def _label(md, T):
    return f"blade m_d={md}, T={T}"


def _ivf(name, seed, configs, out, stage):
    """Resumable: (dataset, seed, method) rows already in `out` are kept and not run again."""
    import faiss

    from experiments.common import evaluate, load, prefix

    X = np.random.default_rng(0).normal(size=(3000, 8))          # load the compiled kernels first
    lc.lift_cluster(X, 5, graph=lc.knn_graph(X, method="nndescent"))
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(zip(old.dataset, old.seed, old.method)) if old is not None else set()
    rows = old.to_dict("records") if old is not None else []
    todo = [c for c in configs if (name, seed, _label(*c)) not in done]
    if not todo and (name, seed, "kmeans") in done:
        return rows
    xb, xq, gt = load(name)
    p = prefix(name, seed)
    xt, C0 = np.load(p + "-xt.npy"), np.load(p + "-C0.npy").astype(np.float32)
    built = {}
    if (name, seed, "kmeans") not in done:
        t0 = time.perf_counter()
        km = faiss.Kmeans(xt.shape[1], K, niter=25, seed=seed, max_points_per_centroid=10 ** 9, verbose=False)
        km.train(xt, init_centroids=C0)
        built["kmeans"] = (km.centroids, time.perf_counter() - t0, {})
    if todo:
        t0 = time.perf_counter()
        X64 = np.ascontiguousarray(xt, dtype=np.float64)
        D, I = lc.knn_graph(X64, method="nndescent")
        t_graph = time.perf_counter() - t0
        r, tie = lc.reference_radius(D), D.mean(1)
        t1 = time.perf_counter()
        path = lift_path(D, I, r, lc.DEFAULTS["eta"], steps=max(T for _, T in todo))
        t_step = (time.perf_counter() - t1) / len(path)
        for md, T in todo:
            Id = np.ascontiguousarray(I[:, :md])
            t2 = time.perf_counter()
            (lab0, rep0), (lab, rep), flag = bladed(X64, path[T - 1], Id, K, tie, r)
            C = means(X64, lab)
            secs = t_graph + t_step * T + time.perf_counter() - t2   # graph, T steps, merge, blade, merge, means
            built[_label(md, T)] = (C, secs, dict(md=md, steps=T, basins=len(rep0), lstsq=flag,
                                                  largest=float(np.bincount(lab).max() / len(lab))))
    for method, (C, secs, info) in built.items():
        for row in evaluate(xb, xq, gt, np.ascontiguousarray(C, dtype=np.float32)):
            rows.append(dict(dataset=name, seed=seed, stage=stage, method=method, train_seconds=secs, lists=len(C),
                             **info, **row))
        print(name, seed, f"{method:22s} {secs:6.1f}s, {len(C)} lists {info}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def ivf(name, out=OUT["ivf"]):
    """Stage 1: seed 0, k-means and the 16 blade configurations."""
    return _ivf(name, 0, [(md, T) for md in MDS for T in TS_IVF], out, stage=1)


def _ratios(v, seed):
    """Cost ratios to k-means per (dataset, method) at recall 0.90 and 0.95 for one seed."""
    from experiments.common import cost_at

    res = []
    for (name, m), g in v[v.seed == seed].groupby(["dataset", "method"]):
        first = g.iloc[0]
        res.append(dict(dataset=name, method=m, lists=first.lists, largest=first.get("largest", np.nan),
                        max_list=first.max_list, imbalance=first.imbalance, build=first.train_seconds,
                        cost90=cost_at(g, 0.90), cost95=cost_at(g, 0.95)))
    r = pd.DataFrame(res).set_index(["dataset", "method"])
    ds = r.index.get_level_values("dataset")
    r["x kmeans 0.90"] = r.cost90.values / r.cost90.xs("kmeans", level="method").reindex(ds).values
    r["x kmeans 0.95"] = r.cost95.values / r.cost95.xs("kmeans", level="method").reindex(ds).values
    return r


def chosen(out=OUT["ivf"]):
    r = _ratios(pd.read_csv(out), 0)
    score = r[["x kmeans 0.90", "x kmeans 0.95"]].mean(1).unstack("dataset")[["sift", "glove"]]
    score = score.drop("kmeans").dropna().mean(1)
    best = score.idxmin()
    md, T = (int(x.split("=")[1]) for x in best.replace("blade ", "").split(", "))
    return (md, T), score.sort_values()


def confirm(out=OUT["ivf"]):
    """Stage 2: seed 1, k-means, the configuration chosen on seed 0 and blade (32, 20)."""
    (md, T), _ = chosen(out)
    configs = [(md, T)] + ([(32, 20)] if (md, T) != (32, 20) else [])
    print("chosen on seed 0:", (md, T), flush=True)
    for name in ("sift", "glove"):
        _ivf(name, 1, configs, out, stage=2)


def report():
    pd.set_option("display.width", 250)
    if os.path.exists(OUT["cluster"]):
        df = pd.read_csv(OUT["cluster"])
        for kind in ("plain", "blade"):
            d = df[df.kind == kind]
            print(f"mean ARI, {kind}: development | evaluation")
            dev = d[d.data.isin(lc.DEV_SETS)].groupby(["md", "T"]).ari.mean().unstack()
            ev = d[d.data.isin(lc.EVAL_SETS)].groupby(["md", "T"]).ari.mean().unstack()
            print(pd.concat({"dev": dev, "eval": ev}, axis=1).round(3).to_string())
        b, p = df[df.kind == "blade"], df[df.kind == "plain"]
        dev = b[b.data.isin(lc.DEV_SETS)].groupby(["md", "T"]).ari.mean()
        ev_b = b[b.data.isin(lc.EVAL_SETS)].groupby(["md", "T"]).ari.mean()
        ev_p = p[p.data.isin(lc.EVAL_SETS)].groupby(["md", "T"]).ari.mean()
        md, T = dev.idxmax()
        print(f"C1: blade chosen on development (m_d {md}, T {T}): evaluation {ev_b.loc[(md, T)]:.3f} vs plain (32, 20) "
              f"{ev_p.loc[(32, 20)]:.3f} -> {ev_b.loc[(md, T)] >= ev_p.loc[(32, 20)] + 0.02}")
        e = df[df.data.isin(lc.EVAL_SETS) & (df.md == md) & (df["T"] == T)].pivot(index="data", columns="kind",
                                                                                  values="ari")
        print(e.round(3).to_string())
        print("blade minus plain, evaluation sets (all m_d, T):",
              (ev_b - ev_p).describe()[["min", "50%", "max"]].round(3).to_dict(), "; lstsq rows:", int(b.lstsq.sum()))
    if os.path.exists(OUT["ivf"]):
        v = pd.read_csv(OUT["ivf"])
        r0 = _ratios(v, 0)
        print("stage 1 (seed 0)")
        print(r0.round(3).to_string())
        if v.seed.eq(1).any():
            (md, T), score = chosen()
            print("chosen on seed 0:", (md, T), "; mean ratio by configuration:", score.round(3).head(5).to_dict())
            r1 = _ratios(v, 1)
            print("stage 2 (seed 1)")
            print(r1.round(3).to_string())
            c, ref = _label(md, T), _label(32, 20)
            a = all(r1.loc[(n, c), f"x kmeans {t}"] <= 1.01 for n in ("sift", "glove") for t in ("0.90", "0.95"))
            bb = (md, T) != (32, 20) and all(r1.loc[(n, c), f"cost{t}"] <= 0.95 * r1.loc[(n, ref), f"cost{t}"]
                                             for n in ("sift", "glove") for t in ("90", "95"))
            print(f"C2 (a) replaces k-means: {a}; (b) improves on blade (32, 20): {bb}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "ivf":
        ivf(sys.argv[2])
    else:
        {"cluster": cluster, "confirm": confirm, "report": report}[cmd]()
