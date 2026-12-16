"""A smaller lifting step: "only sink when the neighbours are near" (the author's proposal; pre-registered).

The proposal (keep the descent by the share f of near neighbours, drop the rise by the share of far ones) is the same
algorithm as the current one with half the step: eta r (1 - 2 f) = eta r - 2 eta r f, the constant eta r goes with
the centring (heights enter only through their differences and their order), so "-eta r f" equals the current rule
with eta / 2 (checked: heights equal to 2e-15, labels identical, in 2-D with T = 80 and 8-D with T = 26). So the
question is whether a smaller eta helps. Development tried eta in {0.05, 0.1, 0.25} and kept 0.05, the smallest.

Candidates (the final design otherwise: m = 48, T(d), blade 0.5; exact graph as in section 15):
    eta 0.05 (final), eta 0.025 (the proposal), eta 0.0125, and, to see whether eta only rescales T,
    eta 0.025 with 2 T(d) steps.
Stage 1, development data (section 15's: S1 = the 54 held-out synthetic sets of section 12.1, S2 = the 10 sets of
    section 3; score (S1 + S2) / 2). A candidate goes on to stage 2 if its score is at least the final's + 0.01 and
    it loses at most 0.10 ARI on every set of S2 (section 15's guard). The best such candidate is taken (eta 0.025
    with 2 T(d) is reported but does not go on: it changes T as well).
Stage 2 (only if a candidate goes on), data never used here: Gagolewski's benchmark, battery uci (ecoli, glass,
    ionosphere, sonar, statlog, wdbc, wine, yeast) and batteries g2mg and h2mg with d in {2, 8, 32, 128} x
    s in {10, 30, 50, 70} (40 sets; any with noise points, label 0, is dropped). Criterion: the candidate's mean ARI
    >= the final's + 0.01 and wins > losses (margin 0.02). If it holds, eta changes in the final design.
Expected: stage 1 stops it. A smaller eta moves the heights less, towards the first step's density order (ToMATo),
and eta between 0.05 and 0.25 changed the development mean ARI by less than 0.05; the weaknesses of section 16.3
(small clusters, thin rings) come from the merge, not the step.

Extension, larger steps (the author's request after stage 1 stopped the smaller ones; pre-registered before its run):
    candidates eta 0.1, 0.2, 0.4 (T(d) unchanged) and, for reference only, eta 0.1 with T(d) / 2 (rounded, at least
    1). The same two stages and criteria (stage 1 on the development data: score >= the final's + 0.01 and no loss
    above 0.10 on a set of S2; stage 2 on the same 40 unused sets), files lift_eta_up_*.csv.
    Expected: stage 1 stops them too. T(d) was fitted with eta = 0.05, so a larger eta overshoots the fitted total
    lift (eta x T) everywhere except where T(d) is clipped at 80 (2-D, where the fit asked for about 120 steps);
    the smaller steps gained on two 2-D sets, so even there the sign is uncertain.

    python -m experiments.lift_eta stage1 | stage2 | report       (smaller steps)
    python -m experiments.lift_eta stage1 up | stage2 up | report up   (larger steps)
"""
from __future__ import annotations

import gzip
import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments import lift_dim as ld
from liftclust import LiftClust, steps_for

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"lift_eta_{t}.csv") for t in ("stage1", "stage2")}


def use(direction):
    """Switch the candidate set and the output files ("down": smaller steps, "up": larger)."""
    global CANDIDATES
    CANDIDATES = SETS[direction]
    tag = "" if direction == "down" else "up_"
    OUT.update({t: os.path.join(RESULTS, f"lift_eta_{tag}{t}.csv") for t in ("stage1", "stage2")})
SETS = {"down": {"eta 0.05 (final)": (0.05, 1), "eta 0.025": (0.025, 1), "eta 0.0125": (0.0125, 1),
                 "eta 0.025, 2 T": (0.025, 2)},
        "up": {"eta 0.05 (final)": (0.05, 1), "eta 0.1": (0.1, 1), "eta 0.2": (0.2, 1), "eta 0.4": (0.4, 1),
               "eta 0.1, T / 2": (0.1, 0.5)}}
REFERENCE = {"eta 0.025, 2 T", "eta 0.1, T / 2"}             # reported, never taken on
CANDIDATES = SETS["down"]
FINAL = "eta 0.05 (final)"
DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "bench", "cdv1")
URL = "https://raw.githubusercontent.com/gagolews/clustering-data-v1/master/{}.{}.gz"
STAGE2 = tuple(f"uci/{n}" for n in ("ecoli", "glass", "ionosphere", "sonar", "statlog", "wdbc", "wine", "yeast")) + \
    tuple(f"{b}/{b}_{d}_{s}" for b in ("g2mg", "h2mg") for d in (2, 8, 32, 128) for s in (10, 30, 50, 70))


def _steps(tmul, d):
    return int(min(max(round(tmul * steps_for(d)), 1), 160))


def fits(X, k, graph=None):
    d = X.shape[1]
    G = lc.knn_graph(X, 48) if graph is None else graph
    out = {}
    for name, (eta, tmul) in CANDIDATES.items():
        est = LiftClust(move=0, n_clusters=k, eta=eta, n_steps=_steps(tmul, d)).fit(X, neighbors=G)
        out[name] = est.labels_
    return out


def stage1(out=None):
    out = out or OUT["stage1"]
    rows = []
    for d in ld.D_CHECK:
        for level in ld.LEVELS:
            for seed in ld.SEEDS_CHECK:
                X, y, *_ = ld.make(d, level, seed)
                for name, lab in fits(X, ld.K).items():
                    rows.append(dict(part="S1", data=f"d{d}-{level}-{seed}", d=d, candidate=name,
                                     ari=lc.scores(y, lab)[0]))
        print("S1", d, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    for name in lc.DEV_SETS + lc.EVAL_SETS:
        X, y = lc.dataset(name)
        X = np.ascontiguousarray(X, dtype=np.float64)
        for cand, lab in fits(X, len(np.unique(y))).items():
            rows.append(dict(part="S2", data=name, d=X.shape[1], candidate=cand, ari=lc.scores(y, lab)[0]))
        print("S2", name, {r["candidate"]: round(r["ari"], 3) for r in rows if r["data"] == name}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def decide1():
    df = pd.read_csv(OUT["stage1"])
    A = df.pivot_table(index=["part", "data"], columns="candidate", values="ari")
    res = []
    for c in CANDIDATES:
        s1, s2 = A.loc["S1", c].mean(), A.loc["S2", c].mean()
        loss = (A.loc["S2", FINAL] - A.loc["S2", c]).max()
        res.append(dict(candidate=c, S1=s1, S2=s2, score=(s1 + s2) / 2, worst_loss=loss))
    t = pd.DataFrame(res).set_index("candidate")
    base = t.loc[FINAL, "score"]
    go = t[(t.index != FINAL) & ~t.index.isin(REFERENCE) & (t.score >= base + 0.01) & (t.worst_loss <= 0.10)]
    return t, (go.score.idxmax() if len(go) else None), A


def _load(p):
    import shutil
    import urllib.request

    os.makedirs(os.path.join(DATA, os.path.dirname(p)), exist_ok=True)
    for e in ("data", "labels0"):
        path = os.path.join(DATA, f"{p}.{e}.gz")
        if not os.path.exists(path):
            with urllib.request.urlopen(URL.format(p, e)) as r, open(path, "wb") as fh:
                shutil.copyfileobj(r, fh)
    with gzip.open(os.path.join(DATA, f"{p}.data.gz"), "rt") as f:
        X = np.loadtxt(f, ndmin=2)
    with gzip.open(os.path.join(DATA, f"{p}.labels0.gz"), "rt") as f:
        y = np.loadtxt(f, dtype=int).ravel()
    return np.ascontiguousarray(X, dtype=np.float64), y


def stage2(out=None):
    out = out or OUT["stage2"]
    _, cand, _ = decide1()
    if cand is None:
        print("stage 1 stopped every candidate; stage 2 not run")
        return []
    rows = []
    for p in STAGE2:
        X, y = _load(p)
        if (y == 0).any():
            print(p, "has noise points: dropped")
            continue
        k = len(np.unique(y))
        G = lc.knn_graph(X, min(48, len(X) - 1))
        for name in (FINAL, cand):
            eta, tmul = CANDIDATES[name]
            est = LiftClust(move=0, n_clusters=k, eta=eta, n_steps=_steps(tmul, X.shape[1])).fit(X, neighbors=G)
            rows.append(dict(data=p, n=len(X), d=X.shape[1], k=k, candidate=name, ari=lc.scores(y, est.labels_)[0]))
        print(p, {r["candidate"]: round(r["ari"], 3) for r in rows if r["data"] == p}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def report():
    pd.set_option("display.width", 200)
    if not os.path.exists(OUT["stage1"]):
        return
    t, cand, A = decide1()
    print(t.round(3).to_string())
    print(A.loc["S2"].round(3).to_string())
    print("goes on to stage 2:", cand)
    if cand and os.path.exists(OUT["stage2"]):
        B = pd.read_csv(OUT["stage2"]).pivot(index="data", columns="candidate", values="ari")
        diff = B[cand] - B[FINAL]
        ok = B[cand].mean() >= B[FINAL].mean() + 0.01 and (diff > 0.02).sum() > (diff < -0.02).sum()
        print(B.round(3).to_string())
        print(f"stage 2: {cand} {B[cand].mean():.3f} vs final {B[FINAL].mean():.3f}; wins {(diff > 0.02).sum()}, "
              f"losses {(diff < -0.02).sum()} -> {ok}")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        use(sys.argv[2])
    {"stage1": stage1, "stage2": stage2, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
