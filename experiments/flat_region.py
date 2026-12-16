"""Flat-density touching clusters from other people's data: does LiftClust beat every other method there?
(pre-registered)

Question (author): in section 16.4, LiftClust beat all eight other methods head to head only on data from the
generator it was found with (arm A), and most of all on its hardest scenes. That generator mostly makes clusters
whose density is flat inside (uniform balls, boxes, arcs) and that touch or overlap without a density valley. Does
the same hold for such clusters made by someone else?

Data: the 120 sets of the real pool of section 16.4 (`win_region.real_pool`: the unused artificial sets of
github.com/deric/clustering-benchmark and the Gagolewski sets that section 16.3 screened out) on which no method has
been run; their descriptors were computed by section 16.4's `select` but not looked at. A third-party generator
(repliclust) was considered and not used: running it was not permitted in this environment.

Rule F, on the data and its true labels only (`win_region.describe`):
    2 <= d <= 8, n <= 20,000, k >= 2, no noise points,
    clusters touch:      share of 10-NN edges joining different true clusters > 0.001,
    flat inside:         spread <= 0.7 (median over clusters of log(q90 / q10) of the kNN density; the split used
                         after the fact in section 16.4, where arm A had median 0.43, the Gaussian arm B 0.70).
Control group: the sets of the same pool that pass every condition except flatness (spread > 0.7).

Methods and measure as in section 16.4 (`explore.win_region.methods`; HDBSCAN = the better of its two settings on
each data set; ARI on all points).

Criterion, on the sets that pass F, for each of the eight other methods O: LiftClust beats O if the mean paired
ARI difference LiftClust - O has a 95 % bootstrap confidence interval (10,000 resamples of the data sets, seed 0)
whose lower end is above 0, and wins > losses (a win or loss is a difference beyond 0.02). The hypothesis holds if
LiftClust beats all eight. With fewer than 8 sets passing F the test is inconclusive. The control group is
reported with the same numbers and no criterion.

Expected: few sets (most benchmark sets are Gaussian-like or well separated); in the flat group LiftClust beats
k-means, average and single linkage but not all eight (in section 16.4 the flat scenes of the three arms together
tied with spectral clustering, 60 wins to 61); in the control group it does not beat all eight either. The
hypothesis is expected not to hold.

    python -m experiments.flat_region select | run | report
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from experiments import lift_cluster as lc
from experiments import win_region as wr
from experiments.explore import win_region as ex

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = {t: os.path.join(RESULTS, f"flat_region_{t}.csv") for t in ("select", "runs")}
RIVALS = wr.RIVALS


def _base(s, noise):
    return bool(2 <= s["d"] <= 8 and s["n"] <= 20_000 and s["k"] >= 2 and noise == 0 and s["cross"] > 0.001)


def select(out=OUT["select"]):
    used = set(pd.read_csv(wr.OUT["runs"]).data)                   # the 12 sets section 16.4 ran
    rows = []
    for src in wr.real_pool():
        if src in used:
            continue
        try:
            X, y, noise = wr.load_real(src)
        except (OSError, ValueError, IndexError) as e:
            rows.append(dict(data=src, group="unreadable", error=str(e)[:80]))
            continue
        if not (2 <= X.shape[1] <= 8 and len(X) <= 20_000):
            rows.append(dict(data=src, n=len(X), d=X.shape[1], noise=noise, group="out"))
            continue
        desc = wr.describe(X, y)
        group = "out" if not _base(desc, noise) else ("flat" if desc["spread"] <= 0.7 else "control")
        rows.append(dict(data=src, noise=noise, **desc, group=group))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.group.value_counts().to_dict())


def run(out=OUT["runs"]):
    sel = pd.read_csv(OUT["select"])
    sel = sel[sel.group.isin(["flat", "control"])]
    old = pd.read_csv(out) if os.path.exists(out) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for name, group in zip(sel.data, sel.group):
        if name in done:
            continue
        X, y, _ = wr.load_real(name)
        res = {c: lc.scores(y, lab)[0] for c, lab in ex.methods(X, len(np.unique(y))).items()}
        res["HDBSCAN"] = max(res["HDBSCAN (5)"], res["HDBSCAN (n/2k)"])
        rows.append(dict(group=group, data=name, n=len(X), d=X.shape[1], k=len(np.unique(y)), **res))
        print(group, name, {c: round(v, 3) for c, v in res.items()}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


def report():
    df = pd.read_csv(OUT["runs"])
    for group in ("flat", "control"):
        g = df[df.group == group]
        rng = np.random.default_rng(0)
        print(f"== {group}: {len(g)} data sets; mean ARI", g[["LiftClust", *RIVALS]].mean().round(3).to_dict())
        if len(g) == 0:
            continue
        verdict = True
        for o in RIVALS:
            diff = (g.LiftClust - g[o]).to_numpy()
            boot = rng.choice(diff, size=(10_000, len(diff))).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            w, t, l_ = int((diff > 0.02).sum()), int((np.abs(diff) <= 0.02).sum()), int((diff < -0.02).sum())
            ok = bool(lo > 0 and w > l_)
            verdict &= ok
            print(f"   {o:9s} {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  {w}/{t}/{l_}  -> "
                  f"{'beats' if ok else 'does not beat'}")
        best = g[list(RIVALS)].max(axis=1)
        m = g.LiftClust - best
        print(f"   against the best other method on each set: {(m > 0.02).sum()}/{(m.abs() <= 0.02).sum()}/"
              f"{(m < -0.02).sum()}")
        if group == "flat":
            print("   hypothesis holds:", "inconclusive (fewer than 8 sets)" if len(g) < 8 else verdict)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
