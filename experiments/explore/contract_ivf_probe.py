"""Exploration (data seen in section 16): does lift-filtered contraction (sections 15.4 and lift_contract.py) help IVF?
SIFT1M, seed-0 training sample, k = 1,024: the final LiftClust on contracted points (M steps, share alpha), centroids =
member means of the original vectors, evaluated as in section 16. k-means and the plain final design are taken from
bench_ivf.csv (same sample and protocol). Search cost (vectors scanned) only; times are not comparable (other jobs ran).

    python experiments/explore/contract_ivf_probe.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments import lift_cluster as lc  # noqa: E402
from experiments.common import cost_at, evaluate, load, prefix  # noqa: E402
from experiments.lift_contract import contract  # noqa: E402
from liftclust import LiftClust  # noqa: E402


def main():
    xb, xq, gt = load("sift")
    xt = np.load(prefix("sift", 0) + "-xt.npy")
    X = np.ascontiguousarray(xt, dtype=np.float64)
    G = lc.knn_graph(X, 48, method="nndescent")
    ref = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "results", "bench_ivf.csv"))
    ref = ref[(ref.dataset == "sift") & (ref.seed == 0)]
    base = {m: [cost_at(g, t) for t in (0.90, 0.95)] for m, g in ref.groupby("method")}
    rows = [dict(method=m, lists=int(g.lists.iloc[0]), max_list=int(g.max_list.iloc[0]),
                 imbalance=float(g.imbalance.iloc[0]), cost90=base[m][0], cost95=base[m][1])
            for m, g in ref.groupby("method")]
    for M, a in ((1, 0.5), (3, 0.5), (3, 1.0)):
        Xm = np.ascontiguousarray(contract(X, G, M, a, use_lift=True))
        lab = LiftClust(move=0, n_clusters=1024).fit(Xm, neighbors=lc.knn_graph(Xm, 48, method="nndescent")).labels_
        kk = lab.max() + 1
        C = np.zeros((kk, X.shape[1]))
        np.add.at(C, lab, X)
        C = (C / np.bincount(lab, minlength=kk)[:, None]).astype(np.float32)
        ev = pd.DataFrame(evaluate(xb, xq, gt, C))
        rows.append(dict(method=f"contract M{M} a{a:g}", lists=kk, max_list=int(ev.max_list.iloc[0]),
                         imbalance=float(ev.imbalance.iloc[0]), cost90=cost_at(ev, 0.90), cost95=cost_at(ev, 0.95)))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows).set_index("method")
    km = df.loc["k-means"]
    df["x k-means 0.90"], df["x k-means 0.95"] = df.cost90 / km.cost90, df.cost95 / km.cost95
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
