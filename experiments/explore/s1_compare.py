"""Exploration: the 54 held-out synthetic sets of section 12.1 (development data by now), the variants of section 15.4
next to standard methods. Not a test: "move + project" is the best of six candidates chosen on these same sets.
HDBSCAN (min_cluster_size n / 2k, noise reassigned) scored 0.000 on the four 24-D sets it ran on (0.005 on average at
12-D) and took minutes per run, so it is not run from 24-D up (the four 24-D rows finished before that change keep it).

    python experiments/explore/s1_compare.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments import lift_cluster as lc  # noqa: E402
from experiments import lift_dim as ld  # noqa: E402
from experiments import neck  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "s1_compare.csv")


def main():
    from sklearn.cluster import KMeans, SpectralClustering
    from sklearn.mixture import GaussianMixture

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    old = pd.read_csv(OUT) if os.path.exists(OUT) else None
    rows = old.to_dict("records") if old is not None else []
    done = set(old.data) if old is not None else set()
    for d in ld.D_CHECK:
        for level in ld.LEVELS:
            for seed in ld.SEEDS_CHECK:
                name = f"d{d}-{level}-{seed}"
                if name in done:
                    continue
                X, y, s, bayes = ld.make(d, level, seed)
                k = ld.K
                res = {"Bayes (true means)": bayes}
                t0 = time.time()
                res["k-means"] = lc.scores(y, KMeans(k, n_init=10, random_state=0).fit_predict(X))[0]
                res["GMM"] = lc.scores(y, GaussianMixture(k, covariance_type="full" if d <= 50 else "diag",
                                                          random_state=0).fit(X).predict(X))[0]
                res["spectral"] = lc.scores(y, SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                                  assign_labels="cluster_qr", random_state=0)
                                            .fit_predict(X))[0]
                D, I = lc.knn_graph(X, 48)
                res["ToMATo"] = lc.scores(y, lc.merge(np.log(D.mean(1) + 1e-300), I, k)[0])[0]
                if d < 24:                       # 0.000 on the four 24-D sets it ran on, minutes per run
                    res["HDBSCAN (n/2k)"] = lc.scores(y, neck._hdbscan(X, max(5, len(X) // (2 * k))))[0]
                for c, v in res.items():
                    rows.append(dict(data=name, d=d, level=level, seed=seed, method=c, ari=v))
                print(name, f"{time.time() - t0:.0f}s", {c: round(v, 3) for c, v in res.items()}, flush=True)
                pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
