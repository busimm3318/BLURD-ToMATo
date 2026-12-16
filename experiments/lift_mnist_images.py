"""MNIST as LiftClust (the final design) divides it, shown as images (figures 27 and 28; illustration, no criterion).

Figure 27: the 70,000 MNIST digits in the 50-dimensional PCA space of section 3 (`mnist50`), k = 10. Each row is one
cluster, largest first: its representative (the lowest element), 15 random members, and the share of every true digit.
Figure 28: the IVF cells of section 16's follow-up (seed-0 training sample of MNIST-784, 1,024 cells asked): the
largest cells with random members.

Run on one thread (OMP, BLAS, numba, FAISS) while the GloVe-200 IVF runs of experiments/ivf_when.py were in progress,
to disturb their timing as little as possible.

    python -m experiments.lift_mnist_images
"""
from __future__ import annotations

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402

from experiments import lift_cluster as lc  # noqa: E402


def raw_mnist():
    from sklearn import datasets as skd

    m = skd.fetch_openml("mnist_784", version=1, data_home=os.path.join(lc.DATA, "sklearn"), as_frame=False,
                         parser="liac-arff")
    return m.data.astype(np.float32) / 255.0, m.target.astype(int)


def _tile(images, n, size=28, pad=2, value=1.0):
    """n images side by side in one array (missing slots left blank)."""
    row = np.full((size, n * (size + pad) - pad), value, dtype=np.float32)
    for i, im in enumerate(images[:n]):
        row[:, i * (size + pad):i * (size + pad) + size] = 1.0 - im.reshape(size, size)   # dark ink on light
    return row


def main():
    import faiss
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from experiments.common import FIG, INK, INK2, SERIES, SURFACE, korean_font, prefix
    from liftclust import LiftClust

    faiss.omp_set_num_threads(1)
    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    rng = np.random.default_rng(0)

    # ---------------------------------------------------------------- figure 27: k = 10 on mnist50
    X50, y = lc.dataset("mnist50")
    imgs, y_raw = raw_mnist()
    assert np.array_equal(y, y_raw)
    est = LiftClust(move=0, n_clusters=10).fit(np.ascontiguousarray(X50, dtype=np.float64))
    lab, reps = est.labels_, est.representatives_
    ari = lc.scores(y, lab)[0]
    order = np.argsort(-np.bincount(lab))
    n_show = 15
    fig = plt.figure(figsize=(13.5, 9.6))
    gs = fig.add_gridspec(len(order), 2, width_ratios=[3.3, 1.25], wspace=0.04, hspace=0.25)
    for r, c in enumerate(order):
        members = np.flatnonzero(lab == c)
        pick = rng.choice(members[members != reps[c]], size=min(n_show, len(members) - 1), replace=False)
        ax = fig.add_subplot(gs[r, 0])
        rep_tile = _tile(imgs[[reps[c]]], 1)
        gap = np.full((28, 10), 1.0, dtype=np.float32)
        ax.imshow(np.hstack([rep_tile, gap, _tile(imgs[pick], n_show)]), cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.add_patch(plt.Rectangle((-1, -1), 29, 29, fill=False, edgecolor=SERIES[1], lw=2))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        share = len(members) / len(lab)
        ax.set_ylabel(f"군집 {r + 1}\n{len(members):,}개 ({share:.0%})", rotation=0, ha="right", va="center",
                      fontsize=9, color=INK2, labelpad=8)
        comp = np.bincount(y[members], minlength=10) / len(members)
        axh = fig.add_subplot(gs[r, 1])
        axh.imshow(comp[None, :], cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for dgt in range(10):
            if comp[dgt] >= 0.1:
                axh.text(dgt, 0, f"{comp[dgt]:.0%}", ha="center", va="center", fontsize=7.5,
                         color=SURFACE if comp[dgt] > 0.55 else INK)
        axh.set_yticks([])
        axh.set_xticks(range(10), [str(d) for d in range(10)] if r == len(order) - 1 else [""] * 10, fontsize=8.5,
                       color=INK2)
        axh.tick_params(length=0)
        for sp in axh.spines.values():
            sp.set_visible(False)
        if r == 0:
            axh.set_title("진짜 숫자의 비율", fontsize=10, color=INK, loc="left")
            ax.set_title("주황 테두리: 대표점(분지의 최저점)   이어서: 무작위로 뽑은 원소 15개", fontsize=10, color=INK,
                         loc="left")
    fig.suptitle(f"LiftClust가 나눈 MNIST 7만 장 (PCA 50차원, k = 10, ARI {ari:.2f}; k-means 0.41)", x=0.06, ha="left",
                 fontsize=12.5, color=INK, fontweight="bold")
    out27 = os.path.join(FIG, "fig27_mnist_clusters.png")
    fig.savefig(out27, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(out27, "ARI", round(ari, 3), "sizes", np.sort(np.bincount(lab))[::-1].tolist())

    # ---------------------------------------------------------------- figure 28: IVF cells on MNIST-784, seed 0
    xt = np.load(prefix("mnist", 0) + "-xt.npy")
    est = LiftClust(move=0, n_clusters=1024).fit(np.ascontiguousarray(xt, dtype=np.float64))
    cells = est.labels_
    sizes = np.bincount(cells)
    order = np.argsort(-sizes)
    top = 8
    fig, axes = plt.subplots(top, 1, figsize=(12.5, 7.4))
    for r, (ax, c) in enumerate(zip(axes, order[:top])):
        members = np.flatnonzero(cells == c)
        pick = rng.choice(members, size=min(20, len(members)), replace=False)
        ax.imshow(_tile(xt[pick] / 255.0, 20), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel(f"칸 {r + 1}\n{sizes[c]:,}개 ({sizes[c] / len(cells):.1%})", rotation=0, ha="right", va="center",
                      fontsize=9, color=INK2, labelpad=8)
    k_means_share = 1 / 1024
    fig.suptitle(f"IVF 칸으로 나눈 MNIST 학습 표본 {len(cells):,}장: 1,024칸을 요청했지만 {len(sizes)}칸. 가장 큰 8칸에서 "
                 f"20장씩 (k-means라면 칸 하나에 평균 {k_means_share:.1%})", x=0.02, ha="left", fontsize=11.5, color=INK,
                 fontweight="bold")
    out28 = os.path.join(FIG, "fig28_mnist_ivf_cells.png")
    fig.savefig(out28, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(out28, "cells", len(sizes), "largest shares", (np.sort(sizes)[::-1][:8] / len(cells)).round(3).tolist())


if __name__ == "__main__":
    main()
