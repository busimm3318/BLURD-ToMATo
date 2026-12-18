# BLURD ToMATo

**BLU**rring mean shift, **R**egraph, **D**ensity merge: ToMATo clustering after a short blur.

[한국어](https://github.com/busimm3318/BLURD-ToMATo/blob/main/README.ko.md)

BLURD ToMATo is a density-based clustering method for point clouds:

1. it builds a nearest-neighbour graph,
2. moves every point twice towards the mean of its near neighbours (a short blurring mean shift),
3. builds the graph again on the moved points, and
4. merges density modes with ToMATo (persistence-based clustering).

The blur removes noise that is independent between neighbours, such as many coordinates that carry no cluster
structure. The new graph drops the edges that crossed between clusters before the blur.

```python
from blurd_tomato import BlurdToMATo

labels = BlurdToMATo(n_clusters=3).fit_predict(X)     # X: (n_samples, n_features) array
```

## Install

```bash
pip install blurd-tomato                                         # from PyPI
pip install "git+https://github.com/busimm3318/BLURD-ToMATo"     # latest main
```

You need Python 3.10 or newer. The dependencies are NumPy, Numba, SciPy, FAISS (`faiss-cpu`) and PyNNDescent. They are
tested on Linux and macOS. The first call compiles the Numba kernels, which takes a few seconds; the compiled
kernels are cached on disk.

## How it works

| step | what it does | default |
|---|---|---|
| 1. graph | m nearest neighbours of every point: a KD-tree up to 3 dimensions, exact FAISS search below 20,000 points, NN-descent (PyNNDescent) from 20,000 points | m = 48 |
| 2. blur | r = median distance to the (m/2)-th neighbour. In each round, every point moves to the mean of itself and its listed neighbours closer than r: a flat-kernel blurring mean shift on the fixed neighbour lists, stopped early | 2 rounds, full step |
| 3. regraph | the m-NN graph of the blurred points | |
| 4. merge | ToMATo on the height log(mean neighbour distance). Points are taken from the densest. Each joins the cluster of its densest neighbour already taken, and clusters that meet merge by persistence. The k most persistent clusters are kept. Without k, the cut is at the largest gap of the persistence values | |

Why each step is there (from the ablations in the research record):

- **The merge must use the rebuilt graph.** Merging on the first graph failed: its edges between clusters survive
  the blur.
- **The blur must be short.** More blurring collapses thin shapes. On the six 2-D development shapes, 2 full rounds
  scored 0.997 ARI, 3 rounds 0.813 and 5 rounds 0.315.
- **A plain flat kernel is enough.** A height-filtered variant was no better (−0.016 ARI). The plain kernel also
  beat kNN-smoothing in the same pipeline (+0.049 ARI, 95 % interval [+0.013, +0.093]).

## Evaluation

All criteria were written down and committed before the confirmation runs. The settings (2 rounds, full step) were
chosen on 34 separate development sets. The confirmation used 60 sets:

- the 40 synthetic shape and blob sets were new;
- the 14 real and 6 large sets had been used in an earlier study of the record, though not to choose these settings.
  On them, the other methods' results were taken from that study (same data and code).

Every method except HDBSCAN was given the true number of clusters. The table shows mean adjusted Rand index (ARI).

| method | shapes (24) | blobs (16) | real (14) | large (6) | all 60 | median time: small / large sets |
|---|---|---|---|---|---|---|
| **BLURD ToMATo** | **0.839** | 0.575 | 0.649 | **0.869** | **0.727** | 0.02–0.13 s / 2.2 s |
| kNN-smoothing → ToMATo | 0.801 | 0.474 | 0.617 | 0.872 | 0.678 | 0.02–0.10 s / 1.9 s |
| spectral clustering | 0.515 | 0.690 | **0.805** | 0.796 | 0.657 | 0.03–0.67 s / 20.1 s |
| ToMATo | 0.675 | 0.397 | 0.577 | 0.644 | 0.575 | 0.01–0.04 s / 1.3 s |
| HDBSCAN | 0.696 | 0.243 | 0.558 | 0.446 | 0.518 | 0.02–0.22 s / 55.8 s |
| k-means | 0.127 | **0.695** | 0.617 | 0.557 | 0.436 | 0.01–0.04 s / 1.3 s |

- **Shapes:** two moons or two circles, 1,500 points, in 2, 8, 32 or 64 dimensions. The extra coordinates are
  Gaussian noise with sd 0, 0.1 or 0.2.
- **Blobs:** scikit-learn blobs (plain, varied, anisotropic) and `make_classification`. They have 465 to 6,001
  points in 4 to 64 dimensions.
- **Real:** 13 single-cell RNA-seq sets and the COIL-20 images, reduced by PCA to 50 dimensions.
- **Large:** shapes and blobs with 20,000 to 100,000 points in 16 to 64 dimensions.
- **Settings:** spectral clustering used a 10-NN affinity with `cluster_qr`. HDBSCAN got the better of
  min_cluster_size 5 and n/2k by ARI, with noise points assigned to the nearest cluster. kNN-smoothing → ToMATo is
  the same pipeline with kNN-smoothing (Wagner et al. 2017) instead of the blur.

Pre-registered results (paired differences in mean ARI over the 60 sets, 95 % bootstrap intervals):

- Against ToMATo: **+0.153** [+0.091, +0.221] at 2.4 times ToMATo's median time.
- Against kNN-smoothing → ToMATo: **+0.049** [+0.013, +0.093].

Reported comparisons, not pre-registered:

- Against spectral clustering: +0.070, with an interval that includes 0.
- Against HDBSCAN: +0.209.
- Against k-means: +0.292.
- On the six large sets, BLURD ToMATo took a median 0.23 times spectral clustering's time and 0.05 times HDBSCAN's.

**When to use it.** It suits non-convex clusters (rings, moons, curved shapes) and data with many noisy coordinates
that carry no cluster structure. It also suits large sets where spectral clustering is slow.

**When not to.**

- On heavily overlapping Gaussian blobs, k-means is better. On 100,000 points in 32 dimensions, BLURD ToMATo scored
  0.275 and k-means 0.867.
- On the blob and real sets above, spectral clustering was more accurate.

**Choosing k.** Give `n_clusters` when you know it; the evaluation above always did. Without it, the cut is at the
largest gap of the persistence values. That found the true k in 52 of the 94 research sets: the 34 development sets
plus the 60 confirmation sets. `persistence_` holds the diagram if you want to choose k yourself.

To run a one-minute check on synthetic data, install `blurd-tomato[bench]` and run
`python benchmarks/benchmark.py` from a clone of this repository.

## API

```python
BlurdToMATo(n_clusters=None, n_neighbors=48, rounds=2, step=1.0, graph="auto")
```

| parameter | meaning |
|---|---|
| `n_clusters` | number of clusters. `None` uses the largest-gap rule. Each separate piece of the neighbour graph stays its own cluster, so you get more than k when the graph has more than k pieces (with a warning). |
| `n_neighbors` | size m of the neighbour lists. It is clipped to n − 1. |
| `rounds` | blurring rounds. `0` gives plain ToMATo on the m-NN graph. |
| `step` | share of the way to the neighbour mean moved per round. |
| `graph` | `"auto"`, `"kdtree"`, `"exact"` or `"nndescent"`. |

After `fit(X)`:

| attribute | contents |
|---|---|
| `labels_` | cluster labels 0 … K−1 |
| `representatives_` | each cluster's densest point |
| `blurred_` | the moved points |
| `heights_` | the log mean neighbour distance after the blur; low means dense |
| `persistence_` | rows of (height, persistence) for each local minimum, most persistent first. `inf` marks the deepest minimum of each separate piece. |
| `n_pieces_` | number of connected components of the graph |
| `radius_` | the blur radius r |
| `neighbors_` | the (distances, indices) of the rebuilt graph |
| `n_neighbors_`, `graph_` | the values actually used |

`blurd_tomato(X, n_clusters=None, **kwargs)` returns the labels directly. The building blocks `knn_graph`, `blur`,
`merge` and `reference_radius` are exported too.

## Origin and credits

BLURD ToMATo came out of the LiftClust research project. The full record keeps every pre-registration, deviation
and failed prediction. It is in [`docs/results.md` at commit
`e8abbd5`](https://github.com/busimm3318/BLURD-ToMATo/blob/e8abbd5/docs/results.md), sections 16.7–16.10. The
package reproduces that pipeline (`experiments/fast_plain.py`, 2 rounds, full step) label for label on all 94 sets
of the record.

None of LiftClust's own mechanisms survived. BLURD ToMATo combines known parts, and its contribution is that
combination and its evaluation:

- **ToMATo:** F. Chazal, L. J. Guibas, S. Y. Oudot, P. Skraba. *Persistence-based clustering in Riemannian
  manifolds.* Journal of the ACM 60(6), 2013.
- **Blurring mean shift:**
  - K. Fukunaga, L. Hostetler. IEEE Transactions on Information Theory, 1975.
  - Y. Cheng. *Mean shift, mode seeking, and clustering.* IEEE TPAMI, 1995.
  - M. Á. Carreira-Perpiñán. *Fast nonparametric clustering with Gaussian blurring mean-shift.* ICML 2006.
- **NN-descent:** W. Dong, M. Charikar, K. Li. WWW 2011 (via PyNNDescent).
- **FAISS:** J. Johnson, M. Douze, H. Jégou. IEEE Transactions on Big Data, 2019.

## License

Apache License 2.0. See [LICENSE](https://github.com/busimm3318/BLURD-ToMATo/blob/main/LICENSE).
