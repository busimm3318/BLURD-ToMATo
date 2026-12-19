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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/blur_rings-dark.png">
  <img alt="Two rings in 32 dimensions: ToMATo splits them wrongly (ARI 0.01); after two blur rounds BLURD ToMATo finds them (ARI 0.99); the 30 noise coordinates shrink from spread 0.100 to 0.013" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/blur_rings-light.png">
</picture>

*Two rings in 32 dimensions: the first 2 carry the rings, the other 30 are Gaussian noise (sd 0.1). The rings look
clear in their own two coordinates, but the noise mixes the neighbour lists, and ToMATo splits the data wrongly.
Two blur rounds shrink the noise coordinates about 8 times, and on the rebuilt graph BLURD ToMATo finds the rings.*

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

FAISS and PyNNDescent are both required, although one run uses at most one of them. They build the graphs of the
evaluated pipeline: FAISS below 20,000 points, NN-descent from 20,000. With them installed, the package reproduces
the evaluated results exactly. This is an early release (0.1, alpha), and the API may still change.

To run a one-minute check on synthetic data, install `blurd-tomato[bench]` and run
`python benchmarks/benchmark.py` from a clone of this repository.

## Input

- **Distance.** Neighbours are found by Euclidean distance; there is no `metric` option.
- **Scale.** Scale features measured in very different units first, for example with scikit-learn's
  `StandardScaler`. Otherwise the feature with the largest spread decides the neighbours.
- **Cosine similarity.** L2-normalise the rows first. For unit vectors
  $`\lVert a - b \rVert^2 = 2 - 2 \cos(a, b)`$, so the neighbours are the same as by cosine similarity.
- **Duplicates** are allowed, but many exact copies fill the neighbour lists and narrow the neighbourhood. In 2-D
  data this can split clusters: two moons with every point tripled fell from ARI 1.0 to 0.65. There, cluster the
  distinct rows (`np.unique(X, axis=0, return_inverse=True)`) and map the labels back.
- **NaN and infinite values** are rejected.

## Where it is ahead, level and behind

**In short.**

- **Ahead:** when curved clusters such as two moons carry noise coordinates, when clusters lie close together or
  differ in size, and on handwritten digits.
- **Level:** on easy shapes and on hard image sets. On large noisy shapes it is level with kNN-smoothing → ToMATo
  and far ahead of the established methods.
- **Behind:** on Gaussian blobs, single-cell data, photos of turning objects, and clusters of unequal spread or
  density.

The figure puts every test of this repository on one scale.

- **Rows.** Each row is one kind of data. Its value is the mean ARI over that row's data sets (1 = the true clusters;
  the count is in brackets).
- **Groups.** Rows are grouped by BLURD ToMATo's distance to the best other method on the same data.
- **Comparison.** The other methods are the established ones (ToMATo, k-means, spectral clustering and HDBSCAN) and
  kNN-smoothing → ToMATo: the same pipeline with kNN-smoothing (Wagner et al. 2017) in place of the blur.
- **Number of clusters.** Every method except HDBSCAN was given the true number of clusters. HDBSCAN got the better
  of two settings, chosen by ARI, which favours it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/overview-dark.png">
  <img alt="Nineteen kinds of data in three groups. Ahead: noisy two moons, close clusters, unequal sizes, handwritten digits. Level: easy shapes, large noisy shapes, two noisy circles, stretched blobs and three hard image sets. Behind: Gaussian blobs (k-means), single-cell RNA-seq and make_classification (spectral clustering), object photos, Pendigits and Letter (HDBSCAN), and unequal spreads or densities (kNN-smoothing)" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/overview-light.png">
</picture>

*The rows come from four tests. All four are described in full, with their own figures, in
[docs/evaluation.md](https://github.com/busimm3318/BLURD-ToMATo/blob/main/docs/evaluation.md).*

- *The 60 confirmation sets of the research record: pre-registered.*
- *Five one-factor sweeps against kNN-smoothing → ToMATo and plain ToMATo, with 20 sets per row: the direction of
  each was pre-registered.*
- *Eight labelled real image and feature sets: predictions pre-registered.*
- *Twelve large noisy shapes under a time limit: descriptive.*

### Ahead

- **Curved clusters with noise coordinates.**
  - Two moons in 8 to 64 dimensions with Gaussian noise coordinates: 0.96, against 0.83 for kNN-smoothing → ToMATo
    and 0.81 for spectral clustering.
  - With strong noise (sd 0.25, 64 dimensions): 0.66 against 0.30.
  - The blur shrinks the noise coordinates before the graph is built again.
- **Clusters close together.** At a centre distance of 4 cluster sds: 0.84 against 0.56. BLURD ToMATo was better on
  all 20 sets. Its blur does not average across a gap wider than its radius; kNN-smoothing does.
- **Clusters of unequal size.** At a size ratio of 16: 0.91 against 0.77. Plain ToMATo fails here (ARI 0).
- **Handwritten digits.**
  - On 14,000-point subsets of MNIST and EMNIST digits: 0.59 against 0.51.
  - On the whole sets it reached 0.67 (MNIST, 70,000 points) and 0.90 (EMNIST, 280,000 points). No other method
    passed 0.56 on either.
- **Speed.** On large noisy shapes BLURD ToMATo is ahead of every established method once the time limit per set is
  about twice plain ToMATo's time.
  - Given 100 s, the established methods reached at most 0.53. BLURD ToMATo reached 0.997, in a median 1.7 times
    plain ToMATo's time.
  - kNN-smoothing → ToMATo is about 15 % faster and nearly as accurate (0.98), so it leads for limits between about
    1.5 and 10 s.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/time_budget-dark.png">
  <img alt="Mean ARI reached within a time limit per data set on noisy shapes, small and large: BLURD ToMATo passes ToMATo, spectral clustering, HDBSCAN and k-means once the limit is about twice plain ToMATo's time, and stays ahead; it ends at 0.84 on the small sets and 0.997 on the large ones" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/time_budget-light.png">
</picture>

*Accuracy reached within a time limit per data set. A run that does not finish within the limit scores 0.*

### Level

- **Easy shapes.** Moons and circles in 2-D, or without noise coordinates: every method is near 1.
- **Large noisy shapes** (20,000 to 100,000 points).
  - BLURD ToMATo scored 0.997 and kNN-smoothing → ToMATo 0.98.
  - Every established method was far behind. The best was plain ToMATo at 0.53; HDBSCAN did not finish 6 of the 12
    within 100 s.
- **Two circles with noise coordinates.** BLURD ToMATo had the highest score, but only 0.40.
- **Stretched Gaussian blobs.** 0.80, as for spectral clustering.
- **Hard image sets.** On Fashion-MNIST, EMNIST letters and KMNIST the mean of every method stayed below
  0.3.
  - KMNIST was the one real set that met all five conditions BLURD ToMATo should suit, and the prediction for it
    failed.
  - On the whole set BLURD ToMATo scored 0.01 against 0.09 for plain ToMATo. One cluster took 91 % of the points: the
    classes do not sit on separate density peaks.

### Behind, and what to use instead

- **Gaussian blobs: use k-means.** 0.45 against 0.72 over 11 sets of up to 100,000 points. On 100,000 points in 32
  dimensions, BLURD ToMATo scored 0.28 and k-means 0.87.
- **Single-cell RNA-seq and `make_classification`: use spectral clustering.** 0.65 against 0.81 on 13 single-cell
  sets, and 0.83 against 0.92 on 4 `make_classification` sets.
- **Photos of turning objects, Pendigits and Letter: HDBSCAN was better.** 0.46 against 0.72 on COIL-20 and COIL-100.
  0.40 against 0.48 on Pendigits and Letter. HDBSCAN's setting was chosen by looking at the labels.
- **Clusters of unequal spread or density: use kNN-smoothing → ToMATo.**
  - At a spread ratio of 4: 0.63 against 0.88.
  - On two circles whose inner circle is denser: 0.38 against 0.74.
  - BLURD ToMATo's single radius barely moves the points of a wide cluster.
  - kNN-smoothing → ToMATo is not part of the package. `benchmarks/time_budget.py` has it as `knn_smoothing_tomato`.
- **Too few points per cluster.** Every method failed when a cluster had fewer points than about the neighbour count
  (48).

## How it works

1. **Graph.** Find the m = 48 nearest neighbours of every point. The search uses a KD-tree up to 3 dimensions, exact
   FAISS search below 20,000 points, and NN-descent (PyNNDescent) from 20,000 points.
2. **Blur.** Let r be the median distance to the 24th neighbour. In each of 2 rounds, every point moves to the mean of
   itself and those of its listed neighbours that are closer than r.
3. **Regraph.** Find the 48 nearest neighbours again, now among the blurred points.
4. **Merge.** Run ToMATo on the height log(mean neighbour distance). It keeps the k most persistent clusters, or,
   without k, cuts at the largest gap of the persistence values.

Why each step is there (from the ablations in the research record):

- **The merge must use the rebuilt graph.** Merging on the first graph failed: its edges between clusters survive
  the blur.
- **The blur must be short.** More blurring collapses thin shapes (figure below).
- **A plain flat kernel is enough.** A height-filtered variant was no better (−0.016 ARI). The plain kernel also
  beat kNN-smoothing in the same pipeline (+0.049 ARI, 95 % interval [+0.013, +0.093]).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/rounds-dark.png">
  <img alt="Mean ARI and time against blur rounds on the 60 confirmation sets: +0.12 from the first round, +0.03 from the second, then a decline; time about 2x plain ToMATo from the first round on" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/rounds-light.png">
</picture>

*Accuracy and time against the number of blur rounds on the 60 confirmation sets (not pre-registered).*

- **Accuracy:** the first round adds +0.12 mean ARI and the second +0.03. After that the mean falls, because thin
  shapes collapse, although the large and blob sets keep gaining a little.
- **Time:** it jumps once, to about twice plain ToMATo, for the rebuilt graph. Each further round adds about 3 % of
  ToMATo's time.

## The method in formulas

**Notation.**

- $`x_1, \dots, x_n \in \mathbb{R}^D`$ are the points.
- $`N(i)`$ holds the indices of the $`m`$ nearest neighbours of point $`i`$ (default $`m = 48`$).

**Shared by both methods: the ToMATo merge** (Chazal et al. 2013). It runs on points $`y_i`$ and a neighbour graph
$`N'(i)`$. The density estimate is the inverse mean neighbour distance:

```math
\hat f_i = \Big( \frac{1}{m} \sum_{j \in N'(i)} \lVert y_i - y_j \rVert \Big)^{-1}
```

Points are taken in decreasing $`\hat f`$. Each point joins the cluster of its densest neighbour that is denser than
itself, or starts a new cluster if there is none:

```math
g(i) = \arg\max_{j \in N'(i),\ \hat f_j > \hat f_i} \hat f_j
```

When point $`i`$ connects two clusters with peaks $`p`$ and $`q`$, $`\hat f_p > \hat f_q`$, the cluster of $`q`$
merges into that of $`p`$ with persistence

```math
\pi_q = \log \hat f_q - \log \hat f_i .
```

The $`k`$ peaks with the largest persistence are kept. The ToMATo paper states this as keeping the peaks with
$`\pi \ge \tau`$.

**Different: which points and which graph the merge gets.**

| | ToMATo | BLURD ToMATo |
|---|---|---|
| points $`y_i`$ | $`x_i`$ | $`x_i^{(2)}`$, the points after two blur rounds |
| graph $`N'(i)`$ | $`N(i)`$, the input graph | the $`m`$ nearest neighbours of $`y_i`$, built again |

**The blur** (BLURD ToMATo only). Set $`x^{(0)} = x`$, and let $`r`$ be the median distance to the $`(m/2)`$-th
neighbour. For $`t = 0, 1`$:

```math
x_i^{(t+1)} = \frac{1}{\lvert S_i^{(t)} \rvert} \sum_{j \in S_i^{(t)}} x_j^{(t)},
\qquad
S_i^{(t)} = \{i\} \cup \{\, j \in N(i) : \lVert x_i^{(t)} - x_j^{(t)} \rVert < r \,\}
```

This is the blurring mean shift of Cheng (1995) with a flat kernel, restricted three ways:

```math
\underbrace{x_i^{(t+1)} = \frac{\sum_{j} K\big(\lVert x_i^{(t)} - x_j^{(t)} \rVert\big)\, x_j^{(t)}}{\sum_{j} K\big(\lVert x_i^{(t)} - x_j^{(t)} \rVert\big)}}_{\text{blurring mean shift: all } j,\ \text{until convergence}}
\qquad\longrightarrow\qquad
\underbrace{x_i^{(t+1)} = \frac{1}{\lvert S_i^{(t)} \rvert} \sum_{j \in S_i^{(t)}} x_j^{(t)}}_{\text{BLURD: } j \in \{i\} \cup N(i)\ \text{within}\ r,\ \ t = 0, 1}
```

- **Candidates:** only the input's own neighbour lists $`N(i)`$, not all points.
- **Kernel:** flat, with radius $`r`$ fixed from the input.
- **Rounds:** two, instead of running to convergence. Run to convergence, every cluster collapses to a point.

The `step` parameter $`\alpha`$ generalises the update to
$`x_i^{(t+1)} = x_i^{(t)} + \alpha\,\big(\text{mean}_{S_i^{(t)}} - x_i^{(t)}\big)`$; the default is $`\alpha = 1`$.

## Limits of the evaluation

- **The true number of clusters was given** to every method except HDBSCAN. Without it, on the 89 research sets below 20,000 points
  (`benchmarks/unknown_k.py`, not pre-registered):
  - BLURD ToMATo with its automatic k reached a mean ARI of 0.675, against 0.737 with the true k.
  - HDBSCAN, given the best of four settings by looking at the true labels, reached 0.631. The difference, +0.045
    [−0.027, +0.118], is not clear.
  - BLURD ToMATo was ahead on shapes (0.82 against 0.75) and blobs (0.54 against 0.36), and behind on the real sets
    (0.48 against 0.67).
  - Each found the true k in about half of the sets: 49 and 50 of 89.
- **The synthetic data come from the same families.** Development and confirmation used the same generators (moons,
  circles, scikit-learn blobs), with new seeds and settings but no new families. The real data are 14 sets, 13 of
  them single-cell RNA-seq. Image and feature data were tested only in the
  separate real-data test (section 4 of [docs/evaluation.md](https://github.com/busimm3318/BLURD-ToMATo/blob/main/docs/evaluation.md)).
- **The tuning was not equal.** BLURD ToMATo's two settings (rounds, step) were chosen on the development sets.
  Spectral clustering and k-means ran with fixed common settings. HDBSCAN got the better of two settings by ARI, a
  choice in its favour.
- **Some results were reused.** On the 14 real and 6 large sets, the other methods' results come from an earlier
  study of the record (same data and code), and these 20 sets had been seen before.
- **Times depend on the machine.** They are wall-clock times in a cloud container; the time-limit benchmark used 4
  cores.

## API

```python
BlurdToMATo(n_clusters=None, n_neighbors=48, rounds=2, step=1.0, graph="auto")
```

**Parameters.**

- `n_clusters`: number of clusters. `None` uses the largest-gap rule. Each separate piece of the neighbour graph
  stays its own cluster, so you get more than k clusters when the graph has more than k pieces (with a warning).
- `n_neighbors`: size m of the neighbour lists, clipped to n − 1.
- `rounds`: blur rounds. `0` gives plain ToMATo on the m-NN graph.
- `step`: the share of the way to the neighbour mean moved in each round.
- `graph`: `"auto"`, `"kdtree"`, `"exact"` or `"nndescent"`.

**Attributes after `fit(X)`.**

- `labels_`: cluster labels 0 … K−1.
- `representatives_`: the index of each cluster's densest point.
- `blurred_`: the moved points.
- `heights_`: the log mean neighbour distance after the blur; low means dense.
- `persistence_`: one row (height, persistence) per local minimum, most persistent first. `inf` marks the deepest
  minimum of each separate piece of the graph.
- `n_pieces_`: the number of connected components of the graph.
- `radius_`: the blur radius r.
- `neighbors_`: the (distances, indices) of the rebuilt graph.
- `n_neighbors_`, `graph_`: the values actually used.

**Choosing k.** Give `n_clusters` when you know it; the evaluation always did. Without it, the cut is at the
largest gap of the persistence values. That found the true k in 52 of the 94 research sets: the 34 development sets
plus the 60 confirmation sets. `persistence_` holds the diagram if you want to choose k yourself.

`blurd_tomato(X, n_clusters=None, **kwargs)` returns the labels directly. The building blocks `knn_graph`, `blur`,
`merge` and `reference_radius` are exported too.

## Origin and credits

BLURD ToMATo came out of the LiftClust research project. The full record keeps every pre-registration, deviation
and failed prediction. It is in [`docs/results.md` at commit
`e8abbd5`](https://github.com/busimm3318/BLURD-ToMATo/blob/e8abbd5/docs/results.md), sections 16.7–16.10. The
package reproduces that pipeline (`experiments/fast_plain.py`, 2 rounds, full step): version 0.1.0 label for label
on all 94 sets of the record.

Version 0.1.1 fixes a bug that the research pipeline had too: a point could be listed as its own neighbour when
points coincide, which the blur can cause in 2-D data. The fix changes the labels on 18 of the 94 sets, mostly
slightly; the mean ARI over the 60 confirmation sets moves from 0.7275 to 0.7271. On one 2-D development set, two
density peaks with almost equal persistence (1.01 and 0.98) swap places, and its ARI falls from 0.99 to 0.01.

Each test is described on its own in [docs/evaluation.md](https://github.com/busimm3318/BLURD-ToMATo/blob/main/docs/evaluation.md). The figures are drawn by
`benchmarks/figures.py` from the CSV files in `benchmarks/results/`. The blur-round sweep is
`benchmarks/rounds_sweep.py`, and the time-limit benchmark on large data is `benchmarks/time_budget.py`.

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
