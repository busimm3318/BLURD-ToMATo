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

## Where it fits: a time limit

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/time_budget-dark.png">
  <img alt="Mean ARI reached within a time limit per data set on noisy shapes, small and large: BLURD ToMATo passes ToMATo, spectral clustering, HDBSCAN and k-means once the limit is about twice plain ToMATo's time, and stays ahead; it ends at 0.84 on the small sets and 0.997 on the large ones" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/time_budget-light.png">
</picture>

*Accuracy reached within a time limit per data set, on noisy shapes: two moons or two circles whose extra
coordinates are Gaussian noise. This is the kind of data BLURD ToMATo does best on in the research record. A run
that does not finish within the limit scores 0, and HDBSCAN was stopped after 100 s. Left: the 24 shape sets of the
confirmation. Right: 12 new large sets from `benchmarks/time_budget.py` (descriptive, not pre-registered).*

If each data set must be clustered within a fixed time:

- **Very short limits**, below plain ToMATo's own run time: only k-means and part of the ToMATo runs finish, and
  k-means cannot separate these shapes (ARI 0.13).
- **About twice plain ToMATo's time or more:** BLURD ToMATo is the most accurate of the established methods, and it
  stays ahead at every longer limit. It needed a median 1.7 times ToMATo's time on the large sets (2.4 times on the
  small ones). On the large sets it reached a mean ARI of 0.997. Given 100 s, the others reached 0.53 (ToMATo), 0.42
  (spectral clustering), 0.28 (HDBSCAN, unfinished on 6 of 12 sets) and 0.13 (k-means).
- **The one close rival** is kNN-smoothing → ToMATo, the same pipeline with kNN-smoothing instead of the blur. It is
  about 15 % faster and slightly less accurate: 0.982 on the large sets, and 0.80 against 0.84 on the small ones. So
  it leads for limits between about 1.5 and 10 s on the large sets. The next section shows where the two differ.

## BLURD ToMATo or kNN-smoothing → ToMATo?

Both pipelines denoise, rebuild the graph and merge with ToMATo. They differ in which neighbours a point is
averaged with:

- **BLURD ToMATo** averages the neighbours within one radius r, the same for the whole data set. It does not average
  across a gap wider than r, but it barely moves the points of a cluster that is much more spread out than r.
- **kNN-smoothing** averages the k nearest neighbours at any distance. It smooths every cluster alike, but points
  near a boundary are averaged with the next cluster.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/denoisers-dark.png">
  <img alt="Five one-factor sweeps: BLURD ToMATo is better as clusters get closer, as their sizes grow unequal and as noise grows on two moons; kNN-smoothing is better as cluster spreads grow unequal and on two circles at moderate noise" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/denoisers-light.png">
</picture>

*Five sweeps that each change one factor, with 20 new data sets per point (`benchmarks/denoiser_contrast.py`). The
expected direction of each sweep was committed before the runs. All five held, each with a 95 % interval that
excludes 0.*

- **Choose BLURD ToMATo** in three cases:
  - clusters close together: +0.28 at a centre distance of 4 sds, better on 20 of 20 data sets;
  - cluster sizes that differ: +0.15 at a size ratio of 16;
  - strong noise coordinates: +0.36 on two moons at sd 0.25.
- **Choose kNN-smoothing → ToMATo** when clusters differ a lot in spread or density:
  - +0.25 for kNN-smoothing at a spread ratio of 4;
  - +0.36 on two circles at sd 0.1 (the inner circle is denser than the outer one).
- **Both fail** when a cluster has fewer points than about the neighbour count (48). At a size ratio of 32 the small
  clusters had 47 points, and every method scored 0.
- **Speed** depends on the size. On these 3,000-point sets kNN-smoothing took 1.27 times BLURD ToMATo's time. On the
  large sets of the time-limit benchmark it took 0.86 times.

The 60 confirmation sets of the record point the same way. The pre-registered difference was +0.049
[+0.013, +0.093] for BLURD ToMATo.
- **BLURD ToMATo's largest leads:** blob sets with many or unequal clusters (up to +0.53) and two single-cell sets
  (+0.40 and +0.19).
- **kNN-smoothing's leads:** 3 of the 4 blob sets whose clusters have different spreads (up to +0.12).

On the real image and feature data further down, BLURD ToMATo beat kNN-smoothing in 29 of 33 runs.
kNN-smoothing was ahead in the other 4: COIL-100 (by 0.001), Letter, one Fashion-MNIST subset and the whole
KMNIST set.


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

## Evaluation on 60 data sets of all kinds

All criteria were written down and committed before the confirmation runs. The settings (2 rounds, full step) were
chosen on 34 separate development sets. Every method except HDBSCAN was given the true number of clusters. The
results were measured with the research pipeline, which version 0.1.0 reproduces exactly; version 0.1.1 changes the
mean over the 60 sets from 0.7275 to 0.7271 (see *Origin and credits*).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/groups-dark.png">
  <img alt="Mean ARI of six methods in each data group: BLURD ToMATo is best on shapes and overall; k-means is best on blobs; spectral clustering is best on real data; kNN-smoothing is marginally best on the large sets" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/groups-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/methods-dark.png">
  <img alt="Mean ARI against median time per data set for six methods; BLURD ToMATo is the most accurate on all 60 sets, at a small fraction of the time of spectral clustering and HDBSCAN on the large sets" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/methods-light.png">
</picture>

The 60 confirmation sets:

- **Shapes (24):** two moons or two circles, 1,500 points, in 2, 8, 32 or 64 dimensions. The extra coordinates are
  Gaussian noise with sd 0, 0.1 or 0.2.
- **Blobs (16):** scikit-learn blobs (plain, varied, anisotropic) and `make_classification`, with 465 to 6,001 points
  in 4 to 64 dimensions.
- **Real (14):** 13 single-cell RNA-seq sets and the COIL-20 images, reduced by PCA to 50 dimensions.
- **Large (6):** shapes and blobs with 20,000 to 100,000 points in 16 to 64 dimensions.

The 40 shape and blob sets were new. The real and large sets had been used in an earlier study of the record,
though not to choose these settings; on them, the other methods' results come from that study (same data and code).

Methods:

- **Spectral clustering:** a 10-NN affinity with `cluster_qr`.
- **HDBSCAN:** the better of min_cluster_size 5 and n/2k by ARI, with noise points assigned to the nearest cluster.
- **kNN-smoothing → ToMATo:** the same pipeline with kNN-smoothing (Wagner et al. 2017) instead of the blur.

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
- On the blob and real sets, spectral clustering and k-means were more accurate.

**Choosing k.** Give `n_clusters` when you know it; the evaluation above always did. Without it, the cut is at the
largest gap of the persistence values. That found the true k in 52 of the 94 research sets: the 34 development sets
plus the 60 confirmation sets. `persistence_` holds the diagram if you want to choose k yourself.

To run a one-minute check on synthetic data, install `blurd-tomato[bench]` and run
`python benchmarks/benchmark.py` from a clone of this repository.

## Real image and feature data, chosen by their conditions

BLURD ToMATo should suit data with five conditions: a known number of clusters, non-convex clusters, coordinates
that carry only noise, clusters of similar spread, and enough points in each cluster. This test looked for large real
data with those conditions. It compared BLURD ToMATo with kNN-smoothing → ToMATo, plain ToMATo and HDBSCAN
(`benchmarks/real_data.py`). The rules for choosing the data and the predictions were committed before any of the
four methods ran.

- **Candidates.** Eight labelled sets:
  - MNIST, Fashion-MNIST, KMNIST, and the EMNIST digits and letters: pixels, reduced by PCA to 50 dimensions.
  - COIL-100: grey 32 × 32 images, reduced by PCA to 50 dimensions.
  - Pendigits and Letter: standardised features.

  No real 3-D point cloud was included. Such clouds have no noise-only coordinates, and no labelled set of separate
  objects was at hand.
- **Conditions.** They were measured from the labels and the data alone.
  - Only KMNIST met all five.
  - MNIST and EMNIST digits missed only the noise coordinates. About 25 % of their variance lies in directions with
    no class information, against the 30 % asked for.
  - The other five missed more.
- **Runs.** Sets with at least 28,000 points ran as five disjoint random subsets of 14,000 points and as a whole.
  The smaller sets ran whole only. Every method except HDBSCAN got the true number of classes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/real_data-dark.png">
  <img alt="ARI of four methods on eight real data sets: all fail on KMNIST; BLURD ToMATo is best on MNIST and EMNIST digits, reaching 0.90 on 280,000 EMNIST digits; HDBSCAN is best on COIL-100, Pendigits and Letter" src="https://raw.githubusercontent.com/busimm3318/BLURD-ToMATo/main/docs/figures/real_data-light.png">
</picture>

Results against the predictions:

- **KMNIST, with all five conditions: the prediction failed.**
  - Every method scored below 0.19.
  - BLURD ToMATo beat kNN-smoothing on all five subsets, but plain ToMATo beat it on two (by 0.001 and 0.034).
  - On the whole set BLURD ToMATo scored 0.014, behind kNN-smoothing (0.037) and plain ToMATo (0.094).
  - Why (examined afterwards): one cluster took 91 % of the points. The other nine were small, dense groups, most of
    them from a single class (up to 98 %). The classes do not sit on separate density peaks. The conditions did not
    test for that. They checked that the 10 nearest neighbours share the class (95 % do), not that a density valley
    lies between classes.
- **MNIST and EMNIST digits, with all but the noise coordinates: the prediction held.**
  - BLURD ToMATo had the highest ARI in all 12 runs.
  - Its mean ARI on the subsets was 0.58 on MNIST and 0.60 on EMNIST digits.
  - On the whole sets it reached 0.67 and 0.90. No other method passed 0.56 on either whole set.
- **COIL-100 and Pendigits, with the most unequal class spreads (29 and 2.5 times): half held.**
  - kNN-smoothing matched BLURD ToMATo on COIL-100 (0.328 against 0.327).
  - It did not match it on Pendigits (0.52 against 0.71).
  - HDBSCAN, with its setting picked by ARI, was best on both (0.66 and 0.76), and on Letter.

Not pre-registered:

- **Wins over all 33 runs.** BLURD ToMATo had a higher ARI than kNN-smoothing in 29, plain ToMATo in 29 and HDBSCAN
  in 28. Subsets of one set are not independent, so these counts are not independent tests.
- **Times on 14,000 points.** BLURD ToMATo about 1 s, kNN-smoothing about 2 s, plain ToMATo 0.5 s and HDBSCAN 8 to
  20 s.
- **Times on 70,000 points.** BLURD ToMATo 4 to 6 s and HDBSCAN 195 to 430 s.
- **Times on EMNIST digits (280,000 points).** BLURD ToMATo 20 s. HDBSCAN did not finish within 600 s.
- **Effect of size.** More points helped BLURD ToMATo only on the digits. On EMNIST digits it rose from 0.60 on
  14,000 points to 0.90 on 280,000. On KMNIST, Fashion-MNIST and EMNIST letters it fell.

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
  them single-cell RNA-seq. Image and feature data were tested only in the separate real-data test above.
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

The figures are drawn by `benchmarks/figures.py` from the CSV files in `benchmarks/results/`. The blur-round sweep is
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
