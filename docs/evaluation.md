# BLURD ToMATo: the tests in detail

[README](https://github.com/busimm3318/BLURD-ToMATo/blob/main/README.md) · [한국어](https://github.com/busimm3318/BLURD-ToMATo/blob/main/docs/evaluation.ko.md)

The README sums these tests up in one figure, grouped by where BLURD ToMATo is ahead, level and behind. This page
gives each test on its own, with its design and figures:

1. a time limit on noisy shapes (descriptive);
2. five one-factor sweeps against kNN-smoothing → ToMATo (directions pre-registered);
3. the 60 confirmation sets of the research record (pre-registered);
4. eight labelled real image and feature sets (predictions pre-registered).

## 1. A time limit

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
  it leads for limits between about 1.5 and 10 s on the large sets. Section 2 shows where the two differ.

## 2. BLURD ToMATo or kNN-smoothing → ToMATo?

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

On the real image and feature data of section 4, BLURD ToMATo beat kNN-smoothing in 29 of 33 runs.
kNN-smoothing was ahead in the other 4: COIL-100 (by 0.001), Letter, one Fashion-MNIST subset and the whole
KMNIST set.

## 3. The 60 confirmation sets

All criteria were written down and committed before the confirmation runs. The settings (2 rounds, full step) were
chosen on 34 separate development sets. Every method except HDBSCAN was given the true number of clusters. The
results were measured with the research pipeline, which version 0.1.0 reproduces exactly; version 0.1.1 changes the
mean over the 60 sets from 0.7275 to 0.7271 (see *Origin and credits* in the README).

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

## 4. Real image and feature data, chosen by their conditions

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
