# Changelog

## Unreleased

- README: the results are now grouped by where BLURD ToMATo is ahead, level and behind, in one overview figure
  over all tests (`overview` in `benchmarks/figures.py`). Each test is described on its own in `docs/evaluation.md`
  (and `docs/evaluation.ko.md`).
- README: a pre-registered test on eight labelled real data sets (image pixels and features), chosen by measured
  conditions, against kNN-smoothing -> ToMATo, plain ToMATo and HDBSCAN (`benchmarks/real_data.py`). The prediction
  for the one set with all five conditions (KMNIST) failed; the one for MNIST and EMNIST digits held.

## 0.1.1 (2026-12-19)

- Fix: with duplicate points, a point could appear in its own neighbour list. The neighbour search assumed that each
  point comes first among its own results. Duplicates at distance 0 can come before it, and then the last true
  neighbour was dropped instead of the point. The point is now removed wherever it stands, for all three graph
  builders.
- Parameter checks: `n_clusters` (None or 1 to n), `n_neighbors` (integer >= 2), `rounds` (integer >= 0), `step`
  (in (0, 1]) and `graph` raise `ValueError` when out of range.
- Tests for duplicate points, identical points and invalid parameters.
- README: where BLURD ToMATo and kNN-smoothing -> ToMATo differ (five pre-registered one-factor sweeps,
  `benchmarks/denoiser_contrast.py`).
- README: input notes (Euclidean distance, scaling, cosine similarity), limits of the evaluation, accuracy without
  the true k, a time-limit benchmark on large noisy shapes, figures in place of tables.

## 0.1.0 (2026-12-18)

First release.

- `BlurdToMATo` estimator (`fit`, `fit_predict`) and the `blurd_tomato` function: 48-NN graph, two rounds of
  flat-kernel blurring mean shift, rebuilt graph, ToMATo merge.
- With `n_clusters` given, the labels are identical to the evaluated research pipeline on all 94 sets of the
  research record.
- Without `n_clusters`, the cut is at the largest gap of the persistence values. Each separate piece of the neighbour
  graph now counts as persisting to the top of the heights, so a disconnected graph no longer gets an extra noise
  cluster. This found the true k in 52 of 94 research sets, against 43 for the plain rule. The rule is unchanged on
  connected graphs.
- A warning when the neighbour graph has more separate pieces than `n_clusters`.
- `persistence_` (the persistence diagram) and `n_pieces_` attributes.
- Input checks: 2-D array, at least 3 rows, finite values.
