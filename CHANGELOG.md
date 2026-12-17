# Changelog

## 0.1.0 (unreleased)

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
