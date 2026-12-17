import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score as ari

from blurd_tomato import (
    BlurdToMATo,
    blur,
    blurd_tomato,
    knn_graph,
    merge,
    reference_radius,
)
from blurd_tomato.core import auto_graph


def noisy_circles(n=1500, extra=30, sd=0.1, seed=0):
    X, y = make_circles(n, noise=0.05, factor=0.5, random_state=seed)
    rng = np.random.default_rng(seed)
    return np.hstack([X, sd * rng.standard_normal((n, extra))]), y


def test_moons_in_the_plane():
    X, y = make_moons(1500, noise=0.08, random_state=1)
    assert ari(y, blurd_tomato(X, 2)) > 0.95


def test_blurring_rescues_rings_buried_in_noise_dimensions():
    X, y = noisy_circles()
    with_blur = ari(y, blurd_tomato(X, 2))
    without = ari(y, blurd_tomato(X, 2, rounds=0))
    assert with_blur > 0.95
    assert with_blur > without + 0.3


def test_exactly_k_clusters_and_labels_are_contiguous():
    X, _ = make_blobs(2000, n_features=8, centers=5, cluster_std=4.0, random_state=3)
    for k in (1, 2, 5, 9):
        m = BlurdToMATo(n_clusters=k).fit(X)
        assert m.n_pieces_ == 1
        assert sorted(np.unique(m.labels_)) == list(range(min(k, len(m.persistence_))))
    assert len(m.persistence_) < 9                      # fewer minima than asked for: all of them come back


def test_separate_pieces_stay_clusters_with_a_warning():
    X, y = make_blobs(2000, n_features=6, centers=3, cluster_std=0.5, center_box=(-40, 40), random_state=0)
    with pytest.warns(UserWarning, match="3 separate pieces"):
        m = BlurdToMATo(n_clusters=1).fit(X)
    assert m.n_pieces_ == 3 and ari(y, m.labels_) == 1.0


def test_without_k_the_largest_persistence_gap_finds_separated_blobs():
    X, y = make_blobs(3000, n_features=6, centers=4, cluster_std=0.6, center_box=(-30, 30), random_state=7)
    lab = blurd_tomato(X)
    assert len(np.unique(lab)) == 4
    assert ari(y, lab) > 0.99


def test_attributes_and_determinism():
    X, _ = noisy_circles(800, extra=10)
    m = BlurdToMATo(n_clusters=2).fit(X)
    assert m.labels_.shape == (800,)
    assert m.blurred_.shape == X.shape and not np.shares_memory(m.blurred_, X)
    assert m.heights_.shape == (800,)
    assert m.radius_ > 0
    P = m.persistence_
    assert P.shape[1] == 2 and np.all(np.diff(P[:, 1]) <= 0)
    assert np.isinf(P[:, 1]).sum() == m.n_pieces_ == 1
    assert m.graph_ == "exact" and m.n_neighbors_ == 48
    D, I = m.neighbors_
    assert D.shape == I.shape == (800, 48)
    for c, rep in enumerate(m.representatives_):       # every representative is its cluster's densest point
        assert m.labels_[rep] == c
        assert m.heights_[rep] == m.heights_[m.labels_ == c].min()
    assert np.array_equal(m.labels_, BlurdToMATo(n_clusters=2).fit_predict(X))


def test_small_inputs_clip_the_neighbour_count():
    X = np.random.default_rng(0).standard_normal((10, 5))
    m = BlurdToMATo(n_clusters=2).fit(X)
    assert m.n_neighbors_ == 9
    assert len(np.unique(m.labels_)) <= 2


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_rejects_non_finite_input(bad):
    X = np.random.default_rng(0).standard_normal((50, 3))
    X[4, 1] = bad
    with pytest.raises(ValueError):
        blurd_tomato(X, 2)


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        blurd_tomato(np.zeros(10), 2)
    with pytest.raises(ValueError):
        blurd_tomato(np.zeros((2, 3)), 1)


def test_auto_graph_choice():
    assert auto_graph(100_000, 3) == "kdtree"
    assert auto_graph(19_999, 4) == "exact"
    assert auto_graph(20_000, 4) == "nndescent"


@pytest.mark.parametrize("method", ["kdtree", "exact", "nndescent"])
def test_graph_builders_find_the_true_neighbours(method):
    X = np.random.default_rng(1).standard_normal((600, 3))
    D, I = knn_graph(X, 10, method=method)
    full = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(full, np.inf)
    truth = np.argsort(full, axis=1)[:, :10]
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, truth)])
    assert recall > (0.99 if method == "nndescent" else 0.999)
    assert np.all(I != np.arange(600)[:, None])
    assert np.all(np.diff(D, axis=1) >= -1e-6)


def test_unknown_graph_method():
    with pytest.raises(ValueError):
        knn_graph(np.zeros((5, 2)), 2, method="ball")


def test_blur_is_the_flat_kernel_blurring_mean_shift():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((60, 4))
    D, I = knn_graph(X, 8, method="exact")
    r = reference_radius(D)
    np.testing.assert_array_equal(blur(X, I, r, rounds=0), X)
    np.testing.assert_array_equal(blur(X, I, r, rounds=3, step=0.0), X)
    out = blur(X, I, r, rounds=1, step=0.5)
    for i in range(60):                                 # half way to the mean of i and its listed neighbours within r
        near = [q for q in I[i] if np.sum((X[i] - X[q]) ** 2) < r * r]
        mean = (X[i] + X[near].sum(0)) / (1 + len(near))
        np.testing.assert_allclose(out[i], X[i] + 0.5 * (mean - X[i]), rtol=1e-12, atol=1e-12)


def test_reference_radius_is_the_median_distance_to_the_middle_neighbour():
    D = np.arange(40, dtype=float).reshape(5, 8)
    assert reference_radius(D) == np.median(D[:, 3])


def test_merge_on_a_path_with_two_valleys():
    # heights along a path 0-1-2-3-4-5-6: valleys at 1 and 5 separated by a ridge at 3
    z = np.array([2.0, 0.0, 1.0, 3.0, 1.5, 0.5, 2.5])
    I = np.array([[1, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 5]])
    lab, reps = merge(z, I, 2)
    assert list(lab) == [0, 0, 0, 0, 1, 1, 1] or list(lab) == [0, 0, 0, 1, 1, 1, 1]
    assert set(reps) == {1, 5}
    lab1, reps1 = merge(z, I, 1)
    assert set(lab1) == {0} and list(reps1) == [1]
    lab_auto, _ = merge(z, I)
    assert len(np.unique(lab_auto)) == 2
