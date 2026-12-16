import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from liftclust import LiftClust, LiftStream, knn_graph, lift_cluster, merge, n_minima, reference_radius
from liftclust.datasets import gmm


def test_moons_separated():
    # the final design of version 1 (move = 0) separates two moons; the official design does not (section 15.4)
    X, y = make_moons(3000, noise=0.06, random_state=0)
    lab = LiftClust(n_clusters=2, move=0).fit_predict(X)
    assert adjusted_rand_score(y, lab) > 0.99


def test_exactly_k_clusters():
    X, _, _ = gmm(4000, 2, 6, sep=3.0, seed=1)
    for k in (2, 4, 6, 9):
        labels, reps, _ = lift_cluster(X, k)
        assert len(reps) == k
        assert set(np.unique(labels)) == set(range(k))


def test_estimator_matches_function():
    X, _, _ = gmm(3000, 3, 5, sep=5.0, seed=2)
    labels, reps, z = lift_cluster(X, 5)
    est = LiftClust(n_clusters=5, n_neighbors=32, n_steps=20, blade=0, graph="exact", move=0).fit(X)   # development
    assert np.array_equal(est.labels_, labels)
    assert np.array_equal(est.representatives_, reps)
    assert np.allclose(est.heights_, z)
    # representatives are the lowest element of their cluster
    for c, r in enumerate(reps):
        assert z[r] == z[labels == c].min()


def test_no_k_never_mixes_separated_groups():
    # without k the gap rule may over-split a Gaussian blob (documented), but never merges separated ones
    X, y = make_blobs(3000, centers=[(-10, 0), (0, 0), (10, 0)], cluster_std=1.0, random_state=0)
    lab = LiftClust().fit_predict(X)
    assert len(np.unique(lab)) >= 3
    for c in np.unique(lab):
        assert np.bincount(y[lab == c]).max() / (lab == c).sum() > 0.99


def test_shaving_marks_noise():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.5, (2000, 2)), rng.uniform(-8, 8, (300, 2))])
    lab = LiftClust(n_clusters=1, shave=0.2, move=0).fit_predict(X)
    assert (lab == -1).sum() > 100
    assert (lab[:2000] == 0).mean() > 0.95


def test_merge_and_minima():
    X, _, _ = gmm(2000, 2, 4, sep=6.0, seed=3)
    D, I = knn_graph(X)
    assert D.shape == I.shape == (2000, 32)
    assert not (I == np.arange(2000)[:, None]).any()
    z = np.log(D.mean(1))
    assert n_minima(z, I, D.mean(1)) >= 4
    labels, reps = merge(z, I, 4)
    assert len(reps) == 4
    assert reference_radius(D) > 0


def test_kdtree_graph_matches_exact():
    X, _, _ = gmm(3000, 3, 5, sep=4.0, seed=6)
    De, Ie = knn_graph(X)
    Dk, Ik = knn_graph(X, method="kdtree")
    assert np.allclose(De, Dk, rtol=1e-4, atol=1e-5)
    same = np.mean([len(np.intersect1d(Ie[i], Ik[i])) for i in range(len(X))])
    assert same > 31.9


@pytest.mark.parametrize("method", ["hnsw"])
def test_approximate_graph_close_to_exact(method):
    X, _, _ = gmm(3000, 8, 10, sep=3.0, seed=4)
    De, Ie = knn_graph(X)
    Da, Ia = knn_graph(X, method=method)
    recall = np.mean([len(np.intersect1d(Ie[i], Ia[i])) / 32 for i in range(len(X))])
    assert recall > 0.95


@pytest.mark.parametrize("engine", ["faiss", "kdtree"])
def test_stream_window(engine):
    rng = np.random.default_rng(0)
    centers = np.array([[-6.0, 0.0], [6.0, 0.0]])
    s = LiftStream(engine=engine)
    for t in range(6):
        lab = rng.integers(2, size=500)
        Xb = centers[lab] + rng.normal(size=(500, 2))
        labels = s.update(Xb, t, 2, expire_before=t - 2)
        assert len(labels) == len(s.P) <= 1500
        assert set(np.unique(labels[labels >= 0])) == {0, 1}


def test_gmm_deterministic():
    a = gmm(1000, 4, 3, seed=7)[0]
    b = gmm(1000, 4, 3, seed=7)[0]
    assert np.array_equal(a, b)


def test_steps_for_dimension():
    from liftclust import steps_for

    assert [steps_for(d) for d in (1, 2, 8, 32, 64, 128, 1024)] == [80, 80, 26, 5, 2, 1, 1]


def test_final_design_matches_the_scored_pipeline():
    # move = 0 reproduces what experiments/lift_design.py scored (m 48, T(d), blade 0.5, exact graph)
    from experiments.lift_blade_grid import bladed
    from experiments.lift_downhill import lift_path
    from liftclust import steps_for

    X, y, _ = gmm(3000, 8, 6, sep=2.0, seed=4)
    est = LiftClust(n_clusters=6, graph="exact", move=0).fit(X)
    assert (est.n_neighbors_, est.n_steps_) == (48, steps_for(8))
    D, I = knn_graph(X, 48)
    r = reference_radius(D)
    z = lift_path(D, I, r, 0.05, steps=steps_for(8))[-1]
    (_, _), (lab, rep), _ = bladed(X, z, I, 6, D.mean(1), r)
    assert np.array_equal(est.labels_, lab)
    assert np.array_equal(est.representatives_, rep)


def test_auto_graph_and_small_n():
    from liftclust import auto_graph

    assert auto_graph(1000, 2) == "kdtree" and auto_graph(1000, 8) == "exact" and auto_graph(300_000, 8) == "nndescent"
    X, _ = make_blobs(40, centers=2, random_state=0)
    est = LiftClust(n_clusters=2).fit(X)                      # n - 1 < 48 neighbours: runs, with m = n - 1
    assert est.n_neighbors_ == 39 and 1 <= len(est.representatives_) <= 2   # fewer basins than k is documented


def test_official_design_matches_the_scored_pipeline():
    # the estimator's defaults (move, then project; section 15.7) reproduce what experiments/lift_project.py scored
    # as "move + project (axis per step, alpha 0.5)"
    from experiments.lift_project import cluster

    for d, k, seed in ((8, 6, 4), (32, 5, 2)):
        X, _, _ = gmm(3000, d, k, sep=2.0, seed=seed)
        X = np.ascontiguousarray(X, dtype=np.float64)
        est = LiftClust(n_clusters=k, graph="exact").fit(X)
        ref = cluster(X, k, "move + project (axis per step, alpha 0.5)", knn_graph(X, 48))
        assert np.array_equal(est.labels_, ref)
        assert est.moved_.shape == X.shape and not np.allclose(est.moved_, X)
    assert LiftClust(n_clusters=2, move=0).fit(X).moved_ is not None
