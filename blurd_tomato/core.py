"""BLURD ToMATo: BLUrring mean shift, Regraph, Density merge.

Algorithm (defaults in brackets)
    1. graph      the m nearest neighbours of every point [m = 48]: a KD-tree up to 3 dimensions, FAISS exact search
                  below 20,000 points, NN-descent (pynndescent) from 20,000 points
    2. blur       r = the median distance to the (m/2)-th neighbour. In each of R rounds [R = 2], every point moves the
                  share `step` [1, i.e. all the way] towards the mean of itself and its listed neighbours that are
                  nearer than r: a flat-kernel blurring mean shift on the fixed neighbour lists, stopped early. Noise
                  that is independent between neighbours averages out; the gaps between clusters stay, because
                  points across a gap are farther than r and do not pull
    3. regraph    the m-NN graph of the blurred points. The first graph's edges that cross between clusters are
                  dropped here; keeping them would let the merge join the clusters
    4. merge      ToMATo (Chazal, Guibas, Oudot & Skraba, J. ACM 2013) on the height log(mean neighbour distance):
                  points are taken from the densest; each joins the cluster of its densest processed neighbour, and
                  clusters meeting at a point merge by persistence. With k given, the k most persistent clusters
                  are kept; without k, the cut is at the largest gap of the persistence values
"""
from __future__ import annotations

import numbers
import warnings

import numpy as np
from numba import njit, prange

N_NEIGHBORS = 48
ROUNDS = 2
STEP = 1.0
NNDESCENT_FROM = 20_000
GRAPHS = ("auto", "kdtree", "exact", "nndescent")


# --------------------------------------------------------------------------------------------- graph

def auto_graph(n, d):
    """KD-tree up to 3 dimensions, FAISS exact search below 20,000 points, NN-descent from 20,000."""
    return "kdtree" if d <= 3 else ("exact" if n < NNDESCENT_FROM else "nndescent")


def _drop_self(D, I):
    """Remove each point from its own list of m + 1 results, wherever it stands; drop the last result if the point
    is not in its list. With duplicate points the point itself need not come first, since its duplicates are at
    distance 0 too."""
    n, m1 = I.shape
    is_self = I == np.arange(n)[:, None]
    has_self = is_self.any(axis=1)
    drop = np.where(has_self, is_self.argmax(axis=1), m1 - 1)
    keep = np.ones((n, m1), dtype=bool)
    keep[np.arange(n), drop] = False
    return D[keep].reshape(n, m1 - 1), I[keep].reshape(n, m1 - 1)


def knn_graph(X, m=N_NEIGHBORS, method="auto"):
    """(distances, indices) of the m nearest neighbours of every point, the point itself excluded.

    Distances are Euclidean. method "kdtree": scipy cKDTree on all threads (exact, float64); "exact": FAISS
    IndexFlatL2 (exact, float32 distances); "nndescent": pynndescent (approximate); "auto": see `auto_graph`."""
    X = np.asarray(X)
    if method == "auto":
        method = auto_graph(*X.shape)
    if method == "kdtree":
        from scipy.spatial import cKDTree

        X64 = np.ascontiguousarray(X, dtype=np.float64)
        D, I = _drop_self(*cKDTree(X64).query(X64, m + 1, workers=-1))
        return np.ascontiguousarray(D, dtype=np.float64), np.ascontiguousarray(I, dtype=np.int64)
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    if method == "nndescent":
        from pynndescent import NNDescent

        I, D = NNDescent(X32, n_neighbors=m + 1, random_state=0, n_jobs=-1).neighbor_graph
        D, I = _drop_self(D, I)
        return D.astype(np.float64), I.astype(np.int64)
    if method != "exact":
        raise ValueError(f"unknown graph method {method!r}")
    import faiss

    index = faiss.IndexFlatL2(X32.shape[1])
    index.add(X32)
    D, I = _drop_self(*index.search(X32, m + 1))
    return np.sqrt(np.maximum(D, 0)).astype(np.float64), I.astype(np.int64)


def reference_radius(D):
    """Median distance to the (m/2)-th neighbour."""
    return float(np.median(D[:, D.shape[1] // 2 - 1]))


# --------------------------------------------------------------------------------------------- blur

@njit(cache=True, parallel=True)
def _blur_round(x, I, r2, step, out):
    n, m = I.shape
    d = x.shape[1]
    for i in prange(n):
        cnt = 1.0
        for a in range(d):
            out[i, a] = 0.0
        for j in range(m):
            q = I[i, j]
            s = 0.0
            for a in range(d):
                t = x[i, a] - x[q, a]
                s += t * t
            if s < r2:
                cnt += 1.0
                for a in range(d):
                    out[i, a] += x[q, a]
        for a in range(d):
            mean = (x[i, a] + out[i, a]) / cnt
            out[i, a] = x[i, a] + step * (mean - x[i, a])


def blur(X, I, r, rounds=ROUNDS, step=STEP):
    """Points after `rounds` rounds of the flat-kernel blurring mean shift on the fixed lists I with radius r."""
    x = np.ascontiguousarray(X, dtype=np.float64).copy()
    I = np.ascontiguousarray(I, dtype=np.int64)
    out = np.empty_like(x)
    for _ in range(rounds):
        _blur_round(x, I, r * r, step, out)
        x, out = out, x
    return x


# --------------------------------------------------------------------------------------------- merge (ToMATo)

@njit(cache=True)
def _find(parent, a):
    root = a
    while parent[root] != root:
        root = parent[root]
    while parent[a] != root:
        nxt = parent[a]
        parent[a] = root
        a = nxt
    return root


@njit(cache=True)
def _tomato_tree(z, order, off, adj):
    """Merge tree on heights z (low = dense), points taken from the lowest up. Returns basin (the cluster root each
    point first joins), up (for a merged root, the root it merged into) and pers (its persistence; inf if never
    merged)."""
    n = len(z)
    parent = np.full(n, -1, dtype=np.int64)
    basin = np.full(n, -1, dtype=np.int64)
    up = np.full(n, -1, dtype=np.int64)
    pers = np.full(n, np.inf)
    for v in order:
        best = -1
        for e in range(off[v], off[v + 1]):
            u = adj[e]
            if parent[u] >= 0 and (best < 0 or z[u] < z[best]):
                best = u
        if best < 0:
            parent[v] = v
            basin[v] = v
            continue
        basin[v] = basin[best]
        ri = _find(parent, best)
        parent[v] = ri
        for e in range(off[v], off[v + 1]):
            u = adj[e]
            if parent[u] < 0:
                continue
            ru = _find(parent, u)
            ri = _find(parent, ri)
            if ru == ri:
                continue
            hi, lo = (ru, ri) if z[ru] > z[ri] else (ri, ru)
            parent[hi] = lo
            up[hi] = lo
            pers[hi] = z[v] - z[hi]
    return basin, up, pers


@njit(cache=True)
def _symmetric_nb(I):
    """CSR lists of the symmetrised graph, every list sorted ascending without repeats."""
    n, m = I.shape
    F = I.copy()
    for i in range(n):
        for t in range(1, m):
            v = F[i, t]
            q = t - 1
            while q >= 0 and F[i, q] > v:
                F[i, q + 1] = F[i, q]
                q -= 1
            F[i, q + 1] = v
    roff = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        for j in range(m):
            roff[I[i, j] + 1] += 1
    roff = np.cumsum(roff)
    rpos = roff[:-1].copy()
    radj = np.empty(n * m, dtype=np.int64)
    for i in range(n):
        for j in range(m):
            u = I[i, j]
            radj[rpos[u]] = i
            rpos[u] += 1
    off = np.zeros(n + 1, dtype=np.int64)
    out = np.empty(2 * n * m, dtype=np.int64)
    w = 0
    for i in range(n):
        a, b, bend = 0, roff[i], roff[i + 1]
        last = -1
        while a < m or b < bend:
            if b >= bend or (a < m and F[i, a] <= radj[b]):
                v = F[i, a]
                a += 1
            else:
                v = radj[b]
                b += 1
            if w == off[i] or v != last:
                out[w] = v
                w += 1
                last = v
        off[i + 1] = w
    return off, out[:w].copy()


def _largest_gap(ps, n_pieces, z_range):
    """How many merged minima to keep without k: the cut at the largest gap of the persistence values, among the
    cuts that leave at least two clusters. Each separate piece of the graph never merges; it counts as persisting
    until the last height (z_range). On a connected graph this is the usual largest-gap rule on the merged
    minima, keeping at least one."""
    vals = np.concatenate([np.full(n_pieces, z_range), np.sort(ps)[::-1]])
    lo, hi = max(n_pieces, 2), len(vals) - 1
    if lo > hi:
        return len(ps) if n_pieces < 2 else 0
    return lo + int(np.argmax(vals[lo - 1:hi] - vals[lo:hi + 1])) - n_pieces


def _merge(z, I, k=None):
    z = np.asarray(z, dtype=np.float64)
    order = np.lexsort((np.zeros(len(z)), z))
    off, adj = _symmetric_nb(np.ascontiguousarray(I, dtype=np.int64))
    basin, up, pers = _tomato_tree(z, order, off, adj)
    minima = np.flatnonzero(basin == np.arange(len(z)))
    essential = minima[~np.isfinite(pers[minima])]     # one per separate piece of the graph
    merged = minima[np.isfinite(pers[minima])]
    p = pers[merged]
    rank = merged[np.lexsort((z[merged], -p))]          # most persistent first, ties to the lower minimum
    if k is None:
        n_keep = _largest_gap(p, len(essential), float(z.max() - z.min()))
    else:
        n_keep = max(k - len(essential), 0)
    keep = np.zeros(len(z), dtype=bool)
    keep[essential] = True
    keep[rank[:n_keep]] = True
    top = minima.copy()
    lookup = np.full(len(z), -1, dtype=np.int64)
    lookup[minima] = np.arange(len(minima))
    for i, mnm in enumerate(minima):
        r = mnm
        while not keep[r]:
            r = up[r]
        top[i] = r
    roots = top[lookup[basin]]
    reps, labels = np.unique(roots, return_inverse=True)
    diagram = np.column_stack([z[minima], pers[minima]])
    diagram = diagram[np.lexsort((diagram[:, 0], -diagram[:, 1]))]
    return labels, reps, diagram, len(essential)


def merge(z, I, k=None):
    """Clusters of the heights z (low = dense) on the neighbour graph I, merged by persistence (ToMATo).

    Returns (labels, representatives): labels 0 .. K-1 and the index of each cluster's lowest (densest) point.
    With k, the k most persistent clusters; every separate piece of the graph stays a cluster of its own, so more
    than k come back when the graph has more than k pieces, and fewer when it has fewer than k minima. Without k,
    the cut is at the largest gap of the persistence values (see `_largest_gap`)."""
    return _merge(z, I, k)[:2]


# --------------------------------------------------------------------------------------------- estimator

class BlurdToMATo:
    """BLURD ToMATo clustering with a scikit-learn style interface.

    Distances are Euclidean, so features measured in very different units should be scaled first (for example with
    scikit-learn's StandardScaler). For cosine similarity, L2-normalise the rows first: for unit vectors
    |a - b|^2 = 2 - 2 cos(a, b), so the neighbours are the same.

    Parameters
    ----------
    n_clusters : int or None
        Number of clusters. None cuts at the largest gap of the persistence values (a heuristic; give k when known).
        If the neighbour graph falls into more than k separate pieces, every piece stays a cluster and a warning
        is raised.
    n_neighbors : int >= 2
        Size m of the neighbour lists (48; clipped to n - 1).
    rounds : int >= 0
        Blurring rounds (2). 0 gives plain ToMATo on the m-NN graph.
    step : float in (0, 1]
        Share of the way to the neighbour mean moved per round (1.0).
    graph : {"auto", "kdtree", "exact", "nndescent"}
        Neighbour search; "auto" = KD-tree up to 3 dimensions, exact below 20,000 points, NN-descent from 20,000.

    Attributes
    ----------
    labels_ : (n,) int cluster labels
    representatives_ : (K,) index of each cluster's densest point
    blurred_ : (n, d) the points after blurring
    heights_ : (n,) log mean neighbour distance on the blurred points (low = dense)
    persistence_ : (minima, 2) the persistence diagram, most persistent first: the height of every local minimum of
        heights_ on the graph and its persistence (inf for the deepest minimum of each separate piece of the graph).
        A large drop after the j-th row suggests j clusters
    n_pieces_ : number of separate pieces (connected components) of the graph; each stays a cluster of its own
    radius_ : the blur radius r
    neighbors_ : (distances, indices) of the graph the clusters were read from
    n_neighbors_, graph_ : the values used
    """

    def __init__(self, n_clusters=None, n_neighbors=N_NEIGHBORS, rounds=ROUNDS, step=STEP, graph="auto"):
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.rounds = rounds
        self.step = step
        self.graph = graph

    def _check_params(self, n):
        def integer(name, v, lo):
            if isinstance(v, bool) or not isinstance(v, numbers.Integral) or v < lo:
                raise ValueError(f"{name} must be an integer >= {lo}, got {v!r}")

        if self.n_clusters is not None:
            integer("n_clusters", self.n_clusters, 1)
            if self.n_clusters > n:
                raise ValueError(f"n_clusters={self.n_clusters} is more than the {n} points")
        integer("n_neighbors", self.n_neighbors, 2)
        integer("rounds", self.rounds, 0)
        if isinstance(self.step, bool) or not isinstance(self.step, numbers.Real) or not 0 < self.step <= 1:
            raise ValueError(f"step must be a number in (0, 1], got {self.step!r}")
        if self.graph not in GRAPHS:
            raise ValueError(f"graph must be one of {GRAPHS}, got {self.graph!r}")

    def fit(self, X, y=None):
        X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
        if X.ndim != 2 or len(X) < 3:
            raise ValueError("X must be a 2-D array with at least 3 rows")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values")
        self._check_params(len(X))
        n, d = X.shape
        self.n_neighbors_ = min(int(self.n_neighbors), n - 1)
        self.graph_ = auto_graph(n, d) if self.graph == "auto" else self.graph
        D, I = knn_graph(X, self.n_neighbors_, method=self.graph_)
        self.radius_ = reference_radius(D)
        if self.rounds > 0:
            self.blurred_ = blur(X, I, self.radius_, int(self.rounds), float(self.step))
            D, I = knn_graph(self.blurred_, self.n_neighbors_, method=self.graph_)
        else:
            self.blurred_ = X
        self.heights_ = np.log(D.mean(1) + 1e-300)
        self.labels_, self.representatives_, self.persistence_, self.n_pieces_ = _merge(self.heights_, I,
                                                                                        self.n_clusters)
        self.neighbors_ = (D, I)
        if self.n_clusters is not None and self.n_pieces_ > self.n_clusters:
            warnings.warn(f"the {self.n_neighbors_}-NN graph falls into {self.n_pieces_} separate pieces, more than "
                          f"n_clusters={self.n_clusters}; returning {self.n_pieces_} clusters", stacklevel=2)
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


def blurd_tomato(X, n_clusters=None, **kwargs):
    """Cluster labels of X (see `BlurdToMATo`)."""
    return BlurdToMATo(n_clusters=n_clusters, **kwargs).fit_predict(X)
