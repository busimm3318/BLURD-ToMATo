"""Lift clustering: give every element a height, push it up when its neighbours are far and down when they
are near, and let the elements run downhill to the lowest points.

Algorithm
    1. neighbour graph   the m nearest neighbours of every element (m = 32; FAISS exact, FAISS HNSW, or
                         NN-descent). A pair closer than r in the lifted space is closer than r in the plane too,
                         so as long as fewer than m elements lie within r the graph sees every "near" pair:
                         O(n m) per step instead of the O(n^2) of all pairs
    2. reference r       the median distance to the (m/2)-th neighbour (scale-free: the radius that holds
                         half of the neighbour list of a typical element)
    3. lifting           z = 0; for T steps: f_i = #{j in N(i): |x_i - x_j|^2 + (z_i - z_j)^2 < r^2} / m;
                         z_i += eta r (1 - 2 g(f_i)); z centred. g is the identity (beta = 0) or the exponential
                         g(f) = (exp(beta f) - 1) / (exp(beta) - 1). Step 1 ranks the elements by local density
                         (z ~ -density); later steps stop counting neighbours at a different height as near,
                         which fills small hollows and deepens the main basins
    4. downhill + merge  elements are taken from the lowest up (ToMATo, Chazal et al. 2013, on the
                         symmetrised graph): an element with no lower neighbour starts a basin (a
                         representative); otherwise it joins the basin of its lowest neighbour, and two basins
                         meeting at it merge by persistence. With k given, exactly the k most persistent basins
                         are kept; without k, the cut is at the largest gap of the persistence diagram
    5. shaving           (optional) an element whose kNN density is below alpha times its basin's peak density
                         is labelled noise (-1)

Final design (docs/results.md, section 15; the defaults of the LiftClust estimator)
    m = 48 neighbours (heights and downhill), r = median distance to the 24th neighbour, eta = 0.05,
    T(d) = round(266.7 d^-1.125) clipped to [1, 80] (80 steps in 2-D, 26 in 8-D, 5 in 32-D, 1 from 100-D up),
    and the curved blade with lambda = 0.5: a smooth surface u with one Gaussian dent through every kept basin
    floor (width = the median distance of the basin's members to its floor / sqrt(2), at least r) is subtracted,
    h = z - lambda u, and the basins of h are merged again. Graph: KD-tree up to 3 dimensions, FAISS exact up to
    200,000 elements, NN-descent above.
    These were chosen on development data only, by a rule fixed before the run (experiments/lift_design.py).
Official design since version 2.0 (docs/results.md, section 15.7; the defaults of the LiftClust estimator)
    move, then project: before the steps above, T(d) rounds on the 48-NN graph of the original points, each with
    one new height axis per round (section 15.3): the height step s_i = eta r (1 - 2 f_i), with f_i the share of
    neighbours nearer than r in (x, all heights so far), adds (s_i - s_j)^2 to the squared lifted distance of every
    pair; then every element moves half way (move = 0.5) towards the mean x of itself and its neighbours that are
    nearer than r in the updated lifted space. The height axes are then dropped (the projection onto the original
    coordinates) and the final design above runs on the moved points. move = 0 is the final design of version 1.
    Chosen by the author (section 15.4: much better in high dimensions, e.g. 96-D synthetic 0.16 -> 0.67, but it
    collapses two-dimensional shapes such as two moons 1.00 -> 0.00, and it did not pass the pre-registered rule).
The development defaults (m = 32, eta = 0.05, T = 20, no blade; M and DEFAULTS below) are what the experiments of
sections 2-14 used; ``lift_cluster`` keeps them so that those experiments reproduce.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

M = 32                                   # development defaults (sections 2-14)
DEFAULTS = dict(eta=0.05, T=20)
FINAL = dict(m=48, eta=0.05, blade=0.5)  # the final design (section 15); T from steps_for(d)
OFFICIAL = dict(m=48, eta=0.05, blade=0.5, move=0.5)   # the official design since 2.0 (section 15.7)


def steps_for(d):
    """Lifting steps of the final design for dimension d: round(266.7 d^-1.125), clipped to [1, 80]."""
    return int(np.clip(round(266.7 * float(d) ** -1.125), 1, 80))


def auto_graph(n, d):
    """Graph builder of the final design: KD-tree up to 3 dimensions, FAISS exact up to 200,000, NN-descent above."""
    return "kdtree" if d <= 3 else ("exact" if n <= 200_000 else "nndescent")


# --------------------------------------------------------------------------------------------- graph

def knn_graph(X, m=M, method="exact"):
    """(distances, indices) of the m nearest neighbours of every element, itself excluded.

    method "exact": FAISS IndexFlatL2 (all pairs, O(n^2 d)); "hnsw": FAISS IndexHNSWFlat (M = 32,
    efConstruction 80, efSearch 128), the approximate search graph-based clustering uses at scale;
    "nndescent": pynndescent's NN-descent, which builds the graph directly (0.988 neighbour recall, 6 s against
    HNSW's 28 s on a 262k SIFT sample); "kdtree": scipy's cKDTree on all threads, exact neighbours with float64
    distances, for low dimensions (the FAISS paths compute distances in float32, so the two exact graphs can
    differ in the last bits and in the order of ties)."""
    if method == "kdtree":
        from scipy.spatial import cKDTree

        X64 = np.ascontiguousarray(X, dtype=np.float64)
        D, I = cKDTree(X64).query(X64, m + 1, workers=-1)
        self_first = I[:, 0] == np.arange(len(X64))
        D = np.where(self_first[:, None], D[:, 1:], D[:, :-1])
        I = np.where(self_first[:, None], I[:, 1:], I[:, :-1])
        return np.ascontiguousarray(D, dtype=np.float64), np.ascontiguousarray(I, dtype=np.int64)
    import faiss

    X32 = np.ascontiguousarray(X, dtype=np.float32)
    if method == "nndescent":                       # NN-descent (pynndescent): builds the kNN graph directly
        from pynndescent import NNDescent

        I, D = NNDescent(X32, n_neighbors=m + 1, random_state=0, n_jobs=-1).neighbor_graph
        return D[:, 1:].astype(np.float64), I[:, 1:].astype(np.int64)
    if method == "hnsw":
        index = faiss.IndexHNSWFlat(X32.shape[1], 32)
        index.hnsw.efConstruction = 80
        index.add(X32)
        index.hnsw.efSearch = 128
    elif method == "exact":
        index = faiss.IndexFlatL2(X32.shape[1])
        index.add(X32)
    else:
        raise ValueError(f"unknown graph method {method!r}")
    D, I = index.search(X32, m + 1)
    self_first = I[:, 0] == np.arange(len(X32))
    D = np.where(self_first[:, None], D[:, 1:], D[:, :-1])
    I = np.where(self_first[:, None], I[:, 1:], I[:, :-1])
    return np.sqrt(np.maximum(D, 0)).astype(np.float64), I.astype(np.int64)


def reference_radius(D):
    """Median distance to the (m/2)-th neighbour."""
    return float(np.median(D[:, D.shape[1] // 2 - 1]))


# --------------------------------------------------------------------------------------------- lifting

@njit(cache=True, parallel=True)
def _near_share(D2, I, z, r2, out):
    n, m = D2.shape
    for i in prange(n):
        c = 0
        for j in range(m):
            dz = z[i] - z[I[i, j]]
            if D2[i, j] + dz * dz < r2:
                c += 1
        out[i] = c / m


def lift(D, I, r, T, eta, beta=0.0):
    """Heights after T lifting steps on the neighbour graph.

    The descent of an element grows with the share f of its neighbours that are near in the lifted space:
    linearly (beta = 0: z += eta r (1 - 2 f)) or exponentially (beta > 0: f is replaced by
    (exp(beta f) - 1) / (exp(beta) - 1), so dense elements sink disproportionately)."""
    n, m = D.shape
    D2, r2 = np.ascontiguousarray(D * D), r * r
    I = np.ascontiguousarray(I)
    z = np.zeros(n)
    f = np.empty(n)
    for _ in range(T):
        _near_share(D2, I, z, r2, f)
        if beta > 0:
            f = np.expm1(beta * f) / np.expm1(beta)
        z += eta * r * (1.0 - 2.0 * f)
        z -= z.mean()
    return z


# --------------------------------------------------------------------------------------------- merge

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
    """ToMATo's merge tree on heights z (minima = modes), elements taken from the lowest up.

    Returns basin (the local minimum each element runs down to: the basin of its lowest already-processed
    neighbour), up (for a merged minimum, the minimum of the set it joined) and pers (the depth of a merged
    minimum below the saddle where it joined; inf for minima never merged).
    """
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
    """CSR lists of the symmetrised graph, every list sorted ascending without repeats: each element's own list
    (sorted) merged with the list of elements pointing at it (ascending by construction)."""
    n, m = I.shape
    F = I.copy()
    for i in range(n):                              # insertion sort of each own list (m entries)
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
    for i in range(n):                              # sources in increasing order: reverse lists come out sorted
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


def _symmetric(I):
    """CSR adjacency of the symmetrised neighbour graph, each list sorted and without repeats (O(n m log m))."""
    return _symmetric_nb(np.ascontiguousarray(I, dtype=np.int64))


def n_minima(z, I, tie):
    """Number of basins (local minima on the symmetrised graph) before any merge."""
    order = np.lexsort((tie, z))
    off, adj = _symmetric(I)
    basin, _, _ = _tomato_tree(z, order, off, adj)
    return int((basin == np.arange(len(z))).sum())


def merge(z, I, k=None, tie=None):
    """Basins of z on the neighbour graph, merged by persistence: exactly k clusters (the k - 1 most persistent
    minima besides the deepest), or, without k, the minima above the largest gap of the persistence diagram.
    Equal heights are taken in the order of ``tie`` (smaller first).

    Returns (labels, representatives): labels in 0 .. K-1 and, for every cluster, the index of its lowest element.
    Fewer than k clusters come back when the graph has fewer basins than k."""
    tie = np.zeros(len(z)) if tie is None else tie
    order = np.lexsort((tie, z))
    off, adj = _symmetric(I)
    basin, up, pers = _tomato_tree(z, order, off, adj)
    minima = np.flatnonzero(basin == np.arange(len(z)))
    merged = minima[np.isfinite(pers[minima])]
    p = pers[merged]
    rank = merged[np.lexsort((z[merged], -p))]          # most persistent first, ties to the deeper minimum
    if k is None:
        ps = np.sort(p)[::-1]
        n_keep = int(np.argmax(ps[:-1] - ps[1:])) + 1 if len(ps) > 1 else len(ps)
    else:
        n_keep = max(k - int((~np.isfinite(pers[minima])).sum()), 0)
    keep = np.zeros(len(z), dtype=bool)
    keep[minima[~np.isfinite(pers[minima])]] = True
    keep[rank[:n_keep]] = True
    top = minima.copy()                                 # the surviving minimum each minimum ends up in
    lookup = np.full(len(z), -1, dtype=np.int64)
    lookup[minima] = np.arange(len(minima))
    for i, mnm in enumerate(minima):
        r = mnm
        while not keep[r]:
            r = up[r]
        top[i] = r
    roots = top[lookup[basin]]
    reps, labels = np.unique(roots, return_inverse=True)
    return labels, reps


def shave(labels, reps, D, alpha):
    """Noise by density ratio: an element whose kNN density (1 / mean neighbour distance) is below alpha times
    the density at its cluster's representative is labelled -1."""
    if alpha <= 0:
        return labels
    dens = 1.0 / (D.mean(1) + 1e-300)
    return np.where(dens < alpha * dens[reps][labels], -1, labels)


# --------------------------------------------------------------------------------------------- curved blade

def _sq(Q, F):
    return np.maximum((Q * Q).sum(1)[:, None] + (F * F).sum(1)[None, :] - 2 * Q @ F.T, 0)


def blade(X, z, labels, reps, r, chunk=50_000):
    """The curved blade u at every element: one Gaussian dent per basin floor, solved to pass through every floor
    height; width = the median distance of the basin's members to its floor / sqrt(2), at least r. Least squares
    when the dent system is singular."""
    X = np.asarray(X, dtype=np.float64)
    F = X[reps]
    s = np.array([np.median(np.sqrt(_sq(X[labels == i], F[i:i + 1])[:, 0])) / np.sqrt(2) for i in range(len(reps))])
    s = np.maximum(s, r)
    s = np.where(s > 0, s, np.sqrt(np.finfo(np.float64).tiny))   # a basin collapsed onto one point (move, project)
    A = np.exp(-_sq(F, F) / (2 * s[None, :] ** 2))
    try:
        a = np.linalg.solve(A, z[reps])
    except np.linalg.LinAlgError:
        a = np.linalg.lstsq(A, z[reps], rcond=None)[0]
    u = np.empty(len(X))
    for c0 in range(0, len(X), chunk):
        u[c0:c0 + chunk] = (a[None, :] * np.exp(-_sq(X[c0:c0 + chunk], F) / (2 * s[None, :] ** 2))).sum(1)
    return u


# --------------------------------------------------------------------------------------------- move, then project

@njit(cache=True, parallel=True)
def _move_round(x, I, E, r2, eta_r, alpha, out):
    n, m = I.shape
    d = x.shape[1]
    D2 = np.empty((n, m))
    step = np.empty(n)
    for i in prange(n):
        c = 0
        for j in range(m):
            q = I[i, j]
            s = 0.0
            for a in range(d):
                t = x[i, a] - x[q, a]
                s += t * t
            D2[i, j] = s
            if s + E[i, j] < r2:
                c += 1
        step[i] = eta_r * (1.0 - 2.0 * (c / m))
    for i in prange(n):
        cnt = 1.0
        for a in range(d):
            out[i, a] = 0.0
        for j in range(m):
            q = I[i, j]
            ds = step[i] - step[q]
            E[i, j] += ds * ds
            if D2[i, j] + E[i, j] < r2:
                cnt += 1.0
                for a in range(d):
                    out[i, a] += x[q, a]
        for a in range(d):
            mean = (x[i, a] + out[i, a]) / cnt
            out[i, a] = x[i, a] + alpha * (mean - x[i, a])


def move_project(X, I, r, T, eta=0.05, alpha=0.5):
    """Positions after T rounds of "move, then project" (one new height axis per round; see the module docstring).

    I: neighbour lists of the original points; r: their reference radius. The lifted coordinates are dropped, so
    the result has the shape of X."""
    x = np.ascontiguousarray(X, dtype=np.float64).copy()
    I = np.ascontiguousarray(I)
    E = np.zeros(I.shape)
    out = np.empty_like(x)
    for _ in range(T):
        _move_round(x, I, E, r * r, eta * r, alpha, out)
        x, out = out, x
    return x


# --------------------------------------------------------------------------------------------- entry points

def lift_cluster(X, k=None, m=M, eta=None, T=None, graph=None, beta=0.0):
    """Functional entry point: (labels, representatives, heights). ``graph`` = (D, I) skips the neighbour search."""
    eta = DEFAULTS["eta"] if eta is None else eta
    T = DEFAULTS["T"] if T is None else T
    D, I = graph if graph is not None else knn_graph(X, m)
    r = reference_radius(D)
    z = lift(D, I, r, T, eta, beta)
    labels, reps = merge(z, I, k, tie=D.mean(1))
    return labels, reps, z


class LiftClust:
    """Lift clustering with a scikit-learn style interface. The defaults are the official design (section 15.7):
    move, then project (move = 0.5), followed by the final design of section 15; move = 0 is that final design alone.

    Parameters
    ----------
    n_clusters : int or None
        Number of clusters to keep (exactly this many when the graph has at least as many basins). None cuts the
        persistence diagram at its largest gap.
    n_neighbors : int
        Size m of the neighbour lists (48; at most n - 1).
    eta : float
        Step size in units of r (0.05).
    n_steps : int or "auto"
        Number of lifting steps T; "auto" = steps_for(d) = round(266.7 d^-1.125) in [1, 80].
    blade : float
        lambda of the curved blade (0.5); 0 turns it off (the development version).
    beta : float
        0 for the linear descent; > 0 for the exponential one.
    graph : {"auto", "exact", "kdtree", "hnsw", "nndescent"}
        How the neighbour graph is built; "auto" = KD-tree up to 3 dimensions, exact up to 200,000, NN-descent above.
    shave : float
        alpha of the density-ratio shaving; 0 (default) labels every element.
    move : float
        Share of the way to the mean of the near neighbours that every element moves in each "move, then project"
        round (0.5); 0 turns the stage off (the final design of version 1).

    Attributes
    ----------
    labels_ : (n,) int; -1 marks noise when shaving is on
    representatives_ : (K,) indices of each cluster's lowest element
    heights_ : (n,) lifted heights z
    surface_ : (n,) heights the clusters were read from (z - lambda u with the blade, else z)
    radius_ : the reference radius r
    neighbors_ : (D, I), the neighbour graph the clusters were read from (of the moved points when move > 0)
    moved_ : (n, d) positions after "move, then project" (X itself when move = 0)
    n_neighbors_, n_steps_, graph_ : the values used
    """

    def __init__(self, n_clusters=None, n_neighbors=FINAL["m"], eta=FINAL["eta"], n_steps="auto",
                 blade=FINAL["blade"], beta=0.0, graph="auto", shave=0.0, move=OFFICIAL["move"]):
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.eta = eta
        self.n_steps = n_steps
        self.blade = blade
        self.beta = beta
        self.graph = graph
        self.shave = shave
        self.move = move

    def fit(self, X, y=None, neighbors=None):
        """neighbors: optional (D, I) graph of X (of the original points when move > 0)."""
        X = np.asarray(X)
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values")
        n, d = X.shape
        self.n_neighbors_ = min(self.n_neighbors, n - 1)
        self.n_steps_ = steps_for(d) if self.n_steps == "auto" else int(self.n_steps)
        self.graph_ = auto_graph(n, d) if self.graph == "auto" else self.graph
        if neighbors is None:
            neighbors = knn_graph(X, self.n_neighbors_, method=self.graph_)
        if self.move > 0:
            D0, I0 = neighbors
            X = move_project(X, I0, reference_radius(D0), self.n_steps_, self.eta, self.move)
            neighbors = knn_graph(X, self.n_neighbors_, method=self.graph_)
        self.moved_ = X
        D, I = neighbors
        tie = D.mean(1)
        self.radius_ = reference_radius(D)
        self.heights_ = lift(D, I, self.radius_, self.n_steps_, self.eta, self.beta)
        labels, reps = merge(self.heights_, I, self.n_clusters, tie=tie)
        self.surface_ = self.heights_
        if self.blade > 0:
            u = blade(X, self.heights_, labels, reps, self.radius_)
            self.surface_ = self.heights_ - self.blade * u
            labels, reps = merge(self.surface_, I, self.n_clusters, tie=tie)
        self.labels_ = shave(labels, reps, D, self.shave)
        self.representatives_ = reps
        self.neighbors_ = (D, I)
        return self

    def fit_predict(self, X, y=None, neighbors=None):
        return self.fit(X, neighbors=neighbors).labels_

    def cluster_centers(self, X):
        """Mean of each cluster's members (noise excluded), as k-means centers would be used."""
        X = np.asarray(X, dtype=np.float64)
        lab = self.labels_
        K = len(self.representatives_)
        sel = lab >= 0
        C = np.zeros((K, X.shape[1]))
        np.add.at(C, lab[sel], X[sel])
        return C / np.maximum(np.bincount(lab[sel], minlength=K), 1)[:, None]
