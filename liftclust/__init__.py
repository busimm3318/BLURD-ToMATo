"""LiftClust: clustering by lifting every element along an extra height axis.

    from liftclust import LiftClust

    lc = LiftClust(n_clusters=2).fit(X)
    lc.labels_, lc.representatives_, lc.heights_
"""
from .core import (DEFAULTS, FINAL, LiftClust, auto_graph, blade, knn_graph, lift, lift_cluster, merge, n_minima,
                   reference_radius, shave, steps_for)
from .stream import LiftStream

__version__ = "1.0.0"
__all__ = ["DEFAULTS", "FINAL", "LiftClust", "LiftStream", "auto_graph", "blade", "knn_graph", "lift", "lift_cluster",
           "merge", "n_minima", "reference_radius", "shave", "steps_for"]
