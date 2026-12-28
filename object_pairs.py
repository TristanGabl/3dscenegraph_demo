"""Which objects are close enough to get an edge in the scene graph."""
import numpy as np
from scipy.spatial import cKDTree


def close_pairs(points, max_gap):
    """points: one (n, 3) array per object, in meters.

    Returns {(i, j): gap} with i < j for all objects whose surfaces are at most max_gap apart.
    The gap is the smallest distance between a vertex of one object and a vertex of the other.
    """
    used = [i for i, p in enumerate(points) if len(p)]
    low = {i: points[i].min(axis=0) for i in used}
    high = {i: points[i].max(axis=0) for i in used}
    trees = {i: cKDTree(points[i]) for i in used}
    pairs = {}
    for a, i in enumerate(used):
        for j in used[a + 1:]:
            # the boxes are never further apart than the surfaces, this skips most pairs
            between_boxes = np.maximum(0, np.maximum(low[i] - high[j], low[j] - high[i]))
            if np.linalg.norm(between_boxes) > max_gap:
                continue
            small, large = sorted((i, j), key=lambda o: len(points[o]))
            gap = trees[large].query(points[small], distance_upper_bound=max_gap + 1e-9)[0].min()
            if gap <= max_gap:
                pairs[i, j] = float(gap)
    return pairs
