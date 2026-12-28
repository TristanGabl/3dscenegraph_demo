"""Measurements of objects and pairs of objects for the relation graph network. Everything in meters, z is up."""
import numpy as np
from scipy.spatial import cKDTree

from object_pairs import close_pairs

MAX_GAP = 0.5   # pairs with a larger distance between the surfaces are never asked
CONTACT = 0.05  # vertices closer than this to the other object count as contact
N_POINTS = 256  # points per object for the point encoder
PAIR_FEATURES = ["dx", "dy", "dz", "horizontal distance", "gap", "contact share source", "contact share target",
                 "contact height source", "contact height target", "footprint share source", "footprint share target",
                 "bottom - top", "top - bottom", "bottom - bottom", "top - top", "height ratio", "footprint ratio"]


def object_features(points, rng):
    """points: list of (n, 3) arrays. Returns sizes, heights (k, 5) and sampled, normalized points (k, N_POINTS, 3)."""
    floor = np.percentile(np.concatenate([p[:, 2] for p in points]), 1)
    boxes, samples = [], []
    for p in points:
        low, high = np.percentile(p, [2, 98], axis=0)
        size = high - low
        boxes.append([*size, low[2] - floor, high[2] - floor])
        chosen = p[rng.choice(len(p), N_POINTS, replace=len(p) < N_POINTS)]
        samples.append((chosen - (low + high) / 2) / max(size.max(), 0.01))
    return np.array(boxes, np.float32), np.array(samples, np.float32)


def pair_features(points):
    """Returns the directed pairs (m, 2) as (source, target) and their features (m, len(PAIR_FEATURES))."""
    bounds = [np.percentile(p, [2, 98], axis=0) for p in points]
    trees = [cKDTree(p) for p in points]
    pairs, rows = [], []
    for (i, j), gap in close_pairs(points, MAX_GAP).items():
        contact = {}
        for a, b in ((i, j), (j, i)):
            share, height = 0.0, 0.5
            if gap <= CONTACT:
                near = np.isfinite(trees[b].query(points[a], distance_upper_bound=CONTACT)[0])
                if near.any():
                    share = near.mean()
                    low, high = bounds[a][:, 2]
                    height = np.clip((points[a][near, 2].mean() - low) / max(high - low, 0.01), 0, 1)
            contact[a] = share, height
        (low_i, high_i), (low_j, high_j) = bounds[i], bounds[j]
        overlap = np.prod(np.clip(np.minimum(high_i, high_j) - np.maximum(low_i, low_j), 0, None)[:2])
        for a, b in ((i, j), (j, i)):
            (low_a, high_a), (low_b, high_b) = bounds[a], bounds[b]
            size_a, size_b = np.maximum(high_a - low_a, 0.01), np.maximum(high_b - low_b, 0.01)
            area_a, area_b = size_a[0] * size_a[1], size_b[0] * size_b[1]
            delta = (low_a + high_a - low_b - high_b) / 2
            pairs.append((a, b))
            rows.append([*delta, np.hypot(*delta[:2]), gap, contact[a][0], contact[b][0], contact[a][1], contact[b][1],
                         min(overlap / area_a, 1), min(overlap / area_b, 1),
                         low_a[2] - high_b[2], high_a[2] - low_b[2], low_a[2] - low_b[2], high_a[2] - high_b[2],
                         np.log(size_a[2] / size_b[2]), np.log(area_a / area_b)])
    return np.array(pairs, np.int64).reshape(-1, 2), np.array(rows, np.float32).reshape(-1, len(PAIR_FEATURES))
