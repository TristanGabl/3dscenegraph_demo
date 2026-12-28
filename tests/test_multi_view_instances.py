"""Synthetic scenes with known objects: python tests/test_multi_view_instances.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_view_instances import cluster_masks

N = 100  # vertices per object
BAD = 99  # id of masks that cover two objects


def scene(n_objects, n_frames, rng, visible=0.7):
    """true object per vertex, and masks with random ids in every frame; each object shows a random part"""
    truth = np.repeat(np.arange(n_objects), N)
    segment_ids = np.full((len(truth), n_frames), -1)
    for f in range(n_frames):
        ids = rng.permutation(n_objects) + 1
        for o in range(n_objects):
            if rng.random() < 0.8:
                start = rng.integers(0, int(N * (1 - visible)) + 1)
                v = o * N + np.arange(start, start + int(N * visible))
                segment_ids[v, f] = ids[o]
    return truth, segment_ids


def cluster(segment_ids, overlapping=()):
    masks = [(f, np.flatnonzero(segment_ids[:, f] == k)) for f in range(segment_ids.shape[1]) for k in np.unique(segment_ids[:, f]) if k > 0]
    masks += overlapping
    return cluster_masks([f for f, _ in masks], [v for _, v in masks], len(segment_ids))


def check(name, truth, segment_ids, overlapping=()):
    owner, tracks = cluster(segment_ids, overlapping)
    seen = ((segment_ids > 0) & (segment_ids != BAD)).any(axis=1)  # only a bad mask: may stay without object
    n = len(np.unique(truth[seen]))
    pairs = {(t, o) for t, o in zip(truth[seen], owner[seen])}
    assert len(pairs) == n == len(tracks), f"{name}: {n} objects, found {len(tracks)}, pairs {sorted(pairs)}"
    print("ok", name)


rng = np.random.default_rng(0)
truth, ids = scene(8, 12, rng)
check("random ids per frame", truth, ids)

merged = ids.copy()  # frames 2 and 5 put objects 0 and 1 into one mask
for f in (2, 5):
    merged[np.isin(truth, (0, 1)) & (merged[:, f] >= 0), f] = BAD
check("one mask over two objects in 2 of 12 frames", truth, merged)

missing = ids.copy()  # visible, but without a mask
for f in range(12):
    missing[(truth == rng.integers(8)) & (missing[:, f] >= 0), f] = 0
check("missing masks", truth, missing)

# front and back are never seen together, only through the frames in between
turn = np.full((N * 4, 7), -1)
for f in range(7):
    turn[f * 50:f * 50 + 100, f] = f + 1
check("walk around one object", np.zeros(N * 4, int), turn)

# vertices 30 to 70 of object 0 also have their own mask in every second image that shows it, like a seat on a toilet
part = np.arange(30, 70)
parts = [(f, part) for f in np.flatnonzero((ids[part] >= 0).all(axis=0))[::2]]
assert len(parts) >= 3
check("a part with its own mask", truth, ids, parts)

once = np.full((N * 2, 4), -1)  # object 1 has a mask in one frame only
once[:N] = 1
once[N:, 0] = 2
assert len(cluster(once)[1]) == 1
print("ok object in one frame only")

assert cluster(np.full((50, 3), -1))[1] == []
print("ok no masks")
