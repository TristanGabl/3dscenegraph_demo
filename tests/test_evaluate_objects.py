"""Checks of the scoring with made-up objects: python tests/test_evaluate_objects.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate_objects import score_images, score_shapes

# 4 true objects of 200 vertices, object 0 is a wall; 100 vertices without a label
true = np.r_[np.repeat(np.arange(4), 200), np.full(100, -1)]
counted = np.array([False, True, True, True])
seen = np.ones(len(true), bool)


def shapes(found, seen=seen):
    r = score_shapes(true, 4, counted, found, found.max() + 1, seen)[0]
    return r["true objects"], r["hits 0.50"], r["wrong 0.50"]


assert shapes(true) == (3, 3, 0)                                                 # perfect, the wall does not count
assert shapes(np.where(true == 3, -1, true)) == (3, 2, 0)                        # one missing
assert shapes(np.where(true >= 1, 1, true)) == (3, 0, 1)                          # three merged into one: IoU 0.33
halves = true.copy(); halves[600:680] = 4; halves[680:760] = 5
assert shapes(halves) == (3, 2, 3)                                               # one split into three parts
extra = true.copy(); extra[800:] = 4
assert shapes(extra) == (3, 3, 0)                                                # an object on unlabeled vertices is no error
assert shapes(true, true != 3) == (2, 2, 0)                                      # never seen, so not counted

# 5 images; mask number = true object + 1, so mask 1 is the wall
ids = np.repeat(np.where(true >= 0, true + 1, 0)[:, None], 5, axis=1)
links = {(f, g + 1): g for f in range(5) for g in range(4)}


def images(ids, links, n=4):
    masks = {(f, k): np.flatnonzero(ids[:, f] == k) for f in range(5) for k in np.unique(ids[:, f]) if k > 0}
    return tuple(score_images(true, 4, counted, ids >= 0, [(f, v) for (f, _), v in masks.items()], [links.get(m, -1) for m in masks], n).values())


assert images(ids, links) == (15, 15, 15, 20, 0)                                 # perfect
split = links | {(3, 2): 4, (4, 2): 4}
assert images(ids, split, 5) == (15, 15, 13, 20, 0)                              # object 1 falls apart: 3 + 2 images
swapped = links | {(4, 2): 2, (4, 3): 1}
assert images(ids, swapped) == (15, 15, 13, 20, 2)                               # objects 1 and 2 swapped in one image
hidden = ids.copy(); hidden[true == 1, 0] = -1; hidden[true == 2, 1] = 0
assert images(hidden, {k: v for k, v in links.items() if k not in ((0, 2), (1, 3))}) == (14, 13, 13, 18, 0)  # one hidden, one without a mask
print("all checks passed")
