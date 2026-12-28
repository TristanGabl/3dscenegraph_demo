"""Checks of the pairs that get an edge. Run: python tests/test_object_pairs.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from object_pairs import close_pairs

grid = np.stack(np.meshgrid(np.arange(0, 2, .02), np.arange(0, 2, .02), [0]), -1).reshape(-1, 3)
floor = grid
book = grid[(grid < .3).all(axis=1)] + [.5, .5, .04]
lamp = book + [0, 0, 1.5]
pairs = close_pairs([floor, book, lamp, np.empty((0, 3))], .1)
assert list(pairs) == [(0, 1)] and np.isclose(pairs[0, 1], .04)
print("ok a gap in the mesh keeps the pair, far and empty objects get none")

# an L-shaped wall: its box contains the chair, its surface is far away
wall = np.concatenate([grid[:, [0, 2, 1]], grid[:, [2, 0, 1]]])
chair = book + [.8, .8, 0]
assert close_pairs([wall, chair], .5) == {}
assert list(close_pairs([wall, chair], 1.5)) == [(0, 1)]
print("ok the surface counts, not the box")

rng = np.random.default_rng(0)
objects = [rng.random((rng.integers(1, 60), 3)) * .4 + rng.random(3) * 2 for _ in range(25)]
brute = {}
for i in range(25):
    for j in range(i + 1, 25):
        gap = np.linalg.norm(objects[i][:, None] - objects[j][None], axis=2).min()
        if gap <= .3:
            brute[i, j] = gap
fast = close_pairs(objects, .3)
assert fast.keys() == brute.keys() and all(np.isclose(fast[k], brute[k]) for k in brute)
print("ok same pairs and gaps as comparing all points")
