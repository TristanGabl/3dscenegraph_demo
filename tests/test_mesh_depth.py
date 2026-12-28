"""Checks of the depth image of a mesh. Run: python tests/test_mesh_depth.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mesh_depth import render_depth

W, H, F = 64, 48, 50.0


def render(vertices, faces):
    x, y, z = np.array(vertices, float).T
    return render_depth(F * x / z + W / 2, F * y / z + H / 2, z, np.array(faces), H, W)


# a wall at 3 m that fills the image, a small square at 1.5 m in front of it
wall = [(-9, -9, 3), (9, -9, 3), (9, 9, 3), (-9, 9, 3)]
square = [(-.3, -.3, 1.5), (.3, -.3, 1.5), (.3, .3, 1.5), (-.3, .3, 1.5)]
two = lambda k: [(k, k + 1, k + 2), (k, k + 2, k + 3)]
depth = render(wall + square, two(0) + two(4))
expected = np.full((H, W), 3.0)
expected[14:34, 22:42] = 1.5
assert np.allclose(depth, expected)
print("ok near surface hides the far one, no holes")

# a slanted floor: the depth follows from the plane y = 1
depth = render([(-50, 1, .1), (50, 1, .1), (50, 1, 90), (-50, 1, 90)], two(0))
rows = np.arange(30, H)
assert np.allclose(depth[rows], (F / (rows + .5 - H / 2))[:, None]) and np.isinf(depth[:20]).all()
print("ok slanted surface, inf where nothing is")

assert np.isinf(render([(x, y, -z) for x, y, z in wall], two(0))).all()
print("ok nothing from behind the camera")
print("all checks passed")
