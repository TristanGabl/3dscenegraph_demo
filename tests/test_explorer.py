"""Checks of the data in the explorer page. Run: python tests/test_explorer.py"""
import base64, json, re, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot.explorer import write_explorer

# a floor with a hole below the cup, a wall at x = 0, a cup at (1, 1), names with HTML in them
grid = np.stack(np.meshgrid(np.arange(0, 4, .1), np.arange(0, 4, .1), [0]), -1).reshape(-1, 3)
floor = grid[np.abs(grid[:, :2] - 1).max(axis=1) > .35]
wall = grid[:, [2, 0, 1]]
cup = np.random.default_rng(0).uniform([.95, .95, .5], [1.05, 1.05, .7], (50, 3))
vertices = np.concatenate([floor, wall, cup, [[2, 2, 2]]])
split = np.split(np.arange(len(vertices) - 1), np.cumsum([len(floor), len(wall)]))
objects = list(zip(["floor", "wall", "</script><b>cup"], split))
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "explorer.html"
    write_explorer(path, vertices, np.array([[0, 1, 2]]), np.full(vertices.shape, 7, np.uint8), objects,
                   {(2, 0): {"standing on": .9}, (2, 1): {"close by": .7}, (0, 2): {}})
    page = path.read_text()
    assert "data:text/javascript" not in page and "importmap" not in page and "__LIBRARY__" not in page
    print("ok no script from a data: address, phone viewers block them")
    data = json.loads(re.search(r'id="data">(.*?)</script>', path.read_text(), re.S)[1])
read = lambda key, kind: np.frombuffer(base64.b64decode(data[key]), kind)
assert np.allclose(read("vertices", "<u2").reshape(-1, 3) * data["step"] + data["low"], vertices, atol=1e-3)
owner = read("owner", "<u2")
assert all((owner[index] == i).all() for i, index in enumerate(split)) and owner[-1] == 65535
assert data["objects"][2]["name"] == "</script><b>cup"
print("ok vertices, owners and names survive")
down, side = data["edges"]
assert np.allclose(down["to"], [1, 1, 0], atol=.01) and down["from"] is None
assert np.allclose(side["to"][0], 0, atol=.01) and np.allclose(side["to"][1:], [1, .6], atol=.06)
print("ok arrow to the floor goes straight down also above a hole, arrow to the wall to its nearest spot")
