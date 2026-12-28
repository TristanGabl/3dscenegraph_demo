"""Checks of the relation graph network and its inputs. Run: python tests/test_relation_graph.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relationship_prediction.graph_features import N_POINTS, PAIR_FEATURES, object_features, pair_features
from relationship_prediction.graph_net import RelationGraphNet

F = {n: i for i, n in enumerate(PAIR_FEATURES)}
rng = np.random.default_rng(0)
box = lambda low, high, n=4000: rng.uniform(low, high, (n, 3))

# a table on the floor, a cup on the table, a far lamp
floor, table = box([0, 0, -.02], [5, 5, 0], 40000), box([1, 1, 0], [2, 2, .8], 20000)
cup, lamp = box([1.4, 1.4, .8], [1.5, 1.5, .9]), box([4, 4, 2], [4.2, 4.2, 2.3])
pairs, f = pair_features([floor, table, cup, lamp])
row = {tuple(p): v for p, v in zip(pairs.tolist(), f)}
assert set(row) == {(0, 1), (1, 0), (1, 2), (2, 1)}
on, under = row[2, 1], row[1, 2]
assert on[F["contact height source"]] < .4 and on[F["contact height target"]] > .9
assert on[F["footprint share source"]] > .95 and on[F["footprint share target"]] < .05
assert abs(on[F["bottom - top"]]) < .05 and on[F["dz"]] > 0
print("ok cup on table: contact at the bottom of the cup and the top of the table")
swap = [("contact share source", "contact share target"), ("contact height source", "contact height target"), ("footprint share source", "footprint share target")]
for a, b in swap:
    assert np.isclose(on[F[a]], under[F[b]]) and np.isclose(on[F[b]], under[F[a]])
for name in ("dx", "dy", "dz", "height ratio", "footprint ratio", "bottom - bottom", "top - top"):
    assert np.isclose(on[F[name]], -under[F[name]])
print("ok the other direction has source and target swapped")

boxes, points = object_features([floor, table, cup, lamp], rng)
assert points.shape == (4, N_POINTS, 3) and abs(boxes[2, 3] - .8) < .05

torch.manual_seed(0)
inputs = lambda idx, p, v: (torch.tensor(points[idx]), torch.tensor(boxes[idx]), torch.zeros(len(idx), 512), torch.tensor(p), torch.tensor(v))
order = np.array([2, 0, 3, 1])  # new position -> old object
new = np.argsort(order)
for rounds in (0, 3):
    net = RelationGraphNet(5, len(PAIR_FEATURES), rounds=rounds).eval()
    with torch.no_grad():
        out = net(*inputs(np.arange(4), pairs, f))
        assert out.shape == (len(pairs), 5)
        assert torch.allclose(out, net(*inputs(order, new[pairs], f)), atol=1e-5)
        # change the floor: the pair cup-table only notices it through message passing
        p, b = points.copy(), boxes.copy()
        p[0], b[0] = p[0] * .1, b[0] + 1
        k = pairs.tolist().index([2, 1])
        changed = net(torch.tensor(p), torch.tensor(b), torch.zeros(4, 512), torch.tensor(pairs), torch.tensor(f))
        assert torch.allclose(out[k], changed[k], atol=1e-6) == (rounds == 0)
print("ok order of the objects does not matter, neighbors count only with message passing")

# the trained network with the names of the pipeline
from relationship_prediction.predict_graph import predict_relations
wall = box([0, -.02, 0], [5, 0, 2.5], 40000)
found = predict_relations([floor, table, cup, wall], ["floor-wood", "table-merged", "cup", "wall-other-merged"])
support = {"standing on", "supported by"}  # both are right, 3DSSG uses them side by side
assert support & set(found[1, 0]) and support & set(found[2, 1])
assert not support & set(found.get((0, 1), {})) and not support & set(found.get((1, 2), {}))
assert (2, 3) not in found and (2, 0) not in found
print("ok trained network: table on floor, cup on table, not the other way round, nothing between cup and wall")
