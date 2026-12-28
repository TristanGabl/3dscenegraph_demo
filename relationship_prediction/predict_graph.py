"""Relations between the objects of a scan with the trained graph network."""
import json
from pathlib import Path

import numpy as np
import torch

from relationship_prediction.graph_features import PAIR_FEATURES, object_features, pair_features
from relationship_prediction.graph_net import RelationGraphNet

ROOT = Path(__file__).resolve().parents[1]


def predict_relations(points, names, device="cpu"):
    """points: one (n, 3) array per object, meters, z up. names: any text, names without an embedding count as unknown.

    Returns {(source, target): {relation: score}} with the relations above their threshold; pairs without a relation are missing.
    """
    pairs, features = pair_features(points)
    if not len(pairs):
        return {}
    boxes, samples = object_features(points, np.random.default_rng(0))
    table = np.load(ROOT / "label_mapping/name_embeddings.npz")
    table = dict(zip(table["names"].tolist(), table["embeddings"]))
    # "floor-wood" -> "floor": the network learned plain names
    simplified = json.loads((ROOT / "label_mapping/coco_name_to_name_simplified.json").read_text())
    embeddings = np.array([table.get(simplified.get(n, n), np.zeros(512)) for n in names], np.float32)

    checkpoint = torch.load(ROOT / "relationship_prediction/relation_graph_net.pth", map_location=device, weights_only=False)
    relations = checkpoint["relations"]
    model = RelationGraphNet(len(relations), len(PAIR_FEATURES), rounds=checkpoint["rounds"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    with torch.no_grad():
        scores = model(*(torch.as_tensor(x, device=device) for x in (samples, boxes, embeddings, pairs, features))).sigmoid().cpu().numpy()
    result = {}
    for pair, row in zip(pairs.tolist(), scores):
        found = {relations[r]: float(row[r]) for r in np.flatnonzero(row > checkpoint["thresholds"])}
        if len(found) > 1:
            found.pop("close by", None)  # says nothing new next to "standing on"
        if found:
            result[tuple(pair)] = dict(sorted(found.items(), key=lambda x: -x[1]))
    return result
