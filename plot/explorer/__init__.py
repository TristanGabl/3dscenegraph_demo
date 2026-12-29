"""One HTML file to explore a scene graph inside its room. It works offline."""
import base64
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
STRUCTURE = ("wall", "floor", "ceiling")


def library():
    """three.js and its controls as one plain script. Phone viewers block modules from data: addresses."""
    three, exports = (HERE / "three.module.min.js").read_text().rsplit("export{", 1)
    names = [entry.split(" as ") for entry in exports[:exports.index("}")].split(",")]
    controls = (HERE / "OrbitControls.js").read_text().replace("export { OrbitControls };", "return OrbitControls;")
    controls = re.sub(r"import (\{.*?\}) from 'three';", r"const \1 = THREE;", controls, count=1, flags=re.S)
    script = (f'const THREE = (() => {{ "use strict"; {three}\nreturn {{{",".join(f"{n[-1]}:{n[0]}" for n in names)}}}; }})();\n'
              f'const OrbitControls = (() => {{ "use strict"; {controls}\n}})();')
    assert "</script" not in script and "<!--" not in script
    return script


def write_explorer(path, vertices, faces, colors, objects, relations):
    """vertices (n, 3) in meters with z up, colors (n, 3) uint8,
    objects: [(name, vertex indices)], relations: {(source, target): {relation: score}}"""
    encode = lambda array: base64.b64encode(np.ascontiguousarray(array).tobytes()).decode()
    low = vertices.min(axis=0)
    step = np.ptp(vertices, axis=0).max() / 65535
    owner = np.full(len(vertices), 65535, np.uint16)
    nodes = []
    for i, (name, index_set) in enumerate(objects):
        owner[index_set] = i
        points = vertices[index_set]
        nodes.append({"name": name, "center": ((points.min(axis=0) + points.max(axis=0)) / 2).round(3).tolist(), "extent": round(float(np.ptp(points, axis=0).max()), 3)})
    # relations to a floor or wall end at the spot next to the object, its center can be far away
    trees = {}

    def nearest(i, j):
        if not nodes[j]["name"].startswith(STRUCTURE) or nodes[i]["name"].startswith(STRUCTURE):
            return None
        points, center = vertices[objects[j][1]], nodes[i]["center"]
        if nodes[j]["name"].startswith("wall"):
            if j not in trees:
                trees[j] = cKDTree(points)
            return points[trees[j].query(center)[1]].round(3).tolist()
        # straight down or up, scans have holes in the floor below objects
        if j not in trees:
            trees[j] = cKDTree(points[:, :2])
        return [*center[:2], round(float(points[trees[j].query(center[:2])[1], 2]), 3)]

    edges = [{"source": int(i), "target": int(j), "relations": list(r), "scores": {k: round(s, 3) for k, s in r.items()}, "from": nearest(j, i), "to": nearest(i, j)} for (i, j), r in relations.items() if r]
    data = {"low": low.tolist(), "step": float(step), "vertices": encode(np.round((vertices - low) / step).astype("<u2")), "faces": encode(np.asarray(faces).astype("<u4")),
            "colors": encode(colors.astype(np.uint8)), "owner": encode(owner.astype("<u2")), "objects": nodes, "edges": edges}
    page = (HERE / "explorer.html").read_text()
    page = page.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    Path(path).write_text(page.replace("__LIBRARY__", library()))
