"""Turn 3RScan and 3DSSG into training graphs: python tools/prepare_3dssg.py <3RScan dir> <3DSSG dir> <output file>

3DSSG dir: the unpacked 3DSSG.zip and 3DSSG_subset.zip (the subset only gives the official split).
"""
import json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relationship_prediction.graph_features import object_features, pair_features


def read_labeled_vertices(path):
    with open(path, "rb") as f:
        header = 1
        for line in f:
            if line.startswith(b"element vertex"):
                n = int(line.split()[2])
            if line.startswith(b"end_header"):
                break
            header += 1
    data = pd.read_csv(path, sep=" ", header=None, skiprows=header, nrows=n, usecols=[0, 1, 2, 6], engine="c").to_numpy()
    return data[:, :3], data[:, 3].astype(int)


def prepare(job):
    path, scan, names, relations = job
    vertices, ids = read_labeled_vertices(path)
    order = np.argsort(ids, kind="stable")
    used, start = np.unique(ids[order], return_index=True)
    points = dict(zip(used.tolist(), np.split(vertices[order], start[1:])))
    keep = [i for i in names if len(points.get(i, ())) >= 10]
    rng = np.random.default_rng(int(scan[:8], 16))
    boxes, samples = object_features([points[i] for i in keep], rng)
    pairs, features = pair_features([points[i] for i in keep])
    return {"scan": scan, "ids": keep, "names": [names[i] for i in keep], "points": samples.astype(np.float16), "boxes": boxes,
            "aabb": np.array([[*points[i].mean(0), *np.ptp(points[i], 0)] for i in keep], np.float32),
            "pairs": pairs, "pair_features": features, "relations": relations}


if __name__ == "__main__":
    scans, labels, out = map(Path, sys.argv[1:4])
    find = lambda name: next(p for p in labels.rglob(name) if "subset" not in str(p))
    names = {s["scan"]: {int(o["id"]): o["label"] for o in s["objects"]} for s in json.load(open(find("objects.json")))["scans"]}
    relations = {s["scan"]: [(a, b, r) for a, b, _, r in s["relationships"]] for s in json.load(open(find("relationships.json")))["scans"]}
    split = {s["scan"]: name for name in ("train", "validation") for s in json.load(open(next(labels.rglob(f"relationships_{name}.json"))))["scans"]}
    room = {}  # scans of the same room share the reference scan
    for r in json.load(open(scans / "3RScan.json")):
        for s in (r["reference"], *(x["reference"] for x in r["scans"])):
            room[s] = r["reference"]
    jobs = [(p, s, names[s], relations[s]) for s in sorted(relations) if s in split and (p := scans / s / "labels.instances.annotated.v2.ply").exists()]
    print(f"{len(jobs)} of {len(relations)} labeled scans", flush=True)
    start, graphs = time.time(), []
    with ProcessPoolExecutor(8) as pool:
        for g in pool.map(prepare, jobs, chunksize=4):
            graphs.append({**g, "split": split[g["scan"]], "room": room[g["scan"]]})
    pickle.dump(graphs, open(out, "wb"))
    print(f"{sum(len(g['ids']) for g in graphs)} objects, {sum(len(g['pairs']) for g in graphs)} directed pairs, {time.time() - start:.0f} s")
