"""Compare two output folders of run_pipeline.py: python tests/compare_outputs.py <dir a> <dir b>"""
import pickle, re, sys
from pathlib import Path

import numpy as np

a, b = Path(sys.argv[1]), Path(sys.argv[2])
SKIP = {"times.json"}
files = lambda d: {p.relative_to(d) for p in d.rglob("*") if p.is_file() and p.name not in SKIP}


def content(root, p):
    data = (root / p).read_bytes()
    if p.suffix == ".html":  # plot ids are random, the title holds the output path
        data = re.sub(rb"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", b"ID", data)
        data = data.replace(str(root.resolve()).replace("/", "\\u002f").encode(), b"ROOT")
    if p.suffix == ".pkl":  # torch writes random storage keys
        seg, info = pickle.loads(data)
        data = (seg.shape, seg.numpy().tobytes(), info)
    return data


def observations(root):
    """vertex -> frames, from the old (pickled sets) or the new (bool matrix) file"""
    p = next(root.rglob("mesh_vertices_frame_observations.np*"))
    if p.suffix == ".npy":
        return [sorted(s) for s in np.load(p, allow_pickle=True)]
    f = np.load(p)
    return [sorted(f["frames"][row].tolist()) for row in f["observations"]]


is_obs = lambda p: p.name.startswith("mesh_vertices_frame_observations")
fa, fb = ({p for p in files(d) if not is_obs(p)} for d in (a, b))
bad = [f"only in one folder: {p}" for p in sorted(fa ^ fb)]
bad += [f"differs: {p}" for p in sorted(fa & fb) if content(a, p) != content(b, p)]
if observations(a) != observations(b):
    bad.append("differs: frame observations")
print("\n".join(bad) or f"identical: {len(fa)} files and the frame observations")
sys.exit(bool(bad))
