"""Compare the objects of a run with the true labels of a converted MultiScan scan. Names do not count.

    python tools/evaluate_objects.py <converted scan> <masks dir or -> <output dir> [--json FILE]

Object shapes, one-to-one matching by IoU over the vertices that at least one image sees:
    recall: true objects that were found, precision: found objects that are true
Same object over the images; a sighting is one true object that is visible in one image:
    masks: sightings with a fitting 2D mask (IoU >= 0.5), the upper limit for the next number
    images: sightings where this mask also belongs to the one object that stands for the true object
    wrong links: masks inside of an object that show another true object than most of its masks
Walls, floors and ceilings do not count, and neither do vertices without a label (as in the MultiScan benchmark).
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masks import load_masks

STRUCTURE = {"wall", "shower_wall", "short_wall", "stall_wall", "low_wall", "floor", "shower_floor", "ceiling", "suspended_ceiling"}
MIN_VERTICES = 100  # smaller true objects are ignored, as in the ScanNet benchmark
MIN_SIGHTING = 50   # visible vertices of a true object in one image


def overlaps(a, n_a, b, n_b):
    """Intersections and IoU of two labelings (-1 = none) of the same vertices."""
    both = (a >= 0) & (b >= 0)
    inter = np.bincount(a[both] * n_b + b[both], minlength=n_a * n_b).reshape(n_a, n_b)
    size_a, size_b = np.bincount(a[a >= 0], minlength=n_a), np.bincount(b[b >= 0], minlength=n_b)
    return inter, inter / np.maximum(size_a[:, None] + size_b[None] - inter, 1)


def score_shapes(true, n_true, counted, found, n_found, seen):
    """true, found: object per vertex or -1; counted: which true objects are real objects with a label"""
    true, found = np.where(seen, true, -1), np.where(seen, found, -1)
    counted = counted & (np.bincount(true[true >= 0], minlength=n_true) >= MIN_VERTICES)
    inter, iou = overlaps(true, n_true, found, n_found)
    size = np.bincount(found[found >= 0], minlength=n_found)
    # an unmatched object that lies mostly on walls, small objects or unlabeled vertices is not an error
    ignorable = size - inter[counted].sum(axis=0) > 0.5 * size
    result = {"true objects": int(counted.sum())}
    best = np.zeros(n_true)
    for threshold in np.round(np.arange(0.25, 1, 0.05), 2):
        valid = np.where((iou >= threshold) & counted[:, None], iou, 0)
        rows, cols = linear_sum_assignment(-(valid + (valid > 0)))
        hit = valid[rows, cols] > 0
        if threshold == 0.25:
            best[rows[hit]] = valid[rows, cols][hit]
        wrong = np.setdiff1d(np.flatnonzero((size > 0) & ~ignorable), cols[hit])
        result[f"hits {threshold:.2f}"], result[f"wrong {threshold:.2f}"] = int(hit.sum()), len(wrong)
    return result, best, counted


def score_images(true, n_true, counted, visible, masks, object_of_mask, n_found):
    """visible: (vertices, frames); masks: list of (frame, visible vertices of the mask); object_of_mask: object or -1"""
    size = np.stack([np.bincount(true[v & (true >= 0)], minlength=n_true) for v in visible.T], axis=1)
    fitting, shown = {}, {}
    for (f, vertices), obj in zip(masks, object_of_mask):
        labels = true[vertices][true[vertices] >= 0]
        inter = np.bincount(labels, minlength=n_true)
        for g in np.flatnonzero(inter / np.maximum(size[:, f] + len(vertices) - inter, 1) >= 0.5):
            fitting.setdefault((g, f), set()).add(obj)
        if obj >= 0 and len(labels) >= 30:
            shown.setdefault(obj, []).append(int(inter.argmax()))
    sightings = [(g, f) for g, f in zip(*np.nonzero(size >= MIN_SIGHTING)) if counted[g]]
    linked = np.zeros((n_true, n_found), int)
    for g, f in sightings:
        for obj in fitting.get((g, f), set()) - {-1}:
            linked[g, obj] += 1
    links = [(len(g), max(g.count(x) for x in set(g))) for g in shown.values()]
    return {"sightings": len(sightings), "with mask": sum(s in fitting for s in sightings), "linked": int(linked[linear_sum_assignment(-linked)].sum()),
            "links": sum(n for n, _ in links), "wrong links": sum(n - most for n, most in links)}


def look(scan, frame, vertices, folder):
    """which vertices the image sees, and the visible vertices of each of its masks"""
    info = json.loads((scan / f"{frame}.json").read_text())
    clip = np.c_[vertices, np.ones(len(vertices))] @ (np.reshape(info["projectionMatrix"], (4, 4)) @ np.linalg.inv(np.reshape(info["cameraPoseARFrame"], (4, 4)))).T
    depth = cv2.imread(str(scan / f"{frame.replace('frame', 'depth')}.png"), cv2.IMREAD_UNCHANGED) / 1000
    front = np.flatnonzero(clip[:, 3] > 0.05)
    x, y = (clip[front, 0] / clip[front, 3] + 1) / 2, (1 - clip[front, 1] / clip[front, 3]) / 2
    ok = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
    front, x, y = front[ok], x[ok], y[ok]
    look_up = lambda image: image[(y * image.shape[0]).astype(int), (x * image.shape[1]).astype(int)]
    near = np.abs(look_up(depth) - clip[front, 3]) < 0.05
    visible = np.zeros(len(vertices), bool)
    visible[front[near]] = True
    return visible, [front[near & (look_up(mask) > 0)] for mask in (load_masks(folder, frame)[0] if folder else [])]


def summary(r):
    share = lambda a, b: f"{a / b:4.0%} ({a}/{b})" if b else "-"
    lines = [f"IoU >= {t}: recall {share(r[f'hits {t}'], r['true objects'])}, precision {share(r[f'hits {t}'], r[f'hits {t}'] + r[f'wrong {t}'])}" for t in ("0.25", "0.50", "0.75")]
    if r.get("links"):
        lines.append(f"images: with mask {share(r['with mask'], r['sightings'])}, and linked {share(r['linked'], r['sightings'])}, wrong links {share(r['wrong links'], r['links'])}")
    return "\n".join(lines)


if __name__ == "__main__":
    import trimesh
    from scipy.spatial import cKDTree

    p = argparse.ArgumentParser()
    p.add_argument("scan", type=Path)
    p.add_argument("masks")
    p.add_argument("output", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    masks = None if a.masks == "-" else Path(a.masks)

    # the pipeline merges equal vertices, so match its vertices to the labeled ones by position
    vertices = np.array(trimesh.load_mesh(a.scan / "export_refined.obj").vertices)
    labeled = np.load(a.scan / "true_objects.npz")
    distance, index = cKDTree(labeled["vertices"]).query(vertices)
    assert distance.max() < 1e-4, "the mesh does not fit to the labels"
    names = {int(k): v for k, v in json.loads((a.scan / "true_objects.json").read_text()).items()}
    n_true = max(names) + 1
    true = np.where(labeled["object_id"][index] > 0, labeled["object_id"][index], -1)
    counted = np.array([k in names and names[k] not in STRUCTURE and not names[k].lower().startswith("remove") for k in range(n_true)])

    folder = a.output / a.scan.resolve().name / "result"
    objects = json.loads((folder / "objects.json").read_text())
    found = np.full(len(vertices), -1)
    for i, o in enumerate(objects):
        found[o["index_set"]] = i
    frames = sorted(f.stem for f in a.scan.glob("frame_*.jpg"))
    visible, frame_masks = zip(*[look(a.scan, f, vertices, masks) for f in frames])
    visible = np.stack(visible, axis=1)

    result, best, counted = score_shapes(true, n_true, counted, found, len(objects), visible.any(axis=1))
    result["found objects"] = len(objects)
    if masks and (folder / "object_frames.json").exists():
        tracks = json.loads((folder / "object_frames.json").read_text())
        owner = {(f, k): i for i, t in enumerate(tracks) for f, numbers in t["masks"].items() for k in numbers}
        all_masks = [(i, m) for i, of_frame in enumerate(frame_masks) for m in of_frame]
        owners = [owner.get((frames[i], k), -1) for i, of_frame in enumerate(frame_masks) for k in range(1, len(of_frame) + 1)]
        result |= score_images(true, n_true, counted, visible, all_masks, owners, len(objects))
    print(summary(result))
    print("IoU per true object:", ", ".join(f"{names[g]} {best[g]:.2f}" for g in np.flatnonzero(counted)))
    if a.json:
        a.json.write_text(json.dumps(result | {"per object": {f"{names[g]}.{g}": round(float(best[g]), 3) for g in np.flatnonzero(counted)}}, indent=1))
