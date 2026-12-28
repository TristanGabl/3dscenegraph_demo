"""Masks of tools/segment_frames.py and tools/segment_frames_sam3.py."""
import json
from pathlib import Path

import numpy as np

DUPLICATE_IOU = 0.7  # two masks of one image above this show the same thing, found with two names


def load_masks(folder, frame):
    """Masks of a frame as (n, height, width) uint8 and their names. The masks can overlap if the tool saved them so."""
    folder = Path(folder)
    if (folder / "all").is_dir():
        path = folder / "all" / f"{frame}.npz"
        if not path.exists():  # nothing found in this image
            return np.zeros((0, 1, 1), np.uint8), []
        with np.load(path) as f:
            masks, scores, names = np.unpackbits(f["masks"], axis=-1)[..., :int(f["width"])], f["scores"], f["names"].tolist()
        keep = best_of_duplicates(masks, scores)
        return masks[keep], [names[i] for i in keep]
    segmentation = np.load(folder / f"{frame}.npz")["segmentation"]
    labels = json.loads((folder / "labels.json").read_text())
    segments = json.loads((folder / f"{frame}.json").read_text())
    return split_segmentation(segmentation, segments), [labels[str(s["category_id"])] for s in segments]


def split_segmentation(segmentation, segments):
    """one mask per segment; the ids of the segments are 1, 2, ..."""
    return (segmentation[None] == np.arange(1, len(segments) + 1)[:, None, None]).astype(np.uint8)


def best_of_duplicates(masks, scores):
    small = masks[:, ::4, ::4].reshape(len(masks), -1).astype(np.float32)  # every 4th pixel is enough for the overlap
    inter = small @ small.T
    size = np.diag(inter)
    iou = inter / np.maximum(size[:, None] + size[None] - inter, 1)
    keep = []
    for i in np.argsort(-scores, kind="stable"):
        if size[i] and (iou[i, keep] < DUPLICATE_IOU).all():
            keep.append(int(i))
    return keep
