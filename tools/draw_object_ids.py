"""Draw the object ids of several runs into the scan images, one row per run.

    python tools/draw_object_ids.py <scan dir> <picture> <masks dir>=<output dir>=<title> ...
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masks import load_masks

scan, picture, runs = Path(sys.argv[1]), sys.argv[2], [r.split("=") for r in sys.argv[3:]]
frames = [p.stem for p in sorted(scan.glob("frame_*.jpg"))]
frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 5).round().astype(int)]
W, H = 560, 420
colors = [tuple(int(c) for c in cv2.cvtColor(np.uint8([[[(i * 67) % 180, 190, 235]]]), cv2.COLOR_HSV2BGR)[0, 0]) for i in range(500)]


def bar(text, height=44):
    return cv2.putText(np.full((height, W * len(frames), 3), 30, np.uint8), text, (12, 31), 0, 0.85, (255, 255, 255), 2, cv2.LINE_AA)


rows = []
for masks, output, title in runs:
    objects = json.load(open(f"{output}/{scan.resolve().name}/result/object_frames.json"))
    row = []
    for frame in frames:
        image = cv2.resize(cv2.imread(str(scan / f"{frame}.jpg")), (W, H), interpolation=cv2.INTER_AREA)
        frame_masks = [cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in load_masks(masks, frame)[0]]
        labels = []
        for i, obj in enumerate(objects):
            m = np.any([frame_masks[k - 1] for k in obj["masks"].get(frame, [])], axis=0)
            if m.any():
                image[m] = 0.45 * image[m] + 0.55 * np.array(colors[i])
                # label at the point that is farthest from the border of the mask
                y, x = np.unravel_index(cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1].argmax(), m.shape)
                labels.append((str(i), int(x) - 6, int(y) + 6))
        for text, x, y in labels:
            cv2.putText(image, text, (x, y), 0, 0.6, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(image, text, (x, y), 0, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        row.append(image)
    names = ", ".join(f"{i} {o['object'].split(' #')[0].replace('-merged', '').replace('-other', '')}" for i, o in enumerate(objects))
    rows += [bar(f"{title}: {len(objects)} objects"), np.hstack(row), bar(names)]
cv2.imwrite(picture, np.vstack(rows))
