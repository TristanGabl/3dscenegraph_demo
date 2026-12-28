"""Run the pipeline without Mask2Former, for timing and for comparing outputs.

Only the network is replaced: the stand-in builds panoptic segments from the
depth maps (one segment per 3D grid cell), so they agree between views.

    python tests/run_pipeline.py <scan dir> <output dir> [--repo DIR] [--no-viz]
"""
import argparse, json, os, sys, time, types
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("scan")
p.add_argument("output")
p.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
p.add_argument("--no-viz", action="store_true")
p.add_argument("--multi-view", action="store_true", help="objects from the masks of all frames")
p.add_argument("--masks", help="output folder of tools/segment_frames.py, instead of the stand-in")
p.add_argument("--debug", action="store_true")
p.add_argument("--cell", type=float, default=0.6)
a = p.parse_args()
scan, output = os.path.abspath(a.scan), os.path.abspath(a.output)
a.masks = a.masks and os.path.abspath(a.masks)
os.chdir(a.repo)
sys.path.insert(0, a.repo)

import cv2
import numpy as np
import torch

NAMES = json.load(open("label_mapping/coco_id_to_name.json"))
CLASSES = [NAMES[str(i)] for i in range(len(NAMES) - 1)]
if a.masks:  # the masks can bring their own names
    CLASSES = list(json.load(open(os.path.join(a.masks, "labels.json"))).values())
# classes the pipeline treats differently: "floor"/"wall"/"table"/"ceiling" are never split
PALETTE = [CLASSES.index(n) for n in ("chair", "couch", "book", "tv", "floor-wood")]
FRAMES = iter(sorted(Path(scan).glob("frame_*.jpg")))


def real_panoptic(path):
    folder = Path(a.masks)
    return torch.from_numpy(np.load(folder / f"{path.stem}.npz")["segmentation"].astype(np.int32)), json.load(open(folder / f"{path.stem}.json"))


def fake_panoptic(path):
    depth = cv2.imread(str(path).replace("frame_", "depth_").replace(".jpg", ".png"), cv2.IMREAD_UNCHANGED) / 1000
    info = json.load(open(path.with_suffix(".json")))
    P = np.array(info["projectionMatrix"]).reshape(4, 4)
    pose = np.array(info["cameraPoseARFrame"]).reshape(4, 4)
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = -depth
    x = ((2 * (u + .5) / w - 1) * depth - P[0, 2] * z) / P[0, 0]
    y = ((1 - 2 * (v + .5) / h) * depth - P[1, 2] * z) / P[1, 1]
    world = np.stack([x, y, z, np.ones_like(z)], -1) @ pose.T
    cell = np.floor(world[..., :3] / a.cell).astype(int)
    key = (cell[..., 0] * 7 + cell[..., 1] * 3 + cell[..., 2] * 5) % 11
    cat = np.array([PALETTE[k % len(PALETTE)] for k in range(11)])[key]
    _, inst = np.unique(np.concatenate([cell.reshape(-1, 3), cat.reshape(-1, 1)], 1), axis=0, return_inverse=True)
    inst = inst.reshape(h, w)
    seg, segs = np.zeros((h, w), np.int32), []
    for i in np.unique(inst):
        m = inst == i
        if m.sum() < 150:
            continue
        segs.append({"id": len(segs) + 1, "isthing": True, "category_id": int(cat[m][0])})
        seg[m] = len(segs)
    img_h, img_w = cv2.imread(str(path)).shape[:2]
    seg = cv2.resize(seg, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy(seg), segs


class Predictor:
    def __init__(self, cfg):
        self.metadata = types.SimpleNamespace(
            stuff_classes=CLASSES, stuff_colors=[[i, 255 - i, 90] for i in range(len(CLASSES))])

    def __call__(self, image):
        return {"panoptic_seg": (real_panoptic if a.masks else fake_panoptic)(next(FRAMES))}


class Vis:
    def __init__(self, image, *_, **__): self.image = image
    def draw_panoptic_seg_predictions(self, *_): return self
    def save(self, path): cv2.imwrite(path, self.image[:, :, ::-1])


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__path__ = []
    m.__dict__.update(attrs)
    sys.modules[name] = m


cfg = types.SimpleNamespace(DATASETS=types.SimpleNamespace(TEST=["x"]))
module("detectron2")
module("detectron2.config", get_cfg=lambda: cfg)
module("detectron2.data", MetadataCatalog=types.SimpleNamespace(get=lambda n: None))
module("detectron2.data.detection_utils", read_image=lambda p, format: cv2.imread(p))
module("detectron2.projects")
module("detectron2.projects.deeplab", add_deeplab_config=lambda c: None)
module("detectron2.engine")
module("detectron2.engine.defaults", DefaultPredictor=Predictor)
module("detectron2.utils")
module("detectron2.utils.visualizer", ColorMode=types.SimpleNamespace(IMAGE=0), Visualizer=Vis)
module("mask2former", add_maskformer2_config=lambda c: None)

import scenegraph3d
from scenegraph3d import SceneGraph3D

SceneGraph3D.setup_config = lambda self, args: cfg
times = {}


def timed(owner, name):
    f = getattr(owner, name)
    def wrapper(*args, **kw):
        t = time.perf_counter()
        try:
            return f(*args, **kw)
        finally:
            times[name] = times.get(name, 0) + time.perf_counter() - t
    setattr(owner, name, wrapper)


for n in ("run_mask2former", "distribute_panoptic_segmentations", "create_graph_edges", "create_3dscenegraph_objects",
          "duplicate_double_check_mask2former", "assign_lost_vertices_to_nearest_object", "update_neighbors",
          "create_multi_view_objects", "save_object_vertices", "save_segmented_pointcloud"):
    if hasattr(SceneGraph3D, n):
        timed(SceneGraph3D, n)

args = types.SimpleNamespace(input=[scan], output=output, opts=[], config_file="")
pipe = SceneGraph3D(args, a.debug, True, False, False, False, SAVE_VIZ=not a.no_viz, **({"MULTI_VIEW_INSTANCES": True, "MASKS_PATH": a.masks} if a.multi_view else {}))
t = time.perf_counter()
pipe.generate_3d_scene_graph()
times["total"] = time.perf_counter() - t
times["other"] = 2 * times["total"] - sum(times.values())
times["total without network stand-in"] = times["total"] - times["run_mask2former"]
print(f"objects: {len(pipe.objects)}, relations: {sum(bool(r) for row in pipe.edge_relationships for r in row)}")
for k, s in times.items():
    print(f"{s:8.3f} s  {k}")
json.dump(times, open(os.path.join(output, "times.json"), "w"), indent=1)
