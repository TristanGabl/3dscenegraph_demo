"""Mask2Former (Swin-L, COCO panoptic) through Hugging Face transformers, without detectron2.

Writes per frame a compressed label image and the segment list, in the class order of detectron2:
    python tools/segment_frames.py <scan dir> <output dir>
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

NAME = "facebook/mask2former-swin-large-coco-panoptic"
scan, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(NAME)
model = Mask2FormerForUniversalSegmentation.from_pretrained(NAME).to(device).eval()
labels = model.config.id2label
stuff = set(range(80, 133))

for path in sorted(scan.glob("frame_*.jpg")):
    t = time.time()
    image = Image.open(path).convert("RGB")
    with torch.inference_mode():
        result = model(**processor(images=image, return_tensors="pt").to(device))
    # same thresholds as the detectron2 config
    result = processor.post_process_panoptic_segmentation(
        result, threshold=0.8, mask_threshold=0.5, overlap_mask_area_threshold=0.8,
        label_ids_to_fuse=stuff, target_sizes=[image.size[::-1]])[0]
    raw = result["segmentation"].cpu().numpy()
    segmentation, segments = np.zeros(raw.shape, np.uint8), []
    for s in result["segments_info"]:
        mask = raw == s["id"]
        if not mask.any():
            continue
        segments.append({"id": len(segments) + 1, "category_id": s["label_id"], "isthing": s["label_id"] < 80, "score": s["score"]})
        segmentation[mask] = len(segments)
    np.savez_compressed(out / (path.stem + ".npz"), segmentation=segmentation)
    (out / (path.stem + ".json")).write_text(json.dumps(segments))
    print(path.stem, f"{time.time() - t:.1f}s", [labels[s["category_id"]] for s in segments], flush=True)
(out / "labels.json").write_text(json.dumps(labels))
