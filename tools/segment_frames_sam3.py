# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "torchvision", "transformers>=5", "pillow", "numpy"]
# ///
"""SAM 3 with a free list of object names, same output format as segment_frames.py.

    uv run tools/segment_frames_sam3.py <scan dir> <output dir> [--limit N] [--prompts tools/prompts/scannet200.txt]

Needs access to https://huggingface.co/facebook/sam3 and a Hugging Face login (`hf auth login`).
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

p = argparse.ArgumentParser()
p.add_argument("scan", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--limit", type=int)
p.add_argument("--prompts", type=Path, help="text file with one object name per line, instead of the list below")
p.add_argument("--threshold", type=float, default=0.5)
p.add_argument("--duplicate-iou", type=float, default=0.7)
a = p.parse_args()

# text prompt -> name in the pipeline (COCO name if there is one)
PROMPTS = {
    "bed": "bed", "pillow": "pillow", "blanket": "blanket", "chair": "chair", "couch": "couch", "table": "table-merged",
    "cabinet": "cabinet-merged", "shelf": "shelf", "door": "door-stuff", "window": "window-other", "curtain": "curtain",
    "wall": "wall-other-merged", "floor": "floor-wood", "ceiling": "ceiling-merged", "rug": "rug-merged", "lamp": "light",
    "picture": "picture", "mirror": "mirror-stuff", "tv": "tv", "laptop": "laptop", "keyboard": "keyboard", "bottle": "bottle",
    "cup": "cup", "book": "book", "backpack": "backpack", "bag": "handbag", "box": "box", "potted plant": "potted plant",
    "power strip": "power strip", "cable": "cable", "shoe": "shoe", "trash can": "trash can", "towel": "towel",
    "clothes": "clothes", "sink": "sink", "toilet": "toilet", "microwave": "microwave", "refrigerator": "refrigerator", "suitcase": "suitcase",
}
if a.prompts:
    PROMPTS = {n: PROMPTS.get(n, n) for n in a.prompts.read_text().splitlines() if n}
coco = json.loads((Path(__file__).resolve().parents[1] / "label_mapping/coco_id_to_name.json").read_text())
names = [coco[str(i)] for i in range(133)]
names += [n for n in dict.fromkeys(PROMPTS.values()) if n not in names]



def quarter_turns(paths):
    """How often np.rot90 has to turn each image until it is upright; from the camera poses (y is up in phone scans)."""
    turns = {}
    for path in paths:
        info = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
        if "cameraPoseARFrame" in info:
            right, up = np.reshape(info["cameraPoseARFrame"], (4, 4))[1, :2]  # the up direction, seen in the image
            if np.hypot(right, up) > 0.3:  # else the camera looks straight up or down
                turns[path] = round(np.degrees(np.arctan2(right, up)) / 90) % 4
    usual = max(set(turns.values()), key=list(turns.values()).count) if turns else 0
    return {path: turns.get(path, usual) for path in paths}


device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
processor = Sam3Processor.from_pretrained("facebook/sam3")
model = Sam3Model.from_pretrained("facebook/sam3").to(device).eval()
(a.output / "all").mkdir(parents=True, exist_ok=True)

texts = {}  # the text features are the same for every image
with torch.inference_mode():
    for prompt in PROMPTS:
        text = processor(text=prompt, return_tensors="pt").to(device)
        texts[prompt] = {"text_embeds": model.get_text_features(**text), "attention_mask": text.attention_mask}

for path, turn in quarter_turns(sorted(a.scan.glob("frame_*.jpg"))[:a.limit]).items():
    t = time.time()
    image = Image.open(path).convert("RGB")
    width, height = image.size
    image = Image.fromarray(np.rot90(np.array(image), turn))  # SAM 3 misses many objects in sideways images
    found = []  # score, name, mask
    with torch.inference_mode():
        inputs = processor(images=image, return_tensors="pt").to(device)
        vision = model.get_vision_features(pixel_values=inputs.pixel_values)
        for prompt, name in PROMPTS.items():
            result = processor.post_process_instance_segmentation(
                model(vision_embeds=vision, **texts[prompt]), threshold=a.threshold, mask_threshold=0.5,
                target_sizes=inputs["original_sizes"].tolist())[0]
            found += [(float(s), name, np.rot90(m.cpu().numpy().astype(bool), -turn)) for s, m in zip(result["scores"], result["masks"])]

    # all masks as found; they can overlap, which the single layer below cannot show
    if found:
        np.savez_compressed(a.output / "all" / f"{path.stem}.npz", masks=np.packbits(np.stack([m for _, _, m in found]), axis=-1),
                            scores=[s for s, _, _ in found], names=[n for _, n, _ in found], width=width)

    # the same thing found with two names: keep the better score
    found.sort(key=lambda x: -x[0])
    kept = []
    for score, name, mask in found:
        if mask.any() and all((mask & m).sum() / (mask | m).sum() < a.duplicate_iou for _, _, m in kept):
            kept.append((score, name, mask))

    kept = kept[:255]  # ids are 8 bit

    # large masks first, so that a pillow lies on top of the bed
    kept.sort(key=lambda x: -x[2].sum())
    raw = np.zeros((height, width), np.uint8)
    for i, (_, _, mask) in enumerate(kept, 1):
        raw[mask] = i
    segmentation, segments = np.zeros_like(raw), []
    for i, (score, name, _) in enumerate(kept, 1):
        if (raw == i).any():
            segments.append({"id": len(segments) + 1, "category_id": names.index(name), "score": score})
            segmentation[raw == i] = len(segments)
    np.savez_compressed(a.output / f"{path.stem}.npz", segmentation=segmentation)
    (a.output / f"{path.stem}.json").write_text(json.dumps(segments))
    print(path.stem, f"{time.time() - t:.1f}s", [f"{names[s['category_id']]} {s['score']:.2f}" for s in segments], flush=True)
(a.output / "labels.json").write_text(json.dumps(dict(enumerate(names))))
