# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers>=5", "numpy"]
# ///
"""CLIP text embeddings of object names for the relation network: uv run tools/embed_names.py <3DSSG classes.txt>

Writes label_mapping/name_embeddings.npz with the names of 3DSSG, ScanNet200 and COCO, so the pipeline needs no text model.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, CLIPTextModelWithProjection

root = Path(__file__).resolve().parents[1]
names = {line.split("\t")[1] for line in open(sys.argv[1]) if "\t" in line}
names |= {n for n in (root / "tools/prompts/scannet200.txt").read_text().splitlines() if n}
names |= set(json.loads((root / "label_mapping/coco_id_to_name.json").read_text()).values())
names = sorted(names)
text = [f"a photo of a {n.split('-')[0] if n.endswith(('-merged', '-stuff', '-other')) else n.replace('-', ' ')}" for n in names]
model = "openai/clip-vit-base-patch16"
tokens = AutoTokenizer.from_pretrained(model)(text, padding=True, return_tensors="pt")
with torch.no_grad():
    e = CLIPTextModelWithProjection.from_pretrained(model)(**tokens).text_embeds
e = e / e.norm(dim=1, keepdim=True)
np.savez_compressed(root / "label_mapping/name_embeddings.npz", names=np.array(names), embeddings=e.numpy().astype(np.float16))
print(len(names), "names")
