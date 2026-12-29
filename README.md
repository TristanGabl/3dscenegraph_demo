# 3dscenegraph_demo:
This is a demo for to showcase the method for generating 3D scene graphs as described in my thesis project "Software pipeline for 3D Scene Graphs".

At this point I want to thank my advisors Dr. Dániel Béla Baráth and Prof. Dr. Marc Pollefeys!

![Demo Screenshot](.read_me_images/title.png)

# Setup and dependencies (tested on Ubuntu 22.04):
1. Clone the repository.

2. Create a venv (python 3.10.12, pip 25.1.1) to install following dependencies in. Was tested on [lighting.ai](https://lightning.ai) server with NVIDIA T4 GPU. 
```bash
python -m venv .venv
```
3. Run following commands to install basic dependencies.
```bash
pip install torch==2.2.0+cu121 torchvision==0.17.0+cu121 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
pip install trimesh==4.6.4
pip install plotly==6.0.0
pip install pandas==2.2.3
pip install plyfile==1.1
pip install open3d==0.19.0
pip install seaborn==0.13.2
pip install scipy==1.15.3
```
5. Run through mask2former installation by stepping through mask2former_install_help.ipynb notebook. This can be a bit tricky without a nvidia gpu, please help yourself to other sources on installation issues. Sometimes need to run "git clone https:/github.com/facebookresearch/Mask2Former.git" in terminal manually before.

4. Download mask2former model (or different model of your choise from model Zoo).
```bash
wget -P model_weights/ https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/panoptic/maskformer2_swin_large_IN21k_384_bs16_100ep/model_final_f07440.pkl
```

5. Unzip the example scan or self scanned (3D Scanner App) scan in scans/ folder.
```bash
unzip scans/Untitled_Scan_20_18_44.zip -d scans/
```

6. Run the main script.
```bash
python main.py --input scans/Untitled_Scan_20_18_44/ 
```

7. Open 3dscenegraph_demo/output/2025_05_30_20_18_10/plot/explorer.html in a browser: the room with its graph. Click an object to see its relations.

# Relations from a graph network:
With objects from all images (`MULTI_VIEW_INSTANCES`), a graph network fills the edges. Objects are nodes, pairs up to 50 cm apart are edges. Every relation gets its own yes/no score, so a pair can have several relations or none. Trained on 3RScan and 3DSSG:
```
python tools/prepare_3dssg.py <3RScan dir> <3DSSG dir> graphs.pkl
python tools/train_relations.py graphs.pkl <output dir> --name-noise
```

# Same object, same id in every image:
Mask2Former numbers its masks anew in every image. `multi_view_instances.py` links them through the mesh: two masks are one object if most images that see both agree. `result/object_frames.json` lists the masks of each object per image. The masks of an image may overlap (a seat and its toilet), and objects that only one image shows are dropped. Set `MULTI_VIEW_INSTANCES = False` in `main.py` for the method of the thesis (one image decides).

![Ids before and after](.read_me_images/same_object_ids.jpg)

Try it without a GPU, with saved Mask2Former masks (made by `tools/segment_frames.py`):
```bash
python tests/run_pipeline.py scans/2025_05_30_20_18_10 output/multi_view --masks tests/example_masks --multi-view
```

# Check changes to the code:
Runs everything except Mask2Former (replaced by a stand-in, so no GPU or weights needed), prints the time per step, and compares two output folders.
```bash
python tests/run_pipeline.py scans/2025_05_30_20_18_10 output/before
python tests/run_pipeline.py scans/2025_05_30_20_18_10 output/after
python tests/compare_outputs.py output/before output/after
```
