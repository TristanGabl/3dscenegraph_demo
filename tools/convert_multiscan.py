"""Convert a MultiScan scan to the folder format of the 3D Scanner App, plus true labels per vertex.

    python tools/convert_multiscan.py <scene_xxxxx_xx dir> <output dir> [--seconds 1] [--max-frames 60]

Takes the sharpest image of every time window. Needs no labels for that, so it works the same on own scans.
"""
import argparse, json, zlib
from pathlib import Path

import cv2
import numpy as np
import trimesh

p = argparse.ArgumentParser()
p.add_argument("scan", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--seconds", type=float, default=1.0, help="length of the time window per image")
p.add_argument("--max-frames", type=int, default=60)
a = p.parse_args()
name = a.scan.resolve().name
file = lambda ending: a.scan / f"{name}{ending}"
out = a.output / name
out.mkdir(parents=True, exist_ok=True)

meta = json.loads(file(".json").read_text())
stream = {s["type"]: s for s in meta["streams"]}
cameras = [json.loads(line) for line in file(".jsonl").read_text().splitlines()]

# the mesh is aligned (z-up, centered), the camera poses are not; the file holds the way from the mesh to the cameras
align = np.linalg.inv(np.array(json.loads(file(".align.json").read_text())["coordinate_transform"]).reshape(4, 4, order="F"))
Z_TO_Y_UP = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])  # the pipeline turns phone scans back to z-up


def sharpness():
    video, values = cv2.VideoCapture(str(file(".mp4"))), []
    while video.grab():
        ok, image = video.retrieve()
        if not ok:
            break
        values.append(cv2.Laplacian(cv2.cvtColor(image[::4, ::4], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    return np.array(values)


def depth_frames(wanted):
    """Depth in meters of the wanted frames; unpacks the stream piece by piece."""
    s = stream["lidar_sensor"]
    h, w = s["resolution"]
    dtype, scale = (np.float16, 1.0) if "float16" in s["encoding"] else (np.uint16, 0.001)
    size, wanted, data = h * w * 2, set(wanted), file(".depth.zlib").open("rb")
    head = data.read(2)
    data.seek(0)
    unpack = zlib.decompressobj(15 if head[0] == 0x78 and int.from_bytes(head, "big") % 31 == 0 else -15)
    buffer, index, result = bytearray(), 0, {}
    while chunk := data.read(1 << 22):
        buffer += unpack.decompress(chunk)
        while len(buffer) >= size:
            if index in wanted:
                result[index] = np.nan_to_num(np.frombuffer(bytes(buffer[:size]), dtype).reshape(h, w).astype(np.float32) * scale)
            del buffer[:size]
            index += 1
    return result, index


sharp = sharpness()
n = min(len(sharp), len(cameras))
windows = np.array_split(np.arange(n), max(1, min(a.max_frames, round(n / stream["color_camera"]["frequency"] / a.seconds))))
chosen = [int(w[sharp[w].argmax()]) for w in windows]
depths, n_depth = depth_frames(chosen)
print(f"{len(sharp)} images, {len(cameras)} cameras, {n_depth} depth maps; {len(chosen)} chosen")

# mesh and labels
mesh = trimesh.load(file(".ply"), process=False)
vertices = (np.c_[mesh.vertices, np.ones(len(mesh.vertices))] @ Z_TO_Y_UP.T)[:, :3]
with open(out / "export_refined.obj", "w") as f:
    np.savetxt(f, vertices, "v %.6f %.6f %.6f")
    np.savetxt(f, mesh.faces + 1, "f %d %d %d")
object_id = np.asarray(mesh.metadata["_ply_raw"]["face"]["data"]["objectId"]).ravel().astype(int)
labels = {o["objectId"]: o["label"].rsplit(".", 1)[0] for o in json.loads(file(".annotations.json").read_text())["objects"]}
vertex_object = np.zeros(len(vertices), int)  # 0 = no label
for k in labels:
    vertex_object[mesh.faces[object_id == k].ravel()] = k
np.savez_compressed(out / "true_objects.npz", vertices=vertices, object_id=vertex_object)
(out / "true_objects.json").write_text(json.dumps(labels, indent=1))

# images, cameras, depth
video, errors, index = cv2.VideoCapture(str(file(".mp4"))), [], 0
for number in chosen:
    while index < number:
        video.grab()
        index += 1
    ok, image = video.read()
    index += 1
    assert ok, f"image {number} is missing"
    h, w = image.shape[:2]
    K = np.array(cameras[number]["intrinsics"]).reshape(3, 3, order="F")
    pose = np.array(cameras[number]["transform"]).reshape(4, 4, order="F")
    pose = Z_TO_Y_UP @ align @ (pose / pose[3, 3])
    projection = np.array([[2 * K[0, 0] / w, 0, 1 - 2 * K[0, 2] / w, 0], [0, 2 * K[1, 1] / h, 2 * K[1, 2] / h - 1, 0], [0, 0, -1, -0.001], [0, 0, -1, 0]])
    cv2.imwrite(str(out / f"frame_{number:05d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / f"depth_{number:05d}.png"), np.clip(depths[number] * 1000, 0, 65535).astype(np.uint16))
    (out / f"frame_{number:05d}.json").write_text(json.dumps({"frame_index": number, "intrinsics": K.ravel().tolist(),
        "cameraPoseARFrame": pose.ravel().tolist(), "projectionMatrix": projection.ravel().tolist()}))
    # check: distance between the mesh and the measured depth
    clip = np.c_[vertices, np.ones(len(vertices))] @ (projection @ np.linalg.inv(pose)).T
    front = clip[:, 3] > 0.1
    x, y = (clip[front, 0] / clip[front, 3] + 1) / 2, (1 - clip[front, 1] / clip[front, 3]) / 2
    inside = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
    dh, dw = depths[number].shape
    errors.append(np.abs(depths[number][(y[inside] * dh).astype(int), (x[inside] * dw).astype(int)] - clip[front, 3][inside]))
errors = np.concatenate(errors)
print(f"{len(vertices)} vertices, {len(labels)} labels; mesh against depth: median {np.median(errors) * 100:.1f} cm, {np.mean(errors < 0.05):.0%} closer than 5 cm")
