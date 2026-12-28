"""Depth image of the mesh as a camera sees it, to find out which vertices an image really shows."""
import numpy as np

NEAR = 0.05            # triangles closer than this (or behind the camera) are left out
CHUNK = 2_000_000      # pixels tested at once


def render_depth(x, y, z, faces, height, width):
    """x, y: vertices in pixels (0 = left or top image border), z: distance along the viewing direction.
    Returns the distance of the nearest triangle at every pixel center, inf where there is none."""
    x, y = x - 0.5, y - 0.5  # pixel centers at whole numbers
    faces = faces[(z[faces] > NEAR).all(axis=1)]
    x, y, z = x[faces], y[faces], z[faces]
    left, right = np.ceil(x.min(axis=1)).clip(0), np.floor(x.max(axis=1)).clip(max=width - 1)
    top, bottom = np.ceil(y.min(axis=1)).clip(0), np.floor(y.max(axis=1)).clip(max=height - 1)
    size = np.maximum(right - left, bottom - top) + 1
    inside = np.flatnonzero((right >= left) & (bottom >= top))
    depth = np.full(height * width, np.inf)
    # triangles with boxes of similar size together, so that each group is one array operation
    group = 2 ** np.ceil(np.log2(size[inside])).astype(int)
    for s in np.unique(group):
        members, (dy, dx) = inside[group == s], np.mgrid[:s, :s].reshape(2, -1)
        for i in np.array_split(members, len(members) * s * s // CHUNK + 1):
            px, py = left[i, None] + dx, top[i, None] + dy
            (x0, x1, x2), (y0, y1, y2) = x[i].T[:, :, None], y[i].T[:, :, None]
            area = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            area = np.where(np.abs(area) < 1e-12, np.nan, area)
            a = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / area
            b = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / area
            c = 1 - a - b
            hit = (np.minimum(np.minimum(a, b), c) >= -1e-6) & (px < width) & (py < height)
            inverse = a / z[i, 0, None] + b / z[i, 1, None] + c / z[i, 2, None]  # 1/z is linear in the image
            np.minimum.at(depth, (py[hit] * width + px[hit]).astype(int), 1 / inverse[hit])
    return depth.reshape(height, width)
