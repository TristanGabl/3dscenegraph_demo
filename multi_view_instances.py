"""Objects that are consistent over all images: the same object gets the same id in every frame.

Follows the idea of MaskClustering (Yan et al., CVPR 2024): every 2D mask is a node, and two
masks belong to one object when most frames that see both show them inside of one mask.
The masks of a frame can overlap: a toilet seat can have its own mask and be part of the toilet mask.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

MIN_VERTICES = 30        # smaller masks and objects are noise
MIN_VISIBLE = 0.3        # a frame says something about a mask if it sees this share of its vertices
MIN_CONTAINED = 0.8      # share of the seen vertices that must lie in one mask of that frame
MAX_SPLIT = 0.3          # a mask that more frames than this split up covers several objects
MIN_CONSENSUS = 0.9      # share of the common frames that must agree before two masks are merged
MIN_FRAMES = 2           # an object that only one frame shows is not reliable


def cluster_masks(frame_of, masks, n_vertices, full_masks=None, structure=None):
    """
    frame_of: frame of each mask
    masks: visible vertices of each mask
    full_masks: same, used only to assign the vertices at the end; so masks can leave out unsafe mask borders
    structure: True for masks of walls, floors and ceilings; a thing cannot be a part of them

    Returns the object id per vertex (-1 = none) and per object its list of masks.
    """
    large = [m for m, vertices in enumerate(masks) if len(vertices) >= MIN_VERTICES]
    if not large:
        return np.full(n_vertices, -1), []
    inside = to_matrix([masks[m] for m in large], n_vertices)
    full = inside if full_masks is None else to_matrix([full_masks[m] for m in large], n_vertices)
    structure = np.zeros(len(large), bool) if structure is None else np.asarray(structure)[large]
    frames, frame_of = np.unique(np.asarray(frame_of)[large], return_inverse=True)
    n_frames = len(frames)
    size = np.asarray(inside.sum(axis=1)).ravel()

    # overlap[a, b]: vertices of mask a that lie in mask b; seen[a, f]: vertices of mask a that have any mask in frame f
    overlap = (inside @ inside.T).toarray()
    has_mask = np.stack([np.asarray(inside[frame_of == f].sum(axis=0)).ravel() > 0 for f in range(n_frames)], axis=1)
    seen = np.asarray(inside @ has_mask.astype(np.int32))
    observed = seen >= MIN_VISIBLE * size[:, None]
    contained = (overlap >= MIN_CONTAINED * np.maximum(seen[:, frame_of], 1)) & observed[:, frame_of]
    contained &= structure[:, None] == structure
    contained_in_frame = np.stack([contained[:, frame_of == f].any(axis=1) for f in range(n_frames)], axis=1)

    # drop masks that the other frames split into several parts
    split_share = (observed & ~contained_in_frame).sum(axis=1) / observed.sum(axis=1)
    good = np.flatnonzero(split_share <= MAX_SPLIT)
    # a dropped mask is no evidence that two others belong together, and its frame says nothing about them
    supporters = contained[np.ix_(good, good)].astype(np.int32)
    masks_of_frame = [np.flatnonzero(frame_of[good] == f) for f in range(n_frames)]
    observers = np.stack([supporters[:, masks_of_frame[f]].any(axis=1) | (observed & ~contained_in_frame)[good, f]
                          for f in range(n_frames)], axis=1).astype(np.int32)
    members = [[m] for m in good]

    # merge, starting with the pairs that most frames see
    for min_observers in range(n_frames, 0, -1):
        while True:
            common = observers @ observers.T
            # count frames and not masks, because two overlapping masks of a frame can both agree
            agree = sum((supporters[:, s] @ supporters[:, s].T > 0).astype(np.int32) for s in masks_of_frame)
            merge = (common >= min_observers) & (agree >= MIN_CONSENSUS * common)
            np.fill_diagonal(merge, False)
            if not merge.any():
                break
            n, label = connected_components(merge, directed=False)
            group = csr_matrix((np.ones(len(label), dtype=np.int32), (label, np.arange(len(label)))), shape=(n, len(label)))
            supporters = ((group @ supporters) > 0).astype(np.int32)
            observers = ((group @ observers) > 0).astype(np.int32)
            members = [[m for i in np.flatnonzero(label == g) for m in members[i]] for g in range(n)]

    members = [g for g in members if len(np.unique(frame_of[g])) >= min(MIN_FRAMES, n_frames)]
    if not members:
        return np.full(n_vertices, -1), []

    # each vertex goes to the object that covers it in most masks, the smaller one if equal
    votes = np.stack([np.asarray(full[g].sum(axis=0)).ravel() for g in members], axis=1)
    small_first = np.argsort((votes > 0).sum(axis=0), kind="stable")
    owner = np.where(votes.any(axis=1), small_first[votes[:, small_first].argmax(axis=1)], -1)

    # remove small objects and number the rest by size
    sizes = np.bincount(owner[owner >= 0], minlength=len(members))
    order = [i for i in np.argsort(-sizes, kind="stable") if sizes[i] >= MIN_VERTICES]
    new_id = np.full(len(members) + 1, -1)
    new_id[order] = np.arange(len(order))
    return new_id[owner], [[large[m] for m in sorted(members[i])] for i in order]


def to_matrix(sets, n):
    rows = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    return csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, np.concatenate(sets))), shape=(len(sets), n))
