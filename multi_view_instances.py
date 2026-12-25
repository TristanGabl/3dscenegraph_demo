"""Objects that are consistent over all images: the same object gets the same id in every frame.

Follows the idea of MaskClustering (Yan et al., CVPR 2024): every 2D mask is a node, and two
masks belong to one object when most frames that see both show them inside of one mask.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

MIN_VERTICES = 30        # smaller masks and objects are noise
MIN_VISIBLE = 0.3        # a frame says something about a mask if it sees this share of its vertices
MIN_CONTAINED = 0.8      # share of the seen vertices that must lie in one mask of that frame
MAX_SPLIT = 0.3          # a mask that more frames than this split up covers several objects
MIN_CONSENSUS = 0.9      # share of the common frames that must agree before two masks are merged


def cluster_masks(segment_ids, full_segment_ids=None):
    """
    segment_ids: (vertices, frames), -1 = not visible, 0 = visible but without a mask, k > 0 = mask k of the frame
    full_segment_ids: same, used only to assign the vertices at the end; so segment_ids can leave out unsafe mask borders

    Returns the object id per vertex (-1 = none) and per object its list of (frame, mask id).
    """
    n_vertices, n_frames = segment_ids.shape

    # number the masks over all frames
    masks = []
    mask_index = np.full(segment_ids.shape, -1)
    for frame in range(n_frames):
        ids, counts = np.unique(segment_ids[:, frame], return_counts=True)
        for k in ids[(ids > 0) & (counts >= MIN_VERTICES)]:
            mask_index[segment_ids[:, frame] == k, frame] = len(masks)
            masks.append((frame, int(k)))
    if not masks:
        return np.full(n_vertices, -1), []
    frame_of = np.array([frame for frame, _ in masks])

    vertices, frames = np.nonzero(mask_index >= 0)
    inside = csr_matrix((np.ones(len(vertices), dtype=np.int32), (mask_index[vertices, frames], vertices)), shape=(len(masks), n_vertices))
    size = np.asarray(inside.sum(axis=1)).ravel()

    # overlap[a, b]: vertices of mask a that lie in mask b; seen[a, f]: vertices of mask a that have any mask in frame f
    overlap = (inside @ inside.T).toarray()
    seen = np.stack([overlap[:, frame_of == f].sum(axis=1) for f in range(n_frames)], axis=1)
    observed = seen >= MIN_VISIBLE * size[:, None]
    contained = (overlap >= MIN_CONTAINED * np.maximum(seen[:, frame_of], 1)) & observed[:, frame_of]
    contained_in_frame = np.stack([contained[:, frame_of == f].any(axis=1) for f in range(n_frames)], axis=1)

    # drop masks that the other frames split into several parts
    split_share = (observed & ~contained_in_frame).sum(axis=1) / observed.sum(axis=1)
    good = np.flatnonzero(split_share <= MAX_SPLIT)
    # a dropped mask is no evidence that two others belong together, and its frame says nothing about them
    supporters = contained[np.ix_(good, good)].astype(np.int32)
    observers = np.stack([supporters[:, frame_of[good] == f].any(axis=1) | (observed & ~contained_in_frame)[good, f]
                          for f in range(n_frames)], axis=1).astype(np.int32)
    members = [[m] for m in good]

    # merge, starting with the pairs that most frames see
    for min_observers in range(n_frames, 0, -1):
        while True:
            common = observers @ observers.T
            agree = supporters @ supporters.T
            merge = (common >= min_observers) & (agree >= MIN_CONSENSUS * common)
            np.fill_diagonal(merge, False)
            if not merge.any():
                break
            n, label = connected_components(merge, directed=False)
            group = csr_matrix((np.ones(len(label), dtype=np.int32), (label, np.arange(len(label)))), shape=(n, len(label)))
            supporters = ((group @ supporters) > 0).astype(np.int32)
            observers = ((group @ observers) > 0).astype(np.int32)
            members = [[m for i in np.flatnonzero(label == g) for m in members[i]] for g in range(n)]

    # each vertex goes to the object that covers it in most frames
    full_segment_ids = segment_ids if full_segment_ids is None else full_segment_ids
    votes = np.zeros((n_vertices, len(members)), dtype=np.int32)
    for i, group in enumerate(members):
        for m in group:
            frame, k = masks[m]
            votes[full_segment_ids[:, frame] == k, i] += 1
    owner = np.where(votes.any(axis=1), votes.argmax(axis=1), -1)

    # remove small objects and number the rest by size
    sizes = np.bincount(owner[owner >= 0], minlength=len(members))
    order = [i for i in np.argsort(-sizes, kind="stable") if sizes[i] >= MIN_VERTICES]
    new_id = np.full(len(members) + 1, -1)
    new_id[order] = np.arange(len(order))
    return new_id[owner], [[masks[m] for m in sorted(members[i])] for i in order]
