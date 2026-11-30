"""Part labels for the refined support, anchored on the Agent's material ownership."""
import numpy as np


def material_labels(coords, volumes):
    """Keep the Agent's ownership wherever it is unambiguous.

    A support cell inside exactly one part's material keeps that part. Cells
    shared by several parts, or added by structure refinement, take the first
    part to reach them by face-connected growth from those fixed cells; a
    shared cell only accepts one of its own owners. Cells growth cannot reach
    go to the nearest fixed cell (shared cells: nearest of their owners)."""
    from collections import deque
    from scipy.spatial import cKDTree
    coords = np.asarray(coords)
    owners = volumes[:, coords[:, 0], coords[:, 1], coords[:, 2]].T
    counts = owners.sum(1)
    labels = np.where(counts == 1, owners.argmax(1), -1).astype(np.int32)
    grid = np.full((64,)*3, -1, dtype=np.int64)
    grid[tuple(coords.T)] = np.arange(len(coords))
    steps = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    queue = deque(np.flatnonzero(labels >= 0).tolist())
    while queue:
        index = queue.popleft()
        part = labels[index]
        q = coords[index]+steps
        q = q[((q >= 0) & (q < 64)).all(1)]
        for other in grid[tuple(q.T)]:
            if other >= 0 and labels[other] < 0 and (counts[other] == 0 or owners[other, part]):
                labels[other] = part
                queue.append(other)
    for index in np.flatnonzero(labels < 0):
        allowed = np.flatnonzero(owners[index]) if counts[index] else np.arange(volumes.shape[0])
        fixed = np.flatnonzero(np.isin(labels, allowed) & (counts == 1))
        labels[index] = labels[fixed[cKDTree(coords[fixed]).query(coords[index])[1]]] if len(fixed) else allowed[0]
    sizes = np.bincount(labels, minlength=volumes.shape[0])
    if (sizes == 0).any():
        raise ValueError(f'Parts without support: {np.flatnonzero(sizes == 0).tolist()}')
    return labels, {'assignment': 'Agent material ownership; growth only for shared and refinement-added cells',
        'agent_owned_rows': int((counts == 1).sum()), 'shared_rows': int((counts > 1).sum()),
        'refinement_added_rows': int((counts == 0).sum()), 'part_sizes': sizes.tolist()}
