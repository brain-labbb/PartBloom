"""Stable support ordering and part protection after the structure refinement."""
import numpy as np


def outer_layer(union):
    """Cells of the solid that face the outside (6-adjacent to empty space connected to the grid border)."""
    from scipy import ndimage as ndi
    faces = ndi.generate_binary_structure(3, 1)
    empty = np.pad(~union, 1, constant_values=True)
    labels, _ = ndi.label(empty, faces)
    outside = (labels == labels[0, 0, 0])[1:-1, 1:-1, 1:-1]
    return union & ndi.binary_dilation(outside, faces)


def protect_parts(refined, volumes, threshold=0.05):
    """Part-protected SS refinement ('surface'): the refinement may add cells and reshape surfaces, but it may
    not take away the part structure the Agent drew. Small parts (fewer than `threshold` of all Agent voxels:
    legs, wings, tails) get every removed voxel back; larger parts may only lose cells of the object's
    outermost layer (the refinement rounds their outer corners) and get back anything removed deeper
    (holes, thinning, seams). Returns the grid and a per-part report."""
    refined, volumes = np.asarray(refined, bool), np.asarray(volumes, bool)
    grid = refined.copy()
    report = []
    union = volumes.any(0)
    shell = outer_layer(union)
    total = max(int(union.sum()), 1)
    for i, volume in enumerate(volumes):
        removed = volume & ~refined
        lost = float(removed.sum() / max(volume.sum(), 1))
        small = volume.sum() < threshold * total
        back = removed if small else removed & ~shell
        restore = bool(back.any())
        grid |= back
        report.append({'part': i, 'voxels': int(volume.sum()), 'removed_by_ss': int(removed.sum()),
                       'lost_fraction': round(lost, 3), 'restored': restore, 'restored_voxels': int(back.sum())})
    return grid, {'mode': 'surface', 'threshold': threshold, 'parts': report,
                  'added_voxels': int((grid & ~refined).sum())}


def ordered_support(grid, original):
    """Preserve first-occurrence order; append newly occupied coordinates by ZYX."""
    result, seen = [], set()
    for row in original:
        key = tuple(int(v) for v in row)
        if grid[key] and key not in seen:
            result.append(key)
            seen.add(key)
    for row in np.argwhere(grid.transpose(2, 1, 0))[:, ::-1]:
        key = tuple(int(v) for v in row)
        if key not in seen:
            result.append(key)
            seen.add(key)
    return np.asarray(result, dtype=np.int64).reshape(-1, 3)
