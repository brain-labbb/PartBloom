import numpy as np
from local_geometry_repair import protect_parts


def _volumes():
    v = np.zeros((2, 64, 64, 64), bool)
    v[0, 10:30, 10:30, 10:30] = True     # thick body, 8000 voxels
    v[1, 40:42, 40:42, 10:30] = True     # thin leg, 80 voxels
    return v


def test_surface_lets_ss_round_outer_corners_of_large_parts_only():
    v = _volumes()
    refined = v.any(0).copy()
    refined[10, 10, 10:30] = False        # an outer edge of the body (outermost layer)
    refined[20, 20, 20] = False           # a hole dug inside the body
    refined[40:42, 40:42, 25:30] = False  # the leg shortened (leg is < 5% of all voxels)
    grid, rep = protect_parts(refined, v, 0.05)
    assert not grid[10, 10, 10:30].any()
    assert grid[20, 20, 20] and grid[40:42, 40:42, 10:30].all()
