"""Fused part meshes (decode mode 'fused'): visible surface from the joint decode, hidden faces from
the Agent's complete part voxels.

Per-part decoding feeds the mesh decoder a slice of the shared SLat it never saw in training: each part
shrinks at its cut (gaps of ~1.7 cells between neighbours) and thin panels get perforated. Joint
decoding gives one seamless skin but leaves parts open where they touch. Here every part is extracted
from the JOINT decoder output with its own scalar field

    sdf_i = max(min(sdf_whole, sdf_own_i), sdf_region_i - dilate)

i.e. the union of the whole object's solid and the part's own per-part decode, intersected with the
part's region. The own decode is needed because the joint decode drops hidden interior structure
(drawer boxes inside a closed cabinet, which the whole-object decode drops). The region is grown by `dilate`
(1.5 of 256^3 cubes) because FlexiCubes bevels the skin/cap crease and two bevels leave a groove. The region is the part's label cells
united with the Agent's amodal voxels of that part (dense_parts.npz: hidden portions, overlaps),
smoothed. Where the whole skin lies inside the region, the part keeps the joint surface exactly
(no seam with the neighbour, which shares that skin); where the region boundary cuts through the whole
solid (a contact with another part, the hidden side of a door), the region boundary closes the part.
Two touching parts get complementary region boundaries there, so their caps coincide.

Pure numpy / scipy: the region fields are built on the CPU and handed to the GPU decode.
"""
import numpy as np
from scipy import ndimage as ndi

N = 64          # Agent / support grid
UP = 4          # mesh decoder: 256^3 cubes = 4^3 per support cell
RES = N * UP    # 256


def region_mask(labels_grid, amodal, index):
    """64^3 region of part index: its label cells (labels_grid == index) or its Agent voxels."""
    region = labels_grid == index
    if amodal is not None:
        region = region | amodal[index]
    return region


def region_sdf(mask, sigma=2.0, margin=3, outside=1.0):
    """Signed distance (normalized object units, negative inside) of a smoothed 64^3 region, sampled on
    the (RES+1)^3 vertex grid of the mesh decoder. sigma: Gaussian smoothing in 256^3 cubes (rounds the
    64-cell staircase); computed in a crop around the region, `outside` beyond it."""
    field = np.full((RES + 1,) * 3, outside, np.float32)
    found = np.argwhere(mask)
    if not len(found):
        return field
    lo = np.maximum(found.min(0) - margin, 0)
    hi = np.minimum(found.max(0) + margin + 1, N)
    crop = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    cubes = crop.repeat(UP, 0).repeat(UP, 1).repeat(UP, 2)
    if sigma > 0:
        cubes = ndi.gaussian_filter(cubes, sigma, mode='constant')
    # vertex value = mean of the 8 cubes around it (vertex v sits between cubes v-1 and v)
    padded = np.pad(cubes, 1)
    verts = sum(padded[a:a + cubes.shape[0] + 1, b:b + cubes.shape[1] + 1, c:c + cubes.shape[2] + 1]
                for a in (0, 1) for b in (0, 1) for c in (0, 1)) / 8.
    inside = verts >= .5
    signed = np.where(inside, -(ndi.distance_transform_edt(inside) - .5), ndi.distance_transform_edt(~inside) - .5)
    v0 = lo * UP
    sub = field[v0[0]:v0[0] + verts.shape[0], v0[1]:v0[1] + verts.shape[1], v0[2]:v0[2] + verts.shape[2]]
    sub[...] = (signed / RES)[:sub.shape[0], :sub.shape[1], :sub.shape[2]].astype(np.float32)
    return field


def labels_grid(coords, labels):
    """64^3 owner grid (-1 = no support) from support coordinates and per-row labels."""
    grid = np.full((N,) * 3, -1, np.int64)
    grid[tuple(np.asarray(coords).T)] = labels
    return grid


def load_amodal(path, names):
    """Agent part voxels (dense_parts.npz) in part_index order; checks the names match."""
    data = np.load(path)
    saved = [str(n) for n in data['names']]
    if saved != list(names):
        raise ValueError(f'dense_parts names {saved} do not match part_index {list(names)}')
    return data['volumes'].astype(bool)
