import numpy as np


def test_region_sdf_sign_and_location():
    import fused_parts as fp
    mask = np.zeros((64,) * 3, bool)
    mask[20:30, 20:30, 20:30] = True
    sdf = fp.region_sdf(mask, sigma=0)
    assert sdf.shape == (257,) * 3
    assert sdf[100, 100, 100] < 0                       # centre of the block (cells 20..29 -> vertices 80..120)
    assert sdf[60, 100, 100] > 0 and sdf[200, 200, 200] == 1.0
    # the zero level sits on the cell boundary: vertex 80 (= cell edge 20) within half a cube
    line = sdf[70:90, 100, 100]
    crossing = 70 + np.argmax(line < 0)
    assert abs(crossing - 80) <= 1


def test_touching_regions_share_their_boundary():
    """Two parts that split a block get complementary region boundaries: caps coincide (no gap)."""
    import fused_parts as fp
    labels = np.full((64,) * 3, -1)
    labels[20:40, 20:30, 20:30] = 0
    labels[20:40, 30:40, 20:30] = 1
    a, b = (fp.region_sdf(fp.region_mask(labels, None, i), sigma=2.0) for i in (0, 1))
    row_a, row_b = a[120, 100:140, 100], b[120, 100:140, 100]
    # along y across the contact (cell 30 = vertex 120): a ends where b begins
    end_a = 100 + np.argmax(row_a > 0)
    start_b = 100 + np.argmax(row_b < 0)
    assert abs(end_a - start_b) <= 1 and abs(end_a - 120) <= 1


def test_amodal_voxels_extend_the_region():
    import fused_parts as fp
    labels = np.full((64,) * 3, -1)
    labels[20:30, 20:30, 20:30] = 0
    amodal = np.zeros((1, 64, 64, 64), bool)
    amodal[0, 20:30, 20:36, 20:30] = True               # hidden portion beyond the label cells
    mask = fp.region_mask(labels, amodal, 0)
    assert mask[25, 33, 25] and not (labels == 0)[25, 33, 25]
    assert fp.region_sdf(mask)[100, 132, 100] < 0
