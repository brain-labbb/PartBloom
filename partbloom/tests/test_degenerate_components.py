import numpy as np
import trimesh

from geometry_decode import drop_degenerate_components


def test_drops_zero_area_components_and_keeps_small_real_ones():
    box = trimesh.creation.box((1, 1, 1))
    speck = trimesh.creation.box((.02, .02, .02))
    speck.apply_translation([.6, 0, 0])
    v0 = len(box.vertices) + len(speck.vertices)
    flat_v = np.array([[2, 0, 0], [2, 1, 0], [2, 2, 0]], float)      # collinear: zero area
    flat_f = np.array([[0, 1, 2], [2, 1, 0]]) + v0
    vertices = np.vstack([box.vertices, speck.vertices, flat_v])
    faces = np.vstack([box.faces, speck.faces + len(box.vertices), flat_f])
    v, f = drop_degenerate_components(vertices, faces)
    out = trimesh.Trimesh(v, f, process=False)
    assert len(f) == len(box.faces) + len(speck.faces) and len(v) == v0
    assert len(out.split(only_watertight=False)) == 2 and abs(out.area - box.area - speck.area) < 1e-9
    v2, f2 = drop_degenerate_components(box.vertices, box.faces)
    assert v2 is box.vertices and f2 is box.faces
