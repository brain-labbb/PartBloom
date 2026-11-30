"""target_fill / target_shell settle the cells other parts hold by detail priority, whatever the order."""
import numpy as np

import target_guidance as tg
from voxel_engine import VoxelCanvas


def box(lo, hi):
    v = np.zeros((64, 64, 64), bool)
    v[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = True
    return v


BODY, HEAD = box((20, 20, 10), (40, 40, 30)), box((26, 26, 31), (34, 34, 40))
SOLID = BODY | HEAD
TORSO_BOX = {'lo': [0, 0, 0], 'hi': [63, 63, 63]}            # one box around everything
HEAD_BOX = {'lo': [24, 24, 28], 'hi': [36, 36, 40]}            # reaches 3 cells into the torso


def canvas():
    c = VoxelCanvas()
    c.target = {'surface': SOLID, 'solid': SOLID, 'shell': tg.outer_layer(SOLID), 'info': {}}
    c.plan_parts = [{'id': 'torso', 'parent': None, 'bbox': [[20, 20, 10], [40, 40, 30]]},
                    {'id': 'head', 'parent': 'torso', 'bbox': [[26, 26, 31], [34, 34, 40]]}]
    c._part('torso'); c._part('head')
    return c


def fill(c, order):
    for part in order:
        c.apply({'op': 'target_fill', 'part': part, **(TORSO_BOX if part == 'torso' else HEAD_BOX)})
    return c.parts['torso'].copy(), c.parts['head'].copy()


def test_detail_priority_in_any_order():
    a = fill(canvas(), ('torso', 'head'))
    b = fill(canvas(), ('head', 'torso'))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    torso, head = a
    assert head[30, 30, 35] and head[30, 30, 29] and not torso[30, 30, 29]   # the head takes what its box covers
    assert not (torso & head).any() and (torso | head).sum() == SOLID.sum()


def test_fill_reports_what_moved():
    c = canvas()
    c.apply({'op': 'target_fill', 'part': 'torso', **TORSO_BOX})
    result = c.apply({'op': 'target_fill', 'part': 'head', **HEAD_BOX})
    assert result['voxels_carved_from']['torso'] > 0
    result = c.apply({'op': 'target_fill', 'part': 'torso', **TORSO_BOX})
    assert result['voxels_kept_by_detail_parts']['head'] > 0
