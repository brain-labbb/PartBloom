"""Prompts and detail ownership: every shared voxel goes to the more detailed part."""
from prompts.definitions import (TARGET_OWNERSHIP_RULE, TARGET_FILL_PRIORITY_RULE, PROMPT_VERSION,
                                 builder_instructions, reviewer_instructions, planner_instructions, tools)


def test_prompts():
    assert PROMPT_VERSION == 'partbloom_voxel_tools_v1'
    builder = builder_instructions()
    assert builder.endswith(TARGET_OWNERSHIP_RULE + TARGET_FILL_PRIORITY_RULE)
    assert 'the harness resolves the overlap (see OWNERSHIP)' in builder and 'overlapping that part' not in builder
    assert 'avoiding large overlaps between distinct parts' not in builder
    assert 'ownership_priority' in reviewer_instructions()
    assert 'owns the shared voxels' in planner_instructions('[[0,0,0],[1,1,1]]')


def test_tools_have_the_target_ops():
    enum = next(x for x in tools() if x['name'] == 'apply_voxel_edits')['parameters']['properties']['edits']['items']['properties']['op']['enum']
    assert enum == ['polygon', 'brush', 'move', 'clear', 'ellipsoid', 'target_trim', 'target_fill', 'target_shell']


def test_detail_ownership_carves_the_parent():
    import numpy as np
    from voxel_engine import VoxelCanvas
    plan = [{'id': 'torso', 'parent': None, 'bbox': [[10, 10, 10], [40, 40, 40]]},
            {'id': 'head', 'parent': 'torso', 'bbox': [[35, 20, 20], [50, 30, 30]]},
            {'id': 'leg', 'parent': None, 'bbox': [[12, 12, 0], [15, 15, 14]]}]
    canvas = VoxelCanvas()
    for p in plan:
        canvas._part(p['id'])
    canvas.plan_parts = plan
    canvas.apply({'op': 'polygon', 'part': 'torso', 'plane': 'xy', 'start': 10, 'end': 40,
                  'vertices': [[10, 10], [40, 10], [40, 40], [10, 40]]})
    r = canvas.apply({'op': 'ellipsoid', 'part': 'head', 'center': [42, 25, 25], 'radii': [8, 5, 5]})
    assert r['voxels_carved_from']['torso'] > 0
    assert not (canvas.parts['torso'] & canvas.parts['head']).any()
    # redrawing the parent never erases the detail
    r = canvas.apply({'op': 'polygon', 'part': 'torso', 'plane': 'xy', 'start': 10, 'end': 40,
                      'vertices': [[10, 10], [40, 10], [40, 40], [10, 40]]})
    assert r['voxels_kept_by_detail_parts']['head'] > 0 and canvas.parts['head'][40, 25, 25]
    # an unrelated smaller part wins too
    canvas.apply({'op': 'brush', 'part': 'leg', 'points': [[13, 13, 2], [13, 13, 13]], 'radius': 1})
    assert canvas.parts['leg'][13, 13, 12] and not canvas.parts['torso'][13, 13, 12]
    s = canvas.summary()
    assert s['ownership_priority'][-1] == 'torso' and s['parts']['torso']['ceded_to_detail_parts']['head'] > 0
    assert all(p['overlap_with_earlier_parts'] == 0 for p in s['parts'].values())


def test_a_parent_split_by_a_carving_detail_is_reported_to_the_detail():
    import numpy as np
    import connectivity
    from voxel_engine import VoxelCanvas
    plan = [{'id': 'body', 'parent': None, 'bbox': [[0, 0, 0], [40, 40, 40]]},
            {'id': 'band', 'parent': 'body', 'bbox': [[0, 18, 0], [40, 22, 40]]}]
    canvas = VoxelCanvas()
    for p in plan:
        canvas._part(p['id'])
    canvas.plan_parts = plan
    canvas.apply({'op': 'polygon', 'part': 'body', 'plane': 'xy', 'start': 10, 'end': 20,
                  'vertices': [[10, 10], [30, 10], [30, 30], [10, 30]]})
    canvas.apply({'op': 'polygon', 'part': 'band', 'plane': 'xy', 'start': 5, 'end': 25,   # cuts body in two
                  'vertices': [[5, 18], [35, 18], [35, 22], [5, 22]]})
    scope = ['band'] + connectivity.carved_parents(canvas.ceded, 'band')
    issues = connectivity.split_issues(canvas.parts, scope, 'band')
    assert scope == ['band', 'body'] and len(issues) == 1
    assert issues[0]['part'] == 'band' and 'body is now 2 disconnected pieces' in issues[0]['problem']
