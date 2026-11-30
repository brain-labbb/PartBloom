import json

import numpy as np
import pytest


def fake_views(folder, yaw=180.):
    """A reference_views folder with a 20x30x10 box as the TRELLIS occupancy (surface only)."""
    folder.mkdir()
    solid = np.zeros((64,) * 3, bool)
    solid[20:40, 15:45, 10:20] = True
    from scipy import ndimage as ndi
    surface = solid & ~ndi.binary_erosion(solid)
    np.save(folder / 'ss_occupancy_64.npy', np.argwhere(surface).astype(np.int16))
    (folder / 'views.json').write_text(json.dumps({'input_yaw_deg': yaw, 'input_pitch_deg': 10}))
    return solid


def target_for(tmp_path):
    import target_guidance as tg
    fake_views(tmp_path / 'views')
    return tg.load(tmp_path / 'views', 0)


def test_target_fill_and_trim(tmp_path):
    from voxel_engine import VoxelCanvas
    canvas = VoxelCanvas()
    canvas.target = target_for(tmp_path)
    canvas.apply({'op': 'polygon', 'part': 'other', 'plane': 'xy', 'start': 10, 'end': 19,
                  'vertices': [[20, 15], [24, 15], [24, 44], [20, 44]]})
    result = canvas.apply({'op': 'target_fill', 'part': 'body', 'lo': [20, 15, 10], 'hi': [39, 44, 19]})
    assert result['voxel_count'] == 20 * 30 * 10   # takes the other part's cells too; with a plan, resolve() settles them
    canvas.apply({'op': 'brush', 'part': 'body', 'points': [[50, 30, 15]], 'radius': 2})
    canvas.apply({'op': 'target_trim', 'part': 'body', 'margin': 0})
    assert not canvas.parts['body'][45:].any()                            # outside the target: trimmed
    summary = canvas.summary()
    assert summary['target_fit']['iou_3d'] == pytest.approx(1.0) and summary['parts']['body']['outside_target_voxels'] == 0


def test_ellipsoid_intersect_rounds_a_block():
    from voxel_engine import VoxelCanvas
    canvas = VoxelCanvas()
    canvas.apply({'op': 'polygon', 'part': 'head', 'plane': 'xy', 'start': 20, 'end': 40,
                  'vertices': [[20, 20], [40, 20], [40, 40], [20, 40]]})
    canvas.apply({'op': 'ellipsoid', 'part': 'head', 'center': [30, 30, 30], 'radii': [10, 10, 10], 'mode': 'intersect'})
    assert not canvas.parts['head'][20, 20, 20] and canvas.parts['head'][30, 30, 30]


def test_target_ops_need_a_target_and_default_summary_is_unchanged():
    from voxel_engine import VoxelCanvas
    canvas = VoxelCanvas()
    with pytest.raises(ValueError):
        canvas.apply({'op': 'target_fill', 'part': 'body', 'lo': [0, 0, 0], 'hi': [5, 5, 5]})
    canvas.apply({'op': 'brush', 'part': 'body', 'points': [[30, 30, 30]], 'radius': 2})
    assert 'target_fit' not in canvas.summary()


def test_fit_ignores_interior_cavities_and_overlaps(tmp_path):
    """The target is an outer skin; hollowing a part or overlapping parts does not lower the fit."""
    from voxel_engine import VoxelCanvas
    target = target_for(tmp_path)
    solid_canvas, hollow_canvas = VoxelCanvas(), VoxelCanvas()
    for canvas in (solid_canvas, hollow_canvas):
        canvas.target = target
        canvas.apply({'op': 'target_fill', 'part': 'body', 'lo': [20, 15, 10], 'hi': [39, 44, 19]})
    hollow_canvas.parts['body'][23:37, 18:42, 13:17] = False        # a drawer box's worth of cavity
    hollow_canvas.apply({'op': 'polygon', 'part': 'drawer', 'plane': 'xy', 'start': 10, 'end': 19,
                         'vertices': [[22, 15], [37, 15], [37, 30], [22, 30]]})   # overlaps the body
    full, hollow = solid_canvas.summary()['target_fit'], hollow_canvas.summary()['target_fit']
    assert hollow['iou_3d'] < full['iou_3d']
    assert hollow['fit'] == pytest.approx(full['fit']) == pytest.approx(1.0)
    shrunk = VoxelCanvas()
    shrunk.target = target
    shrunk.apply({'op': 'target_fill', 'part': 'body', 'lo': [20, 15, 10], 'hi': [29, 44, 19]})
    assert shrunk.summary()['target_fit']['envelope'] < .8         # missing outer skin still costs


def test_target_shell_and_overlap(tmp_path):
    from voxel_engine import VoxelCanvas
    canvas = VoxelCanvas()
    canvas.target = target_for(tmp_path)
    canvas.apply({'op': 'polygon', 'part': 'door', 'plane': 'xy', 'start': 10, 'end': 19,
                  'vertices': [[20, 15], [39, 15], [39, 16], [20, 16]]})
    shell = canvas.apply({'op': 'target_shell', 'part': 'body', 'lo': [20, 15, 10], 'hi': [39, 44, 19], 'depth': 2})
    body = canvas.parts['body']
    assert not body[25, 30, 15] and body[20, 30, 15] and body[21, 30, 15] and not body[22, 30, 15]
    assert body[30, 15, 15] and shell['delta'] == shell['voxel_count']   # the door's cells are taken too (no plan here)
    with pytest.raises(ValueError):
        canvas.apply({'op': 'target_fill', 'part': 'body', 'lo': [0, 0, 0], 'hi': [5, 5, 5], 'overlap': 'yes'})


def test_prompts_and_tools():
    from prompts.definitions import builder_instructions, reviewer_instructions, tools, PROMPT_VERSION
    text = builder_instructions()
    assert 'THE TARGET IS A SKIN' in text and 'FILLING BY PRIORITY' in text
    assert 'functional interiors' in reviewer_instructions()
    edit = next(t for t in tools() if t['name'] == 'apply_voxel_edits')
    props = edit['parameters']['properties']['edits']['items']['properties']
    assert 'target_shell' in props['op']['enum'] and props['overlap'] == {'type': 'boolean'}
    assert PROMPT_VERSION == 'partbloom_voxel_tools_v1'


def _message(text):
    return {'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': text}]}]}


def test_api_runner_orients_the_target_and_shows_it_to_every_role(tmp_path, monkeypatch):
    """agent_runner (run.py's default Agent path) asks for the front, saves the oriented target and
    appends the target note and views to every reference; an invalid answer is retried once."""
    from PIL import Image
    import agent_runner as agent
    fake_views(tmp_path / 'views')
    Image.new('RGB', (8, 8), 'gray').save(tmp_path / 'in.png')
    out = tmp_path / 'coarse'
    out.mkdir()
    answers = iter(['{"front": "up"}', '{"front": "-Y", "reason": "drawers"}'])

    class Client:
        def call(self, inputs, label, tools=None):
            assert label.startswith('orient_target')
            return _message(next(answers))
    target = agent.orient_target(Client(), tmp_path / 'in.png', tmp_path / 'views', out)
    assert (out / 'target_surface_64.npy').is_file() and (out / 'target_views.png').is_file()
    assert target['info']['orientation']['front_in_unoriented_target'] == '-Y'
    monkeypatch.setattr(agent, 'TARGET', target)
    monkeypatch.setattr(agent, 'TARGET_VIEWS', out / 'target_views.png')
    content = agent.reference_content(tmp_path / 'in.png')
    assert any('VOXEL TARGET image' in c.get('text', '') for c in content) and len(content) == 3
    assert 'object_bbox must be its solid extent' in agent.planner_instructions(agent.target_bbox())


def test_api_runner_reverts_a_repair_that_lowers_the_fit(tmp_path):
    import agent_runner as agent
    from voxel_engine import VoxelCanvas
    canvas = VoxelCanvas()
    canvas.target = target_for(tmp_path)
    canvas.apply({'op': 'target_fill', 'part': 'body', 'lo': [20, 15, 10], 'hi': [39, 44, 19]})
    graph = {'parts': [{'id': 'body'}]}
    state = {'best': None, 'rounds': [], 'note': None, 'last_issues': [{'part': 'body', 'problem': 'x'}]}
    agent.revert_if_worse(canvas, graph, 0, state, tmp_path)
    canvas.parts['body'][:, :30] = False                   # a repair that cuts half the body away
    agent.revert_if_worse(canvas, graph, 1, state, tmp_path)
    assert state['rounds'][-1]['reverted'] and canvas.parts['body'][25, 20, 15]
    assert state['note'].startswith('HARNESS') and json.loads((tmp_path / 'target_rounds.json').read_text())[1]['reverted']


def test_split_parts_are_sent_back_then_merged(tmp_path):
    """connected_pieces in the state; a split part is sent back twice, then each
    stray piece goes to the part it touches (or overlaps); a small floating one is dropped."""
    from voxel_engine import VoxelCanvas
    from connectivity import merge_strays, split_issues
    canvas = VoxelCanvas()
    canvas.apply({'op': 'brush', 'part': 'body', 'points': [[20, 20, 20], [40, 20, 20]], 'radius': 3})
    canvas.apply({'op': 'brush', 'part': 'wing', 'points': [[20, 40, 20], [40, 40, 20]], 'radius': 3})
    canvas.parts['body'][28:31, 36:38, 19:21] = True       # stray touching the wing
    canvas.parts['body'][28:30, 30:31, 40:41] = True       # small stray touching nothing
    canvas.parts['body'][28:30, 41:43, 19:21] = True       # stray inside the wing (overlap, no face contact needed)
    assert canvas.summary()['parts']['body']['connected_pieces'] == 4
    assert split_issues(canvas.parts, ['body']) and not split_issues(canvas.parts, ['wing'])
    moves = merge_strays(canvas.parts, ['body'])
    assert sorted(m['to'] or 'dropped' for m in moves) == ['dropped', 'wing', 'wing']
    assert canvas.summary()['parts']['body']['connected_pieces'] == 1 and not canvas.parts['body'][28, 30, 40]
    big = VoxelCanvas()
    big.apply({'op': 'brush', 'part': 'body', 'points': [[10, 10, 10], [20, 10, 10]], 'radius': 2})
    big.apply({'op': 'brush', 'part': 'body', 'points': [[40, 40, 40], [50, 40, 40]], 'radius': 2})
    assert [m['to'] for m in merge_strays(big.parts, ['body'])] == ['kept']   # large floating piece: not dropped


def test_api_runner_sends_split_parts_back_then_merges(tmp_path, monkeypatch):
    import agent_runner as agent
    import connectivity
    from voxel_engine import VoxelCanvas
    canvas = VoxelCanvas()
    canvas.apply({'op': 'brush', 'part': 'body', 'points': [[20, 20, 20], [40, 20, 20]], 'radius': 3})
    canvas.parts['body'][50, 50, 50] = True
    calls = []
    monkeypatch.setattr(agent, 'run_builder', lambda *a, **kw: calls.append((a[5], kw['feedback']['source'], kw['max_api_steps'])))
    agent.connect_parts(None, 'm', canvas, None, tmp_path, 0, {'parts': [{'id': 'body'}]}, 'body')
    assert [c[0] for c in calls] == ['0_connect1', '0_connect2'] and calls[0][2] == max(20, connectivity.CONNECT_STEPS)
    assert canvas.summary()['parts']['body']['connected_pieces'] == 1
    assert json.loads((tmp_path / 'connectivity_autofix.json').read_text())[0]['moves'][0]['to'] is None


def test_api_runner_end_to_end(tmp_path, monkeypatch):
    """agent_runner main: the oriented reconstruction is the canvas target; the Builder gets the target ops and the
    fill-by-priority rule, the Reviewer sees target_fit and the target overlay."""
    import sys
    from PIL import Image
    import agent_runner as agent
    fake_views(tmp_path / 'views')
    Image.new('RGB', (8, 8), 'gray').save(tmp_path / 'in.png')
    (tmp_path / 'api.json').write_text('{}')
    plan = {'object_description': 'box', 'object_bbox': [[20, 15, 10], [39, 44, 19]], 'coordinate_notes': 'n',
            'uncertainty': 'u', 'parts': [
                {'id': 'body', 'name': 'body', 'parent': None, 'function': 'f', 'relative_motion': 'fixed',
                 'bbox': [[20, 15, 10], [39, 44, 19]], 'geometry': 'g', 'connections': [], 'openings': 'none'}]}
    seen = {'builder': [], 'reviewer': [], 'tools': []}

    class Client:
        def __init__(self, *args, **kwargs):
            self.calls = []

        def call(self, inputs, label, tools=None):
            if label.startswith('orient_target'):
                return _message('{"front": "-Y", "reason": "r"}')
            if label == 'part_planning':
                return _message(json.dumps(plan))
            if label.startswith('builder'):
                seen['builder'].append(inputs[0]['content']); seen['tools'].append(tools)
                if label.endswith('step0'):
                    return {'output': [{'type': 'function_call', 'name': 'apply_voxel_edits', 'call_id': 'c',
                                        'arguments': json.dumps({'edits': [{'op': 'target_fill', 'part': 'body',
                                                                            'lo': [20, 15, 10], 'hi': [39, 44, 19]}]})}]}
                return _message('done')
            if label.startswith('review'):
                seen['reviewer'].append(json.dumps(inputs))
                return _message('{"issues": [], "overall": "ok"}')
            raise AssertionError(label)

        def close(self):
            pass
    monkeypatch.setattr(agent, 'Client', Client)
    monkeypatch.setattr(agent, 'TARGET', None)
    monkeypatch.setattr(agent, 'TARGET_VIEWS', None)
    out = tmp_path / 'coarse'
    monkeypatch.setattr(sys, 'argv', ['agent_runner', '--image', str(tmp_path / 'in.png'), '--out', str(out),
                                      '--api-config', str(tmp_path / 'api.json'), '--audit-rounds', '0',
                                      '--repairs', '0', '--voxel-target', str(tmp_path / 'views')])
    agent.main()
    protocol = json.loads((out / 'prompt_protocol.json').read_text())
    assert protocol['version'] == 'partbloom_voxel_tools_v1'
    assert (out / 'target_surface_64.npy').is_file()
    assert 'FILLING BY PRIORITY' in seen['builder'][0]
    enum = seen['tools'][0][0]['parameters']['properties']['edits']['items']['properties']['op']['enum']
    assert 'ellipsoid' in enum and 'target_fill' in enum
    assert 'target_fit' in seen['reviewer'][0]
    assert (out / 'views_final/preview_target.png').is_file()
    assert json.loads((out / 'target_rounds.json').read_text())[0]['fit'] > .9
    assert json.loads((out / 'agent_status.json').read_text())['status'] == 'complete'
