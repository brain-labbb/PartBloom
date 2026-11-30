import json
from pathlib import Path

import pytest
import run


def test_defaults_and_resource_paths():
    config = run.load_config()
    assert 'decode_mode' not in config and 'voxel_target' not in config   # fixed in the code
    assert config['texture_size'] == 2048 and config['texture_appearance'] == 'whole'
    assert config['reasoning_effort'] == 'medium' and config['refine_seeds'] == 3
    assert config['noise_time'] == .65 and config['steps'] == 12
    assert all(Path(config[key]).is_absolute() for key in ('vendor', 'weights', 'python_gpu'))
    assert config['python_gpu'].endswith('.venv/bin/python')
    assert Path(config['vendor']) == run.PROJECT / 'vendor' and Path(config['weights']) == run.PROJECT / 'weights'


def test_redecode_forwards_mode_and_threshold(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    out = tmp_path / 'decoded'
    calls = []

    def invoke(script, args, config, env, gpu=False):
        calls.append((script, args, gpu))
        if script == 'prepare_cached_decode.py':
            out.mkdir()
            (out / 'experiment.json').write_text('{}')

    monkeypatch.setattr(run, 'invoke', invoke)
    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps({'mesh_inner_visibility': .005}))
    run.main(['redecode', '--source', str(source), '--out', str(out),
              '--config', str(config_file), '--no-texture'])
    assert '--mode' not in calls[0][1]   # fused is the only decode
    assert calls[1][0] == 'cached_part_decode.py' and calls[1][2]
    assert calls[1][1][-1] == .005
    assert json.loads((out / 'experiment.json').read_text())['mesh_inner_visibility'] == .005
    with pytest.raises(FileExistsError):
        run.main(['redecode', '--source', str(source), '--out', str(out)])


def test_completed_requires_artifacts(tmp_path):
    (tmp_path / 'agent_status.json').write_text('{"status": "complete"}')
    assert not run.completed(tmp_path, 'agent')
    for name in ('part_index.json', 'cond_img.png', 'dense_parts.npz'):
        (tmp_path / name).touch()
    assert run.completed(tmp_path, 'agent')


def test_resume_skips_finished_stages_and_rejects_changed_config(tmp_path, monkeypatch):
    image = tmp_path / 'image.png'
    image.write_bytes(b'cached input; no image decoding should run')
    credentials = tmp_path / 'external.txt'
    credentials.touch()
    out = tmp_path / 'run'
    out.mkdir()
    manifest = {'image': str(image), 'image_sha256': run.hashlib.sha256(image.read_bytes()).hexdigest(),
                'config': run.load_config(), 'prompt_version': 'partbloom_voxel_tools_v1'}
    (out / 'run.json').write_text(json.dumps(manifest))
    (out / 'parts.png').touch()
    monkeypatch.setattr(run, 'completed', lambda *args: True)
    monkeypatch.setattr(run, 'invoke', lambda *args, **kwargs: pytest.fail('Completed geometry stage repeated'))
    texture_calls = []
    monkeypatch.setattr(run, 'texture', lambda *args: texture_calls.append(args))
    args = ['run', '--image', str(image), '--api-config', str(credentials), '--out', str(out), '--resume']
    assert run.main(args) == 0
    assert texture_calls[0][0] == out / 'refined' and texture_calls[0][-1] is True
    with pytest.raises(ValueError, match='differs'):
        run.main([*args, '--texture-size', '1024'])


def test_native_texture_is_default_and_can_be_disabled(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run, 'refine', lambda *args: None)
    monkeypatch.setattr(run, 'texture', lambda *args: calls.append(args))
    args = ['refine', '--source', str(tmp_path / 'source'), '--out', str(tmp_path / 'output')]
    run.main(args)
    assert len(calls) == 1 and calls[0][1] == tmp_path / 'output/textured'
    run.main([*args, '--no-texture'])
    assert len(calls) == 1


def test_resume_requires_the_same_input_and_config(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'completed', lambda folder, stage: True)
    monkeypatch.setattr(run, 'invoke', lambda *a, **k: None)
    image, api = tmp_path / 'in.png', tmp_path / 'api.json'
    from PIL import Image
    Image.new('RGBA', (4, 4)).save(image)
    api.write_text('{}')
    out = tmp_path / 'r'
    out.mkdir()
    (out / 'run.json').write_text(json.dumps({'image': 'other'}))
    with pytest.raises(ValueError, match='differs'):
        run.main(['run', '--image', str(image), '--api-config', str(api), '--out', str(out), '--resume', '--no-texture'])


def test_reference_views_generated_once_and_passed_to_the_agent(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run, 'invoke', lambda script, args, config, env, gpu=False: calls.append((script, list(map(str, args)), gpu)))
    config = run.load_config()
    assert config['audit_rounds'] == 2
    views = run.reference_views(tmp_path / 'input.png', tmp_path / 'views', config, {})
    assert calls[-1][0] == 'reference_views.py' and calls[-1][2] is True and '--seed' in calls[-1][1]
    views.mkdir(parents=True)
    (views / 'reference_sheet.png').touch()
    run.reference_views(tmp_path / 'input.png', tmp_path / 'views', config, {})
    assert len(calls) == 1  # an existing reconstruction is reused
    run.coarse(tmp_path / 'input.png', tmp_path / 'coarse', tmp_path / 'api.json', config, {}, views)
    script, args, _ = calls[-1]
    assert script == 'agent_runner.py' and args[args.index('--voxel-target') + 1] == str(views)


def test_run_uses_protected_fused_meshes(tmp_path, monkeypatch):
    """run: the TRELLIS reference folder is generated once and passed to the Agent as the voxel target; the
    coarse model is refined with seeds 1, 2 and 3 (protect_parts surface, fused meshes), the Reviewer picks one
    and OUT/refined links to it."""
    calls = []

    def invoke(script, args, config, env, gpu=False):
        args = list(map(str, args))
        calls.append((script, args))
        if script == 'select_refinement.py':
            out = Path(args[args.index('--out') + 1])
            chosen = args[args.index('--candidates') + 2]          # the second candidate
            (out / 'selection.json').write_text(json.dumps({'chosen': chosen}))
    monkeypatch.setattr(run, 'invoke', invoke)
    monkeypatch.setattr(run, 'render', lambda *a: None)
    image = tmp_path / 'image.png'
    from PIL import Image
    Image.new('RGB', (4, 4)).save(image)
    (tmp_path / 'api.json').touch()
    run.main(['run', '--image', str(image), '--api-config', str(tmp_path / 'api.json'), '--out', str(tmp_path / 'r'), '--no-texture'])
    scripts = [c[0] for c in calls]
    assert scripts == ['reference_views.py', 'agent_runner.py'] + ['guided_part_pipeline.py'] * 3 + ['select_refinement.py']
    agent_args, refine_args = calls[1][1], calls[2][1]
    assert agent_args[agent_args.index('--voxel-target') + 1] == str(tmp_path / 'r/reference_views')
    assert agent_args[agent_args.index('--reasoning-effort') + 1] == 'medium'
    assert refine_args[refine_args.index('--protect-threshold') + 1] == '0.05'
    seeds = sorted('1' if '--seed' not in c[1] else c[1][c[1].index('--seed') + 1] for c in calls[2:5])
    assert seeds == ['1', '2', '3']
    assert sorted(c[1][c[1].index('--out') + 1] for c in calls[2:5]) == [str(tmp_path / f'r/refined_s{k}') for k in (1, 2, 3)]
    assert (tmp_path / 'r/refined').is_symlink() and (tmp_path / 'r/refined').resolve().name in ('refined_s1', 'refined_s2', 'refined_s3')
    manifest = json.loads((tmp_path / 'r/run.json').read_text())
    assert manifest['prompt_version'] == 'partbloom_voxel_tools_v1'


def test_script_entry_runs_from_any_directory(tmp_path):
    import subprocess, sys
    result = subprocess.run([sys.executable, str(run.PACKAGE / 'run.py'), '--help'], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0 and 'doctor' in result.stdout
