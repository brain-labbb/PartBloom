"""guided_part_pipeline main with TRELLIS stubbed: SS refinement -> part protection -> labels -> fused decode."""
import json
import sys
import types

import numpy as np
from PIL import Image


def test_refine_protects_parts_labels_and_decodes_fused(tmp_path, monkeypatch):
    import guided_part_pipeline as gpp
    source, out = tmp_path / 'coarse', tmp_path / 'refined'
    source.mkdir()
    volumes = np.zeros((2, 64, 64, 64), bool)
    volumes[0, 10:30, 10:30, 10:30] = True     # body
    volumes[1, 40:42, 40:42, 10:30] = True     # thin leg (< 5 % of all voxels)
    np.savez(source / 'dense_parts.npz', names=np.array(['body', 'leg']), volumes=volumes)
    (source / 'part_index.json').write_text(json.dumps([{'part': 'body'}, {'part': 'leg'}]))
    Image.new('RGB', (4, 4)).save(source / 'cond_img.png')
    seen = {}

    def refine_structure(pipeline, cond, support, noise_time, steps, seed):
        seen['refine'] = (noise_time, steps, seed)
        refined = volumes.any(0).copy()
        refined[40:42, 40:42, 20:30] = False    # the refinement shortens the leg
        refined[20, 20, 20] = False             # and digs a hole in the body
        refined[50, 50, 50] = True              # and adds a cell
        return refined

    def sample_and_decode(pipeline, cond, coords, labels, out_dir, names, amodal, seed):
        seen['decode'] = (len(coords), np.bincount(labels).tolist(), names, amodal is volumes or amodal.shape, seed)
        return []

    def decode(out_dir, part_meshes):
        part_meshes(types.SimpleNamespace(get_cond=lambda images: {}, preprocess_image=lambda image: image), None)
        for i in range(2):
            (out_dir / 'objs' / str(i)).mkdir(parents=True)
            (out_dir / 'objs' / str(i) / f'{i}.obj').touch()
    monkeypatch.setattr(gpp, 'refine_structure', refine_structure)
    monkeypatch.setattr(gpp, 'sample_and_decode', sample_and_decode)
    monkeypatch.setitem(sys.modules, 'trellis_runtime', types.SimpleNamespace(decode=decode))
    monkeypatch.setitem(sys.modules, 'geometry_decode', types.SimpleNamespace(install_geometry_export=lambda v: None))
    monkeypatch.setattr(sys, 'argv', ['guided_part_pipeline.py', '--source', str(source), '--out', str(out), '--seed', '2'])
    gpp.main()
    assert seen['refine'] == (.65, 12, 2) and seen['decode'][2] == ['body', 'leg'] and seen['decode'][4] == 2
    support = np.load(out / 'support.npy')
    grid = np.zeros((64,) * 3, bool)
    grid[tuple(support.T)] = True
    assert grid[20, 20, 20] and grid[40:42, 40:42, 10:30].all() and grid[50, 50, 50]   # protected, addition kept
    assert seen['decode'][0] == volumes.any(0).sum() + 1
    protocol = json.loads((out / 'pipeline_protocol.json').read_text())
    assert protocol['options'] == {'protect_parts': 'surface', 'protect_threshold': .05}
    assert protocol['decode'].startswith('fused')
    assert json.loads((out / 'part_protection.json').read_text())['mode'] == 'surface'
