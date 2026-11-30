"""Union of Agent material -> image-guided SS refinement -> part protection -> shared SLat -> fused part meshes.

Stages: build_support -> refine_structure -> protect_parts (local_geometry_repair.py) -> material_labels
(connected_part_labels.py) -> sample_and_decode (fused_decode.py). run.py runs this once per refinement seed.
"""
import argparse
import gc
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np

from resources import PIPELINE, WEIGHTS_ROOT, support_path
WEIGHTS = WEIGHTS_ROOT/'TRELLIS-image-large/ckpts'


def build_support(volumes):
    """Solid Agent material as drawn: part order, then voxel order, first occurrence kept."""
    from local_geometry_repair import ordered_support
    from scipy import ndimage as ndi
    union = volumes.any(0)
    support = ordered_support(union, np.concatenate([np.argwhere(v) for v in volumes]))
    audit = {'rule': 'union of dense Agent material voxels, unchanged', 'rows': len(support),
             'shared_rows': int((volumes.sum(0) > 1).sum()),
             'components6': int(ndi.label(union, ndi.generate_binary_structure(3, 1))[1])}
    return support, audit


def refine_structure(pipeline, cond, support, noise_time, steps, seed=1):
    """Partial image-guided SS refinement of the support (SS-VAE encode, noise to t, denoise, decode);
    torch.manual_seed(seed)."""
    import torch
    from trellis import models
    encoder = models.from_pretrained(str(WEIGHTS/'ss_enc_conv3d_16l8_fp16')).eval().cuda()
    grid = np.zeros((64,)*3, np.float32)
    grid[tuple(support.T)] = 1
    z = encoder(torch.from_numpy(grid[None, None]).cuda(), sample_posterior=False)
    del encoder
    gc.collect(); torch.cuda.empty_cache()
    sampler = pipeline.sparse_structure_sampler
    torch.manual_seed(seed)
    t = noise_time
    sample = (1-t)*z + (sampler.sigma_min+(1-sampler.sigma_min)*t)*torch.randn_like(z)
    timeline = np.linspace(t, 0, steps+1)
    for now, then in zip(timeline[:-1], timeline[1:]):
        sample = sampler.sample_once(pipeline.models['sparse_structure_flow_model'], sample,
            float(now), float(then), **cond, cfg_strength=5., cfg_interval=(t/2, t)).pred_x_prev
    return (pipeline.models['sparse_structure_decoder'](sample)[0, 0] > 0).cpu().numpy()


def sample_and_decode(pipeline, cond, coords, labels, out, names, amodal, seed=1):
    """Shared SLat on all rows (torch.manual_seed(seed)), then the fused part meshes: the joint skin with each
    part's own decode inside the part's region (fused_decode.py)."""
    import torch
    from fused_decode import fused_meshes
    rows = torch.from_numpy(np.column_stack([np.zeros(len(coords), dtype=np.int32), coords])).int().cuda()
    torch.manual_seed(seed)
    slat = pipeline.sample_slat(cond, rows)
    torch.save({'coords': slat.coords.cpu(), 'feats': slat.feats.cpu()}, out/'shared_slat.pt')
    return fused_meshes(pipeline.models['slat_decoder_mesh'], slat, coords, labels, names, amodal, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--noise-time', type=float, default=.65)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--mesh-inner-visibility', type=float, default=.01)
    parser.add_argument('--resume-latent', action='store_true')
    parser.add_argument('--seed', type=int, default=1, help='seed of the SS refinement and of the SLat sampling '
                        '(run.py refines seeds 1..3 and the Reviewer picks one)')
    parser.add_argument('--protect-threshold', type=float, default=.05,
                        help='part protection: parts below this share of all Agent voxels get every voxel the '
                             'SS refinement removed back; larger parts may only lose cells of the outermost layer')
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if args.resume_latent:
        latent=out/'shared_slat.pt'
        protocol=json.loads((out/'pipeline_protocol.json').read_text())
        shutil.copy2(Path(protocol['source'])/'dense_parts.npz',out/'amodal_parts.npz')
        (out/'experiment.json').write_text(json.dumps({'mode':'fused','latent_source':str(latent),
            'latent_sha256':hashlib.sha256(latent.read_bytes()).hexdigest(),
            'support_sha256':hashlib.sha256(support_path(out).read_bytes()).hexdigest(),
            'labels':'Agent material ownership; growth for shared and refinement-added cells'},indent=2))
        sys.argv=['cached_part_decode.py','--out',str(out),'--retry-failed',
            '--mesh-inner-visibility',str(args.mesh_inner_visibility)]
        runpy.run_path(str(PIPELINE/'cached_part_decode.py'),run_name='__main__')
        return
    if not 0 < args.noise_time < 1 or args.steps < 1:
        raise ValueError('Expected 0 < noise-time < 1 and positive steps')
    index = json.loads((source/'part_index.json').read_text())
    with np.load(source/'dense_parts.npz') as d:
        dense = dict(zip([str(n) for n in d['names']], d['volumes']))
    volumes = np.stack([dense[e['part']] for e in index])
    support, support_audit = build_support(volumes)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source/'cond_img.png', out/'cond_img.png')
    for name in ['part_graph.json', 'basic_info.txt', 'prompt_protocol.json']:
        if (source/name).exists():
            shutil.copy2(source/name, out/name)
    np.save(out/'initial_support.npy', support)
    protocol = {'source': str(source), 'source_part_count': len(index),
        'pipeline': 'union of Agent material -> partial image-guided SS refinement -> part protection -> '
                    'Agent-ownership labels -> shared SLat -> fused part meshes',
        'decode': 'fused: joint skin united with each part\'s own decode inside its region (label | Agent amodal)',
        'noise_time': args.noise_time, 'steps': args.steps, 'seed_structure': args.seed, 'seed_slat': args.seed,
        'cfg_strength': 5., 'cfg_interval': [args.noise_time/2, args.noise_time],
        'mesh_inner_visibility': args.mesh_inner_visibility, 'support_audit': support_audit,
        'native_structure_generation': False, 'texture': False,
        'options': {'protect_parts': 'surface', 'protect_threshold': args.protect_threshold}}
    (out/'pipeline_protocol.json').write_text(json.dumps(protocol, indent=2))
    import trellis_runtime
    import torch
    from connected_part_labels import material_labels
    from geometry_decode import install_geometry_export
    from local_geometry_repair import ordered_support, protect_parts
    install_geometry_export(args.mesh_inner_visibility)

    @torch.no_grad()
    def part_meshes(self, image):
        cond = self.get_cond([self.preprocess_image(image)])
        refined = refine_structure(self, cond, support, args.noise_time, args.steps, args.seed)
        refined, protection = protect_parts(refined, volumes, args.protect_threshold)
        (out/'part_protection.json').write_text(json.dumps(protection, indent=2))
        array = ordered_support(refined, support)
        labels, audit = material_labels(array, volumes)
        np.save(out/'support.npy', array)
        np.save(out/'part_labels.npy', labels)
        (out/'partition.json').write_text(json.dumps(audit, indent=2))
        for i, entry in enumerate(index):
            entry['coords'] = int(np.sum(labels == i))
        (out/'part_index.json').write_text(json.dumps(index, indent=2))
        return sample_and_decode(self, cond, array, labels, out, [e['part'] for e in index], volumes, args.seed)

    trellis_runtime.decode(out, part_meshes)
    if len(list((out/'objs').glob('*/*.obj'))) != len(index):
        raise RuntimeError('Export count differs from planned parts')


if __name__ == '__main__':
    main()
