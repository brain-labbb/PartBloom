"""Decode the fused part meshes again from a frozen shared SLat, without resampling (run.py redecode, and
guided_part_pipeline.py --resume-latent). Per part, the union of the joint decode's SDF (seamless visible skin)
and the part's own decode (hidden structure the joint decode drops), intersected with the part's region (label
cells | Agent amodal voxels, smoothed, grown slightly); see pipeline/fused_decode.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mesh-inner-visibility',type=float,default=.01)
    parser.add_argument('--retry-failed', action='store_true', help='Archive a failed pre-export status, then retry')
    args = parser.parse_args()
    out = args.out.resolve()
    status_file = out/'decode_status.json'
    if args.retry_failed and status_file.exists() and not (out/'objs').exists():
        status = json.loads(status_file.read_text())
        if status['status'] != 'failed':
            raise ValueError('Only failed pre-export runs can be retried')
        archive = out/'decode_attempt_failed.json'
        if archive.exists():
            raise FileExistsError('Failure archive already exists')
        status_file.rename(archive)
    if (out/'decode_status.json').exists() or (out/'objs').exists():
        raise FileExistsError('Refusing to overwrite an existing decode')
    config = json.loads((out/'experiment.json').read_text())
    source = Path(config['latent_source'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == config['latent_sha256']
    from resources import support_path
    assert hashlib.sha256(support_path(out).read_bytes()).hexdigest() == config['support_sha256']
    ownership = np.load(out/'part_labels.npy')
    part_count = len(json.loads((out/'part_index.json').read_text()))
    expected = np.load(support_path(out))
    import trellis_runtime
    import torch
    from trellis.modules.sparse import SparseTensor
    import fused_parts
    from fused_decode import fused_meshes
    from geometry_decode import install_geometry_export
    install_geometry_export(args.mesh_inner_visibility)
    saved = torch.load(source, map_location='cpu', weights_only=True)
    assert np.array_equal(saved['coords'][:, 1:].numpy(), expected)

    @torch.no_grad()
    def part_meshes(self, image):
        slat = SparseTensor(coords=saved['coords'].cuda(), feats=saved['feats'].cuda())
        decoder = self.models['slat_decoder_mesh']
        names = [p['part'] for p in json.loads((out/'part_index.json').read_text())]
        amodal = fused_parts.load_amodal(out/'amodal_parts.npz', names)
        options = {k: config[k] for k in ('region_sigma', 'region_dilate') if k in config}
        meshes = fused_meshes(decoder, slat, expected, ownership, names, amodal, out, options)
        (out/'replay_protocol.json').write_text(json.dumps({**config,
            'SLat_sampling_calls': 0, 'SS_sampling_calls': 0, 'API_calls': 0,
            'geometry_network_weights': 'unchanged TRELLIS 1 mesh decoder',
            'geometry_postprocess': 'official settings with optional low-visibility inner seeds',
            'mesh_inner_visibility':args.mesh_inner_visibility,
            'texture': 'omitted; gaussian placeholder ignored by geometry-only exporter'}, indent=2))
        return meshes

    trellis_runtime.decode(out, part_meshes)
    assert len(list((out/'objs').glob('*/*.obj'))) == part_count
    print('CACHED_PART_DECODE_COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
