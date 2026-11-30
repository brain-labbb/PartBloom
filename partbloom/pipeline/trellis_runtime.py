"""Official TRELLIS 1 runtime: local weights, part decoding and OBJ/GLB export.

Importing this module puts vendor/TRELLIS first on sys.path and sets the
environment TRELLIS reads at import time, so import it before `trellis`.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

from resources import VENDOR, WEIGHTS_ROOT

TRELLIS_ROOT = VENDOR/'TRELLIS'
sys.path.insert(0, str(TRELLIS_ROOT))
os.environ['SPCONV_ALGO'] = 'native'
os.environ.update(HF_HOME=str(WEIGHTS_ROOT/'.huggingface'), TORCH_HOME=str(WEIGHTS_ROOT/'.torch'),
                  U2NET_HOME=str(WEIGHTS_ROOT/'u2net'), HF_HUB_OFFLINE='1')


def load_pipeline():
    import torch
    from trellis.pipelines import TrellisImageTo3DPipeline
    original_hub = torch.hub.load

    def local_hub(repo, model, *args, **kwargs):
        # TRELLIS fetches DINOv2 through torch.hub; serve it from the local checkout and weights.
        if repo != 'facebookresearch/dinov2':
            return original_hub(repo, model, *args, **kwargs)
        kwargs.update(pretrained=False, source='local')
        network = original_hub(str(VENDOR/'dinov2'), model, *args, **kwargs)
        network.load_state_dict(torch.load(WEIGHTS_ROOT/'dinov2/dinov2_vitl14_reg4_pretrain.pth',
                                           map_location='cpu', weights_only=False), strict=True)
        return network
    torch.hub.load = local_hub
    try:
        pipeline = TrellisImageTo3DPipeline.from_pretrained(str(WEIGHTS_ROOT/'TRELLIS-image-large'))
    finally:
        torch.hub.load = original_hub
    pipeline.cuda()
    return pipeline


def observe_mesh_stages(out):
    """Save raw/simplified/postprocessed PLY snapshots per part; processing is unchanged."""
    import torch
    import trimesh
    from trellis.utils import postprocessing_utils as pp
    stages = out/'mesh_stages'
    stages.mkdir(exist_ok=True)
    original_post, original_fill = pp.postprocess_mesh, pp._fill_holes
    counter = {'part': -1}

    def save(name, verts, faces):
        folder = stages/f"part_{counter['part']}"
        folder.mkdir(exist_ok=True)
        if torch.is_tensor(verts): verts = verts.detach().cpu().numpy()
        if torch.is_tensor(faces): faces = faces.detach().cpu().numpy()
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(folder/(name+'.ply'))

    def observed_fill(verts, faces, *args, **kwargs):
        save('simplified', verts, faces)
        result = original_fill(verts, faces, *args, **kwargs)
        save('after_visibility_and_hole_fill', *result)
        return result

    def observed_post(verts, faces, *args, **kwargs):
        counter['part'] += 1
        save('raw_decoder', verts, faces)
        result = original_post(verts, faces, *args, **kwargs)
        save('postprocessed', *result)
        return result
    pp._fill_holes, pp.postprocess_mesh = observed_fill, observed_post


def export_parts(meshes, out):
    """Write objs/<i>/<i>.glb and the +90 deg X-rotated objs/<i>/<i>.obj for each part mesh."""
    import numpy as np
    import trimesh
    from trellis.utils import postprocessing_utils as pp
    rotation = trimesh.transformations.rotation_matrix(np.deg2rad(90), [1, 0, 0])
    for i, mesh in enumerate(meshes):
        if not len(mesh.vertices):
            raise RuntimeError(f'Empty mesh for part {i}')
        folder = out/'objs'/str(i)
        folder.mkdir(parents=True, exist_ok=True)
        glb = pp.to_glb(None, mesh, simplify=.5, texture_size=1024)
        glb.export(folder/f'{i}.glb')
        glb.apply_transform(rotation)
        glb.export(folder/f'{i}.obj')


def decode(out, part_meshes):
    """Load TRELLIS, run part_meshes(pipeline, image) -> meshes, export, write decode_status.json."""
    import torch
    from PIL import Image
    out = Path(out)
    started = time.time()
    report = {'stage': 'decode', 'weights_root': str(WEIGHTS_ROOT), 'trellis': str(TRELLIS_ROOT),
              'entry': 'PartBloom trellis_runtime', 'seed': 1}
    try:
        observe_mesh_stages(out)
        pipeline = load_pipeline()
        export_parts(part_meshes(pipeline, Image.open(out/'cond_img.png')), out)
        report['obj_files'] = [str(f.relative_to(out)) for f in sorted((out/'objs').glob('*/*.obj'))]
        report['status'] = 'complete'
    except Exception:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        report['seconds'] = time.time()-started
        if torch.cuda.is_available():
            report['max_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
        (out/'decode_status.json').write_text(json.dumps(report, indent=2))
