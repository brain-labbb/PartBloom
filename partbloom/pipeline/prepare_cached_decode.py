"""Prepare a fused redecode from an existing refinement folder (its shared SLat, support and labels)."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();out=a.out.resolve()
    latent=source/'shared_slat.pt'
    digest=hashlib.sha256(latent.read_bytes()).hexdigest()
    out.mkdir(parents=True,exist_ok=False)
    from resources import support_path
    shutil.copy2(support_path(source),out/'support.npy')
    for name in ['part_labels.npy','part_index.json','cond_img.png','basic_info.txt','part_graph.json']:
        if (source/name).exists():shutil.copy2(source/name,out/name)
    # the Agent's complete (amodal) part voxels from the coarse stage this SLat was refined from
    protocol=json.loads((source/'pipeline_protocol.json').read_text())
    dense=Path(protocol['source'])/'dense_parts.npz'
    if not dense.is_file():raise FileNotFoundError(f'fused decode needs the coarse dense_parts.npz: {dense}')
    shutil.copy2(dense,out/'amodal_parts.npz')
    (out/'experiment.json').write_text(json.dumps({'mode':'fused','latent_source':str(latent),
        'latent_sha256':digest,'support_sha256':hashlib.sha256((out/'support.npy').read_bytes()).hexdigest(),
        'baseline':str(source),'changed_factor':'mesh decoder context only',
        'labels':'identical source labels','mesh_inner_visibility':.01},indent=2))
    print(out)


if __name__=='__main__':main()
