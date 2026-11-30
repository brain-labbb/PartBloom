"""GPU side of the fused part decode (default mesh decode; the CPU fields are in fused_parts.py).

Used by guided_part_pipeline.py (refine, right after the shared SLat is sampled) and by
cached_part_decode.py (redecode from a saved SLat). Per part:

    sdf_i = max(min(sdf_joint, sdf_own_i), sdf_region_i - dilate)

sdf_joint: the whole SLat decoded together (one seamless visible skin); sdf_own_i: the part's SLat
slice decoded alone (keeps hidden structure the joint decode drops, e.g. drawer boxes); region_i:
the part's label cells united with its Agent voxels (amodal: hidden portions, overlaps), smoothed and
grown by `dilate` 256^3 cubes so neighbouring caps overlap and no groove is left.
"""
import json

import numpy as np

import fused_parts

DEFAULTS = {'region_sigma': 2.0, 'region_dilate': 1.5}


def to_cpu(mesh):
    import torch
    for key in ['vertices', 'faces', 'vertex_attrs', 'face_normal', 'tsdf_v', 'tsdf_s', 'reg_loss']:
        value = getattr(mesh, key, None)
        if torch.is_tensor(value):
            setattr(mesh, key, value.detach().cpu())
    if not mesh.success:
        raise RuntimeError('Empty part mesh')
    return mesh


def fused_meshes(decoder, slat, coords, labels, names, amodal, out, options=None):
    """Meshes (CPU) of all parts. coords: (n, 3) support rows, one per cell; labels: (n,) part index;
    amodal: (parts, 64, 64, 64) Agent voxels in part order, or None. Writes out/fused_audit.json and
    out/whole_skin.ply (the joint skin, Z-up like the exported OBJs)."""
    import torch
    import trimesh
    from trellis.modules.sparse import SparseTensor
    from trellis.representations.mesh.cube2mesh import MeshExtractResult
    from trellis.representations.mesh.utils_cube import sparse_cube2verts, get_dense_attrs, get_defomed_verts
    options = {**DEFAULTS, **(options or {})}
    coords = np.asarray(coords)
    if len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError('fused decode needs one support row per cell')
    owner64 = fused_parts.labels_grid(coords, labels)
    sigma, dilate = float(options['region_sigma']), float(options['region_dilate'])
    ext = decoder.mesh_extractor
    original = decoder.to_representation
    owners = torch.as_tensor(np.asarray(labels), device=slat.feats.device, dtype=torch.long)

    def dense_fields(features):
        # SparseFeatures2Mesh.__call__ up to the dense FlexiCubes inputs
        assert ext.res == fused_parts.RES
        c, feats = features.coords[:, 1:], features.feats.clone()
        sdf, deform, color, weights = [ext.get_layout(feats, n) for n in ['sdf', 'deform', 'color', 'weights']]
        sdf = sdf + ext.sdf_bias
        v_attrs = [sdf, deform, color] if ext.use_color else [sdf, deform]
        v_pos, v_attrs, _ = sparse_cube2verts(c, torch.cat(v_attrs, dim=-1), training=False)
        v_attrs_d = get_dense_attrs(v_pos, v_attrs, res=ext.res + 1, sdf_init=True)
        return {'sdf': v_attrs_d[..., 0], 'deform': v_attrs_d[..., 1:4],
                'colors': v_attrs_d[..., 4:] if ext.use_color else None,
                'weights': get_dense_attrs(c, weights, res=ext.res, sdf_init=False)}

    def extract(sdf_d, deform_d, weights_d, colors_d):
        vertices, faces, _, colors = ext.mesh_extractor(
            voxelgrid_vertices=get_defomed_verts(ext.reg_v, deform_d, ext.res), scalar_field=sdf_d,
            cube_idx=ext.reg_c, resolution=ext.res, beta=weights_d[:, :12], alpha=weights_d[:, 12:20],
            gamma_f=weights_d[:, 20], voxelgrid_colors=colors_d, training=False)
        return MeshExtractResult(vertices=vertices, faces=faces, vertex_attrs=colors, res=ext.res)

    meshes, audit = [], []
    decoder.to_representation = dense_fields
    try:
        whole = decoder(slat)
        skin = extract(whole['sdf'], whole['deform'], whole['weights'], whole['colors'])
        trimesh.Trimesh(skin.vertices.cpu().numpy() @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
                        skin.faces.cpu().numpy(), process=False).export(out / 'whole_skin.ply')
        del skin
        for i in range(len(names)):
            selected = owners == i
            own = decoder(SparseTensor(coords=slat.coords[selected], feats=slat.feats[selected]))
            mask = fused_parts.region_mask(owner64, amodal, i)
            region = torch.from_numpy(fused_parts.region_sdf(mask, sigma).reshape(-1)).to(whole['sdf'].device)
            own_sdf = own['sdf']
            from_whole = whole['sdf'] <= own_sdf
            solid = torch.minimum(whole['sdf'], own_sdf)
            field = torch.maximum(solid, region - dilate / fused_parts.RES)
            deform = torch.where(from_whole[:, None], whole['deform'], own['deform'])
            colors = None if whole['colors'] is None else torch.where(from_whole[:, None], whole['colors'], own['colors'])
            meshes.append(to_cpu(extract(field, deform, whole['weights'], colors)))
            inside = field < 0
            audit.append({'part': names[i], 'label_cells': int((owner64 == i).sum()),
                          'region_cells': int(mask.sum()), 'amodal_only_cells': int((mask & (owner64 != i)).sum()),
                          'inside_vertices': int(inside.sum()),
                          'inside_from_own_decode_only': int((inside & (whole['sdf'] >= 0)).sum())})
            del own
    finally:
        decoder.to_representation = original
    (out / 'fused_audit.json').write_text(json.dumps({
        'rule': 'sdf_part = max(min(sdf_joint, sdf_own_part_decode), sdf(smooth(label | Agent amodal)) - dilate)',
        'options': options,
        'amodal_source': 'Agent dense_parts' if amodal is not None else None, 'parts': audit}, indent=2))
    return meshes
