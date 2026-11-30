"""Official geometry export, with optional cavity repair and no UV/texture."""
import argparse
import json
import runpy
import sys
from pathlib import Path


def drop_degenerate_components(vertices, faces, eps=1e-12):
    """Remove connected components whose total area is zero (e.g. two coincident triangles left
    by the visibility hole fill). Components with any area, however small, are kept: small closed
    pieces near the surface are real details whose thin link was lost in decoding."""
    import numpy as np
    import trimesh
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if not len(faces):
        return vertices, faces
    components = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(faces)), min_len=1)
    keep = [c for c in components if mesh.area_faces[c].sum() > eps]
    if len(keep) == len(components):
        return vertices, faces
    kept = faces[np.sort(np.concatenate(keep))] if keep else faces[:0]
    used, remap = np.unique(kept, return_inverse=True)
    return vertices[used], remap.reshape(kept.shape).astype(faces.dtype)


def install_geometry_export(inner_visibility_threshold=0.):
    import numpy as np
    import trimesh
    from trellis.utils import postprocessing_utils as pp
    from mesh_visibility_repair import install_visibility_repair
    install_visibility_repair(inner_visibility_threshold)

    def to_glb(app_rep, mesh, simplify=.95, fill_holes=True,
               fill_holes_max_size=.04, texture_size=1024, debug=False, verbose=True):
        vertices, faces = pp.postprocess_mesh(
            mesh.vertices.detach().cpu().numpy(), mesh.faces.detach().cpu().numpy(),
            simplify=simplify > 0, simplify_ratio=simplify, fill_holes=fill_holes,
            fill_holes_max_hole_size=fill_holes_max_size,
            fill_holes_max_hole_nbe=int(250 * np.sqrt(1-simplify)),
            fill_holes_resolution=1024, fill_holes_num_views=1000,
            debug=debug, verbose=verbose)
        vertices, faces = drop_degenerate_components(vertices, faces)
        vertices = vertices @ np.array([[1,0,0],[0,0,-1],[0,1,0]])
        return trimesh.Trimesh(vertices, faces, process=False)
    pp.to_glb = to_glb
