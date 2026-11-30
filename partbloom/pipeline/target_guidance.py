"""The TRELLIS 1 reconstruction as a measurable voxel target for the Agent (config voxel_target).

pipeline/reference_views.py saves the 64³ sparse structure TRELLIS 1 generated from the input
image (ss_occupancy_64.npy, TRELLIS frame): the same object the reference sheet shows. Here it is
turned by exact 90° steps about Z so the input camera lies in the Agent's front quadrant
(-Y = object front, azimuth within ±45°), filled, and compared with the Agent canvas:
  - silhouette IoU in the three orthographic views of the Agent preview, and the envelope: how well
    the canvas covers the target's outer layer and stays inside the target (an F1). The target is
    only the outer skin TRELLIS saw, so interior cavities (drawer boxes, the space behind a door) and
    overlaps between parts do not lower the fit; the filled 3D IoU is still reported, for reference;
  - the largest missing (target only) and extra (canvas only) regions of each view, in shared
    coordinates, with the part they belong to or lie next to;
  - per part, the voxels outside the target (dilated by one cell).
overlay() draws the same three views with tick marks: grey = both, red = missing, blue = extra.
The canvas frame is the TRELLIS frame turned by k quarter turns (target.json). The target only guides the
Agent; the refinement stage never reads it, so the Agent canvas stays the frame of every output.

Pure numpy / scipy / PIL: runs in the harness environment.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

N = 64
FACES = ndi.generate_binary_structure(3, 1)
# name, axis projected away, (u axis, v axis) of the panel, camera looks from the high end of the axis?
VIEWS = (('Front (-Y)', 1, (0, 2), False), ('Side (+X)', 0, (1, 2), True), ('Top (+Z)', 2, (0, 1), True))
AXIS = 'xyz'
MIN_PIXELS = 6


def quarter_turns(input_yaw_deg):
    """Quarter turns k (CCW from +X towards +Y) that bring the input camera into the front quadrant.

    TRELLIS camera at yaw has position (sin yaw, cos yaw); the Agent's azimuth a has
    (sin a, -cos a), so a = 180 - yaw. Turning the scene CCW by 90k° adds 90k° to a."""
    a = (180. - input_yaw_deg + 180.) % 360. - 180.
    return int(-round(a / 90.)) % 4, a


def turn(volume, k):
    """Turn a dense (N, N, N, ...) grid CCW about +Z by 90k° (x towards y)."""
    return np.rot90(volume, k, axes=(0, 1)).copy()


def solid(occupancy):
    """Fill the TRELLIS surface occupancy into a solid (enclosed cavities only)."""
    padded = np.pad(occupancy, 2)
    closed = ndi.binary_closing(padded, FACES, iterations=1)
    return ndi.binary_fill_holes(closed)[2:-2, 2:-2, 2:-2] | occupancy


REVERT_MARGIN = .01  # a repair round whose fit drops more than this below the best round is undone
SHELL_DEPTH = 2  # cells of the target's outer layer the canvas is asked to cover; deeper is the Agent's call


def outer_layer(filled, depth=SHELL_DEPTH):
    """Cells of the filled target within depth cells (6-neighbour steps) of its outside."""
    return filled & ~ndi.binary_erosion(filled, FACES, iterations=depth, border_value=0)


FRONT_TURNS = {'-Y': 0, '-X': 1, '+Y': 2, '+X': 3}  # quarter turns that bring that direction to -Y


def load(views_dir, k=None):
    """Target in the canvas frame from a reference_views directory (ss_occupancy_64.npy + views.json).

    k: quarter turns from the TRELLIS frame; None = the input camera's quadrant (quarter_turns).
    The Agent harness asks the model where the object's front faces and passes the k that
    turns it to -Y (agent_runner.orient_target)."""
    views_dir = Path(views_dir)
    meta = json.loads((views_dir / 'views.json').read_text())
    coords = np.load(views_dir / 'ss_occupancy_64.npy').astype(np.int64)
    occupancy = np.zeros((N,) * 3, bool)
    occupancy[tuple(coords.T)] = True
    camera_k, azimuth = quarter_turns(meta['input_yaw_deg'])
    k = camera_k if k is None else int(k) % 4
    occupancy = turn(occupancy, k)
    filled = solid(occupancy)
    found = np.argwhere(filled)
    info = {'source': str(views_dir), 'quarter_turns': k, 'input_azimuth_trellis_frame': round(azimuth, 1),
            'input_azimuth_canvas': round((azimuth + 90 * k + 180) % 360 - 180, 1),
            'input_elevation': meta['input_pitch_deg'], 'surface_cells': int(occupancy.sum()),
            'solid_cells': int(filled.sum()),
            'bbox': [found.min(0).tolist(), found.max(0).tolist()]}
    return {'surface': occupancy, 'solid': filled, 'shell': outer_layer(filled), 'info': info}


def save(target, folder):
    """target.json + target_surface_64.npy (canvas frame) next to the Agent output."""
    folder = Path(folder)
    np.save(folder / 'target_surface_64.npy', np.argwhere(target['surface']).astype(np.int16))
    (folder / 'target.json').write_text(json.dumps(target['info'], indent=2))


def projection(volume, view):
    _, axis, (u, v), _ = view
    mask = volume.any(axis)  # indexed by the two remaining axes in increasing order
    return mask if u < v else mask.T


def front_owner(owner, view):
    """Per panel pixel the part seen first from the view's camera (-1 = empty)."""
    _, axis, (u, v), from_high = view
    grid = np.moveaxis(owner, axis, -1)
    if from_high:
        grid = grid[..., ::-1]
    hit = grid >= 0
    first = hit.argmax(-1)
    seen = np.take_along_axis(grid, first[..., None], -1)[..., 0]
    seen[~hit.any(-1)] = -1
    return seen if u < v else seen.T


def owner_grid(parts):
    owner = np.full((N,) * 3, -1, np.int32)
    for i, volume in enumerate(parts):
        owner[volume & (owner < 0)] = i
    return owner


def regions(mask, owner2d, names, view, kind, top=2):
    labels, count = ndi.label(mask, np.ones((3, 3), bool))
    if not count:
        return []
    sizes = ndi.sum(mask, labels, range(1, count + 1))
    nearest = None
    if kind == 'missing' and (owner2d >= 0).any():
        index = ndi.distance_transform_edt(owner2d < 0, return_distances=False, return_indices=True)
        nearest = owner2d[tuple(index)]
    u, v = view[2]
    found = []
    for label in np.argsort(-sizes)[:top]:
        if sizes[label] < MIN_PIXELS:
            break
        cells = np.argwhere(labels == label + 1)
        lo, hi = cells.min(0), cells.max(0)
        source = (owner2d if kind == 'extra' else nearest)
        part = None
        if source is not None:
            votes = source[labels == label + 1]
            votes = votes[votes >= 0]
            part = names[np.bincount(votes).argmax()] if len(votes) else None
        found.append({'view': view[0], 'kind': kind, 'pixels': int(sizes[label]),
                      AXIS[u]: [int(lo[0]), int(hi[0])], AXIS[v]: [int(lo[1]), int(hi[1])],
                      ('part' if kind == 'extra' else 'next_to_part'): part})
    return found


def fit(parts, names, target):
    """Fit of the canvas (list of part volumes in plan order) against the target."""
    union = np.zeros((N,) * 3, bool)
    for volume in parts:
        union |= volume
    owner = owner_grid(parts)
    report = {'views': {}, 'regions': []}
    ious = []
    for view in VIEWS:
        canvas, goal = projection(union, view), projection(target['solid'], view)
        iou = float((canvas & goal).sum() / max((canvas | goal).sum(), 1))
        ious.append(iou)
        report['views'][view[0]] = round(iou, 3)
        owner2d = front_owner(owner, view)
        report['regions'] += regions(goal & ~canvas, owner2d, names, view, 'missing')
        report['regions'] += regions(canvas & ~goal, owner2d, names, view, 'extra')
    iou3d = float((union & target['solid']).sum() / max((union | target['solid']).sum(), 1))
    near = ndi.binary_dilation(target['solid'], FACES)
    shell = target['shell'] if 'shell' in target else outer_layer(target['solid'])
    coverage = float((shell & ndi.binary_dilation(union, FACES)).sum() / max(shell.sum(), 1))
    precision = float((union & near).sum() / max(union.sum(), 1))
    envelope = 2 * coverage * precision / max(coverage + precision, 1e-9)
    report.update(shell_coverage=round(coverage, 3), precision=round(precision, 3), envelope=round(envelope, 3),
                  iou_3d=round(iou3d, 3))
    report['fit'] = round(.5 * float(np.mean(ious)) + .5 * envelope, 4)
    report['outside_target_voxels'] = {name: int((volume & ~near).sum()) for name, volume in zip(names, parts)}
    return report


def _font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _panel(classes, colours, title, cell=5, margin=30):
    """classes: (N, N) indexed [u, v] -> colour key; u to the right, v up (Top: y down, front at top)."""
    size = N * cell
    image = Image.new('RGB', (size + margin + 8, size + margin + 24), 'white')
    draw = ImageDraw.Draw(image)
    font = _font(11)
    draw.text((margin, 3), title, fill='#263446', font=_font(13))
    for u in range(N):
        for v in range(N):
            key = classes[u, v]
            if key in colours:
                row = v if title.startswith('Top') else N - 1 - v
                x0, y0 = margin + u * cell, 22 + row * cell
                draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=colours[key])
    axis_u, axis_v = {'Front': 'xz', 'Side': 'yz', 'Top': 'xy'}[title.split(' ')[0]]
    for t in range(0, N + 1, 8):
        x = margin + min(t, N - 1) * cell + cell // 2
        draw.line((x, 22 + size, x, 26 + size), fill='#555')
        draw.text((x - 6, 27 + size), str(min(t, 63)), fill='#555', font=font)
        row = min(t, 63) if title.startswith('Top') else N - 1 - min(t, 63)
        y = 22 + row * cell + cell // 2
        draw.line((margin - 4, y, margin, y), fill='#555')
        draw.text((2, y - 6), str(min(t, 63)), fill='#555', font=font)
    draw.text((margin + size - 14, 27 + size + 10), axis_u, fill='#000', font=font)
    draw.text((2, 22 - 2), axis_v, fill='#000', font=font)
    draw.rectangle((margin, 22, margin + size - 1, 22 + size - 1), outline='#ccd')
    return image


def _row(panels, legend):
    width = sum(p.width for p in panels)
    image = Image.new('RGB', (width, panels[0].height + 26), 'white')
    x = 0
    for p in panels:
        image.paste(p, (x, 0))
        x += p.width
    ImageDraw.Draw(image).text((30, panels[0].height + 4), legend, fill='#000', font=_font(14))
    return image


def target_views(target, path):
    """The target alone in the Agent's three orthographic views, with coordinate ticks."""
    panels = []
    for view in VIEWS:
        mask = projection(target['solid'], view)
        panels.append(_panel(np.where(mask, 1, 0), {1: (120, 120, 120)}, view[0]))
    _row(panels, 'VOXEL TARGET silhouettes in canvas coordinates (Top view: front, small y, at the top)').save(path)
    return str(path)


def overlay(parts, target, path, label='VOXEL TARGET'):
    """Canvas vs target per view: grey = both, red = missing (target only), blue = extra (canvas only)."""
    union = np.zeros((N,) * 3, bool)
    for volume in parts:
        union |= volume
    panels = []
    for view in VIEWS:
        canvas, goal = projection(union, view), projection(target['solid'], view)
        classes = np.where(canvas & goal, 1, np.where(goal, 2, np.where(canvas, 3, 0)))
        panels.append(_panel(classes, {1: (175, 175, 175), 2: (225, 45, 45), 3: (50, 105, 235)}, view[0]))
    _row(panels, f'Canvas vs {label}: grey = both, RED = missing ({label.lower()} only), BLUE = extra (canvas only)').save(path)
    return str(path)


def stack(top, bottom, path):
    """Preview collage above the overlay row (one image for Reviewer and repair Builder)."""
    a, b = Image.open(top).convert('RGB'), Image.open(bottom).convert('RGB')
    image = Image.new('RGB', (max(a.width, b.width), a.height + b.height), 'white')
    image.paste(a, ((image.width - a.width) // 2, 0))
    image.paste(b, (0, a.height))
    image.save(path)
    return str(path)


def load_saved(coarse_dir):
    """The oriented target saved in a coarse folder (target_surface_64.npy), or None."""
    path = Path(coarse_dir) / 'target_surface_64.npy'
    if not path.is_file():
        return None
    occupancy = np.zeros((N,) * 3, bool)
    occupancy[tuple(np.load(path).astype(np.int64).T)] = True
    info = json.loads((Path(coarse_dir) / 'target.json').read_text())
    filled = solid(occupancy)
    return {'surface': occupancy, 'solid': filled, 'shell': outer_layer(filled), 'info': info}
