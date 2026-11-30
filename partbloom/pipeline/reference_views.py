"""Reference sheet for the Agent: TRELLIS 1 image -> 3D Gaussians, rendered around the input camera.

Vendor code and weights come from pipeline/resources.py. The official TRELLIS 1 image pipeline generates the object once;
it is rendered at the camera that best matches the input silhouette and around it, and
reference_sheet.png (7 orbit views + 1 top view, labelled by how far the camera moved) is saved
for the Planner, auditor, Builder and Reviewer as a secondary reference for the hidden sides.
It is a guess by another model: the input image stays authoritative.

Usage (GPU environment): reference_views.py --image input.png --out OUT_DIR [--seed 42]
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('SPCONV_ALGO', 'native')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np
from PIL import Image

from resources import VENDOR, WEIGHTS_ROOT

R, FOV = 2.0, 40.0
SHEET_VIEWS = [45, 90, 135, 180, 225, 270, 315]


def image_silhouette(image):
    """Foreground of an object photographed on white (largest component, holes filled)."""
    from scipy import ndimage as ndi
    rgb = np.asarray(image.convert('RGB')).astype(np.int16)
    mask = (255 - rgb).max(-1) > 12
    mask = ndi.binary_opening(mask, iterations=2)
    labels, count = ndi.label(mask)
    if count > 1:
        mask = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    return ndi.binary_fill_holes(mask)


def load_pipeline(vendor, weights):
    import torch
    os.environ['TORCH_HOME'] = str(weights / '.torch')
    sys.path.insert(0, str(vendor / 'TRELLIS'))
    hub = torch.hub.load

    def local_hub(repo, model, *args, **kwargs):
        if repo == 'facebookresearch/dinov2':
            kwargs.update(pretrained=False, source='local')
            network = hub(str(vendor / 'dinov2'), model, *args, **kwargs)
            network.load_state_dict(torch.load(weights / 'dinov2/dinov2_vitl14_reg4_pretrain.pth',
                                               map_location='cpu', weights_only=False), strict=True)
            return network
        return hub(repo, model, *args, **kwargs)
    torch.hub.load = local_hub
    from trellis.pipelines import TrellisImageTo3DPipeline
    pipeline = TrellisImageTo3DPipeline.from_pretrained(str(weights / 'TRELLIS-image-large'))
    pipeline.cuda()
    return pipeline


def norm_mask(m, size=256):
    import cv2
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    s = max(y1 - y0, x1 - x0) + 1
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    pad = np.zeros((m.shape[0] + 2 * s, m.shape[1] + 2 * s), np.uint8)
    pad[s:s + m.shape[0], s:s + m.shape[1]] = m
    crop = pad[cy + s - s // 2: cy + s - s // 2 + s, cx + s - s // 2: cx + s - s // 2 + s]
    return cv2.resize(crop * 255, (size, size), interpolation=cv2.INTER_AREA) > 127


def render(gaussian, yaws_deg, pitches_deg, res):
    """Colour on white and alpha (from black/white backgrounds), uint8 (N, res, res, 3) / (N, res, res)."""
    from trellis.utils import render_utils
    ex, ix = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
        [float(np.deg2rad(y)) for y in yaws_deg], [float(np.deg2rad(p)) for p in pitches_deg], R, FOV)
    white = render_utils.render_frames(gaussian, ex, ix, {'resolution': res, 'bg_color': (1, 1, 1)}, verbose=False)['color']
    black = render_utils.render_frames(gaussian, ex, ix, {'resolution': res, 'bg_color': (0, 0, 0)}, verbose=False)['color']
    alpha = [np.clip(255 - (w.astype(np.int16) - b.astype(np.int16)).mean(-1), 0, 255).astype(np.uint8)
             for w, b in zip(white, black)]
    return white, alpha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--res', type=int, default=768)
    ap.add_argument('--ring', default='0,45,90,135,180,225,270,315')
    ap.add_argument('--ring-elev', type=float, default=20.0)
    ap.add_argument('--top-elev', type=float, default=70.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    t0 = time.time()
    pipe = load_pipeline(VENDOR, WEIGHTS_ROOT)
    print(f'load {time.time()-t0:.1f}s', flush=True)
    rgb = Image.open(a.image).convert('RGB')
    silhouette = image_silhouette(rgb)
    rgba = Image.merge('RGBA', (*rgb.split(), Image.fromarray((silhouette * 255).astype(np.uint8))))
    t1 = time.time()
    with torch.no_grad():  # the steps of pipe.run(rgba, seed=a.seed, formats=['gaussian']), keeping the structure
        cond = pipe.get_cond([pipe.preprocess_image(rgba)])
        torch.manual_seed(a.seed)
        coords = pipe.sample_sparse_structure(cond, 1, {})
        gaussian = pipe.decode_slat(pipe.sample_slat(cond, coords, {}), ['gaussian'])['gaussian'][0]
    # 64³ occupancy in the TRELLIS frame (x, y, z): the Agent's voxel target.
    np.save(os.path.join(a.out, 'ss_occupancy_64.npy'), coords[:, 1:].cpu().numpy().astype(np.int16))
    print(f'generate {time.time()-t1:.1f}s', flush=True)

    # --- locate input camera by silhouette IoU ---
    in_mask = norm_mask(silhouette.astype(np.uint8))

    def best(grid):
        alphas = render(gaussian, [g[0] for g in grid], [g[1] for g in grid], 256)[1]
        ious = []
        for am in alphas:
            mm = norm_mask((am > 127).astype(np.uint8))
            ious.append((mm & in_mask).sum() / (mm | in_mask).sum())
        return grid[int(np.argmax(ious))], float(max(ious))

    (y0, p0), _ = best([(y, p) for p in [0, 10, 20, 30, 40, 50] for y in range(0, 360, 10)])
    (y0, p0), iou = best([(y0 + dy, p0 + dp) for dy in range(-8, 9, 2) for dp in range(-8, 9, 2) if p0 + dp >= -10])
    print(f'input view: yaw={y0} pitch={p0} IoU={iou:.3f}', flush=True)

    SIGN = -1.0  # azimuth_rel>0 (camera moves to viewer's right / CCW from above) == TRELLIS yaw decreasing
    req = [('input_view', 0.0, float(p0))]
    req += [(f'az{int(az):03d}_el{int(a.ring_elev)}', float(az), float(a.ring_elev)) for az in map(float, a.ring.split(','))]
    req.append((f'top_el{int(a.top_elev)}', 0.0, float(a.top_elev)))
    yy = [y0 + SIGN * az for _, az, _ in req]
    pp = [el for _, _, el in req]
    colours, _ = render(gaussian, yy, pp, a.res)
    recs = []
    for i, (name, az, el) in enumerate(req):
        path = os.path.join(a.out, f'{name}_shaded.png')
        Image.fromarray(colours[i]).save(path)
        recs.append(dict(name=name, canonical=None, path=os.path.abspath(path), azimuth_rel=round(az % 360, 2),
                         elevation=el, trellis_yaw_deg=round(yy[i] % 360, 2), trellis_pitch_deg=pp[i],
                         radius=R, fov_deg=FOV))
    json.dump(dict(generator='TRELLIS 1 (TRELLIS-image-large), Gaussian radiance', input_yaw_deg=y0,
                   input_pitch_deg=p0, input_iou=iou, canonical_az_rel={},
                   convention='azimuth_rel: degrees relative to input camera (0=input view), positive = camera orbits '
                              "to the viewer's right (CCW seen from above, Z up). elevation: degrees above horizon.",
                   views=recs), open(os.path.join(a.out, 'views.json'), 'w'), indent=2)
    sheet(a.out, recs)
    print(f'peak_mem_GB {torch.cuda.max_memory_allocated()/1e9:.1f} total {time.time()-t0:.1f}s')


def sheet(out, recs, tile=384):
    """Labelled 4x2 grid: the ring views at SHEET_VIEWS and the view from above (as reference_views.sheet)."""
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 17)
    except OSError:
        font = ImageFont.load_default()
    chosen = [r for az in SHEET_VIEWS for r in recs if r['name'].startswith('az') and round(r['azimuth_rel']) == az]
    chosen += [r for r in recs if r['name'].startswith('top_el')]
    grid = Image.new('RGB', (4 * tile, 2 * (tile + 26)), 'white')
    draw = ImageDraw.Draw(grid)
    for k, r in enumerate(chosen):
        x, y = k % 4 * tile, k // 4 * (tile + 26)
        az = round(r['azimuth_rel'])
        label = (f"orbit +{az} deg right, {int(r['elevation'])} deg up" if r['elevation'] < 60
                 else f"from above, {int(r['elevation'])} deg up")
        draw.text((x + 6, y + 4), label, fill='black', font=font)
        grid.paste(Image.open(r['path']).convert('RGB').resize((tile, tile)), (x, y + 26))
    grid.save(os.path.join(out, 'reference_sheet.png'))


if __name__ == '__main__':
    main()
