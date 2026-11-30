"""Pick the best of several refinements of the same coarse model (refine_seeds > 1).

TRELLIS refinement is random: the same coarse model refined with different seeds breaks different parts (a leg in three
pieces, a body in two, a hole in a drawer). Each candidate is rendered (assembled, exploded), facts are counted
(watertight parts, parts whose mesh is in several pieces, Agent voxels lost), and the Reviewer model picks one by
looking, with the candidates labelled A, B, ... in a shuffled order. If the request fails, the candidate with the fewest
split parts, then the most watertight parts, then the fewest lost voxels is taken. Writes OUT/selection.json and
OUT/selection_candidates.png; prints the chosen candidate folder.

Usage: select_refinement.py --out RUN --image IMG --plan PART_GRAPH --coarse COARSE --candidates DIR [DIR ...]
       --blender BLENDER [--api-config CFG --model M --reasoning-effort E --protocol P]
"""
import argparse
import glob
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'pipeline')]
from prompts.definitions import SELECT_INSTRUCTIONS  # noqa: E402

VIEWS = [('oblique', 0.0), ('oblique', 0.6)]


def facts(refined, coarse):
    import trimesh
    names = {str(p['index']): p['part'] for p in json.loads((refined / 'part_index.json').read_text())}
    parts = {}
    for p in sorted(glob.glob(str(refined / 'objs/*/*.obj'))):
        m = trimesh.load(p, force='mesh')
        pieces = sum(1 for c in m.split(only_watertight=False) if c.area > 0.002 * m.area)
        parts[names[Path(p).parent.name]] = {'watertight': bool(m.is_watertight), 'pieces': pieces}
    d = np.load(coarse / 'dense_parts.npz')
    union = d['volumes'].astype(bool).any(0)
    lab, sup = np.load(refined / 'part_labels.npy'), np.load(refined / 'support.npy')
    own = np.full((64,) * 3, -1)
    own[tuple(sup.T)] = lab
    return {'watertight_parts': sum(v['watertight'] for v in parts.values()), 'parts': len(parts),
            'parts_in_several_pieces': {n: v['pieces'] for n, v in parts.items() if v['pieces'] > 1},
            'agent_voxels_missing': round(float((union & (own < 0)).sum() / max(union.sum(), 1)), 3)}


def fallback(info):
    """Label of the candidate with the fewest split parts, then the most watertight parts, then the fewest lost voxels."""
    return min(info, key=lambda k: (len(info[k]['parts_in_several_pieces']), -info[k]['watertight_parts'],
                                    info[k]['agent_voxels_missing']))


def sheet(image, renders, labels, path, size=380):
    from PIL import Image, ImageDraw
    canvas = Image.new('RGB', (60 + size * len(VIEWS), size * (len(labels) + 1) + 20), 'white')
    draw = ImageDraw.Draw(canvas)
    inp = Image.open(image).convert('RGB')
    inp.thumbnail((size, size))
    canvas.paste(inp, (60, 0))
    draw.text((60 + size + 10, 10), 'input (top); candidates (rows): assembled | exploded', fill='black')
    for k, label in enumerate(labels):
        y = size + 20 + k * size
        draw.text((10, y + size // 2), label, fill='black')
        for c, png in enumerate(renders[label]):
            if png.exists():
                canvas.paste(Image.open(png).convert('RGB').resize((size, size)), (60 + c * size, y))
    canvas.save(path)
    return path


def ask(args, image, sheet_png, plan, info):
    from api_client import Client, response_text, parse_json
    from agent_runner import img_content
    client = Client(args.api_config, args.model, args.out / 'selection_api_logs', reasoning_effort=args.reasoning_effort,
                    protocol=args.protocol)
    try:
        inputs = [{'role': 'developer', 'content': SELECT_INSTRUCTIONS},
                  {'role': 'user', 'content': [
                      {'type': 'input_text', 'text': 'Image 1 is the input image.'}, img_content(image),
                      {'type': 'input_text', 'text': 'Image 2 is the candidate sheet.'}, img_content(sheet_png),
                      {'type': 'input_text', 'text': 'Part plan=' + json.dumps(plan, ensure_ascii=False)
                       + '\nFacts per candidate=' + json.dumps(info, ensure_ascii=False)}]}]
        answer = parse_json(response_text(client.call(inputs, 'select_refinement')))
    finally:
        client.close()
    if answer.get('pick') not in info:
        raise ValueError(f'pick must be one of {sorted(info)}: {answer}')
    return answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--coarse', type=Path, required=True)
    p.add_argument('--candidates', type=Path, nargs='+', required=True)
    p.add_argument('--blender', required=True)
    p.add_argument('--api-config', type=Path)
    p.add_argument('--model')
    p.add_argument('--reasoning-effort', default='high')
    p.add_argument('--protocol')
    args = p.parse_args()
    order = list(args.candidates)
    random.Random(str(args.out)).shuffle(order)
    labels = dict(zip('ABCDEFGH', order))
    renders = {}
    jobs = []
    for label, folder in labels.items():
        renders[label] = []
        for view, explode in VIEWS:
            png = args.out / 'selection_renders' / f'{folder.name}_{view}_{explode}.png'
            renders[label].append(png)
            jobs.append((folder / 'objs', png, view, explode))
    (args.out / 'selection_renders').mkdir(parents=True, exist_ok=True)

    def render(job):
        objs, png, view, explode = job
        if not png.exists():
            subprocess.run([args.blender, '--background', '--threads', '2', '--python', str(PACKAGE / 'tools/render_mesh.py'),
                            '--', '--input', str(objs), '--output', str(png), '--view', view, '--part-colors',
                            '--explode', str(explode)], capture_output=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(render, jobs))
    info = {label: facts(folder, args.coarse) for label, folder in labels.items()}
    sheet_png = sheet(args.image, renders, list(labels), args.out / 'selection_candidates.png')
    record = {'candidates': {k: str(v) for k, v in labels.items()}, 'facts': info}
    try:
        if args.api_config is None:
            raise ValueError('no API config')
        answer = ask(args, args.image, sheet_png, json.loads(args.plan.read_text()), info)
        record.update(pick=answer['pick'], by='reviewer', answer=answer)
    except Exception as exc:  # the run must not fail because of the selection request
        record.update(pick=fallback(info), by='fallback (fewest split parts, most watertight)', error=str(exc))
    record['chosen'] = str(labels[record['pick']])
    (args.out / 'selection.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(record['chosen'])


if __name__ == '__main__':
    main()
