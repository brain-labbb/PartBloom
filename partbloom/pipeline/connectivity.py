"""One face-connected piece per part (Agent canvas).

The state reports connected_pieces per part; a part left in several pieces is sent back to the
Builder (CONNECT_RETRIES times), and as a last resort merge_strays keeps each part's largest piece
and hands every other piece to the part it touches most.

Parts may overlap (hidden portions run inside other parts), so pieces are counted on each part's
OWN voxels rather than on `volume & ~earlier parts`, and "touching" includes overlapping. A piece touching nothing is dropped only when it is small
(<= MAX_DROP of the part); a larger one is kept and reported, since it more likely is an
element the plan missed than debris. Connectivity is 6-neighbour (shared faces).
"""
import numpy as np
from scipy import ndimage as ndi

FACES = ndi.generate_binary_structure(3, 1)
CONNECT_RETRIES = 2   # automatic Builder send-backs for a split part
CONNECT_STEPS = 6     # model requests per send-back (API runner)
MAX_DROP = .05        # a floating stray piece larger than this share of its part is kept, not dropped


def owner_grid(volumes, order=None):
    """Dense masks -> int grid of owners (index into volumes), -1 for empty. A shared voxel goes to the
    part that comes first in `order` (indices of volumes; default plan order)."""
    grid = np.full(volumes[0].shape, -1, np.int32)
    for i in (range(len(volumes)) if order is None else order):
        grid[volumes[i] & (grid < 0)] = i
    return grid


def detail_order(plan_parts, names):
    """Ownership priority of `names` (canvas order) from the part plan (dicts with id, parent, bbox): their
    indices so that every part comes before all of its ancestors (a child keeps the voxels it shares with its
    parent), and otherwise the part with the smaller planned bbox comes first; ties keep plan order. Parts
    missing from the plan count as roots with an unknown (largest) bbox."""
    plan = {p['id']: p for p in plan_parts}
    position = {name: k for k, name in enumerate(names)}

    def size(name):
        box = plan.get(name, {}).get('bbox')
        try:
            (x0, y0, z0), (x1, y1, z1) = box
            return (abs(x1 - x0) + 1) * (abs(y1 - y0) + 1) * (abs(z1 - z0) + 1)
        except (TypeError, ValueError):
            return float('inf')

    parent = {}
    for name in names:
        up = plan.get(name, {}).get('parent')
        while up is not None and up not in position:  # skip ancestors that are not on the canvas
            up = plan.get(up, {}).get('parent')
        parent[name] = up
    waiting = {name: sum(parent[c] == name for c in names) for name in names}  # children not yet placed
    order, placed = [], set()
    while len(order) < len(names):
        ready = [n for n in names if n not in placed and waiting[n] == 0]
        if not ready:  # a cycle cannot come from a validated plan; fall back to plan order for the rest
            ready = [n for n in names if n not in placed]
        best = min(ready, key=lambda n: (size(n), position[n]))
        order.append(position[best])
        placed.add(best)
        if parent[best] is not None:
            waiting[parent[best]] -= 1
    return order


def pieces(mask, limit=4):
    """(number of face-connected pieces, the largest `limit` pieces as {voxels, bbox_min, bbox_max})."""
    labels, count = ndi.label(mask, FACES)
    if count < 2:
        return count, []
    sizes = np.bincount(labels.ravel())[1:]
    report = []
    for k in np.argsort(-sizes)[:limit]:
        coords = np.argwhere(labels == k + 1)
        report.append({'voxels': int(sizes[k]), 'bbox_min': coords.min(0).tolist(), 'bbox_max': coords.max(0).tolist()})
    return count, report


def split_issues(parts, scope, carver=None):
    """Reviewer-style issues for the parts in `scope` that are not one piece. parts: {name: mask}. With detail
    ownership a part can also split a parent it carved: `carver` names the part being built, and an issue for
    another part in scope asks to reshape the carver (the only part editable in that stage)."""
    issues = []
    for name in scope:
        count, report = pieces(parts[name])
        if count > 1:
            if carver is not None and name != carver:
                issues.append({'part': carver, 'problem': f'{name} is now {count} disconnected pieces where {carver} '
                               f'carved it: ' + str(report),
                               'fix': f'Reshape {carver} so that {name} stays one face-connected piece (do not cut '
                                      f'through it); stray pieces left over are merged by the harness.'})
            else:
                issues.append({'part': name, 'problem': f'{count} disconnected voxel pieces: ' + str(report),
                               'fix': 'Join the pieces with voxels, or erase the stray pieces, so this part is '
                                      'one face-connected piece.'})
    return issues


def carved_parents(ceded, part):
    """Parts that gave voxels to `part` under detail ownership (ceded: loser -> {winner: voxels})."""
    return [loser for loser, winners in ceded.items() if winners.get(part)]


def merge_strays(parts, scope, max_drop=MAX_DROP):
    """Keep each scoped part's largest piece; move every other piece to the part it touches or overlaps
    most; drop a piece that touches nothing if it is at most `max_drop` of the part, else keep it.
    Edits `parts` ({name: mask}) in place; returns the list of moves."""
    names = list(parts)
    moves = []
    for name in scope:
        labels, count = ndi.label(parts[name], FACES)
        if count < 2:
            continue
        sizes = np.bincount(labels.ravel())[1:]
        total = int(parts[name].sum())
        for k in np.argsort(-sizes)[1:]:
            piece = labels == k + 1
            near = ndi.binary_dilation(piece, FACES)
            contact = {other: int((near & parts[other]).sum()) for other in names if other != name}
            contact = {o: c for o, c in contact.items() if c}
            coords = np.argwhere(piece)
            move = {'part': name, 'voxels': int(piece.sum()), 'bbox_min': coords.min(0).tolist(),
                    'bbox_max': coords.max(0).tolist()}
            if contact:
                target = max(contact, key=contact.get)
                parts[name][piece] = False
                parts[target][piece] = True
                move['to'] = target
            elif piece.sum() <= max_drop * total:
                parts[name][piece] = False
                move['to'] = None
            else:
                move['to'] = 'kept'
                move['note'] = f'floating piece larger than {max_drop:.0%} of the part; kept for review'
            moves.append(move)
    return moves
