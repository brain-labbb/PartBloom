"""Deterministic, non-repeating part colors shared by all public pipelines.

Every part has a unique color, a stronger rule than adjacent-only uniqueness.
Greedy farthest-color selection spreads colors out before using similar hues.
No numpy/Blender dependency, so the mapping is testable in the driver runtime.
"""
import colorsys

# Kelly's maximum-contrast colours (medium grey dropped: it is the render background). Up to this many parts
# every colour is clearly distinct; beyond it the HSV fallback below fills in and similar hues appear.
DISTINCT = [
    (0.953, 0.765, 0.000), (0.529, 0.337, 0.573), (0.953, 0.518, 0.000), (0.631, 0.792, 0.945),
    (0.745, 0.000, 0.196), (0.761, 0.698, 0.502), (0.000, 0.533, 0.337), (0.902, 0.561, 0.675),
    (0.000, 0.404, 0.647), (0.976, 0.576, 0.475), (0.376, 0.306, 0.592), (0.965, 0.651, 0.000),
    (0.702, 0.267, 0.424), (0.863, 0.827, 0.000), (0.533, 0.176, 0.090), (0.553, 0.714, 0.000),
    (0.396, 0.271, 0.133), (0.886, 0.345, 0.133), (0.169, 0.239, 0.149), (0.133, 0.133, 0.133),
    (0.949, 0.953, 0.957),
]


def _lab(rgb):
    """sRGB (0-1) to CIE Lab, so colour gaps match what people see."""
    def linear(c):
        return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
    r, g, b = map(linear, rgb)
    x = (.4124 * r + .3576 * g + .1805 * b) / .95047
    y = .2126 * r + .7152 * g + .0722 * b
    z = (.0193 * r + .1192 * g + .9505 * b) / 1.08883
    f = [t ** (1 / 3) if t > .008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def _gap(u, v):
    return sum((a - b) ** 2 for a, b in zip(_lab(u), _lab(v))) ** .5


BASE = [
    (.30,.55,.90), (.95,.42,.18), (.22,.75,.45), (.82,.26,.64),
    (.64,.39,.88), (.15,.78,.80), (.95,.81,.20), (.85,.25,.28),
    (.55,.36,.22), (.96,.65,.78), (.48,.60,.15), (.16,.32,.62),
    (.70,.85,.43), (.72,.72,.72), (.40,.20,.51), (.15,.49,.35),
    (.96,.58,.30), (.46,.76,.94), (.67,.27,.36), (.38,.63,.62),
    (.76,.58,.88), (.82,.72,.47), (.53,.81,.66), (.88,.44,.45),
    (.32,.40,.79), (.77,.49,.17), (.54,.27,.72), (.20,.68,.57),
    (.90,.73,.82), (.63,.68,.86), (.58,.48,.36), (.78,.85,.21),
]


def assign_colors(part_ids, overrides=None, neighbors=None):
    ids = sorted(set(map(str, part_ids)), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
    overrides = {str(k): v for k, v in (overrides or {}).items()}
    neighbors = {str(k): set(map(str, v)) for k,v in (neighbors or {}).items()}
    result, used = {}, set()
    for key in ids:
        if key not in overrides:
            continue
        value = tuple(float(v) for v in overrides[key])
        if len(value) not in (3, 4) or any(not 0 <= v <= 1 for v in value):
            raise ValueError(f'Invalid color for part {key}')
        rgb = tuple(round(v, 6) for v in value[:3])
        if rgb in used:
            raise ValueError('Part color overrides must be unique; repeated colors hide boundaries')
        used.add(rgb)
        result[key] = [*rgb, 1.]
    # Up to len(DISTINCT) parts draw only from the distinct palette; more parts add generated colours.
    candidates = [tuple(round(v, 6) for v in c) for c in DISTINCT]
    if len(ids) > len(DISTINCT):
        candidates += list(BASE)
        for i in range(max(128, len(ids) * 8)):
            candidates.append(colorsys.hsv_to_rgb((i * .618033988749895) % 1,
                                                 (.55,.72,.86)[i % 3], (.68,.82,.95)[i % 3]))
    candidates = list(dict.fromkeys(tuple(round(v, 6) for v in c) for c in candidates))
    remaining = set(ids) - set(result)
    order = {key:i for i,key in enumerate(ids)}
    while remaining:
        # Color constrained/high-degree parts first, deterministically.
        key = max(remaining, key=lambda k: (len(neighbors.get(k,set()) & set(result)),
                                           len(neighbors.get(k,set())), -order[k]))
        available = [c for c in candidates if c not in used]
        nearby = [result[n][:3] for n in neighbors.get(key,set()) if n in result]
        def separation(c):
            # perceptual gap to touching parts first, and to every part already coloured as well, so two
            # parts that do not touch still never get look-alike colours
            global_gap = min(_gap(c, u) for u in used) if used else 0
            return (min(_gap(c, u) for u in nearby) + .5 * global_gap) if nearby else global_gap
        color = max(available, key=separation) if used else candidates[0]
        used.add(color)
        result[key] = [*color, 1.]
        remaining.remove(key)
    return result


def bbox_neighbors(bounds):
    """Conservative adjacency: touching/nearby AABBs, including thin connections."""
    if not bounds:
        return {}
    ids = sorted(bounds)
    lo = [min(bounds[k][0][a] for k in ids) for a in range(3)]
    hi = [max(bounds[k][1][a] for k in ids) for a in range(3)]
    tolerance = sum((b-a)**2 for a,b in zip(lo,hi))**.5 * 1.5/64
    graph = {k:set() for k in ids}
    for i,k in enumerate(ids):
        for other in ids[i+1:]:
            gap = [max(0, bounds[k][0][a]-bounds[other][1][a],
                       bounds[other][0][a]-bounds[k][1][a]) for a in range(3)]
            if sum(g*g for g in gap) <= tolerance*tolerance:
                graph[k].add(other);graph[other].add(k)
    return graph
