"""Validation and on-demand failure diagnostics for input scenes."""
import numpy as np


def validate_indices(name, key, vertices, data, *, upper=True):
    values = np.asarray(data)
    if values.size == 0:
        return
    # Float arrays can arrive from restored or edited scene data. Do not let
    # casting silently turn NaN, infinity or a fractional value into an index.
    if not np.issubdtype(values.dtype, np.integer):
        if not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all() or np.any(values != np.floor(values)):
            raise ValueError(f"'{name}' 的 {key} 顶点索引无效（invalid index），必须为有限整数")
    limit = len(vertices)
    unsigned = np.issubdtype(values.dtype, np.unsignedinteger)
    if unsigned and not upper:
        return
    lowest = 0 if unsigned else int(values.min())
    highest = int(values.max()) if upper and lowest >= 0 else -1
    if lowest < 0 or (upper and highest >= limit):
        bad = lowest if lowest < 0 else highest
        raise ValueError(f"'{name}' 的 {key} 顶点索引 {bad} 越界（index out of bounds），顶点数为 {limit}")


def validate_topology(name, obj):
    vertices = obj.get('V')
    if vertices is None:
        return
    for key in (('F', 'E') if obj.static else ('F', 'E', 'T')):
        data = obj.get(key)
        if data is not None:
            validate_indices(name, key, vertices, data)


def _owners_for(positions, targets, indices, label):
    for index in indices:
        i = int(index)
        if 0 <= i < len(positions):
            point = tuple(float(x) for x in positions[i])
            if point in targets:
                targets[point].add(label)


def _candidates(points, owners):
    names = None
    for point in points:
        current = owners.get(tuple(float(x) for x in point), set())
        names = current.copy() if names is None else names.intersection(current)
    return sorted(names or ())


def _describe(points, owners):
    names = _candidates(points, owners)
    if len(names) == 1:
        return "候选对象 '" + names[0] + "'"
    if names:
        return '候选对象 ' + ', '.join(repr(x) for x in names)
    return '对象未知'


def describe_violations(violations, vert, displacement, static_positions, statistics):
    """Use already reported vertices only; never infer from distance or AABBs.

    Work is done only for an existing native refusal. Exact coordinate matches
    can remain ambiguous when objects overlap, in which case names are candidates.
    """
    previews = []
    for violation in violations:
        kind = violation.get('type')
        if kind == 'contact_offset':
            for pair in violation.get('pairs', [])[:3]:
                previews.append((kind, [pair.get('ei_pos', []), pair.get('ej_pos', [])], None))
        elif kind == 'self_intersection':
            for pair in violation.get('tris', [])[:3]:
                previews.append((kind, list(pair), None))
        elif kind in ('wall', 'sphere'):
            for row in violation.get('vertices', [])[:3]:
                previews.append((kind, [[row.get('pos', [])]], row))
    coords = set()
    for _, groups, _ in previews:
        for group in groups:
            for point in group:
                if len(point) == 3:
                    coords.add(tuple(float(x) for x in point))
    if not coords:
        return ''
    dynamic_owners = {p: set() for p in coords}
    static_owners = {p: set() for p in coords}
    dmap = np.asarray(vert[0], dtype=np.intp)
    positions = np.asarray(vert[1], dtype=np.float64) + np.asarray(displacement, dtype=np.float64)[dmap]
    static = np.asarray(static_positions, dtype=np.float64) if static_positions is not None else np.empty((0,3))
    for item in statistics:
        label = str(item.get('object_name') or item.get('object_uuid') or '未命名')
        if item.get('static_object'):
            _owners_for(static, static_owners, item.get('vertex_indices', ()), label)
        else:
            _owners_for(positions, dynamic_owners, item.get('vertex_indices', ()), label)
    all_owners = {p: dynamic_owners[p] | static_owners[p] for p in coords}
    output = []
    for kind, groups, row in previews[:6]:
        if kind in ('wall', 'sphere'):
            if groups and groups[0] and len(groups[0][0]) == 3:
                output.append(f"{_describe(groups[0], dynamic_owners)} 与 {kind} #{row.get(kind, '?')} 的距离为 {row.get('dist', '?')}")
        else:
            mapped = [_describe(g, all_owners) if g and all(len(p) == 3 for p in g) else '对象未知' for g in groups]
            if mapped:
                output.append(f"{kind}: {' 与 '.join(mapped)}")
    return '；'.join(output)
