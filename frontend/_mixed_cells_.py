"""Conforming material cells for the native PPF scene reader.

A face slot is a *boundary condition for material extension*, not a separate
closed piece of geometry. Use the ordinary one-to-one TetGen backend, then
extend the boundary seeds through the dual graph. Only an explicitly authored
two-sided boundary, or a checked two-volume seam, makes a hard cut.
This module never imports Blender or starts another interpreter.
"""
from collections import defaultdict
from heapq import heappop, heappush, nsmallest

import numpy as np

_SIDES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
_EMPTY = np.empty((0, 3), dtype=np.int64)


def _array(value, name, shape, dtype=np.int64):
    """Do not let an invalid wire value silently narrow to a different ID."""
    a = np.asarray(value)
    if not a.size and a.shape == (0,) and len(shape) == 2:
        a = np.empty((0, shape[1]), dtype=dtype)
    if len(a.shape) != len(shape) or any(n >= 0 and d != n for d, n in zip(a.shape, shape)):
        raise ValueError(f"随心配 {name} 维度错误，应为 {shape}")
    if a.size:
        if dtype is bool:
            valid = a.dtype.kind in "bui" and np.isin(a, (0, 1)).all()
        elif dtype is np.float64:
            valid = a.dtype.kind in "fiu" and np.isfinite(a).all()
        else:
            limit = np.iinfo(dtype)
            valid = (a.dtype.kind in "iu" and int(a.min()) >= limit.min
                     and int(a.max()) <= limit.max)
        if not valid:
            raise ValueError(f"随心配 {name} 有非法数值")
    return np.asarray(a, dtype=dtype)


def _elements(a, size, name):
    if not len(a):
        return
    if a.min() < 0 or a.max() >= size:
        raise ValueError(f"随心配 {name} 顶点编号越界")
    keys = np.sort(a, axis=1)
    if (np.diff(keys, axis=1) == 0).any() or len(np.unique(keys, axis=0)) != len(a):
        raise ValueError(f"随心配 {name} 中有重复顶点或重复单元")


def _edges(faces):
    edges = defaultdict(list)
    for i, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            edges[min(u, v), max(u, v)].append((i, u < v))
    return edges


class MixedBoundaryError(ValueError):
    """Bound only the diagnostic sample; validation always uses every edge."""

    def __init__(self, message, edges):
        self.count = len(edges)
        self.edges = np.asarray(nsmallest(2048, edges), dtype=np.int64).reshape(-1, 2)
        sample = "、".join(f"{u}-{v}" for u, v in self.edges[:3])
        super().__init__(f"{message}（边的原网格顶点编号示例：{sample}）")


def _boundary(faces, role):
    edges = _edges(faces)
    bad = {edge for edge, rows in edges.items() if len(rows) > 2}
    if bad:
        raise MixedBoundaryError(f"{role} 外壳存在非流形边；请删去重叠面或修正分区", bad)
    return {key for key, rows in edges.items() if len(rows) == 1}


def _closed_components(x, faces, role):
    """Orient edge-connected closed surfaces, retaining face/seed identity."""
    edges = _edges(faces)
    nbr = [[] for _ in faces]
    for rows in edges.values():
        if len(rows) != 2:
            raise ValueError(f"{role} 外壳未闭合或非流形")
        (a, sa), (b, sb) = rows
        nbr[a].append((b, sa == sb))
        nbr[b].append((a, sa == sb))
    flip = np.full(len(faces), -1, dtype=np.int8)
    for start in range(len(faces)):
        if flip[start] != -1:
            continue
        flip[start] = 0
        stack, component = [start], []
        while stack:
            i = stack.pop()
            component.append(i)
            for j, reverse in nbr[i]:
                required = flip[i] ^ int(reverse)
                if flip[j] == -1:
                    flip[j] = required
                    stack.append(j)
                elif flip[j] != required:
                    raise ValueError(f"{role} 外壳不可定向")
        idx = np.asarray(component, dtype=np.int64)
        part = faces[idx].copy()
        rev = flip[idx] == 1
        part[rev] = part[rev, ::-1]
        # A closed surface also needs a single cyclic fan at every node.
        links = defaultdict(dict)
        for a, b, c in part.tolist():
            links[a][b], links[b][c], links[c][a] = c, a, b
        for fan in links.values():
            u = v = next(iter(fan))
            for i in range(len(fan)):
                v = fan[v]
                if v == u:
                    break
            if i + 1 != len(fan):
                raise ValueError(f"{role} 外壳含捏合顶点")
        xyz = x[np.unique(part)]
        if len(np.unique(xyz, axis=0)) != len(xyz):
            raise ValueError(f"{role} 外壳有重合但未焊接的顶点")
        a, b, c = np.moveaxis(x[part] - xyz.mean(axis=0), 1, 0)
        volume = float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6.0
        scale = np.linalg.norm(np.ptp(xyz, axis=0))
        if not np.isfinite(volume) or abs(volume) <= 1e-13 * scale**3:
            raise ValueError(f"{role} 无有效闭合体积；薄片请指定为 Shell 或 Static 碰撞面")
        if volume < 0:
            part = part[:, ::-1].copy()
        yield part, idx, abs(volume)


def _seam_rings(boundary):
    """Partition an exact source-index outline into simple disjoint rings."""
    nbr = defaultdict(list)
    for a, b in sorted(boundary):
        if a == b:
            raise ValueError("分区接缝有零长度边，不能自动封口")
        nbr[a].append(b)
        nbr[b].append(a)
    if len(nbr) < 3 or any(len(ns) != 2 for ns in nbr.values()):
        raise ValueError("分区接缝有分叉或开口，不能自动封口")
    remaining = set(nbr)
    rings = []
    while remaining:
        start = min(remaining)
        ring = [start]
        remaining.remove(start)
        prev, nxt = start, min(nbr[start])
        while nxt != start:
            if nxt not in remaining:
                raise ValueError("分区接缝重复穿过同一点，不能自动封口")
            remaining.remove(nxt)
            ring.append(nxt)
            first, second = nbr[nxt]
            prev, nxt = nxt, second if first == prev else first
        if len(ring) < 3:
            raise ValueError("分区接缝少于三个有效顶点")
        rings.append(np.asarray(ring, dtype=np.int64))
    return rings


def _ring_edges(ring):
    return frozenset(tuple(sorted((int(a), int(b)))) for a,b in zip(ring,np.roll(ring,-1)))


def _seam_loop(boundary):
    rings = _seam_rings(boundary)
    if len(rings) != 1:
        raise ValueError(f"同一连通片有多个闭合接缝（{len(rings)} 个环），不能判断内孔与外沿，不自动封底")
    return rings[0]


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _simple_outline(uv):
    """A simple non-degenerate projected boundary. Keep collinear seam nodes."""
    eps = 1e-12  # projected coordinates have order-one diameter
    after = np.roll(uv, -1, axis=0)
    if np.any(np.linalg.norm(after - uv, axis=1) <= eps):
        raise ValueError("接缝有零长度边，不能自动封口")
    # A consecutive reversal, or touching/crossing non-neighbours, is invalid.
    ab = after - uv
    prev = np.roll(ab, 1, axis=0)
    if np.any((np.abs(_cross(prev, ab)) <= eps) & ((prev * ab).sum(axis=1) < 0)):
        raise ValueError("接缝自交或折返，不能自动封口")
    lo, hi = np.minimum(uv, after), np.maximum(uv, after)
    for i in range(len(uv) - 2):
        stop = len(uv) if i else len(uv) - 1
        j = np.arange(i + 2, stop)
        j = j[np.all((lo[j] <= hi[i] + eps) & (hi[j] >= lo[i] - eps), axis=1)]
        if not len(j):
            continue
        a = _cross(ab[i], uv[j] - uv[i])
        b = _cross(ab[i], after[j] - uv[i])
        c = _cross(ab[j], uv[i] - uv[j])
        d = _cross(ab[j], after[i] - uv[j])
        if np.any((np.minimum(a, b) <= eps) & (np.maximum(a, b) >= -eps)
                  & (np.minimum(c, d) <= eps) & (np.maximum(c, d) >= -eps)):
            raise ValueError("接缝自交或有重合点，不能自动封口")
    score = float(_cross(uv, after).sum())
    if abs(score) <= eps:
        raise ValueError("接缝面积不足，不能自动封口")
    return score


def _polygon_cap(uv, ring, *, forbidden=()):
    score = _simple_outline(uv)
    eps = 1e-12
    ids = list(range(len(ring)))
    if score < 0:
        ids.reverse()
    triangles = []
    while len(ids) > 3:
        # Prefer wide, well-conditioned ears; never skip a collinear node.
        v = uv[ids]
        e1, e2 = v - np.roll(v, 1, axis=0), np.roll(v, -1, axis=0) - v
        area = _cross(e1, e2)
        quality = area / np.maximum(np.sum(e1**2 + e2**2, axis=1), eps)
        for k in np.argsort(-quality, kind="stable"):
            if area[k] <= eps:
                continue
            a, b, c = ids[k - 1], ids[k], ids[(k + 1) % len(ids)]
            if tuple(sorted((int(ring[a]), int(ring[c])))) in forbidden:
                continue
            p, q, r = uv[[a, b, c]]
            inside = ((_cross(q - p, v - p) >= -eps) & (_cross(r - q, v - q) >= -eps)
                      & (_cross(p - r, v - r) >= -eps))
            if np.count_nonzero(inside) != 3:
                continue
            triangles.append((a, b, c))
            ids.pop(k)
            break
        else:
            raise ValueError("接缝无法无损三角化；请检查折叠或重复边")
    a, b, c = uv[ids]
    if _cross(b - a, c - a) <= eps:
        raise ValueError("接缝无法无损封口；末端三角形已退化")
    triangles.append(tuple(ids))
    return ring[np.asarray(triangles)]


def _seam_patch(faces, boundary, *, indices=False):
    """A separate closed island should not affect the other island's cut."""
    edges = _edges(faces)
    nbr = [[] for _ in faces]
    for rows in edges.values():
        if len(rows) == 2:
            i, j = rows[0][0], rows[1][0]
            nbr[i].append(j)
            nbr[j].append(i)
    stack = [edges[min(boundary)][0][0]]
    seen = set()
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack.extend(nbr[i])
    if any(edges[e][0][0] not in seen for e in boundary):
        raise ValueError("接缝跨越了多个独立表面，不能推断内部接口")
    rows = np.asarray(sorted(seen), dtype=np.int64)
    return rows if indices else faces[rows]


def _planar_loop(x, boundary):
    ring = _seam_loop(boundary)
    origin = x[ring].mean(axis=0)
    scale = np.linalg.norm(np.ptp(x[ring], axis=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("分区接缝无有效尺寸")
    coords = (x[ring] - origin) / scale
    _, _, basis = np.linalg.svd(coords, full_matrices=False)
    tol = 2e-7  # Blender positions are f32; never snap or alter them
    if np.max(np.abs(coords @ basis[-1])) > tol:
        raise ValueError("分区接缝不共面，不能唯一推断内部接口")
    triangles = _polygon_cap(coords @ basis[:2].T, ring)
    return triangles, ring, origin, scale, basis[-1], tol


def _open_base(x, f, island, boundary, owners, solid_ids, rigid, fixed, open_slots, specs, basis,
               *, only_solids, rest_translation=None, rest_scaling=1., adaptive=True):
    """One disk, one authored Solid slot, no welding by position."""
    from ._mixed_domain_ import close_disk
    slots = np.unique(solid_ids[island])
    regions = np.unique(owners[island])
    if (len(slots) != 1 or slots[0] not in open_slots or len(regions[regions > 0]) != 1
            or np.any(rigid[island] | fixed[island])):
        raise ValueError("开口鼓包须完整属于同一已启用临时封底的 Solid 槽和体区")
    patch = f[island]
    uid = str(slots[0])
    settings = specs.get(uid)
    reference_modes = {"AUTO": "auto", "CAP": "cap", "THICKNESS": "thickness",
                       "FLAT_BOTTOM": "flat_bottom"}
    if settings is not None and settings["mode"] in reference_modes:
        from ._autoclose_bridge_ import build_native
        from ._mixed_domain_ import _linked, _BLENDER_TO_SOLVER
        if not only_solids:
            group, surface, _ = _linked(f, int(island[0]))
            selected = np.searchsorted(group, island)
            if (np.any(selected >= len(group)) or
                    not np.array_equal(group[selected], island)):
                raise ValueError("开口面不在同一连续母体上")
        else:
            surface, selected = patch, np.arange(len(patch), dtype=np.int64)
        try:
            x, lid, volume = build_native(x, surface, selected,
                                          _BLENDER_TO_SOLVER if basis is None else basis,
                                          thickness=settings["depth"],
                                          mode=reference_modes[settings["mode"]], rest_translation=rest_translation,
                                          rest_scaling=rest_scaling,adaptive=adaptive)
        except ValueError as exc:
            if "invalid original collision surface" not in str(exc) or "surface intersection" not in str(exc):
                raise
            # Confirm and highlight only source triangles, never confuse the
            # original intersection with a rejected temporary underside.
            from ._intersection_ import check_self_intersection
            originals = np.sort(patch, axis=1)
            hits = check_self_intersection(x, originals)
            if hits:
                raise MixedVolumeIntersection(originals, hits, original=True) from exc
            raise
        return x, lid, None, uid, volume
    ring = _seam_loop(boundary)
    vertices = np.unique(patch)
    if len(vertices) - len(_edges(patch)) + len(patch) != 1:
        raise ValueError("手动方向封底只支持无孔、无分叉的单片曲面")
    if only_solids:
        f, island = patch, np.arange(len(patch), dtype=np.int64)
    closed = close_disk(x, f, island, ring, boundary, settings, basis)
    return (*closed, uid, None)


def _planar_lid(x, patch, boundary):
    triangles, ring, origin, scale, normal, tol = _planar_loop(x, boundary)
    rest = np.setdiff1d(np.unique(patch), ring)
    dist = ((x[rest] - origin) / scale) @ normal
    if not len(dist) or not (np.all(dist > tol) or np.all(dist < -tol)):
        raise ValueError("开口鼓包必须严格位于底面一侧；不能给薄片、折叠面或跨面体积临时封底")
    return triangles


def _cap(x, left, right, boundary):
    triangles, ring, origin, scale, normal, tol = _planar_loop(x, boundary)
    sides = []
    for faces in (left, right):
        rest = np.setdiff1d(_seam_patch(faces, boundary), ring)
        dist = ((x[rest] - origin) / scale) @ normal
        if not len(rest) or not (np.all(dist > tol) or np.all(dist < -tol)):
            raise ValueError("接缝不能严格分开两侧体积；请检查体区材质与薄面材质是否选对")
        sides.append(np.sign(dist[0]))
    if sides[0] == sides[1]:
        raise ValueError("两侧体积位于接缝同侧，拒绝生成重叠体")
    return triangles


def _tetgen(x, faces, options):
    from ._mesh_ import TriMesh

    return TriMesh((x, faces))._tetrahedralize_tetgen(options, None)


def _restore_ids(nodes, expected, raw, surface, cells):
    """Support TetGen reordering without a proximity weld or an ID guess."""
    raw = _array(raw, "TetGen 顶点", (-1, 3), np.float64)
    surface = _array(surface, "TetGen 表面", (-1, 3))
    cells = _array(cells, "TetGen 四面体", (-1, 4))
    _elements(surface, len(raw), "TetGen 表面")
    _elements(cells, len(raw), "TetGen 四面体")
    used = np.unique(surface)
    source = np.unique(expected)
    if len(used) != len(source) or len(np.unique(cells)) != len(raw):
        raise ValueError("TetGen 未能保留一一对应的表面或生成了孤立点")
    used = used[np.lexsort(raw[used, ::-1].T)]
    xyz = np.asarray([nodes[i] for i in source])
    order = np.lexsort(xyz[:, ::-1].T)
    if not np.allclose(raw[used], xyz[order], rtol=0, atol=1e-9):
        raise ValueError("TetGen 改动了原始表面位置，无法保持共点焊接")
    mapping = np.full(len(raw), -1, dtype=np.int64)
    mapping[used] = source[order]
    interior = np.flatnonzero(mapping < 0)
    mapping[interior] = np.arange(len(nodes), len(nodes) + len(interior))
    nodes.extend(raw[interior])
    return mapping[cells]


def _sides(t):
    return [tuple(sorted((t[i], t[j], t[k]))) for i, j, k in _SIDES]


def _material_cells(nodes, tets, exterior, volume, *, split_seam=()):
    """Split only conflicting cells, without changing any external facet.

    Each tagged exterior facet must prescribe its own incident cell. Fill the
    rest by shortest centroid-path through adjacent cells. Exact ties use the
    smaller stable slot UID. Neither triangle order nor vertex winding votes.
    """
    cells = []
    seam = set(split_seam)
    for t in tets.tolist():
        sides = _sides(t)
        labels = {exterior[key] for key in sides if exterior.get(key) is not None}
        if len(labels) > 1 or (seam and seam.issuperset(t)):
            # A curved interface can form a positive Solid cell whose four
            # nodes all belong to a single PDRD body. The validated Solid
            # sub-volume is not rigid: add a free node *strictly inside* the
            # tet and keep its four outer facets and all neighbors unchanged.
            center = len(nodes)
            nodes.append(np.mean([nodes[k] for k in t], axis=0))
            cells.extend((center, *side) for side in sides)
        else:
            cells.append(t)
    if not cells:
        raise ValueError("TetGen 没有生成体单元")
    t = np.asarray(cells, dtype=np.int64)
    local, compact = np.unique(t.ravel(), return_inverse=True)
    points = np.asarray([nodes[i] for i in local], dtype=np.float64)
    p = points[compact.reshape(t.shape)]
    delta = p[:, 1:] - p[:, :1]
    det = np.linalg.det(delta)
    lengths = np.linalg.norm(delta, axis=2).max(axis=1)
    if not np.isfinite(det).all() or np.any(np.abs(det) <= 1e-12 * lengths**3):
        raise ValueError("TetGen 或局部细分产生了退化四面体")
    if not np.isclose(np.abs(det).sum() / 6, volume, atol=0., rtol=2e-8):
        raise ValueError("四面体总体积与外壳体积不符，可能存在自交或重叠")
    flip = det < 0
    t[flip, :2] = t[flip, 1::-1]
    incident = defaultdict(list)
    for i, row in enumerate(t.tolist()):
        for a, b, c in _SIDES:
            face = (row[a], row[b], row[c])
            j = face.index(min(face))
            incident[tuple(sorted(face))].append((i, face[(j + 1) % 3]))
    adj = [[] for _ in t]
    seeds, boundary = {}, set()
    for key, rows in incident.items():
        if len(rows) == 1:
            boundary.add(key)
            if exterior.get(key) is not None:
                i = rows[0][0]
                if seeds.setdefault(i, exterior[key]) != exterior[key]:
                    raise ValueError("单个体单元仍有冲突的外表面材质")
        elif len(rows) == 2 and rows[0][1] != rows[1][1]:
            i, j = rows[0][0], rows[1][0]
            adj[i].append(j)
            adj[j].append(i)
        else:
            raise ValueError("四面体接口折叠或非流形")
    if boundary != set(exterior):
        raise ValueError("TetGen 未保留原始三角面连接关系，无法保持材质及共点焊接")
    centers = p.mean(axis=1)
    best = [(float("inf"), 0)] * len(t)
    queue = []
    for i, slot in seeds.items():
        best[i] = (0., slot)
        heappush(queue, (0., slot, i))
    while queue:
        cost, slot, i = heappop(queue)
        if best[i] != (cost, slot):
            continue
        for j in adj[i]:
            if j in seeds:
                continue
            diff = centers[j] - centers[i]
            candidate = (cost + float(np.sqrt(diff @ diff)), slot)
            if candidate < best[j]:
                best[j] = candidate
                heappush(queue, (*candidate, j))
    if not all(np.isfinite(cost) for cost, _ in best):
        raise ValueError("某个体积没有可用的外表面材质")
    return t, np.asarray([slot for _, slot in best], dtype=np.int32)


def _fixed_boundary(faces, fixed, gaps):
    """Consume only connected Static patches that exactly close boundary holes."""
    candidates = np.flatnonzero(fixed)
    if not len(candidates) or not gaps:
        return np.empty(0, dtype=np.int64)
    edges = _edges(faces[candidates])
    adj = [[] for _ in candidates]
    for rows in edges.values():
        if len(rows) == 2:
            a, b = rows[0][0], rows[1][0]
            adj[a].append(b)
            adj[b].append(a)
    covered, seen, included = set(), set(), []
    for start in range(len(candidates)):
        if start in seen:
            continue
        stack, indices = [start], []
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            indices.append(candidates[i])
            stack.extend(adj[i])
        boundary = _boundary(faces[indices], "Static 碰撞面")
        if boundary and boundary.issubset(gaps):
            if boundary & covered:
                raise ValueError("多个 Static 表面覆盖同一开口，无法推断边界")
            covered.update(boundary)
            included.extend(indices)
    return np.asarray(included, dtype=np.int64)


def _contains_point(x, faces, p):
    """Solid-angle winding; crossing and touching surfaces are checked first."""
    a, b, c = np.moveaxis(x[faces] - p, 1, 0)
    la, lb, lc = (np.linalg.norm(z, axis=1) for z in (a, b, c))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    denom = (la * lb * lc + lc * np.sum(a * b, axis=1)
             + lb * np.sum(a * c, axis=1) + la * np.sum(b * c, axis=1))
    winding = np.arctan2(det, denom).sum() / (2 * np.pi)
    return abs(winding) > .5


class MixedVolumeIntersection(ValueError):
    """Local triangle indices until the scene loader attaches world geometry."""

    def __init__(self, triangles, hits, *, original=False):
        reason = "Solid 原始面存在自交" if original else "体积外壳或接缝存在自交"
        super().__init__(f"{reason}（检测到 {len(hits)} 对三角面），拒绝生成重叠体")
        self.count = len(hits)
        self.original = original
        # Bound the diagnostic payload, never the actual validation.
        self.pairs = triangles[np.asarray(hits[:200], dtype=np.int64)]


def _merge_original_intersections(issues):
    first = issues[0]
    if len(issues) > 1:
        first.count = sum(issue.count for issue in issues)
        first.pairs = np.concatenate([issue.pairs for issue in issues])[:200]
        first.args = (f"Solid 原始面存在自交（{len(issues)} 个岛，"
                      f"检测到 {first.count} 对三角面），拒绝生成重叠体",)
    return first


def _validate_volumes(x, parts):
    if not parts:
        return
    from ._intersection_ import check_self_intersection

    # A shared geometric interface must use the same vertex indices with
    # *opposite* winding. Include it once in the raw Rust intersection query.
    orientation, bounds = {}, []
    for _, faces, _, _ in parts:
        v = x[np.unique(faces)]
        bounds.append((v.min(axis=0), v.max(axis=0)))
        for row in faces.tolist():
            key = tuple(sorted(row))
            sign = row[(row.index(key[0]) + 1) % 3] == key[1]
            if key not in orientation:
                orientation[key] = sign
            elif orientation[key] is None or orientation[key] == sign:
                raise ValueError("体区位于共用面同侧或接口重叠")
            else:
                orientation[key] = None
    triangles = np.asarray(list(orientation), dtype=np.int64)
    used = x[np.unique(triangles)]
    if len(np.unique(used, axis=0)) != len(used):
        raise ValueError("不同体区含重合但未焊接的顶点，请连接实际共点")
    hits = check_self_intersection(x, triangles)
    if hits:
        raise MixedVolumeIntersection(triangles, hits)
    # Two nested independent closed components never intersect each other's
    # skin. Meshing both anyway would count the interior mass twice.
    start, end = np.moveaxis(np.asarray(bounds), 1, 0)
    for i, (lo, hi) in enumerate(bounds):
        candidates = np.flatnonzero(np.all((lo >= start) & (hi <= end), axis=1))
        for j in candidates:
            if i == j:
                continue
            candidate = np.setdiff1d(parts[i][1], parts[j][1])
            if not len(candidate) or _contains_point(x, parts[j][1], x[candidate[0]]):
                raise ValueError("检测到嵌套或重叠的独立闭壳，不能把同一体积解算两次")


def _canonical(faces):
    """TetGen receives the same input for re-ordered, re-wound polygon rows."""
    shift = np.argmin(faces, axis=1)
    rotated = np.take_along_axis(faces, (shift[:, None] + np.arange(3)) % 3, axis=1)
    return rotated[np.lexsort(rotated[:, ::-1].T)]


def _gap_islands(f, idx, gaps):
    """Edge components of one physical role, never of individual paint slots.

    Static closure patches were consumed before this step. Face IDs still
    point to the original source. Number islands in first-source-face order,
    including the closed ones, so a diagnostic is repeatable on re-transfer.
    """
    edges = _edges(f[idx])
    nbr = [[] for _ in idx]
    boundary = defaultdict(set)
    for edge, rows in edges.items():
        a = rows[0][0]
        if edge in gaps:
            boundary[a].add(edge)
        else:
            b = rows[1][0]  # _boundary already rejected non-manifold edges
            nbr[a].append(b)
            nbr[b].append(a)
    seen = set()
    number = 0
    for start in range(len(idx)):
        if start in seen:
            continue
        number += 1
        todo, part, outline = [start], [], set()
        while todo:
            i = todo.pop()
            if i not in seen:
                seen.add(i)
                part.append(int(idx[i]))
                outline.update(boundary.get(i, ()))
                todo.extend(nbr[i])
        if outline:
            yield number, np.asarray(sorted(part), dtype=np.int64), outline


def _projection_frames(coords, directions=()):
    # Search view directions, not a plane to which we move the input. The
    # vertices stay exactly at the authored positions when we lift the faces.
    _, _, basis = np.linalg.svd(coords, full_matrices=False)
    area_vector = np.sum(np.cross(coords, np.roll(coords, -1, axis=0)), axis=0)
    accepted = []
    # Near the best fit first; try independent bases for a folded silhouette.
    axes = list(basis) + list(np.eye(3))
    mixed = [basis[-1] + i * basis[k] for i in (-.5, .5, -1., 1.) for k in (0,1)]
    samples = (basis[-1], area_vector, *directions, *mixed, *axes)
    for axis in samples:
        norm = np.linalg.norm(axis)
        if norm <= 1e-12:
            continue
        axis = axis / norm
        if any(abs(axis @ previous) >= 1 - 1e-8 for previous in accepted):
            continue
        accepted.append(axis)
        coordinate = np.eye(3)[int(abs(axis).argmin())]
        u = np.cross(axis, coordinate)
        u /= np.linalg.norm(u)
        yield np.column_stack((u, np.cross(axis, u)))


def _additional_triangle_hits(x, source, candidate):
    """Supplement the global native audit for new triangles touching source.

    Adjacent triangles may meet along their common vertex/edge, but not be
    coplanar and overlap, cross, or touch anywhere else. Normalization keeps
    the conservative tolerance scale-independent.
    """
    from .ppf_autoclose.geometry import _bad_pair
    f = np.vstack((source, candidate))
    p = x[f]
    span = float(np.ptp(p.reshape(-1,3), axis=0).max())
    if not np.isfinite(span) or span <= 0:
        return True
    origin = p[0,0]
    p = (p-origin) / span
    normal = np.cross(p[:,1]-p[:,0], p[:,2]-p[:,0])
    length = np.linalg.norm(normal, axis=1)
    if np.any(length <= 1e-18):
        return True
    normal /= length[:,None]
    lo, hi = p.min(axis=1), p.max(axis=1)
    tol, start, budget = 1e-9, len(source), 0
    for i in range(start,len(f)):
        nearby = np.flatnonzero(np.all((lo[:i] <= hi[i] + tol) & (hi[:i] >= lo[i] - tol), axis=1))
        budget += len(nearby)
        if budget > 3_000_000:
            raise ValueError("接缝交叠校验超出预算")
        for j in nearby:
            ids = np.intersect1d(f[i],f[j])
            if len(ids)==3 or _bad_pair(p[i],p[j],normal[i],normal[j],(x[ids]-origin)/span,tol):
                return True
    return False


def _adaptive_seam_caps(x, ring, source, occupied=(), directions=()):
    """Generate checked candidates with original rim nodes and no added nodes."""
    from .ppf_autoclose.core import _constrained_cap_ears
    if len(ring) > 512:
        raise ValueError("接缝超出自动三角化预算（512 条边），请简化边界或明确指定接口")
    rim = x[ring]
    scale = float(np.linalg.norm(np.ptp(rim, axis=0)))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("分区接缝无有效尺寸")
    coords = (rim-rim.mean(axis=0))/scale
    ring_edges = _ring_edges(ring)
    forbidden = set(_edges(source)) - ring_edges
    obstacles = np.vstack((source, *occupied)) if len(occupied) else source
    seen = set()
    for projection in _projection_frames(coords, directions):
        uv = coords @ projection
        for alternate in (False,True):
            try:
                if alternate:
                    if len(ring) > 192:
                        continue  # exact search is cubic; try all other fast projections
                    tri = ring[_constrained_cap_ears(uv,ring,obstacles,coords)]
                else:
                    tri = _polygon_cap(uv,ring,forbidden=forbidden)
            except ValueError:
                continue
            signature = tuple(sorted(tuple(sorted(face)) for face in tri.tolist()))
            if signature in seen:
                continue
            seen.add(signature)
            edges = _edges(tri)
            if len(tri) != len(ring)-2 or frozenset(e for e,v in edges.items() if len(v) == 1) != ring_edges:
                continue
            if forbidden.intersection(edges) or _additional_triangle_hits(x,obstacles,tri):
                continue
            yield tri


def _new_lid(x, ring, source, occupied, directions=()):
    for cap in _adaptive_seam_caps(x,ring,source,occupied,directions):
        return cap
    raise ValueError("没有找到不与原表面或其他盖面相交的盖面；请明确指定接口或调整局部边界")


def _solid_cap_groups(x, rims):
    """Group only coplanar, strictly nested rims on one connected skin.

    Two physical mouths on opposite ends of a tube must stay separate.
    At a missing annular end the outer rim encloses an inner rim in the
    *same plane*. Triangulate material between rims, not across the lumen.
    Non-nested/nonplanar rims take the original checked 3D disk path.
    """
    from shapely.geometry import Polygon
    by_island = defaultdict(list)
    for rec in rims:
        by_island[int(rec[0][0])].append(rec)
    for group in by_island.values():
        parents = [None] * len(group)
        areas = [float('inf')] * len(group)
        for i, (_, _, _, ring) in enumerate(group):
            rim = x[ring]
            origin = rim.mean(axis=0)
            scale = np.linalg.norm(np.ptp(rim, axis=0))
            if scale <= 0:
                continue
            pts = (rim - origin) / scale
            _, _, basis = np.linalg.svd(pts, full_matrices=False)
            if abs(pts @ basis[-1]).max() > 2e-7:
                continue
            outer = Polygon(pts @ basis[:2].T)
            if not outer.is_valid or outer.area <= 0:
                continue
            for j, (_, _, _, inner) in enumerate(group):
                if i == j:
                    continue
                q = (x[inner] - origin) / scale
                if abs(q @ basis[-1]).max() > 2e-7:
                    continue
                hole = Polygon(q @ basis[:2].T)
                size = outer.area * scale ** 2
                if (hole.is_valid and outer.contains(hole)
                    and outer.boundary.disjoint(hole.boundary) and size < areas[j]):
                    parents[j], areas[j] = i, size
        for i, outer in enumerate(group):
            k, depth = i, 0
            while parents[k] is not None:
                k, depth = parents[k], depth + 1
                if depth > len(group):
                    raise ValueError("多环接缝的包含关系不明确")
            if depth % 2 == 0:
                yield [outer, *(group[j] for j,p in enumerate(parents) if p == i)]


def _annular_lid(x, rings, source, occupied):
    from shapely.geometry import Polygon
    # A constrained triangulator is preferred; older Shapely may only
    # provide ordinary Delaunay. Both routes must pass identical edge,
    # footprint and intersection checks before a candidate is accepted.
    outer = x[rings[0]]
    origin = outer.mean(axis=0)
    _, _, basis = np.linalg.svd(outer-origin, full_matrices=False)
    uv = [(x[r]-origin) @ basis[:2].T for r in rings]
    poly = Polygon(uv[0],uv[1:])
    if not poly.is_valid or poly.area <= 0:
        raise ValueError("环形缺面边界交叠或退化")
    try:
        from shapely import constrained_delaunay_triangles
        pieces = constrained_delaunay_triangles(poly).geoms
    except (ImportError,NotImplementedError):
        from shapely.ops import triangulate
        pieces = [p for p in triangulate(poly) if poly.covers(p)]
    index = {tuple(p):int(k) for r,coords in zip(rings,uv) for k,p in zip(r,coords)}
    try:
        face = np.asarray([[index[tuple(p)] for p in t.exterior.coords[:-1]] for t in pieces],np.int64)
    except KeyError as exc:
        raise ValueError("环形盖面产生了非原边界点") from exc
    edges = set().union(*(_ring_edges(r) for r in rings))
    if (face.ndim!=2 or face.shape[1]!=3 or not len(face) or
        _boundary(face,"环形盖面") != edges or
        len(face) != sum(map(len,rings))+2*(len(rings)-1)-2 or
        abs(sum(t.area for t in pieces)-poly.area) > 1e-8*poly.area or
        _additional_triangle_hits(x,np.vstack([source,*occupied]),face)):
        raise ValueError("无法构造保留内孔且不相交的环形盖面")
    return face


def _shared_cap(x, left, right, outline, source, occupied):
    ring = _seam_loop(outline)
    points = x[ring]
    extent = float(np.linalg.norm(np.ptp(points,axis=0)))
    if extent <= 0:
        raise ValueError("分区接缝无有效尺寸")
    coords = (points-points.mean(axis=0))/extent
    _, _, basis = np.linalg.svd(coords,full_matrices=False)
    if np.max(np.abs(coords@basis[-1])) <= 2e-7:
        # The existing planar validation and canonical diagonal stay unchanged.
        return _cap(x,left,right,outline)
    ia = np.setdiff1d(np.unique(left),ring)
    ib = np.setdiff1d(np.unique(right),ring)
    directions = (x[ia].mean(axis=0)-x[ib].mean(axis=0),) if len(ia) and len(ib) else ()
    return _new_lid(x,ring,source,occupied,directions)


def _regions(x, f, owners, solid_ids, rigid, fixed, open_slots, specs, basis, back, rest_translation=None, rest_scaling=1., adaptive=True, rigid_auto=False):
    domains, native_domains = {}, {}
    # Old A/B interior faces remain explicit hard partitions. With only
    # exterior paint the union closes, not each individual material slot.
    signed = np.count_nonzero(owners, axis=1)
    explicit = (signed == 2).any()
    result = {}
    if explicit:
        for value in np.unique(owners):
            if value:
                result[int(value)] = np.flatnonzero(np.any(owners == value, axis=1))
    else:
        for key, selector in ((1, owners > 0), (-1, owners < 0)):
            idx = np.flatnonzero(selector.any(axis=1))
            if len(idx):
                result[key] = idx
    if rigid.any():
        result[0] = np.flatnonzero(rigid)

    def role(key):
        return "PDRD" if key == 0 else "Solid" if key > 0 else "Static 体"

    gaps = {key: _boundary(f[idx], role(key)) for key, idx in result.items()}
    independent = fixed.copy()
    if not explicit and 1 in result and gaps[1]:
        # A Static collision PATCH closes the elastic boundary; it prescribes
        # its own nodes only, never the incident cell or any generated node.
        extra = _fixed_boundary(f, fixed, gaps[1])
        if len(extra):
            result[1] = np.r_[result[1], extra]
            independent[extra] = False
            gaps[1] = _boundary(f[result[1]], role(1))
    # Pair exact, complete rims by original index, not a coincident-looking
    # location or the union of every gap on the connected face component.
    pending = defaultdict(list)
    for key, idx in result.items():
        if not gaps[key]:
            continue
        for number, island, outline in _gap_islands(f,idx,gaps[key]):
            title = f"{role(key)} 第 {number} 岛"
            try:
                rings = _seam_rings(outline)
            except ValueError as exc:
                raise MixedBoundaryError(f"{title}：{exc}", outline) from exc
            for ring in rings:
                edge_set = _ring_edges(ring)
                label = f"{title}（{len(edge_set)} 条开边）"
                pending[edge_set].append((key,island,label,ring,len(rings)))

    additions = defaultdict(list)
    interfaces, hidden, hidden_slots, disks, rigid_lids = [], [], [], [], []
    rigid_lid_slot_by_row = {}
    volume_source = f[np.unique(np.concatenate(tuple(result.values())))] if result else _EMPTY

    # The original patches own any exact common interface. Solve them before
    # considering external caps, so a rigid mouth cannot swallow a Solid seam.
    for outline, matches in pending.items():
        if len(matches)==1:
            continue
        key,island,title,_,_=matches[0]
        if len(matches)!=2 or explicit or key==matches[1][0]:
            raise MixedBoundaryError(f"{title} 共享边界无法唯一配对",outline)
        other,adjacent,_,_,_=matches[1]
        try:
            seam=_shared_cap(x,f[island],f[adjacent],outline,volume_source,interfaces)
        except ValueError as exc:
            raise MixedBoundaryError(f"{title} 接口失败：{exc}",outline) from exc
        interfaces.append(seam)
        # _closed_components supplies outward winding independently. The
        # global volume audit requires opposite winding on each shared face.
        additions[key].append(seam)
        additions[other].append(seam)

    solid_rims = []
    repaired_seeds = set()
    gap_owners=defaultdict(set)
    for key,outlines in gaps.items():
        for edge in outlines:
            gap_owners[edge].add(key)
    for outline,matches in pending.items():
        if len(matches)!=1:
            continue
        key,island,title,ring,ring_count=matches[0]
        if any(len(gap_owners[e])>1 for e in outline):
            raise MixedBoundaryError(
                f"{title} 只与相邻体区共用部分边，无法唯一推断共用接口；请明确指定完整接口",outline)
        if key==0 and not explicit and rigid_auto:
            if len(island)!=len(result[0]):
                raise MixedBoundaryError(f"{title}：目前只支持一个连通动态刚体",outline)
            try:
                rigid_lid=_new_lid(x,ring,volume_source,[*interfaces,*rigid_lids])
            except ValueError as exc:
                raise MixedBoundaryError(f"{title} 刚体临时封底失败：{exc}",outline) from exc
            base = sum(len(chunk) for chunk in rigid_lids)
            rigid_lids.append(rigid_lid)
            # additions[0] already starts with shared interfaces; record the
            # exact rows this virtual rigid lid will occupy in that stack.
            start = len(result[0]) + sum(len(chunk) for chunk in additions[key])
            for offset in range(len(rigid_lid)):
                row = start + offset
                if row in rigid_lid_slot_by_row:
                    raise ValueError("刚体体积封盖在闭合刚体中出现重复行")
                rigid_lid_slot_by_row[row] = base + offset
            additions[key].append(rigid_lid)
        elif key==1 and not explicit:
            # A single missing patch on an already handled shell (e.g.
            # a torus) is also not a disk-shaped protrusion to be thickened.
            patch = f[island]
            disk_patch = (ring_count == 1 and
                          len(np.unique(patch)) - len(_edges(patch)) + len(patch) == 1)
            if disk_patch:
                disks.append((island,outline,title))
            else:
                solid_rims.append((island,outline,title,ring))
        else:
            raise MixedBoundaryError(
                f"{title} 外壳未闭合，未找到完整共用接口或未启用开口临时封底。"
                "请检查分区与未焊接顶点。",outline)
    rigid_lid=np.vstack(rigid_lids) if rigid_lids else _EMPTY
    if len(rigid_lid_slot_by_row) != len(rigid_lid):
        raise ValueError("刚体体积封盖未能与闭合刚体唯一匹配")
    applied, source_intersections = set(), []
    # These are actual unmatched boundary half-edges, not topological handles.
    # All shared interfaces and rigid caps have already been resolved. Assign
    # the hidden cap by its incident original faces, not by island face count.
    # Direct caps preserve every rim vertex (also for a nonplanar, concave rim).
    incidence = _edges(f) if solid_rims else {}
    for group in _solid_cap_groups(x, solid_rims) if solid_rims else ():
        island, _, title, ring = group[0]
        outline = set().union(*(r[1] for r in group))
        adjacent = np.asarray(sorted({i for e in outline for i, *_ in incidence[e]
                             if (owners[i] > 0).any()}), dtype=np.int64)
        slots = np.unique(solid_ids[adjacent])
        if len(slots)!=1 or slots[0] not in open_slots:
            raise MixedBoundaryError(f"{title} 的边缘必须属于同一个已启用开口封底的 Solid 槽",outline)
        uid = str(slots[0])
        if specs.get(uid, {}).get("mode", "AUTO") not in {"AUTO","CAP"}:
            raise MixedBoundaryError(f"{title}：多开口直接封盖须选自动或直接封盖，不代替手动方向加厚",outline)
        try:
            occupied = [*interfaces,*rigid_lids,*hidden]
            lid = (_new_lid(x,ring,f,occupied) if len(group) == 1 else
                   _annular_lid(x,[r[3] for r in group],f,occupied))
        except ValueError as exc:
            raise MixedBoundaryError(f"{title} 外部开口封底失败：{exc}",outline) from exc
        hidden.append(lid)
        hidden_slots.extend([int(uid)] * len(lid))
        additions[1].append(lid)
        repaired_seeds.add(tuple(sorted(f[island[0]])))
        applied.add(uid)
    only_solids = (not explicit and not rigid.any() and not fixed.any()
                   and bool(np.all((owners > 0).any(axis=1))))
    for island, outline, title in disks:
        if not len(open_slots):
            raise MixedBoundaryError(
                f"{title} 外壳未闭合。单槽单环可勾选“开口临时封底”；"
                "开放地形请选世界轴和加厚距离后重新传输。薄片请选 Shell。", outline)
        try:
            before = len(x)
            x, lid, domain, uid, native = _open_base(
                x, f, island, outline, owners, solid_ids, rigid, fixed, open_slots, specs, basis,
                only_solids=only_solids,rest_translation=rest_translation,rest_scaling=rest_scaling,adaptive=adaptive)
        except MixedVolumeIntersection as exc:
            if not exc.original:
                raise
            source_intersections.append(exc)
            continue
        except ValueError as exc:
            raise MixedBoundaryError(f"Solid 开口临时封底失败：{title}：{exc}", outline) from exc
        if len(x) > before:
            # The legacy directed extruder appends sorted source IDs.
            ids = native[2]["boundary_source_ids"] if native is not None else np.unique(f[island])
            if len(ids) != len(x) - before:
                raise ValueError("加厚点与原始点不对应")
            back.extend(ids)
        applied.add(uid)
        hidden.append(lid)
        hidden_slots.extend([int(uid)] * len(lid))
        additions[1].append(lid)
        if native is not None:
            native_domains[tuple(sorted(f[island[0]]))] = native
        if domain is not None:
            marker = tuple(domain.marker)
            if marker in domains:
                raise MixedBoundaryError(f"{title} 母体标记冲突，拒绝生成体积", outline)
            domains[marker] = (domain, title)
    if source_intersections:
        raise _merge_original_intersections(source_intersections)
    if any(uid not in applied and row["mode"] != "AUTO" for uid, row in specs.items()):
        raise ValueError("指定加厚的 Solid 槽已闭合或已有真实接口；请关闭该槽的临时封底")
    cap = np.vstack(interfaces) if interfaces else _EMPTY
    volume_only = np.vstack(hidden) if hidden else _EMPTY
    parts, checks, claimed, prebuilt = [], {}, set(), {}
    for key, idx in result.items():
        faces = f[idx]
        if additions[key]:
            faces = np.vstack([faces, *additions[key]])
        # A two-sided A/B interface has no unique exterior slot; its first
        # fallback slot must never leak into both adjacent volumes.
        labels = [None if fixed[i] or (key > 0 and (signed[i] == 2 or rigid[i]))
                  else int(solid_ids[i]) if key > 0 else 0 for i in idx]
        labels += [None] * (len(faces) - len(idx))
        pieces = list(_closed_components(x, faces, role(key)))
        if key == 0 and len(pieces) != 1:
            raise ValueError("目前一个随心配物体只支持一个连通动态刚体")
        if key == 0 and len(rigid_lid) > 0:
            # _closed_components supplies the outward winding; publish that
            # exact orientation for the virtual rigid lid used by preview and
            # weld_plan instead of the raw pre-orientation triangles.
            piece, order, _ = pieces[0]
            oriented_lid = np.empty_like(rigid_lid)
            filled = np.zeros(len(rigid_lid), dtype=bool)
            for face_row, orig_idx in zip(piece, order):
                slot = rigid_lid_slot_by_row.get(int(orig_idx))
                if slot is None:
                    continue
                if filled[slot]:
                    raise ValueError("刚体体积封盖在闭合刚体中出现重复行")
                oriented_lid[slot] = face_row
                filled[slot] = True
            if not bool(filled.all()):
                raise ValueError("刚体体积封盖未能与闭合刚体唯一匹配")
            rigid_lid = oriented_lid
        for piece, order, volume in pieces:
            seeds = {tuple(sorted(face)): labels[i] for face, i in zip(piece.tolist(), order)}
            if key == 1 and domains:
                markers = domains.keys() & seeds.keys()
                if len(markers) > 1 or markers & claimed:
                    marker = min(markers)
                    owner, title = domains[marker]
                    raise MixedBoundaryError(f"{title} 对应多个母体或体区", owner.boundary)
                if markers:
                    marker = markers.pop()
                    claimed.add(marker)
                    checks[len(parts)] = domains[marker]
            if key == 1:
                hits = native_domains.keys() & seeds.keys()
                if len(hits) > 1:
                    raise ValueError("多个 AutoClose 分区不能合并为同一个物理体")
                if hits:
                    prebuilt[len(parts)] = native_domains[hits.pop()]
                # AUTO is permission to repair an open boundary, not a mesher
                # selector. A closed piece without a generated cap uses normal
                # tetrahedralization, exactly as if its checkbox were off.
            parts.append((key, piece, seeds, volume))
    if len(claimed) != len(domains):
        owner, title = domains[min(domains.keys() - claimed)]
        raise MixedBoundaryError(f"{title} 未找到唯一的待验证母体单元", owner.boundary)
    return parts, independent, cap, volume_only, x, checks, np.asarray(hidden_slots, dtype=np.int32), prebuilt, rigid_lid, repaired_seeds


def build_worker_topology(description, *, tetrahedralize=None, basis=None, rest_translation=None, rest_scaling=1., _adaptive=True):
    """Return local positions, conforming cells and original surface maps.

    source_ids always maps the *entire* source, including standalone Rod
    endpoints. Only interior nodes may be appended. An independent face is
    never copied to close an unrelated volume, and user mesh data is immutable.
    """
    d = description
    x = _array(d["vertices"], "顶点", (-1, 3), np.float64)
    f = _array(d["faces"], "面", (-1, 3))
    n = len(f)
    o = _array(d.get("owners", np.zeros((n, 2), int)), "体区", (n, 2))
    rods = _array(d.get("rods", []), "Rod", (-1, 2))
    _elements(f, len(x), "面")
    _elements(rods, len(x), "Rod")
    if not len(x) or not (n or len(rods)):
        raise ValueError("没有可传输的随心配面或 Rod")
    if n:
        a, b, c = np.moveaxis(x[f], 1, 0)
        edge = np.maximum(np.sum((b - a)**2, axis=1), np.sum((c - a)**2, axis=1))
        if np.any(np.linalg.norm(np.cross(b - a, c - a), axis=1) <= 1e-12 * edge):
            raise ValueError("随心配网格有退化三角形")
    if len(rods):
        edges = _edges(f)
        if any(tuple(sorted(e)) in edges for e in rods.tolist()):
            raise ValueError("Rod 只能指定给不属于面的独立边")
        if np.any(np.linalg.norm(x[rods[:, 1]] - x[rods[:, 0]], axis=1) <= 1e-12):
            raise ValueError("Rod 含零长度边")

    def vector(name, count=n, dtype=np.int32, seq=False):
        default = np.arange(count) if seq else np.zeros(count, dtype=dtype)
        return _array(d.get(name, default), name, (count,), dtype)

    poly_ids = vector("poly_ids", n, np.int64, True)
    shell, rigid, fixed = (vector(k + "_mask", n, bool) for k in ("shell", "rigid", "fixed"))
    shell_ids, solid_ids = vector("shell_ids"), vector("solid_ids")
    rod_ids = vector("rod_ids", len(rods))
    rod_edges = vector("rod_edge_ids", len(rods), np.int64, True)
    signed = np.count_nonzero(o, axis=1)
    if np.any(fixed & ((signed > 0) | shell | rigid)):
        raise ValueError("Static 碰撞面不能与其他面材质重叠")
    if np.any(rigid & (shell | (signed > 1))):
        raise ValueError("PDRD 不能与 Shell 或双体接口重叠")
    if np.any((signed == 2) & (shell | (o[:, 0] == o[:, 1]))):
        raise ValueError("显式体区接口两侧标记冲突")
    if np.any((signed == 0) & ~(rigid | shell | fixed)):
        raise ValueError("部分面尚未指定随心配物理材质")
    options = dict(d.get("options", {}))
    if any(key not in ("min_ratio", "max_volume") or type(value) not in (float, int)
           or not np.isfinite(value) or value <= 0 for key, value in options.items()):
        raise ValueError("TetGen 只接受有效的最小半径边长比和最大体积")
    if options.get("min_ratio", 1.) < 1:
        raise ValueError("TetGen 最小半径边长比不能小于 1")
    open_slots = _array(d.get("solid_open_base_v1", []), "临时封底槽", (-1,), np.int32)
    if (np.any(open_slots <= 0) or len(open_slots) != len(np.unique(open_slots))
            or not np.isin(open_slots, solid_ids[(o > 0).any(axis=1)]).all()):
        raise ValueError("临时封底的 Solid 槽编号无效，请重新传输")
    source_count = len(x)
    cap = volume_only = rigid_lid = _EMPTY
    specs = d.get("solid_domain_v2", {})
    if "solid_domain_v2" in d:
        from ._mixed_domain_ import validate_wire
        validate_wire(specs, open_slots)
    rigid_auto = d.get("rigid_open_base_v1")
    if "rigid_open_base_v1" in d and (type(rigid_auto) is not int or rigid_auto != 1 or not rigid.any()):
        raise ValueError("PDRD 临时封底设置无效，请使用配套插件重新传输")
    back = []
    try:
        parts, independent, cap, volume_only, x, checks, hidden_slots, prebuilt, rigid_lid, repaired_seeds = _regions(
            x, f, o, solid_ids, rigid, fixed, open_slots, specs, basis, back, rest_translation,rest_scaling,_adaptive,rigid_auto == 1)
        _validate_volumes(x, parts)
    except MixedVolumeIntersection as exc:
        # Generated side/base IDs do not index the Blender mesh.
        exc.points = x[exc.pairs]
        keys = {tuple(row) for row in exc.pairs.reshape(-1, 3)}
        generated = {tuple(sorted(row)) for row in np.vstack((cap, volume_only, rigid_lid)).tolist()}
        source = {}
        for tri, poly in zip(f, poly_ids):
            key = tuple(sorted(tri))
            if key in keys and key not in generated:
                source[key] = int(poly)
        exc.source_faces = [
            [source.get(tuple(tri)) for tri in pair] for pair in exc.pairs
        ]
        raise
    nodes = list(x)
    bodies = [part for key, part, _, _ in parts if not key]
    rigid_faces = bodies[0] if bodies else _EMPTY.copy()
    element_rows, id_rows, static = [], [], []
    seam = np.intersect1d(np.unique(rigid_faces),np.unique(cap))
    for part_id, (key, part, exterior, volume) in enumerate(parts):
        if not key:
            continue
        if part_id in prebuilt and tetrahedralize is None and not options:
            provisional, interior, _ = prebuilt[part_id]
            cells = np.where(provisional < 0, len(nodes) - 1 - provisional, provisional)
            nodes.extend(interior)
        else:
            source, local = np.unique(part.ravel(), return_inverse=True)
            generate = tetrahedralize or _tetgen
            result = generate(x[source], _canonical(local.reshape(-1, 3)), options)
            cells = _restore_ids(nodes, part, *result)
        seam_split = key > 0 and len(seam) >= 4 and bool(np.isin(cells,seam).all(axis=1).any())
        if seam_split:
            tets, ids = _material_cells(nodes, cells, exterior, volume, split_seam=seam)
        else:
            tets, ids = _material_cells(nodes, cells, exterior, volume)
        multi_lid = not repaired_seeds.isdisjoint(exterior)
        if part_id in prebuilt or seam_split or multi_lid:
            # Material splits vary exact tet vertex order and may add centers.
            # Recheck the cells actually returned for native serialization.
            from .ppf_autoclose.core import check_native_rest, GeometryError
            from ._mixed_domain_ import _BLENDER_TO_SOLVER
            final_basis=_BLENDER_TO_SOLVER if basis is None else np.asarray(basis)
            used,ci=np.unique(tets,return_inverse=True)
            actual=np.asarray([nodes[i] for i in used])@final_basis.T
            this_adaptive=any(c["route"]=="nonplanar_cap_adaptive_planes_tetgen"
                              for c in prebuilt[part_id][2]["components"]) if part_id in prebuilt else False
            try:
                check_native_rest(actual,ci.reshape(tets.shape),rest_translation,margin=this_adaptive or seam_split or multi_lid,scaling=rest_scaling)
            except GeometryError as exc:
                if not (_adaptive and this_adaptive):raise
                # Real material subdivisions can alter tet anchors and shape.
                # Retry complete topology with direct certified cap; do not
                # patch a session's late tables or return incompatible cells.
                print(f"[PPF Solid] 最终单元静止形状检查失败，重建原边直接封盖：{exc}",flush=True)
                return build_worker_topology(description,tetrahedralize=tetrahedralize,basis=basis,
                    rest_translation=rest_translation,rest_scaling=rest_scaling,_adaptive=False)
        if part_id in checks:
            domain, title = checks[part_id]
            try:
                domain.check(np.asarray(nodes), tets)
            except ValueError as exc:
                raise MixedBoundaryError(f"{title}：{exc}", domain.boundary) from exc
        element_rows.append(tets)
        id_rows.append(ids)
        static.append(np.full(len(ids), key < 0, dtype=bool))
    tets = np.vstack(element_rows) if element_rows else np.empty((0, 4), np.int64)
    ids = np.concatenate(id_rows) if id_rows else np.empty(0, np.int32)
    mask = np.concatenate(static) if static else np.empty(0, bool)
    if len(rigid_faces) and np.any(np.isin(tets[~mask], rigid_faces).all(axis=1)):
        raise ValueError("Solid 体单元所有点都落在刚体上，请检查接缝或体区")
    return dict(vertices=np.asarray(nodes, dtype=np.float64), tets=tets, tet_ids=ids,
                ppf_solid_slot=ids, static_cell_mask=mask, source_ids=np.arange(source_count, dtype=np.int64),
                back_sources=np.asarray(back, dtype=np.int64),
                faces=f, poly_ids=poly_ids, shell_mask=shell, rigid_mask=rigid,
                fixed_mask=fixed, shell_ids=shell_ids, rods=rods, rod_ids=rod_ids,
                rod_edge_ids=rod_edges, rigid_faces=rigid_faces, rigid_lid=rigid_lid, shell_faces=f[shell],
                shell_face_ids=shell_ids[shell], fixed_faces=f[independent],
                fixed_ids=np.unique(f[fixed]), interface_faces=cap, volume_only_faces=volume_only,
                volume_only_slot_ids=hidden_slots,
                autoclose_routes=[component["route"] for _, _, info in prebuilt.values()
                                  for component in info["components"]])


def mesh_exterior_cells(vertices, faces, owners, solid_ids, *, tetrahedralize=None, **extra):
    """Array entry point for callers with an already decoded source mesh."""
    d = dict(vertices=vertices, faces=faces, owners=owners, solid_ids=solid_ids,
             **{k: v for k, v in extra.items() if v is not None})
    return build_worker_topology(d, tetrahedralize=tetrahedralize)
