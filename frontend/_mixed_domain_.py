"""Open Solid construction for the PPF mixed-cell worker (NumPy only).

Design and test shapes informed by PPF AutoClose 3.0 (MIT, see
third_party/AutoClose-MIT.txt).  The actual shell, weld, TetGen labelling, contact,
and output contracts are PPF's, not the reference package's proxy contract.

No remeshed skin, no normal guess on a free sheet, and no proxy fallback.
All geometry is in a temporary copy. The submitted faces and IDs are untouched.
"""
import numpy as np

# Solver Y-up directions of world axes in Blender Z-up authoring space.
_AXES = {sign + key: np.asarray(axis, float) * factor
         for key, axis in (("X", (1, 0, 0)), ("Y", (0, 0, -1)), ("Z", (0, 1, 0)))
         for sign, factor in (("+", 1), ("-", -1))}
_BLENDER_TO_SOLVER = np.column_stack([_AXES["+" + k] for k in "XYZ"])
_TOL = 2e-8  # barycentric, not a fixed length in scene units


def validate_wire(specs, slots):
    if not isinstance(specs, dict) or set(specs) != set(map(str, slots)) or not len(slots):
        raise ValueError("Solid 封底参数与材质槽不匹配，请重新传输")
    for row in specs.values():
        if (not isinstance(row, dict) or set(row) != {"mode", "depth"}
                or not isinstance(row["mode"], str)
                or row["mode"] not in ("AUTO", "IN", "CAP", "THICKNESS", "FLAT_BOTTOM", *_AXES)
                or type(row["depth"]) not in (float, int)
                or not np.isfinite(row["depth"]) or row["depth"] <= 0):
            raise ValueError("Solid 加厚须指定有效的方向和正厚度，请重新传输")


def _boxes(a, b, c, d):
    """Stream all potentially intersecting box pairs. Bound working memory.

    Each pair belongs to one leaf pair only. Do not use a sample or reject
    an ordinary large mother merely because the Cartesian product is large.
    """
    x, y = (a + b) / 2, (c + d) / 2
    stack = [(np.arange(len(a)), np.arange(len(c)))]
    used = pairs = 0
    while stack:
        i, j = stack.pop()
        if not len(i) or not len(j):
            continue
        mask = ((a[i] <= d[j].max(axis=0)) & (b[i] >= c[j].min(axis=0))).all(axis=1)
        i = i[mask]
        if not len(i):
            continue
        mask = ((c[j] <= b[i].max(axis=0)) & (d[j] >= a[i].min(axis=0))).all(axis=1)
        j = j[mask]
        if not len(j):
            continue
        if len(i) * len(j) > 32768:
            left = len(i) >= len(j)
            ids = i if left else j
            mid = x[i] if left else y[j]
            k = len(ids) // 2
            ordered = ids[np.argpartition(mid[:, np.argmax(np.ptp(mid, axis=0))], k)]
            for group in (ordered[:k], ordered[k:]):
                stack.append((group, j) if left else (i, group))
            continue
        used += len(i) * len(j)
        row, col = np.nonzero(((a[i, None] <= d[j]) & (b[i, None] >= c[j])).all(axis=2))
        pairs += len(row)
        if used > 180_000_000 or pairs > 8_000_000:
            raise ValueError("母体附近重叠候选过多，未能完整验证，拒绝生成体积")
        if len(row):
            yield i[row], j[col]


def _winding(points, tri):
    """Slow path for rays grazing an edge or a face parallel to the ray."""
    if len(points) * len(tri) > 24_000_000:
        raise ValueError("母体边界数值判定不明确，请调整局部网格")
    solid = np.empty(len(points), bool)
    for i, p in enumerate(points):
        a, b, c = np.moveaxis(tri - p, 1, 0)
        la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
        den = (la * lb * lc + np.sum(a * b, 1) * lc
               + np.sum(a * c, 1) * lb + np.sum(b * c, 1) * la)
        total = np.arctan2(np.sum(a * np.cross(b, c), 1), den).sum() / (2 * np.pi)
        if not np.isfinite(total) or abs(total - np.rint(total)) > 1.e-6:
            raise ValueError("母体内外判定不稳定，拒绝在边界外生成体积")
        solid[i] = int(abs(round(total))) % 2
    return solid


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _inside(points, tri):
    """Parity for every centroid, with a solid-angle fallback at grazing rays."""
    shear = np.array([.363051286943, -.738315283216])
    uv = tri[:, :, :2] - tri[:, :, 2:] * shear
    xy = points[:, :2] - points[:, 2:] * shear
    a, b, c = np.moveaxis(uv, 1, 0)
    e, f = b - a, c - a
    den = _cross2(e, f)
    count = np.zeros(len(points), np.int64)
    unsure = np.zeros(len(points), bool)
    for i, j in _boxes(xy, xy, uv.min(1) - 1e-12, uv.max(1) + 1e-12):
        rel = xy[i] - a[j]
        divisor = den[j]
        good = np.abs(divisor) > 1e-12
        unsure[i[~good]] = True
        inv = 1. / np.where(good, divisor, 1.)
        u = _cross2(rel, f[j]) * inv
        v = _cross2(e[j], rel) * inv
        w = 1. - u - v
        height = tri[j, 0, 2]*w + tri[j, 1, 2]*u + tri[j, 2, 2]*v - points[i, 2]
        edge = np.minimum(np.minimum(u, v), w)
        unsure[i[(edge >= -1e-8) & ((edge < 1e-8) | (np.abs(height) < 1e-10))]] = True
        np.add.at(count, i[(edge > 0) & (height > 0)], 1)
    result = count % 2 == 1
    result[unsure] = _winding(points[unsure], tri)
    return result


def _clips(poly):
    """Clip a mother triangle to the open interior of the reference tetrahedron."""
    for k in np.argsort(np.min(poly, axis=0)):
        clipped = []
        p = poly[-1]
        for q in poly:
            if (p[k] > _TOL) != (q[k] > _TOL):
                clipped.append(p + ((_TOL - p[k]) / (q[k] - p[k])) * (q - p))
            if q[k] > _TOL:
                clipped.append(q)
            p = q
        if not clipped:
            return False
        poly = clipped
    return True


class _Domain:
    """Validated closed parent, using the original triangle IDs and orientation."""
    def __init__(self, x, parent, patch, boundary):
        self.parent = parent
        self.boundary = boundary
        self.marker = np.sort(patch[0])
        self.origin = x[parent].min(axis=(0, 1))
        self.scale = np.ptp(x[parent], axis=(0, 1)).max()
        self.tri = (x[parent] - self.origin) / self.scale

    def owns(self, part):
        return np.any(np.all(np.sort(part, axis=1) == self.marker, axis=1))

    def check(self, x, tets):
        tri = self.tri
        tet = (x[tets] - self.origin) / self.scale
        inside = _inside(tet.mean(1), tri)
        if not inside.all():
            raise ValueError(f"Solid 超出母体（{int((~inside).sum())} 个体单元中心在外），请减小厚度或检查方向")
        transform = (tet[:, 1:] - tet[:, :1]).transpose(0, 2, 1)
        if np.any(np.linalg.cond(transform) > 1e9):
            raise ValueError("体单元过扁，无法可靠验证母体，请调整厚度或分区")
        inv = np.linalg.inv(transform)
        checked = 0
        for i, j in _boxes(tet.min(1) - 1e-12, tet.max(1) + 1e-12, tri.min(1), tri.max(1)):
            checked += len(i)
            local = (tri[j] - tet[i, :1]) @ inv[i].transpose(0, 2, 1)
            coords = np.concatenate((local, 1. - local.sum(2, keepdims=True)), axis=2)
            if not np.isfinite(coords).all():
                raise ValueError("母体坐标溢出，拒绝生成未经验证的体积")
            possible = np.flatnonzero((coords.max(1) > _TOL).all(1))
            for k in possible:
                if _clips(coords[k]):
                    raise ValueError(f"Solid 穿过母体（单元 {i[k]}，原面顶点 {self.parent[j[k]].tolist()}），请减小厚度或检查分区")
        print(f"[PPF Solid] verified {len(tet)} cell centres, {checked} surface pairs", flush=True)


def _linked(f, start):
    from ._mixed_cells_ import _edges
    links = _edges(f)
    seen, todo, open_surface = {start}, [start], False
    flip = {start: False}
    while todo:
        i = todo.pop()
        a, b, c = map(int, f[i])
        for e, g in ((a, b), (b, c), (c, a)):
            neigh = links[min(e,g), max(e,g)]
            if len(neigh) > 2:
                raise ValueError("开口区域与相邻面组成非流形母体，不能推断内外")
            if len(neigh) < 2:
                open_surface = True
            for j, same in neigh:
                if j == i:
                    continue
                rev = flip[i] ^ (same == (e < g))
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
                    flip[j] = rev
                elif flip[j] != rev:
                    raise ValueError("开口面不可定向")
    ids = np.array(sorted(seen))
    surface = f[ids].copy()
    reverse = np.array([flip[i] for i in ids], bool)
    surface[reverse] = surface[reverse, ::-1]
    return ids, surface, open_surface


def _extrude(x, patch, ring, world, mode, depth, has_parent):
    from ._mixed_cells_ import _simple_outline
    # Area-weighted inward direction is accepted only for an injective height
    # graph. A folded or overhanging patch is not a valid translation sweep.
    a, b, c = np.moveaxis((x[patch] - x[ring[0]]) @ world.T, 1, 0)
    normals = np.cross(b-a, c-a)
    axis = _AXES.get(mode)
    if axis is None:
        normal = np.sum(normals, axis=0)
        length = np.linalg.norm(normal)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("没有可验证的向内加厚方向")
        axis = -normal / length
    signs = (normals @ axis) / np.linalg.norm(normals, axis=1)
    if not ((signs < -1e-6).all() or (signs > 1e-6).all()):
        raise ValueError("所选方向存在折叠、侧立或反向面，请改换方向或缩小分区")
    if has_parent and (signs > 0).any():
        raise ValueError("所选方向朝向母体外部，拒绝向外加厚")
    u = np.cross(np.eye(3)[np.argmin(np.abs(axis))], axis)
    u /= np.linalg.norm(u)
    uv = ((x[ring] - x[ring[0]]) @ world.T) @ np.column_stack([u, np.cross(axis, u)])
    scale = np.linalg.norm(np.ptp(uv, axis=0))
    if not np.isfinite(scale) or scale <= 0 or not 1e-7 < depth / scale < 1e4:
        raise ValueError("加厚距离相对开口过小或过大，请调整厚度")
    _simple_outline(uv / scale)
    source = np.unique(patch)
    shifted = x[source] + np.linalg.solve(world, axis * depth)
    nodes = np.vstack((x, shifted))
    ids = np.full(len(x), -1, np.int64)
    ids[source] = np.arange(len(x), len(nodes))
    rim = np.sort(np.column_stack((ring, np.roll(ring, -1))), axis=1)
    a, b = rim.T
    # Original points are shared across all material regions. Only the
    # translated, non-rendered back and its side walls are added to the worker.
    generated = np.vstack((ids[patch], np.column_stack((a,b,ids[b])),
                           np.column_stack((a,ids[b],ids[a]))))
    return nodes, generated


def _open_winding_hint(x, raw, oriented, world):
    """Preserve the authored majority; the BFS seed face has no authority."""
    def normals(f):
        a, b, c = np.moveaxis((x[f] - x[f[0, 0]]) @ world.T, 1, 0)
        return np.cross(b-a, c-a)
    authored, coherent = normals(raw), normals(oriented)
    area = np.linalg.norm(authored, axis=1)
    if not np.all(np.isfinite(area)) or np.any(area <= 0.):
        raise ValueError("开放母体存在退化面，不能自动判方向")
    agree = np.dot(area, np.einsum('ij,ij->i', authored, coherent) > 0.) / area.sum()
    if max(agree, 1.-agree) < .95:
        raise ValueError("开放母体面绕序方向不一致，不能自动推断加厚侧；请检查面法线")
    return oriented if agree >= .5 else oriented[:, ::-1]


def _normal_lid(x, patch, ring, world, depth):
    """AutoClose 3.0 (MIT) local-normal prism geometry; PPF still tetrahedralizes."""
    source, ids = np.unique(patch, return_inverse=True)
    ids = ids.reshape(patch.shape)
    w = (x[source] - x[source[0]]) @ world.T
    w_ = w[ids]
    n = np.cross(w_[:, 1]-w_[:, 0], w_[:, 2]-w_[:, 0])
    mag = np.linalg.norm(n, axis=1)
    accum = np.zeros_like(w)
    budget = np.zeros(len(w))
    for j in ids.T:
        np.add.at(accum, j, n)
        np.add.at(budget, j, mag)
    length = np.linalg.norm(accum, axis=1)
    if (not np.isfinite(length).all() or np.any(mag <= 0.)
            or np.any(length <= 1e-6*budget)):
        raise ValueError("开口边界附近顶点法线互相抵消，无法单侧加厚")
    direction = accum / length[:, None]
    scale = np.linalg.norm(np.ptp(w, axis=0))
    if not np.isfinite(scale) or not 1e-7 < depth/scale < 1e4:
        raise ValueError("加厚距离相对开口过小或过大，请调整厚度")
    rim = np.sort(np.column_stack((ring, np.roll(ring, -1))), axis=1)
    # Validate each swept prism against the consistently wound flat reference.
    # This check is not a substitute for auditing the full boundary below.
    z = w[np.sort(ids, axis=1)]
    ref = z - depth*(n/mag[:, None])[:, None, :]
    moved = (w-depth*direction)[np.sort(ids, axis=1)]
    def determinant(bottom):
        dets = []
        for a, b, c, d in ((bottom[:,0],bottom[:,1],bottom[:,2],z[:,2]),
                           (bottom[:,0],bottom[:,1],z[:,1],z[:,2]),
                           (bottom[:,0],z[:,0],z[:,1],z[:,2])):
            dets.append(np.einsum('ij,ij->i', b-a, np.cross(c-a,d-a)))
        return np.stack(dets)
    reference = determinant(ref)
    actual = determinant(moved)
    if not np.isfinite(actual).all() or np.any(actual*np.sign(reference) <= 1e-7*np.abs(reference)):
        raise ValueError("局部法线加厚会导致单元翻折；请减小厚度或修复异常法线")
    shifted = x[source] - np.linalg.solve(world, (depth*direction).T).T
    nodes = np.vstack((x, shifted))
    mapping = np.full(len(x), -1, np.int64)
    mapping[source] = np.arange(len(x), len(nodes))
    a, b = rim.T
    # Same diagonal as the validated prism on every shared edge.
    generated = np.vstack((mapping[patch], np.column_stack((a,b,mapping[a])),
                           np.column_stack((b,mapping[b],mapping[a]))))
    return nodes, generated


def _nonplanar_lid(x, ring, world):
    """AutoClose 3.0 curved-cap idea: ear-clip the projected rim, lift
    triangles onto the exact original vertices. No new geometry on the skin."""
    from ._mixed_cells_ import _polygon_cap
    points = (x[ring] - x[ring[0]]) @ world.T
    points -= points.mean(axis=0)
    scale = np.linalg.norm(np.ptp(points, axis=0))
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError("开口无有效尺寸")
    points /= scale
    _, _, basis = np.linalg.svd(points, full_matrices=False)
    triangles = _polygon_cap(points @ basis[:2].T, ring)
    return x, triangles


def _open_auto_lid(x, f, group, surface, patch_indices, ring, boundary, world, depth):
    from ._mixed_cells_ import _closed_components
    from ._intersection_ import check_self_intersection
    surface = _open_winding_hint(x, f[group], surface, world)
    patch = surface[patch_indices]
    other = f[np.setdiff1d(np.arange(len(f)), group)]
    errors = []
    for label, fn in (("平均法线", lambda: _extrude(x, patch, ring, world, "AUTO", depth, False)),
                      ("局部法线", lambda: _normal_lid(x, patch, ring, world, depth)),
                      ("非共面保边补底", lambda: _nonplanar_lid(x, ring, world))):
        try:
            nodes, lid = fn()
            # Source/source hits elsewhere in an open connected mother are
            # not introduced by the cap. The standard scene validation and
            # the selected closed Solid still validate their own surfaces.
            pairs = check_self_intersection(nodes, np.vstack((surface, lid)))
            created = sum(j >= len(surface) for i, j in pairs)
            if created:
                raise ValueError(f"临时封底确有相交（{created} 对涉及新面）")
            _unowned(nodes, other, nodes[np.unique(np.vstack((patch, lid)))])
            parts = list(_closed_components(nodes, np.vstack((patch, lid)), "自动封底"))
            if len(parts) != 1:
                raise ValueError("未得到唯一闭壳")
            oriented, order, _ = parts[0]
            base = order < len(patch)
            if not np.array_equal(oriented[base], patch[order[base]]):
                raise ValueError("封底会翻转原有受力面")
            note = "直接补边，不使用加厚距离" if label == "非共面保边补底" else f"厚度 {depth:.6g}"
            print(f"[PPF Solid] 开放岛自动选向：{label}；{note}；按母体面绕序推定侧向，非经体积证明的内侧", flush=True)
            return nodes, lid
        except ValueError as exc:
            errors.append(f"{label}：{exc}")
    raise ValueError("开放岛自动加厚和直接补底均未通过检查；" + "；".join(errors))


def _unowned(x, other, sample):
    """Refuse nested disconnected shells, even if no face touches the patch.

    Disconnected, separately painted surfaces have no cavity ownership contract.
    Skip exact disjoint boxes; never union, subtract or weld by proximity.
    """
    from ._mixed_cells_ import _edges
    if not len(other):
        return
    lo, hi = sample.min(0), sample.max(0)
    if np.any(x[other].min(axis=(0, 1)) > hi) or np.any(x[other].max(axis=(0, 1)) < lo):
        return
    neighbours = [[] for _ in other]
    for rows in _edges(other).values():
        first = rows[0][0]
        for i, _ in rows[1:]:
            neighbours[i].append(first)
            neighbours[first].append(i)
    visited = set()
    for i in range(len(other)):
        if i in visited:
            continue
        stack, group = [i], []
        while stack:
            k = stack.pop()
            if k not in visited:
                visited.add(k)
                group.append(k)
                stack.extend(neighbours[k])
        xyz = x[other[group]]
        if np.all((xyz.min(axis=(0, 1)) <= hi) & (lo <= xyz.max(axis=(0, 1)))):
            raise ValueError("其他独立面与待封区域边界范围重叠，不能安全推断内外")


def close_disk(x, f, island, ring, boundary, settings, basis):
    from ._mixed_cells_ import _closed_components, _planar_lid
    from ._intersection_ import check_self_intersection
    mode = settings["mode"] if settings else "AUTO"
    world = _BLENDER_TO_SOLVER if basis is None else np.asarray(basis, dtype=float)
    if (world.shape != (3, 3) or not np.isfinite(world).all()
            or np.linalg.det(world) <= 0 or np.linalg.cond(world) > 1e6):
        raise ValueError("世界空间变换不可逆，无法计算封底方向")
    group, surface, opened = _linked(f, int(island[0]))
    selected = np.searchsorted(group, island)
    if not np.array_equal(group[selected], island):
        raise ValueError("开口面不在同一连续母体上")
    if len(ring) > 8192:
        raise ValueError("开口边界超过单环验证预算，拒绝省略检查")
    domain = None
    if not opened:
        # Use the full connected shell, not the painted patch. Tri order is
        # restored after orientation so per-triangle material and polygon IDs
        # remain attached to the input mesh.
        components = list(_closed_components(x, surface, "母体"))
        if len(components) != 1:
            raise ValueError("无法唯一确定闭合母体")
        oriented, order, _ = components[0]
        surface[order] = oriented
        if check_self_intersection(x, surface):
            raise ValueError("母体存在自交，不能安全判定内外")
        domain = _Domain(x, surface, surface[selected], boundary)
    elif mode == "IN":
        raise ValueError("仅闭合母体可判断内侧；开放地形须选择世界轴正负方向")
    patch = surface[selected]
    generated = None
    if mode == "AUTO":
        try:
            lid = _planar_lid(x, patch, boundary)
        except ValueError as exc:
            if domain is None:
                if not settings:
                    raise ValueError("未收到加厚距离，请用批次匹配的插件重新传输") from exc
                x, generated = _open_auto_lid(
                    x, f, group, surface, selected, ring, boundary, world, settings["depth"])
                return x, generated, None
        else:
            if domain is None:
                generated = lid
            else:
                candidate, order, _ = next(_closed_components(x, np.vstack((patch, lid)), "平盖"))
                # An air-side cap would require reversing the source skin.
                if np.array_equal(candidate[np.flatnonzero(order == 0)[0]], patch[0]):
                    generated = lid
    if generated is None:
        if not settings:
            raise ValueError("旧平盖不在母体内，请用新版插件设置向内加厚距离并重新传输")
        x, generated = _extrude(x, patch, ring, world, mode, settings["depth"], domain is not None)
    # Do not infer a void or union for nested disconnected shells. Until there
    # is an explicit ownership contract, fail when their bounds overlap.
    other = f[np.setdiff1d(np.arange(len(f)), group)]
    _unowned(x, other, x[np.unique(np.vstack((patch, generated)))])
    # A closed mother's unselected wall may exactly touch the new inner
    # side. A broad surface-overlap query cannot tell touch from penetration.
    # In that case _validate_volumes audits the closed solid itself, then
    # _Domain.check clips every mother triangle against every candidate cell.
    # On a free sheet there is no such inside test; keep the crossing guard.
    if domain is None and check_self_intersection(x, np.vstack((surface, generated))):
        raise ValueError("临时底面或侧壁与原网格相交，请减小厚度或检查分区")
    return x, generated, domain

