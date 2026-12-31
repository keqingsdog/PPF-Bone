"""One solver vertex per welded node, with Bone's native PDRD inertia.

The closed PDRD mesh supplies inertia and a local rest frame.  A common
Solid boundary belongs to that closed mesh but NOT to the contact skin.
There is no duplicated slave vertex, spring, or after-the-fact snap.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .mixed_topology import _elements


@dataclass(frozen=True)
class WeldPlan:
    body: object
    shared: np.ndarray
    surface: np.ndarray
    rigid_skin: np.ndarray
    interfaces: int
    attachments: dict


def _body(x, faces, density):
    if not np.isfinite(density) or density <= 0:
        raise ValueError("刚体密度必须为正数")
    ids = np.unique(faces)
    pos = x[ids]
    center = pos.mean(axis=0)
    y = pos - center
    aa, bb, cc = (x[faces[:, i]] - center for i in range(3))
    area2 = np.linalg.norm(np.cross(bb-aa, cc-aa), axis=1)
    edge2 = np.maximum(np.sum((bb-aa)**2, axis=1), np.sum((cc-aa)**2, axis=1))
    if not np.isfinite(area2).all() or np.any(area2 <= 1e-12 * edge2):
        raise ValueError("刚体含退化三角形")
    # A directed edge must have exactly one oppositely oriented mate. A
    # single cycle in each vertex link also excludes two shells pinched
    # together at a vertex (ordinary vertex connectivity misses this).
    links = {int(i): {} for i in ids}
    for face in faces:
        a, b, c = map(int, face)
        for u, v, w in ((a,b,c), (b,c,a), (c,a,b)):
            if v in links[u]:
                raise ValueError("刚体需要闭合、朝向一致的曲面")
            links[u][v] = w
    for link in links.values():
        start = next(iter(link))
        node, fan = start, set()
        while node in link and node not in fan:
            fan.add(node)
            node = link[node]
        if node != start or len(fan) != len(link):
            raise ValueError("刚体需要闭合且无捏合点的单一流形表面")
    seen, todo = set(), [int(ids[0])]
    while todo:
        u = todo.pop()
        if u not in seen:
            seen.add(u)
            todo.extend(set(links[u]) - seen)
    if len(seen) != len(ids):
        raise ValueError("目前一次只支持一个连通动态刚体")
    gram = y.T @ y
    condition = np.linalg.cond(gram)
    if not np.isfinite(condition) or condition > 1e10:
        raise ValueError("刚体形状退化")
    vt = np.einsum('ij,ij->i', aa, np.cross(bb, cc)) / 6
    sv = vt.sum()
    def sq(a):
        return np.einsum('ij,ij->i', a, a)
    moment = (vt/20 * (sq(aa+bb+cc)+sq(aa)+sq(bb)+sq(cc))).sum() * np.sign(sv)
    if abs(sv) < 1e-10 or not 1e-6 < moment/(abs(sv)*np.trace(gram)/len(ids)) < 100:
        raise ValueError("刚体体积或惯性不合理")
    row = np.r_[0, len(ids), abs(sv), center, np.linalg.inv(gram).ravel(),
                density*moment/np.trace(gram), np.zeros(7)]
    if not np.isfinite(row.astype('<f4')).all() or np.float32(row[15]) <= 0:
        raise ValueError("刚体质量或惯量超出原生数值范围")
    return (ids, y, row), np.sign(sv)


def weld_plan(vertices, topology, rigid_faces, rod_edges, density, blocked=(), *, volume_only_rigid=()):
    """Validate at author time, again at export; never weld by tolerance."""
    x = np.asarray(vertices, dtype=np.float64)
    rigid = _elements(rigid_faces, 3, len(x), "dynamic rigid")
    rod = _elements(rod_edges, 2, len(x), "Rod")
    lid = _elements(np.asarray(volume_only_rigid).reshape(-1, 3), 3, len(x), "volume-only rigid lid")
    # The authoritative closed rigid mesh already carries the lid for volume
    # and inertia; it must never enter the physical contact skin.
    oriented = {tuple(f) for tri in rigid for f in (tri, np.roll(tri,1), np.roll(tri,2))}
    lid_keys = {tuple(sorted(f)) for f in lid}
    if len(lid_keys) != len(lid) or any(tuple(f) not in oriented for f in lid):
        raise ValueError("刚体体积封盖必须是闭合刚体中方向一致的唯一三角面")
    if len(rod) and np.any(np.linalg.norm(x[rod[:,1]] - x[rod[:,0]], axis=1) <= 1e-12):
        raise ValueError("Rod 含零长度边")
    sr = topology.shell_surface_rows
    order = np.r_[sr, np.setdiff1d(np.arange(len(topology.surface)), sr)]
    surface = topology.surface[order]
    if not len(rigid):
        return WeldPlan(None, np.empty(0,dtype=np.int64), surface, rigid, 0, {})
    body, sign = _body(x, rigid, density)
    ids = body[0]
    anchors = np.intersect1d(ids, topology.static_vertices)
    conflicts = np.intersect1d(ids, np.asarray(blocked, dtype=np.int64))
    if len(conflicts):
        raise ValueError(f"动态刚体与 PPF Fixed 冲突（{len(conflicts)} 个共点）；需要锚点请改用 PPF Static")
    if len(rod) and np.any(np.isin(rod, ids).all(axis=1)):
        raise ValueError("同一条 Rod 边的两端不能都锁在同一刚体上")
    if len(topology.shell_faces) and np.any(np.isin(topology.shell_faces, ids).all(axis=1)):
        raise ValueError("Shell 三角形不能三个点全属于同一刚体；共边焊接请保留可变形点")
    if len(topology.elastic_tets) and np.any(np.isin(topology.elastic_tets, ids).all(axis=1)):
        raise ValueError("Solid 体单元不能所有点都属于同一刚体")
    attachments = {key: np.intersect1d(ids, elements) for key, elements in (
        ("Shell", topology.shell_faces), ("Solid", topology.elastic_tets), ("Rod", rod))}
    shared = np.unique(np.concatenate(list(attachments.values())))
    # A face interface is authored exactly once. It appears both in the
    # Solid boundary and in the closed PDRD surface, with opposite outward
    # orientations. Remove BOTH contact copies, but not the tetrahedron,
    # the PDRD volume contribution or any solver node.
    keep = np.ones(len(surface), dtype=bool)
    skin = np.array([tuple(sorted(f)) not in lid_keys for f in rigid], dtype=bool)
    interfaces = 0
    if len(np.union1d(attachments["Solid"], anchors)) >= 3:
        exterior = {tuple(sorted(f)): i for i, f in enumerate(surface)}
        for i, f in enumerate(rigid):
            if not skin[i]:
                continue
            j = exterior.get(tuple(sorted(f)))
            if j is None:
                continue
            if j < len(sr):
                raise ValueError("刚体与 Solid 的内部接口不能再标成 Shell")
            a, b, c = surface[j]
            same = tuple(f) in ((a,b,c), (b,c,a), (c,a,b))
            if same == (sign > 0):
                raise ValueError("Solid / Static 与动态刚体位于接口同侧，体积发生重叠")
            keep[j] = skin[i] = False
            interfaces += 1
    return WeldPlan(body, shared, surface[keep], rigid[skin], interfaces, attachments)


MANIFEST = "mixed-rigid-weld.json"


def write_rigid(b, plan, rev):
    if plan.body is None:
        return
    ids, y, row = plan.body
    vi = np.zeros(len(rev), '<u4')
    vi[rev[ids]] = 1
    for name, val, dt in [('body', row, '<f4'), ('vert_index', vi, '<u4'),
                          ('vert_list', rev[ids], '<u4'), ('rest_centered', y, '<f4')]:
        np.asarray(val, dtype=dt).tofile(b / f'pdrd_{name}.bin')
    if len(plan.shared):
        manifest = {"version": 1, "shared_solver_ids": rev[plan.shared].tolist(),
                    "interfaces": plan.interfaces, "rigid_skin_faces": len(plan.rigid_skin),
                    "attachments": {k: rev[v].tolist() for k, v in plan.attachments.items()}}
        (b.parent / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def needs_weld_solver(root):
    """Preflight the *exported* session, not the current selection.

    A legacy backend must not silently apply first-node culling, even if
    the manifest was lost while copying the directory.
    """
    import tomllib
    root = Path(root)
    b = root / "bin"
    manifest = root / MANIFEST
    owner_file = b / "pdrd_vert_index.bin"
    if not owner_file.is_file():
        if manifest.exists():
            raise ValueError("焊接缓存缺少刚体节点表，请重新导出")
        return False
    counts = tomllib.loads((root / "info.toml").read_text(encoding="utf-8"))["count"]
    n = counts["vert"]
    owners = np.fromfile(owner_file, "<u4")
    if len(owners) != n:
        raise ValueError("刚体节点表长度无效，请重新导出")
    bound = []
    for name, width, count in (("tri",3,counts["shell_count"]),
                               ("rod",2,counts["rod"]), ("tet",4,counts["tet"])):
        if not count:
            continue
        a = np.fromfile(b / (name+".bin"), "<u8", count=width*count)
        if len(a) != width*count or a.max() >= n:
            raise ValueError("焊接场景索引无效，请重新导出")
        bound.append(a[owners[a] != 0])
    ids = np.unique(np.concatenate(bound)) if bound else np.empty(0, dtype=np.uint64)
    if manifest.exists() or len(ids):
        if not manifest.is_file():
            raise ValueError("缺少刚体焊接清单，请重新导出")
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(info, dict) or info.get("version") != 1 or not len(ids) or \
                not np.array_equal(np.sort(info.get("shared_solver_ids", [])), ids):
            raise ValueError("刚体焊接清单与当前场景不一致，请重新导出")
        return True
    return False
