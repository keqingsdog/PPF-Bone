"""Bind per-element regions to a *single* normal Scene object and UUID.

The normal builder owns global indices, pin/velocity clocks, collision,
session state, playback and all non-mixed objects. Only the additional
element blocks and the rigid subset of a mixed UUID are scattered here.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import json

import numpy as np

from ._mixed_cells_ import MixedBoundaryError, MixedVolumeIntersection, build_worker_topology
from ._mixed_shared import drivers, static_anchors
from ._mixed_shared.mixed_topology import partition_mixed_regions
from ._mixed_shared.rigid_export import weld_plan


def _indices(values, n):
    a = np.asarray(values)
    if (a.ndim != 1 or (a.size and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n))
            or len(a) != len(np.unique(a))):
        raise ValueError("随心配点索引错误，请重新传输")
    return a.astype(np.int64)


def _movement(data, source_ids, topology, fps):
    if data is None:
        return []
    track = {key: np.asarray(value) for key, value in data.items()}
    # As in the standard sampler, the time base belongs solely to Param.
    if fps is None or not np.isfinite(float(fps)) or float(fps) <= 0:
        raise ValueError("随心配 Static 时间轴无效")
    track["clock"] = [0, len(track["owner"]) - 1, float(fps), drivers.STEPS]
    for key in ("owner", *drivers.SLOTS):
        if key not in track:
            continue
        m = track[key]
        if m.ndim != 3 or m.shape[1:] != (4, 4) or len(m) < 2 or m.shape != track["owner"].shape:
            raise ValueError("随心配 Static 关键帧矩阵无效")
        drivers._check_matrix(m)
    for key in tuple(track):
        if key.startswith("group_"):
            track[key] = _indices(track[key], len(source_ids))
    return drivers.sample_rigid_drives(topology, source_ids, track)


def _values(slots, ids, kind, fields):
    """One scalar per physical element. Zero is a legacy sentinel only where documented."""
    out = {key: np.empty(len(ids), dtype=float) for key in fields}
    for uid in np.unique(ids):
        row = slots.get(str(int(uid)), {})
        if not uid or row.get("kind") != kind:
            raise ValueError(f"{kind}: 物理槽 {uid} 与网格不符，请重新传输")
        for key, (field, fallback) in fields.items():
            v = float(row[field])
            if not v and fallback is not None:
                v = fallback
            if not np.isfinite(v) or v < 0 or (v == 0 and key != "bend"):
                raise ValueError(f"{kind}: {field} 无效")
            out[key][ids == uid] = v
    return out


def _singleton(slots, kind):
    choices = [row for row in slots.values() if row["kind"] == kind]
    if len(choices) != 1:
        raise ValueError(f"{kind}: 须有唯一可用的物理槽")
    return choices[0]


# The 0.3.2 worker accepts only a flat uid -> legacy material table. Use an
# explicit envelope for V2 so an old runtime cannot silently solve a balloon
# as uninflated ARAP. Unmodified files keep the exact original wire.
_CONTACT = {"contact-gap", "contact-offset", "friction"}
_MEMBRANE = {"model", "poiss-rat", "plasticity", "plasticity-threshold"}
_BENDING = {"strain-limit", "bend-rest-from-geometry", "bend-plasticity",
            "bend-plasticity-threshold", "bending-damping"}
_ALLOWED = {
    "SHELL": _CONTACT | _MEMBRANE | _BENDING | {"deformation-damping", "pressure",
                                         "shrink-x", "shrink-y", "bend-warp", "bend-weft"},
    "SOLID": _CONTACT | _MEMBRANE | {"deformation-damping", "shrink"},
    "ROD": _CONTACT | _BENDING | {"deformation-damping", "length-factor", "bend"},
    "RIGID": _CONTACT, "FIXED_FACE": _CONTACT,
}


def _slot_records(records):
    if "material_slots_v2" not in records:
        if any(not isinstance(v, dict) or "material_v2" in v for v in records.values()):
            raise ValueError("随心配物理材质版本不一致，请重新传输")
        return records, {}
    rows = records.get("material_slots_v2")
    if len(records) != 1 or not isinstance(rows, dict):
        raise ValueError("随心配物理槽版本错误，请更新配套运行库")
    extras = {}
    for uid, record in rows.items():
        if not isinstance(record, dict) or not int(uid) or str(int(uid)) != uid:
            raise ValueError("随心配物理槽编号非法")
        if "material_v2" not in record:
            continue
        kind = record.get("kind")
        terms = record["material_v2"]
        if not isinstance(terms, dict) or not terms or not set(terms) <= _ALLOWED.get(kind, set()):
            raise ValueError(f"随心配 {kind} 物理槽 {uid} 有不支持的参数")
        values = {}
        for key, value in terms.items():
            if key == "model":
                if value not in ("arap", "snhk" if kind == "SOLID" else "baraff-witkin"):
                    raise ValueError(f"{kind}: 不支持材料模型 {value}")
                values[key] = value
                continue
            positive = key in {"contact-gap", "shrink", "shrink-x", "shrink-y", "length-factor"}
            if (type(value) not in (int, float) or not np.isfinite(float(value))
                    or value < 0. or value > np.finfo(np.float32).max
                    or (value and not np.float32(value)) or (positive and not value)
                    or (key == "poiss-rat" and not 0. < np.float32(value) < .5)
                    or (key == "bend-rest-from-geometry" and value not in (0., 1.))):
                raise ValueError(f"{kind} 物理槽 {uid}: {key} 不是有效参数")
            values[key] = float(np.float32(value))
        if (kind == "SHELL" and values.get("strain-limit", 0.) > 0.
                and any(values.get(k, 1.) != 1. for k in ("shrink-x", "shrink-y"))):
            raise ValueError(f"Shell 物理槽 {uid}: 启用限制拉伸时，U、V 倍率必须均为 1")
        extras[int(uid)] = values
    return rows, extras


def _pressure_check(x, faces, pressure):
    """The native origin-dependent potential is valid only on each *whole*
    consistently outward oriented, closed, constant-pressure component.
    Disconnected zero-pressure cloth may remain open.
    """
    from ._mixed_cells_ import _edges, _closed_components
    active = pressure > 0
    if not active.any():
        return
    for incidences in _edges(faces).values():
        if any(active[i] for i, _ in incidences) and (
                len(incidences) != 2 or not all(active[i] for i, _ in incidences)):
            raise ValueError("Shell 充气只支持闭合外壳整体同压，不能只给局部面充气")
    selected = faces[active]
    values = pressure[active]
    for part, idx, _ in _closed_components(x, selected, "Shell 充气"):
        if not np.array_equal(part, selected[idx]):
            raise ValueError("Shell 充气要求所有面法线一致朝外，请先重新计算外侧法线")
        if np.any(values[idx] != values[idx[0]]):
            raise ValueError("Shell 充气时同一连通外壳的各个物理槽必须同压")


def _shell_data(m, desc, d, extras, uv_slots=()):
    """Reconcile the authored loop order against the actual solved shell rows."""
    ids = d["shell_face_ids"]
    faces = m.plan.surface[:len(ids)]
    source = d["shell_faces"]
    if not np.array_equal(np.sort(faces, axis=1), np.sort(source, axis=1)):
        raise ValueError("Shell 物理槽与求解网格三角面不一致")
    pressure = np.zeros(len(ids))
    directional = np.zeros(len(ids), dtype=bool)
    for uid in np.unique(ids):
        terms = extras.get(int(uid), {})
        pressure[ids == uid] = terms.get("pressure", 0.)
        directional[ids == uid] = bool(
            uid in uv_slots or terms.get("model") == "baraff-witkin" or terms.get("bend-warp", 0.)
            or terms.get("bend-weft", 0.) or terms.get("shrink-x", 1.) != terms.get("shrink-y", 1.))
    enabled = desc.get("shell_open_base_v1", [])
    if enabled:
        from ._shell_pressure_caps_ import build_pressure_caps
        if not all(any(np.array_equal(a, np.roll(b, shift)) for shift in range(3))
                   for a, b in zip(faces, source)):
            raise ValueError("Shell 虚拟封盖不能改变原始面的有向顶点顺序")
        # The cap follows the actual final physical triangle orientation.
        m.pressure_caps = build_pressure_caps(m.x, faces, ids, enabled, pressure)
        remaining = np.ones(len(ids), dtype=bool)
        for component in m.pressure_caps:
            remaining[component["shell_rows"]] = False
        _pressure_check(m.x, source[remaining], pressure[remaining])
        if not np.array_equal(faces, source):
            _pressure_check(m.x, faces[remaining], pressure[remaining])
    else:
        _pressure_check(m.x, source, pressure)
        if not np.array_equal(faces, source):
            _pressure_check(m.x, faces, pressure)
    if not directional.any():
        return
    authored = np.asarray(desc.get("shell_uv_v2", []), dtype=np.float32)
    if authored.shape != (len(ids), 3, 2):
        raise ValueError("方向性 Shell 缺少活动 UV，请展开后重新传输原网格")
    coords = authored[directional]
    a, b, c = coords.astype(np.float64).transpose(1, 0, 2)
    e, f = b - a, c - a
    det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    scale = np.maximum((e*e).sum(axis=1), (f*f).sum(axis=1))
    if (not np.isfinite(coords).all() or np.any(np.abs(det) <= 1.e-10 * scale)
            or np.any(scale > np.finfo(np.float32).max / 4)
            or np.any((e*e).sum(axis=1) < np.finfo(np.float32).tiny)):
        raise ValueError("方向性 Shell 的 UV 已退化或缺失；请展开有效 UV 并重新传输")
    corners = (faces[directional, :, None] == source[directional, None, :]).argmax(axis=2)
    m.artist_uv = (directional, np.take_along_axis(coords, corners[:, :, None], axis=1))


def _skin_ids(m, d, slots):
    """Map contact terms by actual triangle identity, not authored row index.

    One elastic cell contributes each exposed solid triangle. A Static
    surface filling a hole in that volume owns its own contact skin. Hidden
    rigid seams are already excluded by weld_plan.
    """
    from ._mixed_cells_ import _SIDES

    fixed = {tuple(sorted(face)) for face in d["faces"][d["fixed_mask"]]}
    singleton = {row["kind"]: int(uid) for uid, row in slots.items()
                 if row["kind"] in {"FIXED_FACE", "RIGID"}}
    rows = m.plan.surface[m.shell_count:]
    keys = [tuple(sorted(face)) for face in rows]
    lookup = {key: i for i, key in enumerate(keys)}
    ids = np.zeros(len(rows) + len(m.plan.rigid_skin), dtype=np.int64)
    active = ~d["static_cell_mask"]
    for tet, slot_id in zip(d["tets"][active], d["tet_ids"][active]):
        for a, b, c in _SIDES:
            key = tuple(sorted((tet[a], tet[b], tet[c])))
            i = lookup.get(key)
            if i is None:
                continue
            if ids[i]:
                raise ValueError("Solid 接触表面不唯一")
            ids[i] = slot_id
    for key in fixed:
        if key not in lookup:
            raise ValueError("Static 面没有对应的接触表面")
        ids[lookup[key]] = singleton["FIXED_FACE"]
    if len(m.plan.rigid_skin):
        ids[len(rows):] = singleton["RIGID"]
    return ids


def _patches(ids, extras, *, only_contact=False, omit_contact=False):
    """Sparse patches leave group defaults and untouched animated frames intact."""
    for uid in np.unique(ids):
        terms = {k: v for k, v in extras.get(int(uid), {}).items()
                 if (not only_contact or k in _CONTACT) and (not omit_contact or k not in _CONTACT)}
        if terms:
            yield np.flatnonzero(ids == uid), terms


def _apply_slots(m, desc, d, slots, extras, maps=None):
    uv_slots = ()
    if maps is not None:
        from ._mixed_weights_ import compile_maps
        uv_slots = compile_maps(m, d, slots, extras, maps)
    _shell_data(m, desc, d, extras, uv_slots)
    m.patches = {
        "shell": list(_patches(d["shell_face_ids"], extras)),
        "rod": list(_patches(d["rod_ids"], extras)),
        "tet": list(_patches(d["tet_ids"][~d["static_cell_mask"]], extras, omit_contact=True)),
    }
    if any(slots[str(uid)]["kind"] in {"SOLID", "RIGID", "FIXED_FACE"}
           and _CONTACT.intersection(terms) for uid, terms in extras.items()):
        m.patches["skin"] = list(_patches(_skin_ids(m, d, slots), extras, only_contact=True))


def _scatter(m, kind, table, offset, count, animated):
    for indices, terms in (m.patches or {}).get(kind, ()):
        for key, value in terms.items():
            for row in (table[key], *animated.get(key, ())):
                if len(row) < offset + count:
                    raise ValueError(f"随心配 {kind}: {key} 的物理行数不足")
                # Avoid dtype coercion (e.g. strings truncated to 'baraf'
                # by a NumPy array originally containing only 'arap').
                for index in indices:
                    row[offset + int(index)] = value
    for field in (m.weight_fields or {}).get(kind, ()):
        field.write(table, animated, offset, count, m.weight_times)


def _deform_stream(data, d, x, source, plan, drives, fps):
    wire = data.get("static_deform_animation")
    if wire is None:
        return None
    if not isinstance(wire, dict) or fps is None or not np.isfinite(fps) or fps <= 0:
        raise ValueError("随心配 Static 形变时间轴无效")
    ids = _indices(wire["ids"], len(source))
    frames = np.ascontiguousarray(wire["vert_frames"], dtype=np.float64)
    if (not len(ids) or not np.array_equal(ids, d["fixed_ids"])
            or frames.ndim != 3 or not len(frames) or frames.shape[1:] != (len(ids), 3)
            or not np.isfinite(frames).all() or not np.array_equal(x[ids], frames[0])):
        raise ValueError("Static 形变首帧、分区或顶点编号不匹配，请重新捕获并传输")
    if any(np.intersect1d(t.ids, ids).size for t in drives):
        raise ValueError("Static 形变和刚性关键帧不能重复绑定")
    if plan.body:
        # Only one carrier may own a shared rigid vertex. Pointwise linear
        # interpolation can move one anchor or a translating set; rotation of
        # multiple anchors would shorten the chords between their samples.
        shared = np.isin(ids, plan.body[0])
        if shared.any():
            anchors = frames[:, shared]
            offsets = anchors - anchors[:, :1]
            eps = 8 * np.finfo("f4").eps * max(1.e-12, float(np.max(np.abs(anchors))))
            if not np.allclose(offsets, offsets[:1], atol=eps, rtol=0):
                raise ValueError("多个 Static 刚体共点的逐帧线性位移不保持刚性；请只保留一个共点或使用刚性物体关键帧")
            drives.append(static_anchors.StaticTrack(
                ids[shared], np.arange(len(frames), dtype=float) / fps,
                anchors[:, 0], np.broadcast_to(np.eye(3), (len(frames), 3, 3))))
            ids, frames = ids[~shared], frames[:, ~shared]
    return ids, frames, fps


@dataclass
class Mixed:
    x: np.ndarray
    source: np.ndarray
    plan: object
    tets: np.ndarray
    rods: np.ndarray
    shell: dict
    solid: dict
    rod: dict
    pinned: np.ndarray
    soft: np.ndarray
    strength: float
    tracks: list
    carrier: object
    patches: object = None
    artist_uv: object = None
    deformation: object = None
    cap_preview: object = None
    pressure_caps: object = None
    native_shell_start: object = None
    weight_fields: object = None
    weight_times: tuple = ()

    @property
    def shell_count(self):
        return len(self.shell["density"])

    @property
    def skin(self):
        return np.vstack((self.plan.surface[self.shell_count:], self.plan.rigid_skin))

    def uv(self):
        """Material coordinates from the same world rest triangle as the solver."""
        if not self.shell_count:
            return None
        a, b, c = self.x[self.plan.surface[:self.shell_count]].transpose(1, 0, 2)
        u, v = b - a, c - a
        length = np.linalg.norm(u, axis=1)
        uv = np.zeros((len(a), 3, 2))
        uv[:, 1, 0] = length
        uv[:, 2, 0] = np.sum(u * v, axis=1) / length
        uv[:, 2, 1] = np.linalg.norm(np.cross(u, v), axis=1) / length
        if self.artist_uv is not None:
            mask, coords = self.artist_uv
            uv[mask] = coords
        return uv

    def attach(self, obj):
        obj._mixed_mesh = self

        def pin(ids, pull, track=None, basis=None, captured=None):
            if not len(ids):
                return
            holder = obj.pin(ids.tolist())
            if pull:
                holder.pull(pull)
            if captured is not None:
                from ._decoder_ import _apply_static_deformation
                if not np.array_equal(holder.index, ids):
                    raise ValueError("Static 形变顶点的焊接顺序已改变")
                _apply_static_deformation(holder, *captured)
            if track is not None:
                axes = np.eye(3) if basis is None else basis
                n = len(track.times)
                holder.transform_keyframes(
                    local_vert=(self.x[ids] - track.shift[0]) @ axes,
                    times=track.times.tolist(), translations=track.shift.tolist(),
                    quaternions=static_anchors._quaternions(track.delta @ axes).tolist(),
                    scales=np.ones((n, 3)).tolist(),
                    segments=[{"interpolation": "LINEAR"} for _ in range(n - 1)],
                    rest_translation=np.zeros(3))

        selected = np.concatenate([t.ids for t in self.tracks]) if self.tracks else np.empty(0, int)
        if self.deformation is not None:
            ids, frames, fps = self.deformation
            selected = np.concatenate((selected, ids))
        if len(np.unique(selected)) != len(selected) or not np.isin(selected, self.pinned).all():
            raise ValueError("多个 Static 驱动重复占用同一顶点或包含未固定点")
        if self.deformation is not None and ids.size:
            mask = np.isin(ids, self.soft)
            for chosen, strength in ((~mask, 0.), (mask, self.strength)):
                if chosen.any():
                    pin(ids[chosen], strength, captured=(frames[:, chosen], fps))
        for t in [None, *self.tracks]:
            ids = t.ids if t is not None else np.setdiff1d(self.pinned, selected)
            use_soft = np.isin(ids, self.soft)
            pin(ids[~use_soft], 0, t)
            pin(ids[use_soft], self.strength, t)
        if self.carrier:
            pin(self.carrier.followers, 0, self.carrier.track, self.carrier.basis)


def _without_volume_bases(topology, faces):
    """Remove only generated volume closure rows before weld/CCD assembly.

    The tet connectivity, every original surface and all source IDs survive.
    An actual Shell occupying a closure triangle still owns its own collision.
    """
    if not len(faces):
        return topology
    hidden = {tuple(sorted(row)) for row in faces.tolist()}
    remove = np.asarray([tuple(sorted(row)) in hidden for row in topology.surface.tolist()], dtype=bool)
    if np.count_nonzero(remove) != len(faces):
        raise ValueError("临时封底与其他体区重叠，无法单独移除底面碰撞")
    rows = topology.shell_surface_rows
    remove[rows] = False
    remap = np.cumsum(~remove) - 1
    return replace(topology, surface=topology.surface[~remove], shell_surface_rows=remap[rows])


def _cap_preview_rows(uid, name, vertices, topology, specs, pressure_caps=()):
    """Publish accepted solver geometry only; never construct another lid here."""
    out = []
    def emit(kind, rows, slots=(), rigid=False, **meta):
        payload = dict(type="solid_cap_preview_v1", object_uuid=str(uid), object_name=name,
                       cap_kind=kind, solid_slots=list(slots), rigid=bool(rigid),
                       count=len(rows), **meta)
        if 0 < len(rows) <= 12000:
            keep, index = np.unique(rows, return_inverse=True)
            payload["vertices"] = np.round(vertices[keep], 9).tolist()
            payload["faces"] = index.reshape(-1, 3).tolist()
        elif len(rows):
            payload["unavailable"] = "preview_size_limit"
        out.append(payload)
    f, slot_ids = topology["volume_only_faces"], topology["volume_only_slot_ids"]
    for slot in np.unique(slot_ids):
        spec = specs.get(str(slot), {})
        emit("SOLID", f[slot_ids == slot], [int(slot)], slot=int(slot),
             mode=spec.get("mode","AUTO"), depth=spec.get("depth"))
    if len(topology["rigid_lid"]):
        emit("RIGID",topology["rigid_lid"],rigid=True)
    seams = topology["interface_faces"]
    if len(seams):
        # A common face can be adjacent to different Solid slots. Use the
        # accepted tet's material, not the active UI slot or a nearest point.
        lookup = {tuple(sorted(map(int,face))): i for i,face in enumerate(seams)}
        owners = [set() for _ in seams]
        member = np.zeros(len(vertices),bool)
        member[seams.ravel()] = True
        tets, labels = topology["tets"], topology["tet_ids"]
        def rows_near(tris):
            return np.flatnonzero(member[tris].all(axis=1))
        for start in range(0,len(tets),4096):
            cells = tets[start:start+4096]
            near = np.flatnonzero((member[cells].sum(axis=1)>=3) &
                                 ~topology["static_cell_mask"][start:start+len(cells)])
            for ids in ((0,1,2),(0,1,3),(0,2,3),(1,2,3)):
                tris = cells[near][:,ids]
                for j in rows_near(tris):
                    owner = lookup.get(tuple(sorted(map(int,tris[j]))))
                    if owner is not None:
                        owners[owner].add(int(labels[start+near[j]]))
        rigid = set()
        rf=topology["rigid_faces"]
        for start in range(0,len(rf),4096):
            part=rf[start:start+4096]
            for j in rows_near(part):
                i=lookup.get(tuple(sorted(map(int,part[j]))))
                if i is not None: rigid.add(i)
        groups={}
        for i,names in enumerate(owners):
            groups.setdefault((tuple(sorted(names)),i in rigid),[]).append(i)
        for (names,isrigid),indices in groups.items():
            emit("SHARED",seams[indices],names,isrigid)
    for component in pressure_caps or ():
        emit("SHELL", component["triangles"], shell_slots=[int(i) for i in component["slot_ids"]])
    # Presence distinguishes a successfully built closed/no-cap object from
    # a stale server, failed build or a mesh not yet transferred.
    if not out:
        emit("EMPTY",[])
    return out


def prepare(obj, materials, fps, *, rest_scaling=1.):
    data = obj["mixed_mesh_v1"]
    desc = dict(data["description"], vertices=obj["vert"], faces=obj["face"])
    params = materials.get(obj["uuid"])
    key = "shell_open_base_v1"
    def checked_flags(value):
        if not isinstance(value, (list, tuple)) or any(type(i) is not int or i <= 0 for i in value) or len(set(value)) != len(value):
            raise ValueError("Shell 充气虚拟封盖槽编号无效")
        return list(value)
    shell_enabled = checked_flags(desc.get(key, []))
    if shell_enabled != checked_flags(params.get(key, []) if isinstance(params, dict) else []):
        raise ValueError("Shell 充气虚拟封盖设置已改变，请重新传输原网格")
    if isinstance(params, dict) and not np.array_equal(
            params.get("solid_open_base_v1", []), desc.get("solid_open_base_v1", [])):
        raise ValueError("Solid 临时封底设置已改变，请重新传输原网格")
    if isinstance(params, dict) and params.get("solid_domain_v2") != desc.get("solid_domain_v2"):
        raise ValueError("Solid 封底方向或厚度已改变，请重新传输原网格")
    key = "rigid_open_base_v1"
    if isinstance(params, dict) and ((key in params) != (key in desc)
            or (key in params and (type(params[key]) is not int or params[key] != desc[key]))):
        raise ValueError("PDRD 临时封底设置已改变，请重新传输原网格")
    matrix = np.asarray(obj["transform"], dtype=float)
    drivers._check_matrix(matrix[None])
    try:
        d = build_worker_topology(desc, basis=matrix[:3, :3],rest_translation=matrix[:3, 3],rest_scaling=rest_scaling)
    except MixedBoundaryError as exc:
        from ._scene_ import ValidationError

        xyz = np.asarray(desc["vertices"], dtype=np.float64)[exc.edges]
        world = xyz @ matrix[:3, :3].T + matrix[:3, 3]
        raise ValidationError(str(exc), violations=[{
            "type": "mixed_boundary",
            "count": exc.count,
            "segments": world.tolist(),
            "mixed_source_edges": exc.edges.tolist(),
            "object_name": obj["name"],
        }]) from exc
    except MixedVolumeIntersection as exc:
        from ._scene_ import ValidationError

        xyz = exc.points
        world = xyz @ matrix[:3, :3].T + matrix[:3, 3]
        raise ValidationError(str(exc), violations=[{
            "type": "self_intersection",
            "count": exc.count,
            "tris": world.tolist(),
            # Keep the standard self-intersection wire shape. Null means a
            # generated seam triangle, not a face the user can select.
            "mixed_source_faces": exc.source_faces,
            "object_name": obj["name"],
        }]) from exc
    x = d["vertices"] @ matrix[:3, :3].T + matrix[:3, 3]
    source = d["source_ids"]
    if not np.array_equal(source, np.arange(len(obj["vert"]))):
        raise ValueError("随心配解算网格丢失原始顶点编号")
    slots = params
    if not isinstance(slots, dict):
        raise ValueError(f"{obj['name']}: 物理槽未传输，请更新配套插件并重新传输")
    slots = dict(slots)
    slots.pop("solid_open_base_v1", None)
    slots.pop("solid_domain_v2", None)
    slots.pop("rigid_open_base_v1", None)
    slots.pop("shell_open_base_v1", None)
    version = slots.pop("static_deform_version", None)
    captured = "static_deform_animation" in data
    if ((version is not None) != captured or (captured and
            (type(version) != int or version != 1 or data["static_deform_animation"] is None
             or "static" in data or not np.array_equal(matrix, np.eye(4))))):
        raise ValueError("随心配 Static 形变版本或起始变换不一致，请使用配套插件、运行库重新传输")
    weighted_version = slots.pop("participation_pin_v1", None)
    if weighted_version is not None and (type(weighted_version) != int or weighted_version != 1):
        raise ValueError("局部软体权重版本不匹配，请重新传输")
    if "material_maps_v1" in slots and ("material_slots_v2" not in slots or slots["material_maps_v1"] is None):
        raise ValueError("随心配权重需要配套的物理槽表")
    maps = slots.pop("material_maps_v1", None)
    slots, extras = _slot_records(slots)
    for uid in shell_enabled:
        if uid not in d["shell_face_ids"] or slots.get(str(uid), {}).get("kind") != "SHELL":
            raise ValueError("Shell 充气虚拟封盖必须使用已分配的 Shell 物理槽")
    static = _indices(data["static_points_v2" if captured else "static"], len(source))
    fixed = _indices(data["fixed"], len(source))
    if np.intersect1d(static, fixed).size:
        raise ValueError("同一顶点不能同时属于 Static 和 Fixed")
    pinned = np.union1d(np.union1d(static, fixed), d["fixed_ids"])
    topology = partition_mixed_regions(x, d["tets"], d["static_cell_mask"],
                                       d["shell_faces"], d["fixed_faces"], pinned)
    topology = _without_volume_bases(topology, d["volume_only_faces"])
    density = float(_singleton(slots, "RIGID")["rigid_density"]) if len(d["rigid_faces"]) else 0.
    plan = weld_plan(x, topology, d["rigid_faces"], d["rods"], density, blocked=fixed, volume_only_rigid=d["rigid_lid"])
    used = np.unique(np.concatenate([a.ravel() for a in
                     (plan.surface, d["rigid_faces"], d["rods"], d["tets"])]))
    if len(used) != len(x):
        raise ValueError("随心配网格中存在未分配物理单元的孤立点，请指定或移除")
    plate = _singleton(slots, "FIXED_FACE") if len(d["fixed_ids"]) else {}
    strength = float(plate["plate_stiffness"]) if plate.get("soft_plates") else 0.
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Static 碰撞面拉力无效")
    soft = d["fixed_ids"] if strength else np.empty(0, int)
    drives = _movement(data.get("motion"), source, topology, fps)
    if captured and np.intersect1d(d["fixed_ids"], fixed).size:
        raise ValueError("逐帧 Static 不能与世界固定点重叠")
    deformation = _deform_stream(data, d, x, source, plan, drives, fps)
    carrier, pinned, drives = static_anchors.prepare(x, plan, topology.static_vertices, drives, soft)
    # These are native (density-normalized) units, not Blender's Pa sliders.
    # Fallback values mirror the bundled legacy native_template sentinel values.
    shell = _values(slots, d["shell_face_ids"], "SHELL", {
        "density": ("shell_density", None), "young-mod": ("shell_young", None),
        "bend": ("shell_bend", None)})
    solid = _values(slots, d["tet_ids"][~d["static_cell_mask"]], "SOLID", {
        "density": ("solid_density", 500.), "young-mod": ("young", None)})
    rod = _values(slots, d["rod_ids"], "ROD", {
        "density": ("rod_density", 100.), "young-mod": ("rod_young", 10000.)})
    mixed = Mixed(x, source, plan, topology.elastic_tets, d["rods"], shell, solid,
                  rod, pinned, soft, strength, drives, carrier, deformation=deformation)
    if extras or maps is not None or shell_enabled:
        _apply_slots(mixed, desc, d, slots, extras, maps)
    mixed.cap_preview = _cap_preview_rows(obj['uuid'], obj['name'], x, d, desc.get('solid_domain_v2', {}), mixed.pressure_caps)
    return mixed


def reindex(result, objects, mixed):
    """Restore contiguous Rod-only / Shell / surface / tet-interior prefixes."""
    maps = result["map_by_name"]
    rank = np.full(result["concat_count"], 2, dtype=np.uint8)
    rank[:result["shell_vert_range"][1]] = 1
    rank[:result["rod_vert_range"][1]] = 0
    for entry in objects:
        uid = entry["name"]
        ids = maps[uid]
        if uid in mixed:
            m = mixed[uid]
            rank[ids] = 3
            rank[ids[m.rods]] = 0
            rank[ids[m.skin]] = 2
            rank[ids[m.plan.surface[:m.shell_count]]] = 1
        elif entry["tets"] is not None:
            rank[ids] = 3
            if entry["faces"] is not None:
                rank[ids[entry["faces"]]] = 2
    inverse = np.empty(len(rank), dtype=np.int64)
    inverse[np.argsort(rank, kind="stable")] = np.arange(len(rank))
    for name, ids in maps.items():
        maps[name] = inverse[ids]
    rod_end, shell_end = int((rank == 0).sum()), int((rank < 2).sum())
    result["rod_vert_range"] = (0, rod_end)
    result["shell_vert_range"] = (rod_end, shell_end)


def append_elements(mixed, objects, maps, stats, rods, faces, tets, rod_c, face_c, tables,
                    colors, intensities, animated, extend):
    """Keep original shell prefix, then append only non-shell contact faces."""
    rod_table, face_table, tet_table = tables
    if any(m.weight_fields for m in mixed.values()):
        from ._mixed_weights_ import seed_schedules
        seed_schedules(mixed, face_table, animated)
    roster = {row["object_uuid"]: row for row in stats}
    parts = [[arr.reshape(-1, width)] for arr, width in zip((rods, faces, tets), (2, 3, 4))]
    flags = [[rod_c], [face_c]]
    offsets = list(map(len, (rods, faces, tets)))

    def override(table, index, n, values):
        for key, values_for_key in values.items():
            values_for_key = np.broadcast_to(values_for_key, (n,)).tolist()
            table[key][index:index+n] = values_for_key
            if table is face_table:
                for frame in animated.get(key, ()):
                    frame[index:index+n] = values_for_key

    for uid, m in mixed.items():
        obj = objects[uid]
        ids = maps[uid]
        info = roster[uid]
        start, count = info["face_range"]
        m.native_shell_start = int(start)
        if count != m.shell_count:
            raise ValueError("随心配 Shell 行数与宿主组装结果不一致")
        if count:
            override(face_table, start, count, {**m.shell, "model": "arap", "poiss-rat": 0.3})
            _scatter(m, "shell", face_table, start, count, animated)
        pinned = np.zeros(len(ids), dtype=bool)
        for pin in obj.pin_list:
            pinned[pin.index] = True
        for k, (table, elements, name, values) in enumerate((
                (rod_table, m.rods, "rod_range", {**m.rod, "bend": 0., "contact-gap": .0001,
                                                 "contact-offset": .001}),
                (face_table, m.skin, "face_range", {"model": "arap", "poiss-rat": .3}),
                (tet_table, m.tets, "tet_range", {**m.solid, "model": "arap", "poiss-rat": .3}))):
            n = len(elements)
            if not n:
                continue
            offset = offsets[k]
            if name != "face_range" or not count:
                info[name] = [offset, n]
            elif start + count == offset:
                info[name] = [start, count + n]
            else:
                # Statistics must not claim other objects' intervening faces.
                info["mixed_skin_range"] = [offset, n]
            offsets[k] += n
            parts[k].append(ids[elements])
            if k < 2:
                flags[k].append(pinned[elements].all(axis=1))
            # A shell proxy has stretch plasticity slots; the native rod
            # reader rejects those. Use the real kind-specific registry so
            # ordinary and mixed rods share the same wire, including key order.
            if k == 0:
                from ._param_ import ParamHolder, object_param
                extend(ParamHolder(object_param("rod")), table, n)
            else:
                extend(obj.param, table, n)
            if k == 1:
                colors.extend([obj.dynamic_color] * n)
                intensities.extend([obj.dynamic_intensity] * n)
                for key, frames in animated.items():
                    for frame in frames:
                        frame.extend(table[key][-n:])
            override(table, offset, n, values)
            _scatter(m, ("rod", "skin", "tet")[k], table, offset, n, animated if k == 1 else {})
            if k == 1 and len(m.plan.rigid_skin):
                rigid = len(m.plan.rigid_skin)
                override(table, offset+n-rigid, rigid, {"model": "pdrd"})
        info["closed_surface"] = False
    return tuple(np.concatenate(arrays, axis=0) for arrays in parts + flags)


def add_bodies(mixed, maps, rows, owners, indices, centered, bindings):
    chunks = [centered]
    for name, m in mixed.items():
        if not m.plan.body:
            continue
        local, y, row = m.plan.body
        idx = maps[name][local]
        row = row.copy()
        row[0] = len(indices)
        body = len(bindings)
        owners[idx] = body + 1
        indices.extend(idx.tolist())
        chunks.append(y.astype(np.float32))
        rows.extend(row.tolist())
        bindings.append({"body_uuid": name, "runtime_body_index": body, "vertex_count": len(idx)})
    return np.vstack(chunks), len(bindings)


def finish(fixed, mixed, maps):
    fixed._mixed_sources = {uid: m.source for uid, m in mixed.items()}
    fixed._mixed_welds = {}
    payload, seals = [], []
    bindings = {row["body_uuid"]: row["runtime_body_index"]
                for row in fixed._pdrd_body_bindings}
    for uid, m in mixed.items():
        if len(m.plan.shared):
            fixed._mixed_welds[uid] = maps[uid][m.plan.shared].tolist()
        if not m.carrier:
            continue
        wire, seal = m.carrier.payload(m.x, maps[uid])
        row = wire["bodies"][0]
        row["runtime_body_index"] = bindings[uid]
        payload.append(row)
        seals.append(dict(runtime_body_index=bindings[uid],
                          **{k: v for k, v in seal.items() if k != "version"}))
    pressure_components = []
    for uid, m in mixed.items():
        for component in m.pressure_caps or ():
            rows = np.asarray(component["shell_rows"], dtype=np.int64) + m.native_shell_start
            caps = np.asarray(maps[uid])[component["triangles"]]
            if np.any(rows < 0) or np.any(rows >= fixed._shell_count):
                raise ValueError("Shell 虚拟封盖所属面超出原生 Shell 范围")
            original = np.asarray(maps[uid])[m.plan.surface[component["shell_rows"]]]
            actual = fixed._tri[rows]
            if not all(any(np.array_equal(a, np.roll(b, shift)) for shift in range(3))
                       for a, b in zip(actual, original)):
                raise ValueError("Shell 虚拟封盖最终原生面方向不一致")
            pressure_components.append(dict(shell_faces=rows.tolist(), caps=caps.tolist()))
    fixed._shell_pressure_caps_v1 = (dict(version=1, components=pressure_components)
                                    if pressure_components else None)
    validate_pressure_caps_plan(fixed)
    if not seals:
        return
    if len(bindings) == 1:
        fixed._mixed_anchor_seal = {"version": 1, **{
            k: v for k, v in seals[0].items() if k != "runtime_body_index"}}
    else:
        fixed._mixed_anchor_seal = {"version": 2, "bodies": seals}
    fixed._mixed_anchor_count = sum(len(s["vertex_ids"]) for s in seals)
    fixed._mixed_anchor_rows = payload
    merge_motion(fixed)


def merge_motion(fixed, world_scaling=1.):
    """Merge with, never replace, the ordinary authored PDRD motion rows."""
    anchors = getattr(fixed, "_mixed_anchor_rows", None)
    if not anchors:
        return
    old = getattr(fixed, "_pdrd_object_animation_payload", None)
    standard = [r for r in (old or {}).get("bodies", ()) if not r.get("mixed_static_anchors")]
    # The native mesh/pin reader applies world_scaling on ingest; the
    # object-motion wire instead stores physical metres, just like ordinary
    # PDRD. Never mutate the unscaled rows retained for a repack.
    scale = float(np.float32(world_scaling))  # SimArgs.world_scaling is f32
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("随心配世界缩放必须为正数")
    if scale != 1.:
        from copy import deepcopy
        anchors = deepcopy(anchors)
        for row in anchors:
            row["reference_origin_world_m"] = (np.asarray(row["reference_origin_world_m"]) * scale).tolist()
            for frame in row["reference_frames"]:
                frame["origin_world_m"] = (np.asarray(frame["origin_world_m"]) * scale).tolist()
    rows = sorted(standard + anchors, key=lambda r: r["runtime_body_index"])
    used = {r["runtime_body_index"] for r in rows}
    if len(used) != len(rows):
        raise ValueError("同一刚体不能同时使用 Static 锚点和独立关键帧")
    for attr in ("_pdrd_object_force_payload", "_pdrd_object_spring_payload"):
        if any(row["runtime_body_index"] in used for row in
               (getattr(fixed, attr, None) or {}).get("bodies", ())):
            raise ValueError("同一刚体不能叠加 Static 锚点与其他驱动")
    fixed._pdrd_object_animation_payload = dict(
        version=1, kind="ppf.pdrd_object_animation", bodies=rows)


def require_solver(contract, fixed):
    """Check the actual installed solver, never the name of a binary or profile."""
    from ._r14_product_profile import build_feature_probe, solver_child_env
    import os
    import subprocess
    features = set()
    if getattr(fixed, "_shell_pressure_caps_v1", None):
        features.add("mixed-shell-pressure-caps")
    if any(getattr(p, "additive_goal", False) for p in getattr(fixed, "_pin", ())):
        features.add("mixed-additive-goal")
    if getattr(fixed, "_mixed_welds", None):
        features.add("mixed-rigid-weld")
    seal = getattr(fixed, "_mixed_anchor_seal", None)
    if seal:
        features.update(("mixed-static-anchors", "pdrd-unified-clock"))
        if seal["version"] == 2:
            features.add("mixed-static-anchors-multi")
    if not features:
        return

    def probe(env):
        proc = subprocess.run([str(contract.exe_path), "--probe"], env=env,
                              cwd=contract.profile.runtime_dir, check=True,
                              timeout=60, capture_output=True, text=True)
        return proc.stdout

    lines = build_feature_probe(contract.profile, "--probe",
                                solver_child_env(contract.profile, os.environ), probe).splitlines()
    missing = [key for key in sorted(features) if lines.count(key + ": 1") != 1]
    if missing:
        raise ValueError("此求解器未验证随心配功能，请使用配套版本：" + ", ".join(missing))


def validate_pressure_caps_plan(fixed):
    """Independently derive all required components from final native rows.

    Every physical shell face, not merely entries discovered by the mixed
    preparation pass, participates. The cap topology is frozen for the
    entire material schedule: zero pressure removes force, not CSR rows.
    """
    payload = getattr(fixed, "_shell_pressure_caps_v1", None)
    count = int(fixed._shell_count)
    faces = np.asarray(fixed._tri[:count], dtype=np.int64).reshape(-1, 3)
    if len(faces) != count:
        raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: invalid native shell prefix")
    params = fixed._tri_param
    first = np.asarray(params.get("pressure", np.zeros(count)), dtype=np.float64)
    rows = (first, *getattr(fixed, "_tri_param_anim", {}).get("pressure", ()))
    active = np.zeros(count, dtype=bool)
    pressure = []
    for row in rows:
        a = np.asarray(row, dtype=np.float64)
        if a.ndim != 1 or len(a) < count or not np.isfinite(a[:count]).all() or np.any(a[:count] < 0):
            raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: invalid pressure material row")
        p = a[:count]
        pressure.append(p)
        active |= p > 0
    declared = {}
    if payload is not None:
        if not isinstance(payload, dict) or payload.get("version") != 1 or not isinstance(payload.get("components"), list):
            raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: malformed component payload")
        for component in payload["components"]:
            indices, caps = component.get("shell_faces"), component.get("caps")
            if (not isinstance(indices, list) or not indices or
                    any(type(i) is not int or i < 0 or i >= count for i in indices) or
                    len(set(indices)) != len(indices) or not isinstance(caps,list) or not caps or
                    any(not isinstance(t,list) or len(t)!=3 or
                        any(type(v) is not int or v < 0 for v in t) for t in caps)):
                raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: invalid declared shell component")
            key = frozenset(indices)
            if key in declared:
                raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: duplicate component")
            declared[key] = caps
    if not active.any():
        if declared:
            raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: all-zero pressure must not generate caps")
        return
    # Real native vertex incidence, independent of the authored cap planner.
    from ._mixed_cells_ import _edges
    incidences = _edges(faces)
    parent = list(range(count))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for incident in incidences.values():
        for j, _ in incident[1:]:
            a,b = find(incident[0][0]),find(j)
            if a != b:
                parent[b] = a
    components = {}
    for i in range(count):
        components.setdefault(find(i), []).append(i)
    rim = {}
    for edge, incident in incidences.items():
        key = find(incident[0][0])
        if len(incident) != 2:
            rim.setdefault(key, []).append((edge, len(incident)))
    required = set()
    for key, boundary in rim.items():
        members = components[key]
        if not active[members].any():
            continue
        if any(n > 2 for _,n in boundary):
            raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: non-manifold pressured component")
        for p in pressure:
            if np.any(p[members] != p[members[0]]):
                raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: nonuniform component pressure schedule")
        member_key = frozenset(members)
        required.add(member_key)
        if member_key in declared:
            rim_vertices = {v for edge,_ in boundary for v in edge}
            if any(v not in rim_vertices for tri in declared[member_key] for v in tri):
                raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: cap maps outside native rim")
    if required != set(declared):
        raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: incomplete or extra global pressure cap components; rebuild required")


def _read_pressure_caps(path):
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: unreadable sidecar") from exc
    if not isinstance(payload, dict):
        raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: invalid sidecar")
    return payload


def validate_preserved_pressure_caps(fixed, root):
    """Preflight before deleting/re-exporting any preserved session input."""
    validate_pressure_caps_plan(fixed)
    payload = getattr(fixed, "_shell_pressure_caps_v1", None)
    before = _read_pressure_caps(Path(root) / "bin/shell_pressure_caps_v1.json")
    if before != payload:
        raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: preserved checkpoint cap topology changed or missing; fresh Build required")


def export_shell_pressure_caps(fixed, bin_path):
    validate_pressure_caps_plan(fixed)
    path = Path(bin_path) / "shell_pressure_caps_v1.json"
    payload = getattr(fixed, "_shell_pressure_caps_v1", None)
    if payload:
        path.write_text(json.dumps(payload, allow_nan=False, sort_keys=True), encoding="utf-8")
    elif path.exists():
        path.unlink()


def require_pressure_caps_command(fixed, root, command):
    validate_pressure_caps_plan(fixed)
    payload = getattr(fixed, "_shell_pressure_caps_v1", None)
    present = _read_pressure_caps(Path(root) / "bin/shell_pressure_caps_v1.json")
    if present != payload:
        raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: sidecar does not exactly match the final scene plan")
    path = Path(command)
    raw = path.read_bytes()
    if not payload:
        if b"--require-shell-pressure-caps-v1" in raw:
            raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: stale command marker")
        return
    lines = raw.splitlines(keepends=True)
    found = 0
    flag = b"--require-shell-pressure-caps-v1"
    for i, line in enumerate(lines):
        if b"--path " not in line:
            continue
        found += 1
        if flag not in line:
            body = line.rstrip(b"\r\n")
            lines[i] = body + b" " + flag + line[len(body):]
    if found != 1:
        raise ValueError("SHELL_PRESSURE_CAPS_REQUIRED: 无法封装求解器启动命令")
    result = b"".join(lines)
    if result != raw:
        path.write_bytes(result)


def export_map(fixed, root):
    mapping = dict(fixed._map_by_name)
    for uid, source in fixed._mixed_sources.items():
        mapping[uid] = np.asarray(mapping[uid])[source]
    seal = getattr(fixed, "_mixed_anchor_seal", None)
    if seal:
        (Path(root) / static_anchors.SEAL).write_text(json.dumps(seal, allow_nan=False), encoding="utf-8")
    return mapping
