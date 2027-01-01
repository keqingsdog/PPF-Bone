"""Typed per-object regions inside the normal Blender Scene + Param envelopes."""
import numpy as np

from . import drivers, slot_data
from .exterior_cells import scene_description


def can_share_motion(context):
    """Preserve old per-object evaluation order in stateful scenes."""
    from ..core.encoder.captured_pdrd_motion import _trusted_evaluation_callback
    from ..core.encoder.transfer_bone_stage import _callback_token
    scene = context.scene
    if (getattr(scene.rigidbody_world, "enabled", False)
            or any(not _trusted_evaluation_callback(fn)
                   for bucket in _callback_token() for fn in bucket)):
        return False
    for obj in scene.objects:
        if (getattr(obj.animation_data, "drivers", None)
                or any(m.show_viewport and m.type in {
                    "CLOTH", "SOFT_BODY", "FLUID", "DYNAMIC_PAINT", "PARTICLE_SYSTEM", "NODES"
                } for m in obj.modifiers)):
            return False
    return True


def _motion(context, obj, features, start, count, captured=None, *, motion_jobs=None):
    """Schedule only uncaptured tracks; direct callers consume the same sampler."""
    cfg = obj.s1mix_settings
    nodes = {"owner": obj}
    # Frame offsets only, matching the normal Scene contract: the frame
    # rate and time scale come from Param, even for Update Params.
    capture = {"group_4": features["fixed_points"]}
    if captured is not None:
        # The PC2 already includes world transforms. Exclude its vertices
        # from implicit owner motion while retaining independent old tracks.
        capture["group_4"] = np.union1d(capture["group_4"], captured)
    for i, (name, key) in enumerate(zip(drivers.NAMES, drivers.SLOTS)):
        ids = drivers._group(obj, name)
        driver = getattr(cfg, "s1mix_drive_" + key, None)
        if driver is None and not len(ids):
            continue
        if not len(ids) or not driver or driver.type != "EMPTY" or driver.name not in context.view_layer.objects:
            raise ValueError(f"{obj.name}: {name} 须绑定当前场景中的 Empty 及有效顶点组")
        if captured is not None and len(np.intersect1d(ids, captured)):
            raise ValueError(f"{obj.name}: Static 形变捕获与旧控制物体重复绑定")
        capture[f"group_{i}"] = ids
        nodes[key] = driver
    if any(node.rigid_body for node in nodes.values()):
        raise ValueError(f"{obj.name}: 请改用物体变换关键帧，不能叠加 Blender 刚体模拟")
    if not any((len(features["static_points"]), len(features["static_volume_faces"]),
                captured is None and len(features["static_faces"]), len(nodes) > 1)):
        return None
    moving = any(n.animation_data or n.constraints or n.parent for n in nodes.values())
    if not moving and len(nodes) == 1:
        return None
    total = max(1, int(count) - 1) * drivers.STEPS + 1 if moving else 2
    matrices = {name: np.empty((total, 4, 4), dtype=np.float64) for name in nodes}
    capture.update(matrices)
    job = (total, nodes, matrices)
    if motion_jobs is None:
        from ..core.utils import finish_encode_steps
        finish_encode_steps(sample_motion_steps(context, start, [job]))
    else:
        motion_jobs.append(job)
    return capture


def sample_motion_steps(context, start, jobs):
    """One dependency graph per half-frame, with Transfer/ESC checkpoints."""
    import time
    from ..core.frame_time import set_scene_frame
    from ..core.transform import zup_to_yup
    scene = context.scene
    frame, sub = scene.frame_current, scene.frame_subframe
    total = max(n for n, _, _ in jobs)
    try:
        basis = zup_to_yup()
        report_at = 0.
        for k in range(total):
            step, substep = divmod(k, drivers.STEPS)
            scene.frame_set(start + step, subframe=substep / drivers.STEPS)
            deps = context.evaluated_depsgraph_get()
            for n, nodes, matrices in jobs:
                if k < n:
                    for name, node in nodes.items():
                        matrices[name][k] = np.asarray(basis @ node.evaluated_get(deps).matrix_world)
            # Coalesce progress: modal ticks trigger a panel/viewport repaint.
            # No sleep or explicit redraw; never drop an animation sample.
            if time.monotonic() >= report_at or k + 1 == total:
                yield "Sampling collider motion: {done}/{total} frames", step + 1, (total - 1) // drivers.STEPS + 1
                report_at = time.monotonic() + .065
    finally:
        set_scene_frame(scene, frame, sub)
    for _, _, matrices in jobs:
        for values in matrices.values():
            drivers._check_matrix(values)


def _pins(group, obj, uid, features, *, weighted_out=None):
    """Keep normal Pin IDs in their native space, outside carrier ownership.

    The generated tet interior is appended, never reordered ahead of original
    vertices. Ordinary groups can therefore use the normal Scene pin field.
    A hard owner-following group instead joins the existing Static track, so
    that a point shared with PDRD becomes a carrier and never a second pin.
    """
    from ..core.encoder.pin import pin_vertex_indices, participation_weights
    from ..core.pin_reference import decode_stored_pin_identifier
    from ..core.uuid_registry import resolve_pin

    normal, follow, weighted = set(), set(), set()
    for pin in group.pin_vertex_groups:
        if pin.object_uuid != uid:
            continue
        if resolve_pin(pin) != obj:
            raise ValueError(f"{obj.name}: 无法确认 Pin 顶点组所属物体")
        _, name = decode_stored_pin_identifier(pin.name)
        points = pin_vertex_indices(obj, name, pin.name, group.name)
        if pin.mixed_participation:
            if pin.mixed_follow_owner or any(op.op_type == "TORQUE" for op in pin.operations):
                raise ValueError(f"{obj.name}: 局部软体参与权重不能和硬跟随模式或扭矩叠用")
            points = {i for i, w in participation_weights(obj, name).items() if w < 1.}
            if (normal | follow | weighted) & points:
                raise ValueError(f"{obj.name}: 局部软体权重点与其他 Pin 重叠")
            weighted.update(points)
        elif pin.mixed_follow_owner:
            if (pin.use_pull or pin.use_pin_duration or pin.operations or
                    pin.has_captured_anim or pin.allow_intersection):
                raise ValueError(f"{obj.name} / {name}: 跟随物体关键帧须使用无其他操作的硬 Pin")
            if weighted.intersection(points):
                raise ValueError(f"{obj.name}: 局部软体权重点与硬 Pin 重叠")
            follow.update(points)
        else:
            if weighted.intersection(points):
                raise ValueError(f"{obj.name}: 局部软体权重点与普通 Pin 重叠")
            normal.update(points)
    if weighted:
        deformable = set(features["solid_faces"].flat) | set(features["shell_faces"].flat)
        if not weighted <= deformable:
            raise ValueError(f"{obj.name}: 局部软体参与权重仅应用于 Shell／Solid 顶点")
    if weighted_out is not None:
        weighted_out.extend(sorted(weighted))
    normal.update(weighted)
    if not (normal or follow):
        return []
    taken = set(features["static_points"]) | set(features["fixed_points"])
    taken.update(features["static_faces"].flat)
    taken.update(features["static_volume_faces"].flat)
    if (normal | follow) & taken:
        raise ValueError(f"{obj.name}: Pin 与 Static 面或旧版 PPF Static / PPF Fixed 点组重复，请移除重复指派")
    if any((normal | follow).intersection(drivers._group(obj, name)) for name in drivers.NAMES):
        raise ValueError(f"{obj.name}: Pin 与旧版驱动顶点组重复，请移除重复指派")
    if normal & follow:
        raise ValueError(f"{obj.name}: 同一点不能同时用普通 Pin 和跟随物体关键帧")
    if normal.intersection(features["rigid_faces"].flat):
        raise ValueError(f"{obj.name}: 刚体共点请在 Pin 中勾选“跟随物体关键帧”作为锚点")
    if follow:
        features["static_points"] = np.union1d(features["static_points"], np.asarray(sorted(follow), dtype=np.int64))
    # Ordinary overlapping Pins resolve in list order in the Param encoder.
    return sorted(normal)


def _open_slots(obj, features):
    # Only explicit, assigned Solid slots may opt into generated volume bases.
    used = set(features["solid_ids"])
    return sorted(int(s.uid) for s in obj.s1mix_settings.material_slots
                  if s.kind == "SOLID" and s.solid_open_base and s.uid in used)


def _shell_open_slots(obj, features):
    # Stable authoring preferences only for edge-connected components with
    # actual boundary edges; closed shells keep the previous Scene/Param wire.
    # Pressure is deliberately absent from this topology test: the worker
    # generates no lid until positive pressure, and a normal parameter Build
    # may then reuse the same transferred rim. No triangulation here.
    ids = np.asarray(features["shell_ids"])
    used = set(ids)
    selected = {int(s.uid) for s in obj.s1mix_settings.material_slots
                if s.kind == "SHELL" and s.shell_open_base and s.uid in used}
    faces = np.asarray(features["shell_faces"], dtype=np.int64).reshape(-1,3)
    if not selected or not len(faces):
        return []
    edges = np.sort(np.concatenate([faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]]]), axis=1)
    _, inverse, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    if not np.any(count == 1):
        return []
    faces_by_edge = np.tile(np.arange(len(faces)), 3)[np.argsort(inverse, kind="stable")]
    parent = list(range(len(faces)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    boundary_rows = []
    start = 0
    for n in count:
        n = int(n)
        first = int(faces_by_edge[start])
        if n == 1:
            boundary_rows.append(first)
        else:
            for k in faces_by_edge[start+1:start+n]:
                a,b = find(first),find(int(k))
                if a != b:
                    parent[b] = a
        start += n
    open_roots = {find(i) for i in boundary_rows}
    open_slots = {int(ids[i]) for i in range(len(faces)) if find(i) in open_roots}
    return sorted(selected & open_slots)


def _domain_settings(obj, slots):
    # Geometry is versioned in both Scene and Param. An old receiver rejects
    # extra envelope keys, rather than accepting only a legacy planar lid.
    return {str(s.uid): {"mode": s.solid_base_mode, "depth": float(s.solid_base_depth)}
            for s in obj.s1mix_settings.material_slots if s.uid in slots}


def _rigid_open_base(obj, features):
    return len(features["rigid_faces"]) > 0 and any(
        s.rigid_open_base for s in obj.s1mix_settings.material_slots if s.kind == "RIGID")


def encode_object(context, obj, group, uid, matrix, start, count, *, motion_jobs=None):
    if not uid or getattr(obj, "s1mix_source", None):
        raise ValueError(f"{obj.name}: 随心配需传输带 UUID 的原网格，不是派生解算表面")
    # Features and topology must come from the same live BMesh copy.
    # Drop Blender's temporary mesh before any animation/depsgraph callbacks.
    with slot_data.transfer_mesh(obj) as mesh:
        features = slot_data.features_for_scene(obj, group, mesh=mesh)
        from . import slot_weights
        directional = slot_weights.encode(context, obj, features, 1., start, uv_only=True)
        features["map_uv_slots"] = {int(k) for k, rows in directional.items()
                                    if any(r["target"] > 0 for r in rows.values())}
        desc = scene_description(context, obj, group, features, mesh=mesh)
    open_slots = _open_slots(obj, features)
    if open_slots:
        desc["solid_open_base_v1"] = open_slots
        desc["solid_domain_v2"] = _domain_settings(obj, open_slots)
    if _rigid_open_base(obj, features):
        desc["rigid_open_base_v1"] = 1
    shell_open_slots = _shell_open_slots(obj, features)
    if shell_open_slots:
        desc["shell_open_base_v1"] = shell_open_slots
    weighted_ids = []
    pins = _pins(group, obj, uid, features, weighted_out=weighted_ids)
    # Geometry (including slot assignment) and motion require Transfer. Slot
    # values live only in Param so that Update Params never retransmits meshes.
    info = dict(name=str(obj.name), uuid=uid,
                vert=np.asarray(desc.pop("vertices"), dtype=np.float32),
                face=np.asarray(desc.pop("faces"), dtype=np.uint32),
                transform=np.asarray(matrix, dtype=np.float64).reshape(4, 4))
    data = dict(description=desc, static=features["static_points"],
                fixed=features["fixed_points"])
    if weighted_ids:
        data["participation_ids_v1"] = weighted_ids
    captured = None
    cache = None
    if len(features["static_faces"]):
        from ..core.capture_provenance import static_for_scene
        from ..core.utils import static_mesh_deforms
        cache = static_for_scene(context.scene, obj)
        if cache is None and static_mesh_deforms(obj, context):
            raise ValueError(f"{obj.name}: 随心配的 Static 面含有形变，请先执行「捕获形变」或「总捕获」。")
    if cache is not None:
        if (cache.ndim != 3 or cache.shape[1:] != info["vert"].shape or not len(cache)
                or not np.isfinite(cache).all()):
            raise ValueError(f"{obj.name}: Static 形变缓存与原网格不匹配，请重新捕获。")
        captured = np.unique(features["static_faces"])
        if np.intersect1d(captured, data["fixed"]).size:
            raise ValueError(f"{obj.name}: Static 形变与旧版 Fixed 世界固定点重叠，请先移除重复指派。")
        # Pure Static starts at PC2 row 0 in solver world space; do the
        # same here, also for the shared seam, free vertices and ordinary
        # Pin rest pose. Only fixed-face IDs receive subsequent rows.
        info["vert"] = np.ascontiguousarray(cache[0], dtype=np.float32)
        info["transform"] = np.eye(4)
        data["static_deform_animation"] = dict(
            ids=captured, vert_frames=np.ascontiguousarray(cache[:, captured], dtype=np.float32))
        # Older workers index data["static"] unconditionally. Never let
        # them ignore the new channel and silently solve a stationary plate.
        data["static_points_v2"] = data.pop("static")
    elif obj.data.shape_keys or obj.modifiers or obj.data.animation_data:
        from ..core.encoder.mesh import _start_frame_eval_local_verts
        from ..models.groups import get_addon_data
        local = _start_frame_eval_local_verts(obj, context, get_addon_data(context.scene).state, "MIXED")
        if local is None or local.shape != info["vert"].shape or not np.isfinite(local).all():
            raise ValueError(f"{obj.name}: 随心配起始形变顶点与原网格不匹配。")
        info["vert"] = np.ascontiguousarray(local, dtype=np.float32)
    motion = _motion(context, obj, features, start, count, captured, motion_jobs=motion_jobs)
    if motion is not None:
        data["motion"] = motion
    if pins:
        info["pin"] = pins
    info["mixed_mesh_v1"] = data
    return info


def encode_materials(groups, world_scaling=1., *, context=None, fps=None, start_frame=None):
    from ..core.uuid_registry import resolve_assigned
    result = {}
    for group in groups:
        if group.object_type != "MIXED":
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            uid = assigned.uuid
            if not uid or uid in result:
                raise ValueError("每个随心配原网格必须分配唯一 UUID")
            obj = resolve_assigned(assigned)
            features = slot_data.features_for_scene(obj, group)
            _pins(group, obj, uid, features)  # Same validation on Update Params.
            weighted = any(pin.object_uuid == uid and pin.mixed_participation
                           for pin in group.pin_vertex_groups)
            rows = {str(key): value for key, value in features["slots"].items()}
            if any("material_v2" in row for row in rows.values()):
                # A v1 worker must refuse these records rather than silently
                # running ARAP / uninflated / no limit on the wrong material.
                for row in rows.values():
                    params = row.get("material_v2", {})
                    for key in ("contact-gap", "contact-offset"):
                        if key in params:
                            params[key] *= float(world_scaling)
                rows = {"material_slots_v2": rows}
            if len(features["static_faces"]):
                from ..core.pc2 import has_static_deform_animation
                if has_static_deform_animation(obj):
                    if "material_slots_v2" not in rows:
                        rows = {"material_slots_v2": rows}
                    rows["static_deform_version"] = 1
            open_slots = _open_slots(obj, features)
            if open_slots:
                if "material_slots_v2" not in rows:
                    rows = {"material_slots_v2": rows}
                rows["solid_open_base_v1"] = open_slots
                rows["solid_domain_v2"] = _domain_settings(obj, open_slots)
            if _rigid_open_base(obj, features):
                if "material_slots_v2" not in rows:
                    rows = {"material_slots_v2": rows}
                rows["rigid_open_base_v1"] = 1
            shell_open_slots = _shell_open_slots(obj, features)
            if shell_open_slots:
                if "material_slots_v2" not in rows:
                    rows = {"material_slots_v2": rows}
                rows["shell_open_base_v1"] = shell_open_slots
            if weighted:
                if "material_slots_v2" not in rows:
                    rows = {"material_slots_v2": rows}
                # Old receivers reject this wrapped record, not silently hard-pin.
                rows["participation_pin_v1"] = 1
            if any(m.enabled for s in obj.s1mix_settings.material_slots for m in s.material_maps):
                if context is None or fps is None or start_frame is None:
                    raise ValueError("物理槽权重需要场景起始帧与解算帧率")
                from . import slot_weights
                maps = slot_weights.encode(context, obj, features, fps, start_frame)
                if maps:
                    if "material_slots_v2" not in rows:
                        rows = {"material_slots_v2": rows}
                    rows["material_maps_v1"] = maps
            result[uid] = rows
    return result
