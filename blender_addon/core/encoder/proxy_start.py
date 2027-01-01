"""Read-only placement of owned proxies at the evaluated solver start frame."""

from types import MappingProxyType


def _projection_inputs(arm, bone, proxy, driven):
    """Shared eligibility and author-record checks for live and frozen placement."""
    from ..bone_author_follow import _load_author_record
    if bone.name not in driven:
        return None
    settings = bone.s1_bone_physics
    # The proxy animation/constraint graph, not the source bone, owns placement.
    ad = proxy.animation_data
    if ((settings.root_motion_source == 'OBJECT' and
         (settings.root_mode != 'FREE' or settings.root_control_events))
            or (ad and (ad.action or ad.drivers or ad.nla_tracks))
            or any(not c.mute for c in proxy.constraints)):
        return None
    record = _load_author_record(settings, proxy)
    if record is None:
        return None
    pose = arm.pose.bones.get(bone.name)
    if pose is None:
        return None
    return settings, record, pose


def projected(arm, bone, proxy, driven):
    """Project a proven authoring offset without touching transform channels."""
    from ..bone_author_follow import _rigid_frame
    inputs = _projection_inputs(arm, bone, proxy, driven)
    if inputs is None:
        return None
    _settings, record, pose = inputs
    target = arm.matrix_world @ pose.matrix @ record[0][2]
    # Do not mask a scale error in the stored record or bypass native guards.
    if not _rigid_frame(target):
        return None
    # Re-orthogonalize accumulated float32 chain rounding without altering pose.
    frame = target.to_quaternion().normalized().to_matrix().to_4x4()
    frame.translation = target.translation
    return frame


def _author_record_stamp(proxy):
    return str(proxy.get('s1_bone_author_follow_v1', '') or '')


def _pose_authoring_token(scene):
    """Fingerprint user-authored animation/rig state (not evaluated cyclic pose)."""
    import hashlib
    from ..utils import get_id_fcurves

    digest = hashlib.sha256()

    def add(tag, value):
        digest.update(tag.encode("utf-8", "replace"))
        digest.update(b"\0")
        digest.update(repr(value).encode("utf-8", "replace"))
        digest.update(b"\0")

    def matrix_token(matrix):
        try:
            return tuple(round(float(matrix[i][j]), 7) for i in range(4) for j in range(4))
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

    def curves_token(owner):
        rows = []
        try:
            for fc in get_id_fcurves(owner):
                rows.append((
                    str(getattr(fc, 'data_path', '')),
                    int(getattr(fc, 'array_index', 0)),
                    bool(getattr(fc, 'mute', False)),
                    str(getattr(fc, 'extrapolation', '')),
                    tuple((round(float(kp.co.x), 7), round(float(kp.co.y), 9),
                           round(float(kp.handle_left.y), 9), round(float(kp.handle_right.y), 9))
                          for kp in fc.keyframe_points),
                ))
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            pass
        return tuple(rows)

    def constraints_token(owner):
        rows = []
        try:
            for con in owner.constraints:
                rows.append((str(con.type), str(con.name), bool(con.mute),
                             round(float(getattr(con, 'influence', 1.0)), 7),
                             str(getattr(getattr(con, 'target', None), 'name', '')),
                             str(getattr(con, 'subtarget', '')), str(getattr(con, 'pole_target', None) and getattr(con.pole_target, 'name', '')),
                             str(getattr(con, 'pole_subtarget', '')),
                             int(getattr(con, 'chain_count', 0))))
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            pass
        return tuple(rows)

    def drivers_token(ad):
        rows = []
        try:
            for fc in ad.drivers:
                drv = fc.driver
                variables = tuple((str(v.name), str(v.type),
                                   tuple((str(getattr(t, 'id', None) and getattr(t.id, 'name', '')),
                                          str(getattr(t, 'bone_target', '')), str(getattr(t, 'data_path', '')))
                                         for t in v.targets))
                                  for v in drv.variables)
                rows.append((str(fc.data_path), int(fc.array_index), bool(fc.mute),
                             str(drv.type), str(drv.expression), variables))
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            pass
        return tuple(rows)

    try:
        add('scene', (scene.frame_start, scene.frame_end,
                      round(float(scene.render.fps) / max(float(scene.render.fps_base), 1e-9), 7),
                      round(float(scene.unit_settings.scale_length), 7)))
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        pass
    try:
        from ...models.groups import get_addon_data, has_addon_data
        if has_addon_data(scene):
            state = get_addon_data(scene).state
            add('state', (float(state.frame_start), bool(state.use_scene_frame_start),
                          int(state.frame_count), float(state.world_scaling)))
    except (AttributeError, ImportError, ReferenceError, RuntimeError, TypeError, ValueError):
        pass
    try:
        arms = sorted((arm for arm in scene.objects
                       if arm.type == 'ARMATURE' and not arm.library
                       and arm.data is not None and not arm.data.library),
                      key=lambda item: item.as_pointer())
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        arms = []
    for arm in arms:
        add('arm', (arm.name, matrix_token(arm.matrix_world)))
        try:
            add('rest', tuple((bone.name, matrix_token(bone.matrix_local))
                              for bone in arm.data.bones))
            add('basis', tuple((pb.name, matrix_token(pb.matrix_basis))
                               for pb in arm.pose.bones))
            add('pose_constraints', tuple((pb.name, constraints_token(pb))
                                          for pb in arm.pose.bones))
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            pass
        ad = getattr(arm, 'animation_data', None)
        if ad is not None:
            try:
                add('arm_action', (getattr(getattr(ad, 'action', None), 'name', ''),
                                   bool(getattr(ad, 'use_nla', False)),
                                   tuple((str(strip.name), bool(strip.mute),
                                          str(getattr(getattr(strip, 'action', None), 'name', '')))
                                         for strip in ad.nla_tracks)))
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                pass
            add('arm_curves', curves_token(arm))
            add('arm_drivers', drivers_token(ad))
        for bone in arm.data.bones:
            proxy = bone.s1_bone_physics.proxy
            if proxy is None:
                continue
            add('proxy', proxy.name)
            add('proxy_constraints', constraints_token(proxy))
            pad = getattr(proxy, 'animation_data', None)
            if pad is not None:
                add('proxy_action', (getattr(getattr(pad, 'action', None), 'name', ''),
                                     bool(getattr(pad, 'use_nla', False))))
                add('proxy_curves', curves_token(proxy))
                add('proxy_drivers', drivers_token(pad))
    return digest.hexdigest()


def capture_start_proxy_frames(scene):
    """Freeze projected proxy frames from the currently evaluated start frame."""
    from ...models.bone_bindings import proxy_parent_armature
    from ..bone_author_follow import time_driven_bones
    if scene is None:
        return MappingProxyType({})
    frames = {}
    for arm in scene.objects:
        if arm.type != 'ARMATURE' or arm.library or arm.data is None or arm.data.library:
            continue
        driven = time_driven_bones(arm)
        if not driven:
            continue
        for bone in arm.data.bones:
            settings = bone.s1_bone_physics
            proxy = settings.proxy
            if not settings.enabled or proxy is None:
                continue
            if not proxy.get('s1_bone_proxy_owned', False):
                continue
            if proxy_parent_armature(proxy) is not arm:
                continue
            if scene.objects.get(arm.name) != arm:
                continue
            frame = projected(arm, bone, proxy, driven)
            if frame is None:
                continue
            frames[proxy.as_pointer()] = (
                arm.as_pointer(), arm.s1_armature_uuid, bone.name,
                _author_record_stamp(proxy), frame.copy())
    return MappingProxyType(frames)


def capture_start_bone_frames(scene):
    """Freeze start-frame bone world frames and scales used by transport plans.

    The frozen matrices are read only when rebuilding a transport plan for an
    active capture, so cyclic armature evaluation cannot change the plan
    signature between Capture, Transfer and Run.
    """
    from ...models.bone_bindings import bone_world_frame_scale, proxy_parent_armature
    if scene is None:
        return MappingProxyType({})
    frames = {}
    for arm in scene.objects:
        if arm.type != 'ARMATURE' or arm.library or arm.data is None or arm.data.library:
            continue
        if scene.objects.get(arm.name) != arm:
            continue
        for bone in arm.data.bones:
            settings = bone.s1_bone_physics
            proxy = settings.proxy
            if (not settings.enabled or proxy is None
                    or proxy_parent_armature(proxy) is not arm
                    or scene.objects.get(proxy.name) != proxy):
                continue
            try:
                frame, scale = bone_world_frame_scale(arm, bone)
            except (AttributeError, ReferenceError, TypeError, ValueError, RuntimeError):
                continue
            if frame is None or not scale:
                continue
            density = (float(settings.density)
                       if settings.is_property_set("density") else None)
            frames[(arm.as_pointer(), arm.s1_armature_uuid, bone.name)] = (
                frame.copy(), float(scale), density)
    return MappingProxyType(frames)


_UPLOAD_SNAPSHOTS = {}


def projection_lookup(scene, *, record_upload_snapshot=False):
    """Build a lightweight per-armature map only for owned proxies encountered."""
    import bpy
    from ...models.bone_bindings import proxy_parent_armature
    from ..bone_author_follow import time_driven_bones
    from . import captured_bone_motion
    armatures = {}
    frozen = captured_bone_motion.start_proxy_frames_for(scene)
    snapshot = None
    if record_upload_snapshot:
        snapshot = {}
        _UPLOAD_SNAPSHOTS[scene.as_pointer()] = {
            'scene': scene, 'filepath': bpy.data.filepath, 'proxies': snapshot,
            'pose_token': _pose_authoring_token(scene)}
    def lookup(proxy):
        if not proxy.get('s1_bone_proxy_owned'):
            return None
        arm = proxy_parent_armature(proxy)
        if arm is None:
            return None
        key = arm.as_pointer()
        if key not in armatures:
            armatures[key] = (
                {bone.s1_bone_physics.proxy.as_pointer(): bone
                 for bone in arm.data.bones
                 if bone.s1_bone_physics.enabled and bone.s1_bone_physics.proxy is not None},
                time_driven_bones(arm))
        bones, driven = armatures[key]
        bone = bones.get(proxy.as_pointer())
        if bone is None or scene.objects.get(arm.name) != arm:
            return None
        result = None
        entry = frozen.get(proxy.as_pointer()) if frozen else None
        if entry is not None:
            try:
                arm_ptr, arm_uuid, bone_name, record_stamp, matrix = entry
                if (arm.as_pointer() == arm_ptr
                        and arm.s1_armature_uuid == arm_uuid
                        and bone.name == bone_name
                        and _author_record_stamp(proxy) == record_stamp
                        and _projection_inputs(arm, bone, proxy, driven) is not None):
                    result = matrix.copy()
            except (AttributeError, ReferenceError, TypeError, ValueError, RuntimeError):
                pass
        if result is None:
            result = projected(arm, bone, proxy, driven)
        if snapshot is not None and result is not None:
            snapshot[proxy.as_pointer()] = (
                arm.as_pointer(), arm.s1_armature_uuid, bone.name,
                _author_record_stamp(proxy), result.copy())
        return result
    return lookup


def detect_non_idempotent_start_poses(context, state):
    """Compare two live start-frame evaluations to diagnose cyclic pose drift.

    Called only after a Transfer/Run hash mismatch, so the normal path pays no
    extra evaluation or dependency-graph cost.  Returns (bone_names, peak_m) or
    None when the start pose is idempotent (or no driven proxies participate).
    """
    from ..rigid_pose import suspend_playback
    from ..bone_author_follow import time_driven_bones
    from .captured_bone_motion import preserve_during_output
    from .mesh import evaluate_at_start_frame

    scene = context.scene
    arms = [arm for arm in scene.objects
            if arm.type == 'ARMATURE' and not arm.library
            and arm.data is not None and not arm.data.library]
    if not any(any(b.s1_bone_physics.enabled for b in arm.data.bones) for arm in arms):
        return None
    candidates = []
    for arm in arms:
        driven = time_driven_bones(arm)
        if not driven:
            continue
        for bone in arm.data.bones:
            settings = bone.s1_bone_physics
            proxy = settings.proxy
            if settings.enabled and proxy is not None and proxy.get('s1_bone_proxy_owned', False):
                candidates.append((arm, bone, proxy, driven))
    if not candidates:
        return None

    def snapshot():
        frames = {}
        for arm, bone, proxy, driven in candidates:
            frame = projected(arm, bone, proxy, driven)
            if frame is not None:
                frames[(arm.as_pointer(), bone.name)] = frame
        return frames

    saved = (scene.frame_current, scene.frame_subframe)
    current_pose_token = None
    try:
        with preserve_during_output(context), suspend_playback():
            with evaluate_at_start_frame(context, state):
                first = snapshot()
            with evaluate_at_start_frame(context, state):
                second = snapshot()
                current_pose_token = _pose_authoring_token(scene)
    finally:
        if (scene.frame_current, scene.frame_subframe) != saved:
            from ..frame_time import set_scene_frame
            set_scene_frame(scene, saved[0], saved[1])
            context.view_layer.update()

    drifting = []
    peak_m = 0.0
    for key, first_frame in first.items():
        second_frame = second.get(key)
        if second_frame is None:
            continue
        max_diff = max(abs(float(first_frame[i][j]) - float(second_frame[i][j]))
                       for i in range(4) for j in range(4))
        if max_diff > 1e-5:
            drifting.append(key[1])
            if max_diff > peak_m:
                peak_m = max_diff
    if not drifting:
        # The Transfer sync itself can commit a one-time cyclic pose change
        # before hashing.  In that case two post-commit evaluations are stable;
        # compare the live start pose with the exact matrices used by that
        # upload, but only while every author-record stamp is still identical.
        import bpy
        info = _UPLOAD_SNAPSHOTS.get(scene.as_pointer())
        if (info is not None and info.get('scene') is scene
                and info.get('filepath') == bpy.data.filepath
                and info.get('pose_token') is not None
                and info.get('pose_token') == current_pose_token):
            by_proxy = {proxy.as_pointer(): (arm, bone)
                        for arm, bone, proxy, _driven in candidates}
            for proxy_ptr, entry in info.get('proxies', {}).items():
                found = by_proxy.get(proxy_ptr)
                if found is None:
                    continue
                arm, bone = found
                try:
                    arm_ptr, arm_uuid, bone_name, record_stamp, upload_frame = entry
                    if (arm.as_pointer() != arm_ptr
                            or arm.s1_armature_uuid != arm_uuid
                            or bone.name != bone_name
                            or _author_record_stamp(bone.s1_bone_physics.proxy) != record_stamp):
                        continue
                    live_frame = second.get((arm_ptr, bone_name))
                    if live_frame is None:
                        continue
                    max_diff = max(abs(float(upload_frame[i][j]) - float(live_frame[i][j]))
                                   for i in range(4) for j in range(4))
                except (AttributeError, ReferenceError, TypeError, ValueError, RuntimeError):
                    continue
                if max_diff > 1e-5:
                    drifting.append(bone_name)
                    if max_diff > peak_m:
                        peak_m = max_diff
    if not drifting:
        return None
    return drifting, peak_m
