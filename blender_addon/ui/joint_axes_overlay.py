"""Active joint axes, sampled outside the viewport draw callback."""
import math
import json

import bpy
import gpu
from bpy.app.handlers import persistent
from mathutils import Euler, Matrix, Quaternion
from gpu_extras.batch import batch_for_shader

from ..models.bone_bindings import (active_armature, active_bone, bone_world_matrix,
                                    has_physical_joint_parent, rigid_matrix, _frame)
from ..core import idle_guard

_handler = None
_frames = {}
_pmx_cache = {}
_pmx_tables = {}
_owner_snapshot_cache = {}
_proxy_index = {}
_legacy_offsets = {}
_gpu_axes = {}
_pose_revision = 0
_sample_cache = {}
_axes_suspended = False


def _axes_enabled():
    """Any enabled scene can need this shared display cache."""
    return any(
        (display := getattr(scene, 's1_bone_display', None)) is not None
        and display.enabled and display.show_joint_axes
        for scene in bpy.data.scenes
    )


def _suspend_axes():
    """Discard display-only state once, preserving legacy author offsets."""
    global _axes_suspended, _pose_revision, _draw_selection_signature
    if _axes_suspended:
        return
    _axes_suspended = True
    _pose_revision += 1
    _draw_selection_signature = None
    _frames.clear()
    _sample_cache.clear()
    _pmx_cache.clear()
    _pmx_tables.clear()
    _owner_snapshot_cache.clear()
    _proxy_index.clear()
    _gpu_axes.clear()


def display_changed():
    """Respond to the master and axes switches without walking scene objects."""
    global _axes_suspended, _draw_selection_signature
    if not _axes_enabled():
        _suspend_axes()
        return
    _axes_suspended = False
    _draw_selection_signature = None
    if _handler is not None:
        from ..core import on_demand
        on_demand.arm(_sample, 0.0)


@persistent
def _reset_for_load(*_args):
    global _pose_revision, _draw_selection_signature, _axes_suspended
    _axes_suspended = False
    _pose_revision += 1
    _draw_selection_signature = None
    _frames.clear()
    _sample_cache.clear()
    _pmx_cache.clear()
    _pmx_tables.clear()
    _owner_snapshot_cache.clear()
    _proxy_index.clear()
    _legacy_offsets.clear()
    _gpu_axes.clear()


@persistent
def _invalidate_armature_index(_scene, depsgraph):
    from ..core.capture_origin import is_timeline_batch_active
    if is_timeline_batch_active():
        return
    # A disabled axes display does not need to inspect every changed object.
    # Clear the display caches once so changes made while off cannot be reused.
    if not _axes_enabled():
        _suspend_axes()
        return
    if _axes_suspended:
        display_changed()
    # Bone membership, names and custom body identities belong to Armature data.
    # Pose transforms update armature/proxy objects and invalidate sampled axes
    # without forcing a table rebuild. Viewport orbit triggers none of these.
    global _pose_revision
    changed = False
    rebuild = False
    for update in depsgraph.updates:
        try:
            item = update.id
            if isinstance(item, bpy.types.Armature):
                changed = True
                if getattr(update, 'is_updated_geometry', True):
                    rebuild = True
            elif (isinstance(item, bpy.types.Object)
                  and (item.type == 'ARMATURE' or item.get('s1_bone_proxy_owned'))):
                changed = True
        except (AttributeError, ReferenceError, TypeError):
            continue
    if changed:
        _pose_revision += 1
        # Pose/bone edits re-arm ONE deferred sample; nothing runs at rest.
        try:
            display = _scene.s1_bone_display
            if display.enabled and display.show_joint_axes:
                from ..core import on_demand
                on_demand.arm(_sample, 0.0)
        except (AttributeError, ReferenceError):
            pass
    if rebuild:
        _pmx_cache.clear()
        _pmx_tables.clear()
        _owner_snapshot_cache.clear()
        _proxy_index.clear()


def _selected_bones(context, arm):
    """Resolve selection once per sample, never during GPU drawing."""
    result = {p.name: p.bone for p in (context.selected_pose_bones or ())
              if p.id_data == arm}
    objects = context.selected_objects or ()
    proxies = [obj for obj in objects if obj.get('s1_bone_uuid')]
    if proxies:
        key = arm.as_pointer()
        index = _proxy_index.get(key)
        if index is None:
            index = {b.s1_bone_physics.bone_uuid: b.name for b in arm.data.bones
                     if b.s1_bone_physics.bone_uuid}
            _proxy_index[key] = index
        for obj in proxies:
            bone = arm.data.bones.get(index.get(obj.get('s1_bone_uuid'), ''))
            if bone and bone.s1_bone_physics.proxy == obj:
                result[bone.name] = bone
    return tuple(result.values())


def _pose_world(context, arm, bone):
    evaluated = arm.evaluated_get(context.evaluated_depsgraph_get())
    return evaluated.matrix_world @ evaluated.pose.bones[bone.name].matrix


def _proxy_world(context, arm, bone, owner_snapshot=None):
    from ..core.bone_author_follow import read_author_offset
    proxy = bone.s1_bone_physics.proxy
    deps = context.evaluated_depsgraph_get()
    if proxy.animation_data or proxy.constraints:
        return rigid_matrix(proxy.evaluated_get(deps).matrix_world, proxy.name)
    offset, authority = read_author_offset(context.scene, arm, bone, owner_snapshot=owner_snapshot)
    if offset is None:
        return None
    key = (context.scene.as_pointer(), arm.as_pointer(), bone.name, proxy.as_pointer())
    if authority == 'legacy_current_pose':
        offset = _legacy_offsets.setdefault(key, offset.copy())
    else:
        _legacy_offsets.pop(key, None)
    return rigid_matrix(_pose_world(context, arm, bone) @ offset, proxy.name)


def native_frame(arm, bone, context=None, owner_snapshot=None):
    context = context or bpy.context
    s = bone.s1_bone_physics
    if (not s.enabled or not s.proxy or s.joint_control_mode != 'NATIVE'
            or not has_physical_joint_parent(bone, arm=arm)):
        return None
    if s.use_auto_frames:
        evaluated = arm.evaluated_get(context.evaluated_depsgraph_get())
        return (bone_world_matrix(evaluated, evaluated.data.bones[bone.name]) @ Matrix.Rotation(math.pi / 2, 4, 'Z')
                @ Euler(tuple(s.joint_axis_euler)).to_matrix().to_4x4())
    parent = bone.parent
    ps = parent.s1_bone_physics
    if ps.enabled:
        if not ps.proxy:
            return None
        world = _proxy_world(context, arm, parent, owner_snapshot)
        if world is None:
            return None
    else:
        evaluated = arm.evaluated_get(context.evaluated_depsgraph_get())
        world = bone_world_matrix(evaluated, evaluated.data.bones[parent.name])
    frame = _frame(s, 'parent')
    _frame(s, 'child')
    local = Quaternion(frame['quaternion_wxyz']).to_matrix().to_4x4()
    local.translation = frame['translation_m']
    return world @ local


def _pmx_table(arm):
    """Per-armature body_uuid -> candidate PMX joint rows cache.

    Rebuilt only when the armature data or its joint table changes; the
    per-drag hot path becomes a single dict lookup per selected bone.
    """
    raw = arm.get('s1_mmd_joints_v1', '[]')
    ptr = arm.as_pointer()
    table = _pmx_tables.get(ptr)
    if (table is not None and table['data'] == arm.data.as_pointer()
            and table['raw'] == raw):
        return table
    names = {b.s1_bone_physics.body_uuid: b.name for b in arm.data.bones
             if b.s1_bone_physics.body_uuid}
    by_bone = {}
    try:
        records = json.loads(raw)
    except (ValueError, TypeError):
        records = ()
    for row in records:
        try:
            a, b = row['body_a_uuid'], row['body_b_uuid']
        except (KeyError, TypeError):
            continue
        if a == b:
            continue
        a_name, b_name = names.get(a), names.get(b)
        if a_name is None or b_name is None:
            continue
        by_bone.setdefault(a_name, []).append((b_name, b_name, row['joint_uuid'], a_name, row))
        by_bone.setdefault(b_name, []).append((a_name, a_name, row['joint_uuid'], a_name, row))
    table = {'data': arm.data.as_pointer(), 'raw': raw, 'by_bone': by_bone}
    if len(_pmx_tables) >= 16:
        _pmx_tables.clear()
    _pmx_tables[ptr] = table
    return table


def pmx_frame(context, arm, bone, owner_snapshot=None):
    from ..core.encoder.pmx_joints import _mmd_endpoint
    s = bone.s1_bone_physics
    if not _mmd_endpoint(bone) or s.physical_model != 'RIGID':
        return None
    table = _pmx_table(arm)
    cached = table['by_bone'].get(bone.name, ())
    if not cached:
        return None
    choices = []
    for other_name, _other_key, joint_uuid, a_name, row in cached:
        other, side_a = arm.data.bones.get(other_name), arm.data.bones.get(a_name)
        if (other is None or side_a is None
                or side_a.s1_bone_physics.body_uuid != row['body_a_uuid']
                or other.s1_bone_physics.body_uuid not in (row['body_a_uuid'], row['body_b_uuid'])):
            continue
        if not _mmd_endpoint(other) or other.s1_bone_physics.physical_model != 'RIGID':
            continue
        if other == bone.parent:
            child, order = bone, 0
        elif other.parent == bone:
            child, order = other, 1
        else:
            child, order = None, 2
        if child is not None and not child.s1_bone_physics.pmx_parent_joint_enabled:
            continue
        choices.append((order, other.name, joint_uuid, side_a, row))
    if not choices:
        return None
    choices.sort(key=lambda item: item[:3])
    selected = context.window_manager.s1_display_pmx_joint
    choice = next((item for item in choices if item[2] == selected), choices[0])
    side_a, record = choice[3:]
    frame = record['frame_a']
    local = Quaternion(frame['quaternion_wxyz']).to_matrix().to_4x4()
    local.translation = frame['translation_m']
    world = _proxy_world(context, arm, side_a, owner_snapshot)
    return world @ local if world is not None else None


def _sample():
    if _handler is None:
        return None
    # The GPU master switch also owns the joint-axes overlay. Without this
    # guard its independent 10 Hz timer kept sampling PMX joint frames and
    # tagging redraws while the user had switched the overlay off. The
    # check only reads the per-scene switch, no object/bone enumeration.
    if not _axes_enabled():
        _suspend_axes()
        return None
    from ..core.capture_origin import is_timeline_batch_active
    if is_timeline_batch_active():
        return .1
    manager = bpy.context.window_manager
    if any(getattr(getattr(w, 'screen', None), 'is_animation_playing', False) for w in manager.windows):
        return .1
    if any(
        (getattr(op, 'bl_idname', '') or '').startswith('TRANSFORM_OT_')
        or (getattr(getattr(op, 'bl_rna', None), 'identifier', '') or '').startswith('TRANSFORM_OT_')
        for w in manager.windows for op in getattr(w, 'modal_operators', ())
    ):
        # Do not rebuild PMX joint axes from every hover/move event during a
        # bone transform; the pose preview overlay already shows the motion.
        return .1
    fresh = {}
    snapshots = {}
    seen_keys = set()
    for window in manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is None:
                continue
            key = (window.as_pointer(), area.as_pointer())
            seen_keys.add(key)
            try:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    context = bpy.context
                    if not (context.scene.s1_bone_display.enabled
                            and context.scene.s1_bone_display.show_joint_axes):
                        continue
                    arm = active_armature(context)
                    if arm is None:
                        continue
                    selected = _selected_bones(context, arm)
                    if not selected:
                        continue
                    arm_key = (arm.as_pointer(), arm.data.as_pointer(),
                               len(bpy.data.objects), arm.s1_armature_uuid)
                    signature = (
                        context.scene.as_pointer(), arm_key, _pose_revision,
                        context.scene.frame_current,
                        getattr(context.window_manager, 's1_display_pmx_joint', None),
                        tuple((bone.name, bone.s1_bone_physics.joint_control_mode,
                               bool(bone.s1_bone_physics.use_hierarchy_joint))
                              for bone in selected),
                    )
                    cached = _sample_cache.get(key)
                    if cached is not None and cached[0] == signature:
                        if cached[1]:
                            fresh[key] = cached[1]
                        continue
                    axes = [[], [], []]
                    snapshot = snapshots.get(arm_key)
                    if snapshot is None:
                        snapshot = _owner_snapshot_cache.get(arm_key)
                    if snapshot is not None:
                        # A rename or replacement invalidates the name-based
                        # cache even when the total object count is unchanged.
                        for uid, entries in snapshot['arms_by_uuid'].items():
                            if any((obj := bpy.data.objects.get(name)) is None
                                   or obj.type != 'ARMATURE'
                                   or int(obj.session_uid) != session_uid
                                   or obj.s1_armature_uuid != uid
                                   for name, session_uid in entries):
                                snapshot = None
                                _owner_snapshot_cache.pop(arm_key, None)
                                break
                    if snapshot is None:
                        from collections import Counter, defaultdict
                        from ..models.bone_bindings import armature_data_owner_counts
                        arms_by_uuid = defaultdict(list)
                        for obj in bpy.data.objects:
                            if obj.type == 'ARMATURE':
                                arms_by_uuid[obj.s1_armature_uuid].append((obj.name, int(obj.session_uid)))
                        counts = Counter(b.s1_bone_physics.proxy.as_pointer() for b in arm.data.bones
                                         if b.s1_bone_physics.proxy)
                        snapshot = {'data_owner_counts': armature_data_owner_counts(),
                                    'proxy_counts': counts, 'arms_by_uuid': arms_by_uuid}
                        if len(_owner_snapshot_cache) >= 16:
                            _owner_snapshot_cache.clear()
                        _owner_snapshot_cache[arm_key] = snapshot
                    snapshots[arm_key] = snapshot
                    # Keep only names and session IDs across callbacks. Resolve
                    # live objects for the duration of this sample.
                    current_arms = {}
                    for uid, entries in snapshot['arms_by_uuid'].items():
                        live = []
                        for name, session_uid in entries:
                            obj = bpy.data.objects.get(name)
                            if (obj is not None and obj.type == 'ARMATURE'
                                    and int(obj.session_uid) == session_uid
                                    and obj.s1_armature_uuid == uid):
                                live.append(obj)
                        current_arms[uid] = live
                    owner_snapshot = dict(snapshot, arms_by_uuid=current_arms)
                    for bone in selected:
                        try:
                            frame = (pmx_frame(context, arm, bone, owner_snapshot) if bone.s1_bone_physics.joint_control_mode == 'MMD'
                                     else native_frame(arm, bone, context, owner_snapshot))
                            if frame is None:
                                continue
                            size = max(0.05, min(1.0, bone.length * 0.5))
                            origin = frame.translation
                            for i in range(3):
                                axes[i].extend((tuple(origin), tuple(origin + frame.to_3x3().col[i] * size)))
                        except (ValueError, RuntimeError, ReferenceError, AttributeError, KeyError, TypeError):
                            continue
                    frames = tuple(tuple(points) for points in axes) if axes[0] else ()
                    if len(_sample_cache) >= 16 and key not in _sample_cache:
                        _sample_cache.clear()
                    _sample_cache[key] = (signature, frames)
                    if frames:
                        fresh[key] = frames
            except (ValueError, RuntimeError, ReferenceError, AttributeError, KeyError, TypeError):
                continue
            if fresh.get(key) != _frames.get(key):
                region.tag_redraw()
    for key in list(_sample_cache):
        if key not in seen_keys:
            _sample_cache.pop(key, None)
    for window in manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D' and (window.as_pointer(), area.as_pointer()) in _frames and (window.as_pointer(), area.as_pointer()) not in fresh:
                area.tag_redraw()
    _frames.clear()
    _frames.update(fresh)
    return None


_draw_selection_signature = None


def _note_draw_selection(context):
    """Selection changes redraw the viewport without a depsgraph update.

    The draw handler only compares a cheap selection signature and arms one
    deferred sample on change; the sample itself is a one-shot timer that
    returns None, so an idle viewport has zero callbacks and zero redraws.
    """
    global _draw_selection_signature
    try:
        arm = active_armature(context)
        if arm is None:
            signature = None
        else:
            selected = _selected_bones(context, arm)
            proxies = tuple(obj.as_pointer() for obj in (context.selected_objects or ())
                            if obj.get('s1_bone_uuid'))
            signature = (context.scene.as_pointer(), arm.as_pointer(),
                         tuple(sorted((b.name, bool(b.s1_bone_physics.enabled))
                                      for b in selected)),
                         proxies)
    except (ValueError, RuntimeError, ReferenceError, AttributeError):
        return
    if signature == _draw_selection_signature:
        return
    _draw_selection_signature = signature
    if signature is not None:
        from ..core import on_demand
        on_demand.arm(_sample, 0.0)


def _draw():
    context = bpy.context
    display = getattr(getattr(context, 'scene', None), 's1_bone_display', None)
    if display is None or not display.enabled or not display.show_joint_axes:
        return
    if not context.space_data.overlay.show_overlays:
        return
    if display.show_joint_axes:
        _note_draw_selection(context)
    key = (context.window.as_pointer(), context.area.as_pointer())
    axes = _frames.get(key)
    if axes is None:
        return
    cached = _gpu_axes.get(key)
    if cached is None or cached[0] != axes:
        shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        cached = (axes, shader, tuple(batch_for_shader(shader, 'LINES', {'pos': points}) for points in axes))
        _gpu_axes[key] = cached
    shader, batches = cached[1:]
    depth, width = gpu.state.depth_test_get(), gpu.state.line_width_get()
    try:
        gpu.state.depth_test_set('NONE')
        gpu.state.line_width_set(3.0)
        for batch, color in zip(batches, ((1, .15, .15, 1), (.2, 1, .2, 1), (.2, .45, 1, 1))):
            shader.bind()
            shader.uniform_float('color', color)
            batch.draw(shader)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.line_width_set(width)


def register():
    global _handler, _draw_selection_signature
    _draw_selection_signature = None
    if _handler is None:
        _handler = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')
    # No timer at registration: depsgraph edits and viewport selection changes
    # arm a single one-shot _sample, which returns None when done.
    if _invalidate_armature_index not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_invalidate_armature_index)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _reset_for_load not in handlers:
            handlers.append(_reset_for_load)


def unregister():
    global _handler
    from ..core import on_demand
    on_demand.disarm(_sample)
    if _invalidate_armature_index in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_invalidate_armature_index)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _reset_for_load in handlers:
            handlers.remove(_reset_for_load)
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, 'WINDOW')
        _handler = None
    _frames.clear()
    _sample_cache.clear()
    _pmx_cache.clear()
    _proxy_index.clear()
    _legacy_offsets.clear()
    _gpu_axes.clear()
