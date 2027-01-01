"""Transport bone intent through the original parameter upload and hash."""
from __future__ import annotations

from copy import deepcopy
from itertools import pairwise
import json
import math

import numpy as np

SCHEMA = "PPF_BLENDER_BONES_V1"
_S = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.],
               [0., -1., 0., 0.], [0., 0., 0., 1.]])


def _frame(value, label):
    """Convert a Blender world rigid frame, retaining bone-local coordinates."""
    from mathutils import Matrix
    a = np.asarray(value, dtype=np.float64)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or abs(np.linalg.det(a[:3, :3]) - 1) > 1e-6):
        raise ValueError(f"BLENDER_BONE_INVALID: {label}: scale/shear/reflection unsupported")
    solver = _S @ a
    q = Matrix(solver[:3, :3].tolist()).to_quaternion().normalized()
    quat = np.asarray(tuple(q), dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return {"translation_m": solver[:3, 3].tolist(),
            "quaternion_wxyz": quat.tolist()}


def _root_events(settings, start_frame, fps):
    events = [{'frame':float(event.frame),'mode':event.mode,'pose_binding':event.pose_binding} for event in settings.root_control_events]
    result = []
    modes = {"FREE": "dynamic", "KINEMATIC": "kinematic", "STATIC": "static"}
    for event in events:
        if not isinstance(event, dict) or set(event) != {"frame", "mode", "pose_binding"} or event["mode"] not in modes:
            raise ValueError("BLENDER_BONE_INVALID: root_control_events_json: expected frame/mode event")
        frame = event["frame"]
        if isinstance(frame, bool) or not isinstance(frame, (int, float)) or not math.isfinite(frame) or frame <= start_frame:
            raise ValueError("BLENDER_BONE_INVALID: root event must follow simulation start")
        item={'time_s':(frame-start_frame)/fps,'mode':modes[event['mode']]}
        if event['mode']!='FREE':
            item['pose_binding'] = ('current_hold' if event['mode']=='STATIC' else 'rigid_delta_v1') if event['pose_binding']=='CURRENT' else 'absolute'
        result.append(item)
    if any(a['time_s'] >= b['time_s'] for a, b in zip(result, result[1:])):
        raise ValueError('Bone control events must be in strictly increasing frame order')
    return result


def _drives(settings, start_frame, fps):
    result = {'coordinate_model': 'parent_local_swing_twist_x_v1'}
    for axis in ('twist_x', 'swing_y', 'swing_z'):
        channels = {}
        for mode in ('position', 'velocity', 'torque'):
            channel = getattr(getattr(settings, 'drive_' + axis), mode)
            if not channel.enabled:continue
            gain_key = {'position':'gain_Nm_per_rad','velocity':'gain_Nms_per_rad','torque':'gain'}[mode]
            value_key = {'position':'value_rad','velocity':'value_rad_per_s','torque':'value_Nm'}[mode]
            keys = [{'time_s':(float(key.frame)-start_frame)/fps, value_key:float(key.value)} for key in channel.targets]
            if not keys or keys[0]['time_s'] != 0. or any(a['time_s'] >= b['time_s'] for a,b in zip(keys,keys[1:])):
                raise ValueError('Drive targets must start at the simulation start frame and increase strictly')
            channels[mode] = {'enabled':True,gain_key:float(channel.gain),'max_effort_Nm':float(channel.max_effort),'interpolation':'linear_hold','target_keys':keys}
        if channels:result[axis] = channels
    return result if len(result)>1 else None



def _select_joint_coordinate_model(row, physical_ids, rigid_ids=None):
    """Mark real rigid/FEM joints and generated physical parent anchors."""
    parent = row.get('parent_body_uuid')
    anchor = row.get('automatic_parent_anchor_v1')
    anchored = isinstance(anchor, dict) and bool(anchor.get('anchor_body_uuid'))
    if row.get('body_uuid') in physical_ids and (parent in physical_ids or anchored):
        control = row['physics'].get('angular_control_v1')
        hard = any(key in row['physics'] for key in ('angular_hard_hinge_v1', 'joint_d6_hard_v1'))
        if hard and (row.get('body_uuid') not in (rigid_ids if rigid_ids is not None else physical_ids)
                     or parent not in (rigid_ids if rigid_ids is not None else physical_ids)):
            return
        if control is not None:
            control['coordinate_model'] = ('parent_local_swing_twist_x_continuous_v2'
                                           if hard else 'material_spin_path_v3')
        for field in ('angular_soft_limits_v1', 'angular_drives_v1'):
            if field in row['physics']:
                row['physics'][field]['coordinate_model'] = ('parent_local_swing_twist_x_continuous_v2'
                                                           if hard else 'material_spin_path_v3')


def _action_curves(action, slot=None):
    if action is None:
        return
    if getattr(action, 'is_action_layered', bool(getattr(action, 'layers', ()))):
        if slot is None:
            return
    else:
        yield from getattr(action, 'fcurves', ())
        return
    for layer in getattr(action, 'layers', ()):
        for strip in layer.strips:
            for bag in getattr(strip, 'channelbags', ()):
                if bag.slot_handle == slot.handle:
                    yield from bag.fcurves


def _has_unsupported_scale_animation(ad, paths):
    def affects_scale(curve):
        return not curve.mute and curve.data_path in paths

    if any(affects_scale(curve) for curve in ad.drivers):
        return True

    def strip_keys_scale(strip):
        return (any(affects_scale(curve) for curve in
                    _action_curves(strip.action, getattr(strip, 'action_slot', None)))
                or any(strip_keys_scale(child) for child in strip.strips))

    if any(strip_keys_scale(strip) for track in ad.nla_tracks for strip in track.strips):
        return True

    action = ad.action
    curves = [curve for curve in _action_curves(action, getattr(ad, 'action_slot', None))
              if affects_scale(curve)]
    if not curves:
        return False
    if (ad.use_tweak_mode or ad.action_blend_type != 'REPLACE' or ad.action_influence != 1.
            or ad.action_extrapolation != 'HOLD'
            or (ad.use_nla and any(not track.mute and track.strips for track in ad.nla_tracks))):
        return True
    layers = getattr(action, 'layers', ())
    if len(layers) > 1 or any(len(layer.strips) != 1 for layer in layers):
        return True
    return any(not _is_constant_positive_scale_curve(curve) for curve in curves)


def _is_constant_positive_scale_curve(curve):
    """Prove constancy between keys as well as outside the keyed range."""
    keys = curve.keyframe_points
    if not keys or curve.sampled_points or curve.modifiers or curve.extrapolation != 'CONSTANT':
        return False
    value = keys[0].co.y
    if not math.isfinite(value) or value <= 0. or any(key.co.y != value for key in keys):
        return False
    for left, right in pairwise(keys):
        if left.interpolation == 'BEZIER':
            if left.handle_right.y != value or right.handle_left.y != value:
                return False
        elif left.interpolation not in {'CONSTANT', 'LINEAR'}:
            return False
    return True


def _known_scale_validation_handlers(scene):
    """Only allow the plugin's own reviewed callbacks, with pose playback off."""
    import bpy
    from .. import rigid_pose

    if (scene.get(rigid_pose.CACHE_KEY) or rigid_pose._detached_display_pending(scene)
            or getattr(getattr(scene, 'rigidbody_world', None), 'enabled', False)):
        return False
    # Registered observers can be added independently of this encoder. Match
    # the actual addon package, including extension-style package names.
    prefix = __package__.split('.core.', 1)[0] + '.'
    return all(getattr(handler, '__module__', '').startswith(prefix)
               for name in ('frame_change_pre', 'frame_change_post',
                            'depsgraph_update_pre', 'depsgraph_update_post')
               for handler in getattr(bpy.app.handlers, name))


def _provably_fixed_fk_scale(arm, names, paths):
    """Prove bounded FK and its object-parent chain have fixed uniform scale.

    Unknown actions, inheritance, controllers or curve interpolation retain
    evaluation. This is not a general dependency graph proof.
    """
    from ...models.bone_bindings import _rest_frame_for_drift

    if arm.constraints or any(
            pose.constraints for pose in arm.pose.bones):
        return False  # Sibling/descendant IK can affect relevant bones.
    def action_valid(owner, scale_paths, movement_paths):
        ad = owner.animation_data
        if ad is None:
            return True
        if (ad.drivers or ad.nla_tracks or ad.use_tweak_mode
                or ad.action_blend_type != 'REPLACE' or ad.action_influence != 1.
                or ad.action_extrapolation != 'HOLD' or ad.action is None):
            return False
        action = ad.action
        if (getattr(action, 'is_action_layered', bool(getattr(action, 'layers', ())))
                and getattr(ad, 'action_slot', None) is None):
            return False
        layers = getattr(action, 'layers', ())
        if len(layers) > 1 or any(len(layer.strips) != 1 for layer in layers):
            return False
        for curve in _action_curves(action, getattr(ad, 'action_slot', None)):
            if curve.mute:
                continue
            if curve.data_path in scale_paths:
                if (not 0 <= curve.array_index < 3
                        or not _is_constant_positive_scale_curve(curve)
                        or abs(curve.keyframe_points[0].co.y
                               - owner.path_resolve(curve.data_path)[curve.array_index]) > 1.e-7):
                    return False
                continue
            if (curve.data_path not in movement_paths or not 0 <= curve.array_index < 3
                    or curve.extrapolation != 'CONSTANT' or curve.modifiers
                    or curve.sampled_points or not curve.keyframe_points):
                return False
            for key in curve.keyframe_points:
                if (key.interpolation not in {'BEZIER', 'LINEAR', 'CONSTANT'}
                        or not all(math.isfinite(float(v)) and abs(v) <= 1.e3
                                   for v in (key.co.y, key.handle_left.y, key.handle_right.y))
                        or not all(math.isfinite(float(v)) for v in
                                   (key.co.x, key.handle_left.x, key.handle_right.x))):
                    return False
        return True

    def constant_basis(owner):
        return (all(math.isfinite(float(value)) and abs(float(value)) <= 1.e3
                    for field in ('location', 'rotation_euler', 'rotation_quaternion',
                                  'rotation_axis_angle')
                    for value in getattr(owner, field))
                and 0.25 <= owner.scale[0] <= 4.
                and all(value == owner.scale[0] for value in owner.scale))

    if (not constant_basis(arm) or not all(math.isfinite(float(value)) and abs(value) <= 1.e3
            for value in (*arm.delta_location, *arm.delta_rotation_euler,
                          *arm.delta_rotation_quaternion))
            or any(value != 1. for value in arm.delta_scale)):
        return False
    # Prove every object link is a positive similarity. A fixed uniform
    # inverse and fixed uniform scale stay uniform under animated rotations.
    from ...models.bone_bindings import similarity_frame_scale
    object_scale = 1.0
    accumulated_error = 0.0
    depth = 0
    current = arm
    while current.parent is not None:
        depth += 1
        if depth > 12 or current.parent_type != 'OBJECT':
            return False
        matrix = current.matrix_parent_inverse
        if (any(not math.isfinite(float(v)) or abs(float(v)) > 1.e3
                for v in matrix.translation)
                or any(abs(matrix[3][j] - (1. if j == 3 else 0.)) > 1.e-7
                       for j in range(4))):
            return False
        basis = matrix.to_3x3()
        if basis.determinant() <= 0.:
            return False
        columns = [basis.col[i] for i in range(3)]
        scale_sq = sum(column.dot(column) for column in columns) / 3.
        if not math.isfinite(scale_sq) or scale_sq <= 0.:
            return False
        gram_error = max(abs(columns[i].dot(columns[j]) / scale_sq
                             - (1. if i == j else 0.))
                         for i in range(3) for j in range(3))
        accumulated_error += gram_error
        if accumulated_error > 5.e-7:
            return False
        try:
            _, inverse_scale = similarity_frame_scale(matrix, current.name)
        except (ValueError, RuntimeError):
            return False
        parent = current.parent
        if parent.constraints or not constant_basis(parent):
            return False
        if (any(value != 1. for value in parent.delta_scale)
                or not all(math.isfinite(float(value)) and abs(value) <= 1.e3
                           for value in (*parent.delta_location, *parent.delta_rotation_euler,
                                         *parent.delta_rotation_quaternion))):
            return False
        movement_paths = {'location'}
        if parent.rotation_mode not in {'QUATERNION', 'AXIS_ANGLE'}:
            movement_paths.update(('rotation_euler', 'delta_rotation_euler'))
        if not action_valid(parent, {'scale', 'delta_scale'}, movement_paths):
            return False
        object_scale *= inverse_scale * parent.scale[0]
        if not 0.25 <= object_scale <= 4.:
            return False
        current = parent
    movement = {'location'}
    if arm.rotation_mode not in {'QUATERNION', 'AXIS_ANGLE'}:
        movement.add('rotation_euler')
        movement.add('delta_rotation_euler')
    depth_by_name = {}
    ancestor_scale_by_name = {}
    for name in names:
        pose = arm.pose.bones[name]
        trail = []
        cur = pose
        while cur is not None and cur.name not in depth_by_name:
            trail.append(cur)
            cur = cur.parent
        for node in reversed(trail):
            parent = node.parent
            if parent is None:
                depth_by_name[node.name] = 0
                ancestor_scale_by_name[node.name] = 1.0
            else:
                depth_by_name[node.name] = depth_by_name[parent.name] + 1
                # Same order as math.prod(parent.scale[0] for parent in
                # pose.parent_recursive): immediate parent first, then root.
                ancestor_scale_by_name[node.name] = (
                    parent.scale[0] * ancestor_scale_by_name[parent.name])
    for name in names:
        pose = arm.pose.bones[name]
        bone = pose.bone
        rest = _rest_frame_for_drift(bone.matrix_local)
        if (not constant_basis(pose) or bone.inherit_scale != 'FULL'
                or rest is None or rest[1] > 5.e-7
                or depth_by_name[pose.name] > 12):
            return False
        # Uniform factors can be composed without shear; bound the aggregate
        # to avoid overflow/near-singularity along an otherwise simple chain.
        effective = (object_scale * arm.scale[0] * pose.scale[0]
                     * ancestor_scale_by_name[pose.name])
        if not 0.25 <= effective <= 4.:
            return False
        if pose.rotation_mode not in {'QUATERNION', 'AXIS_ANGLE'}:
            movement.add(pose.path_from_id('rotation_euler'))
        movement.add(pose.path_from_id('location'))
    return action_valid(arm, paths, movement)



_TRANSFORM_OBJECT_PATHS = {
    'location', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle',
    'scale', 'delta_location', 'delta_rotation_euler', 'delta_rotation_quaternion',
    'delta_scale',
}


def _object_animation_moves_transform(ad):
    """True when RNA animation can move this object's own world transform.

    Conservative: any driver, active NLA strip, or non-muted transform F-curve
    counts as animated; anything unrecognized falls back to the frame walk.
    """
    if ad is None:
        return False
    if ad.drivers:
        return True
    for track in ad.nla_tracks:
        if track.mute:
            continue
        if any(strip.action is not None for strip in track.strips):
            return True
    action = ad.action
    if action is None:
        return False
    for curve in _action_curves(action, getattr(ad, 'action_slot', None)):
        if curve.mute:
            continue
        if curve.data_path in _TRANSFORM_OBJECT_PATHS:
            return True
    return False


def _object_has_active_constraint(obj):
    return any(not constraint.mute for constraint in obj.constraints)


def _object_parent_chain_static(obj):
    """Prove the OBJECT parent chain carries no time-varying transform."""
    current = obj
    depth = 0
    while current.parent is not None:
        depth += 1
        if depth > 16 or current.parent_type != 'OBJECT':
            return False
        parent = current.parent
        if _object_has_active_constraint(parent):
            return False
        if _object_animation_moves_transform(parent.animation_data):
            return False
        current = parent
    return True


_OBJECT_STATIC_TYPES = {'MESH', 'CURVE', 'EMPTY', 'FONT', 'ARMATURE', 'SURFACE', 'META', 'LIGHT'}


def _object_full_static_proof(obj, memo):
    if obj in memo:
        return memo[obj]
    # Cycle guard: an unresolved chain must not count as static.
    memo[obj] = False
    ok = (not _object_has_active_constraint(obj)
          and not _object_animation_moves_transform(obj.animation_data)
          and _object_parent_chain_static(obj))
    memo[obj] = ok
    return ok


def _pose_rna_animated(arm, prefix):
    """True if any active action/driver/NLA curve can move *prefix*.

    Conservative: an unreadable layered-action slot counts as animated.
    """
    ad = arm.animation_data
    if ad is None:
        return False
    for driver in ad.drivers:
        if not driver.mute and driver.data_path.startswith(prefix):
            return True
    action = ad.action
    if action is not None:
        if (getattr(action, 'is_action_layered', bool(getattr(action, 'layers', ())))
                and getattr(ad, 'action_slot', None) is None):
            return True
        for curve in _action_curves(action, getattr(ad, 'action_slot', None)):
            if not curve.mute and curve.data_path.startswith(prefix):
                return True

    def strip_affects(strip):
        if getattr(strip, 'mute', False):
            return False
        action = getattr(strip, 'action', None)
        if action is not None:
            slot = getattr(strip, 'action_slot', None)
            if (getattr(action, 'is_action_layered', bool(getattr(action, 'layers', ())))
                    and slot is None):
                return True
            for curve in _action_curves(action, slot):
                if not curve.mute and curve.data_path.startswith(prefix):
                    return True
        for child in getattr(strip, 'strips', ()) or ():
            if strip_affects(child):
                return True
        return False

    for track in ad.nla_tracks:
        if track.mute:
            continue
        for strip in track.strips:
            if strip_affects(strip):
                return True
    return False


def _pose_bone_animated(arm, pb):
    return _pose_rna_animated(arm, pb.path_from_id())


def _constraint_rna_animated(arm, pb, constraint):
    try:
        prefix = constraint.path_from_id()
    except Exception:
        prefix = f'{pb.path_from_id()}.constraints["{constraint.name}"]'
    if _pose_rna_animated(arm, prefix):
        return True
    # Blender's Action constraint carries its own action instead of using
    # armature.animation_data.  Any unmuted non-empty action is time-varying
    # unless fully muted; conservatively count it as animated.
    action = getattr(constraint, 'action', None)
    if action is not None:
        if (getattr(action, 'is_action_layered', bool(getattr(action, 'layers', ())))
                and getattr(constraint, 'action_slot', None) is None):
            return True
        for curve in getattr(action, 'fcurves', ()):
            if not curve.mute:
                return True
    return False


_CONSTRAINT_TARGET_SUBTARGET = {
    'pole_target': 'pole_subtarget',
    'auxiliary_target': 'auxiliary_subtarget',
    'offset_object': 'offset_subtarget',
    'mirror_object': 'mirror_subtarget',
}
_CONSTRAINT_OBJECT_PROPS = {}


def _constraint_object_targets(constraint):
    """Return ``(object, subtarget)`` dependencies touched by a constraint.

    Handles the main target plus object pointers such as IK pole_target and
    Shrinkwrap auxiliary_target; unsupported object pointers are still
    returned with an empty subtarget (armature targets then fail closed).
    """
    try:
        import bpy
    except Exception:
        bpy = None
    result = []
    seen = set()

    def add(target, subtarget):
        if target is None:
            return
        key = target.as_pointer()
        if key in seen:
            return
        seen.add(key)
        result.append((target, subtarget or ''))

    add(getattr(constraint, 'target', None), getattr(constraint, 'subtarget', '') or '')
    try:
        rna = constraint.bl_rna
        type_key = rna.identifier
        props = _CONSTRAINT_OBJECT_PROPS.get(type_key)
        if props is None:
            props = []
            for prop in rna.properties:
                if prop.type != 'POINTER':
                    continue
                ident = prop.identifier
                if ident in ('rna_type', 'id_data', 'target'):
                    continue
                sub_attr = _CONSTRAINT_TARGET_SUBTARGET.get(ident)
                if sub_attr is None:
                    if ident.endswith('_target'):
                        sub_attr = ident[:-7] + '_subtarget'
                    elif ident.endswith('target'):
                        sub_attr = ident[:-6] + '_subtarget'
                props.append((ident, sub_attr))
            _CONSTRAINT_OBJECT_PROPS[type_key] = props
        for ident, sub_attr in props:
            try:
                value = getattr(constraint, ident)
            except Exception:
                continue
            if value is None:
                continue
            if bpy is not None and not isinstance(value, bpy.types.Object):
                continue
            subtarget = ''
            if sub_attr:
                try:
                    subtarget = getattr(constraint, sub_attr, '') or ''
                except Exception:
                    subtarget = ''
            add(value, subtarget)
    except Exception:
        # Unknown RNA surface: fail closed rather than assuming static.
        return result, False
    return result, True


def _constraint_ik_chain_ancestors(arm, pb, constraint):
    """Bones whose evaluated pose is also driven by an IK owner constraint."""
    if constraint.type not in {'IK', 'SPLINE_IK'}:
        return ()
    try:
        count = int(getattr(constraint, 'chain_count', 0) or 0)
    except Exception:
        count = 0
    if count <= 1:
        return ()
    result = []
    cur = pb.parent
    remaining = count - 1
    seen = {pb.name}
    while cur is not None and remaining > 0 and cur.name not in seen:
        seen.add(cur.name)
        result.append(cur)
        cur = cur.parent
        remaining -= 1
    return result


def _armature_bone_static_map(arm, requested_pose_bones, obj_memo=None):
    """Return ``{bone_name: time_invariant}`` for requested pose bones.

    This is a greatest-fixed-point proof over the real dependency graph:
    parent links, constraint targets (main/pole/auxiliary), and IK side
    effects on chain ancestors are edges.  A dependency cycle with no RNA /
    driver / Action-constraint animation and only static external targets is
    therefore provably time-invariant: every input repeats at every frame, so
    the deterministic evaluation repeats too.  A bad node propagates failure
    only to bones that depend on it, keeping unrelated chains eligible.
    """
    requested = list(requested_pose_bones)
    if obj_memo is None:
        obj_memo = {}
    pose_by_name = {pb.name: pb for pb in arm.pose.bones}
    failed = {name: False for name in requested if name not in pose_by_name}
    valid_requested = [name for name in requested if name in pose_by_name]

    # Reachable pose-bone graph across armatures.
    direct_ok = {}
    edges = {}
    ik_extra_edges = {}
    stack = [(arm, name) for name in valid_requested]
    seen = set()
    while stack:
        current_arm, bone_name = stack.pop()
        key = (current_arm.as_pointer(), bone_name)
        if key in seen:
            continue
        seen.add(key)
        pb = current_arm.pose.bones.get(bone_name)
        if pb is None:
            direct_ok[key] = False
            edges[key] = []
            continue
        ok = True
        dependencies = []
        pending = []
        if not _object_full_static_proof(current_arm, obj_memo):
            ok = False
        if ok and _pose_bone_animated(current_arm, pb):
            ok = False
        if ok:
            for constraint in pb.constraints:
                if constraint.mute:
                    continue
                if _constraint_rna_animated(current_arm, pb, constraint):
                    ok = False
                    break
                targets, rna_ok = _constraint_object_targets(constraint)
                if not rna_ok:
                    ok = False
                    break
                for target, subtarget in targets:
                    if target.type == 'ARMATURE':
                        if not _object_full_static_proof(target, obj_memo):
                            ok = False
                            break
                        if not subtarget:
                            ok = False
                            break
                        tpb = target.pose.bones.get(subtarget)
                        if tpb is None:
                            ok = False
                            break
                        dependencies.append((target.as_pointer(), subtarget))
                        pending.append((target, subtarget))
                    elif target.type in _OBJECT_STATIC_TYPES:
                        if not _object_full_static_proof(target, obj_memo):
                            ok = False
                            break
                    else:
                        ok = False
                        break
                if not ok:
                    break
                # IK on a child also rewrites its parent chain pose.  The
                # ancestor therefore depends on the IK owner's inputs.
                for ancestor in _constraint_ik_chain_ancestors(current_arm, pb, constraint):
                    ancestor_key = (current_arm.as_pointer(), ancestor.name)
                    ik_extra_edges.setdefault(ancestor_key, []).append(key)
            if ok and pb.parent is not None:
                dependencies.append((current_arm.as_pointer(), pb.parent.name))
                pending.append((current_arm, pb.parent.name))
        direct_ok[key] = ok
        edges[key] = dependencies if ok else []
        if ok:
            for dep_arm, dep_name in pending:
                dep_key = (dep_arm.as_pointer(), dep_name)
                if dep_key not in seen:
                    stack.append((dep_arm, dep_name))

    # Merge IK side-effect edges into ancestors that are already in the graph
    # (the owner's parent edge above guarantees each such ancestor was visited).
    for ancestor_key, owners in ik_extra_edges.items():
        if ancestor_key in edges:
            edges[ancestor_key] = list(edges[ancestor_key]) + owners

    # A node is false if it can reach any node whose direct inputs are bad.
    reverse = {}
    for src, deps in edges.items():
        for dst in deps:
            if dst in direct_ok:
                reverse.setdefault(dst, []).append(src)
    bad = {key for key, ok in direct_ok.items() if not ok}
    queue = list(bad)
    while queue:
        current = queue.pop()
        for predecessor in reverse.get(current, ()):
            if predecessor not in bad:
                bad.add(predecessor)
                queue.append(predecessor)

    result = dict(failed)
    for name in valid_requested:
        result[name] = (arm.as_pointer(), name) not in bad
    return result


def _pose_bone_static_proof(arm, pb, stack, checked, obj_memo):
    """Compatibility wrapper; returns one bone's cycle-aware static result."""
    result = _armature_bone_static_map(arm, [pb.name], obj_memo).get(pb.name, False)
    if checked is not None:
        checked[pb.name] = result
    return result


def _armature_worlds_static_proof(arm, requested_pose_bones):
    """Prove the requested bones' world transforms are time-invariant.

    Covers the armature object, its OBJECT parent chain, FK parent links,
    non-muted constraints' targets (main/pole/auxiliary), IK chain side
    effects, and dependency cycles with static inputs.  Any animation,
    unknown constraint surface, unsupported target, or animated external
    dependency returns False only for bones that depend on it.
    """
    requested = list(requested_pose_bones)
    if not requested:
        return True
    result = _armature_bone_static_map(arm, requested)
    return all(result.get(name, False) for name in requested)


def _plan_pose_bones_by_arm(plan):
    _, _, _, anchors, roots = plan
    by_arm = {}

    def add(arm, pose_bone):
        if pose_bone is not None:
            by_arm.setdefault(arm, set()).add(pose_bone.name)

    for arm, bone_name, _row, _root, _source_mode in roots:
        add(arm, arm.pose.bones.get(bone_name))
    for request in anchors.values():
        add(request['arm'], request['parent'])
        add(request['arm'], request['ancestor'])
        for pose_bone in request['chain']:
            add(request['arm'], pose_bone)
    return by_arm


def _proxy_object_time_invariant(proxy):
    return (proxy is not None
            and not _object_has_active_constraint(proxy)
            and not _object_animation_moves_transform(proxy.animation_data)
            and _object_parent_chain_static(proxy))


def _plan_sampling_static_sets(plan):
    """Classify roots and anchors independently as static or moving.

    Returns ``(static_root_ids, static_anchor_ids)``.  This allows a mixed
    rig to skip only the proven-static chains each frame instead of paying
    all-or-nothing per-frame sampling for the entire plan.
    """
    _, _, _scale_sources, anchors, roots = plan
    by_arm = {}

    def arm_names(arm):
        return by_arm.setdefault(arm, set())

    for arm, bone_name, _row, _root, source_mode in roots:
        if source_mode == 'POSE':
            arm_names(arm).add(bone_name)
    for request in anchors.values():
        names = arm_names(request['arm'])
        names.add(request['parent'].name)
        if request['ancestor'] is not None:
            names.add(request['ancestor'].name)
        for pose_bone in request['chain']:
            names.add(pose_bone.name)
    maps = {arm: _armature_bone_static_map(arm, names)
            for arm, names in by_arm.items()}

    static_roots = set()
    for arm, bone_name, _row, root, source_mode in roots:
        if source_mode == 'POSE':
            ok = maps.get(arm, {}).get(bone_name, False)
        else:
            proxy = arm.data.bones[bone_name].s1_bone_physics.proxy
            ok = _proxy_object_time_invariant(proxy)
        if ok:
            static_roots.add(id(root))

    static_anchors = set()
    for request in anchors.values():
        arm = request['arm']
        names = {request['parent'].name}
        if request['ancestor'] is not None:
            names.add(request['ancestor'].name)
        names.update(pose_bone.name for pose_bone in request['chain'])
        arm_map = maps.get(arm, {})
        if all(arm_map.get(name, False) for name in names):
            static_anchors.add(id(request))
    return static_roots, static_anchors


def _plan_worlds_time_invariant(plan):
    """Prove every participating bone/proxy world transform is time-invariant."""
    _, _, scale_sources, anchors, roots = plan
    static_roots, static_anchors = _plan_sampling_static_sets(plan)
    if any(id(root) not in static_roots for _arm, _bone, _row, root, _mode in roots):
        return False
    if any(id(request) not in static_anchors for request in anchors.values()):
        return False
    # The one-shot shortcut also skips per-frame _validate_pose_scales_at_frame,
    # so pose scale sources must be proven static or scale-invariant too.
    if not (_scale_sources_scale_static_proof(scale_sources)
            or _scale_sources_worlds_static_proof(scale_sources)):
        return False
    return True


def _fill_constant_keys(plan, frame_count, fps, *, only_roots=None, only_anchors=None):
    """Replicate the start-frame keys for every remaining frame in memory.

    The start frame has already been sampled once through the original
    sampler, so the initial-frame override, anchor reference/records and
    bridge-chain validation all ran on the real evaluated pose.
    """
    _, _, _, anchors, roots = plan
    if frame_count < 2:
        return

    def constant_key(base, offset):
        return {"time_s": offset / float(fps),
                "center_world_m": list(base["center_world_m"]),
                "rotation_world_wxyz": list(base["rotation_world_wxyz"])}

    for _arm, _bone_name, _row, root, _source_mode in roots:
        if only_roots is not None and id(root) not in only_roots:
            continue
        if root["mode"] == "static" and not root.get("control_events"):
            continue
        if not root["keys"]:
            continue
        base = root["keys"][0]
        for offset in range(1, frame_count):
            root["keys"].append(constant_key(base, offset))
    for request in anchors.values():
        if only_anchors is not None and id(request) not in only_anchors:
            continue
        if request["ancestor"] is not None:
            # Bridge track: the ancestor-relative reference and records were
            # recorded at frame 0; no per-frame keys are emitted.
            continue
        if not request["keys"]:
            continue
        base = request["keys"][0]
        for offset in range(1, frame_count):
            request["keys"].append(constant_key(base, offset))


_SCALE_SAFE_CONSTRAINT_TYPES = {
    'COPY_ROTATION', 'COPY_LOCATION', 'LIMIT_ROTATION', 'LIMIT_LOCATION',
    'LIMIT_SCALE', 'DAMPED_TRACK', 'LOCKED_TRACK', 'TRACK_TO', 'SHRINKWRAP',
    'CLAMP_TO', 'FLOOR', 'PIVOT', 'SAME_VOLUME',
}


def _armature_scale_static_proof(arm, names):
    """Prove pose/object world scale of *names* is frozen across frames.

    This is narrower than the full world-static proof (loc/rot animation is
    allowed), but safe: no animated scale channels, no object constraints or
    animated object-parent chain, every active constraint touching a scale
    source is scale-preserving, and no stretching IK chain covers a source.
    """
    if not names:
        return True
    names = set(names)
    pose_by_name = {pb.name: pb for pb in arm.pose.bones}
    if any(name not in pose_by_name for name in names):
        return False
    if _object_has_active_constraint(arm) or not _object_parent_chain_static(arm):
        return False
    paths = {pose_by_name[name].path_from_id('scale') for name in names}
    paths.update({'scale', 'delta_scale'})
    for obj in (arm,):
        ad = obj.animation_data
        if ad is not None and _has_unsupported_scale_animation(ad, paths):
            return False

    for name in names:
        pb = pose_by_name[name]
        for constraint in pb.constraints:
            if constraint.mute:
                continue
            ctype = constraint.type
            if ctype in _SCALE_SAFE_CONSTRAINT_TYPES:
                continue
            if ctype == 'TRANSFORM' and getattr(constraint, 'map_to', None) != 'SCALE':
                # Rotation/location-only mapping cannot alter output scale.
                continue
            # COPY_TRANSFORMS / COPY_SCALE / STRETCH_TO / ACTION / IK on the
            # source itself / unknown types remain conservative.
            return False

    # A stretching IK/SPLINE_IK modifies every bone in its chain; reject when
    # any chain bone is a scale source (which already includes all ancestors
    # of every enabled bone, so descendants are covered through inheritance).
    for pb in arm.pose.bones:
        for constraint in pb.constraints:
            if constraint.mute or constraint.type not in {'IK', 'SPLINE_IK'}:
                continue
            if constraint.type == 'SPLINE_IK':
                chain = {pb.name}
                cur = pb.parent
                while cur is not None:
                    chain.add(cur.name)
                    cur = cur.parent
                if chain & names:
                    return False
                continue
            if not bool(getattr(constraint, 'use_stretch', False)):
                continue
            chain = {pb.name} | {item.name for item in _constraint_ik_chain_ancestors(arm, pb, constraint)}
            if chain & names:
                return False
    return True


def _scale_sources_scale_static_proof(sources):
    by_arm = {}
    for arm, bone, _initial_scale in sources:
        by_arm.setdefault(arm, set()).add(bone.name)
    for arm, names in by_arm.items():
        if not _armature_scale_static_proof(arm, names):
            return False
    return True


def _scale_sources_worlds_static_proof(sources):
    by_arm = {}
    for arm, bone, _initial_scale in sources:
        by_arm.setdefault(arm, set()).add(bone.name)
    for arm, names in by_arm.items():
        if not _armature_worlds_static_proof(arm, names):
            return False
    return True


def _pose_scale_sources(context, *, explicit_only=False):
    """Collect scale references inside one unchanged-frame bone cache."""
    from ...models.bone_bindings import bone_frame_cache
    from ..utils import finish_encode_steps
    with bone_frame_cache():
        return finish_encode_steps(_pose_scale_sources_steps(
            context, explicit_only=explicit_only))


def _pose_scale_sources_steps(context, *, explicit_only=False, chunked=False):
    """Chunked form of :func:`_pose_scale_sources` used by the staged Run check."""
    from ...models.bone_bindings import bone_world_frame_scale
    sources = {}
    sample_needed = False
    fast = None
    total_bones = max(1, sum(len(arm.data.bones) for arm in context.scene.objects
                             if arm.type == "ARMATURE"))
    done_bones = 0
    for arm in context.scene.objects:
        if arm.type != "ARMATURE":
            continue
        names = set()
        ancestors = set()
        for bone in arm.data.bones:
            if bone.s1_bone_physics.enabled:
                names.add(bone.name)
                parent_bone = bone.parent
                while parent_bone is not None and parent_bone.name not in ancestors:
                    ancestors.add(parent_bone.name)
                    names.add(parent_bone.name)
                    parent_bone = parent_bone.parent
            done_bones += 1
            if chunked:
                yield ("Checking bone scale sources: {done}/{total} bones", done_bones, total_bones)
        if not names:
            continue
        ad = arm.animation_data
        arm_ad = ad
        paths = {arm.pose.bones[name].path_from_id('scale') for name in names} | {'scale', 'delta_scale'}
        if ad is not None:
            if _has_unsupported_scale_animation(ad, paths):
                raise ValueError(f'{arm.name}: animated pose/object scale is unsupported; use a static positive uniform pose scale')
            sample_needed = True
        sample_needed |= bool(arm.constraints) or any(arm.pose.bones[name].constraints for name in names)
        ancestor = arm.parent
        while ancestor is not None:
            # An animated object ancestor can change the armature world frame
            # even when the armature has no action of its own.
            sample_needed = True
            ad = ancestor.animation_data
            if ad is not None and _has_unsupported_scale_animation(ad, {'scale', 'delta_scale'}):
                raise ValueError(f'{ancestor.name}: animated ancestor object scale is unsupported')
            ancestor = ancestor.parent
        if explicit_only:
            continue
        if arm_ad is not None or arm.parent is not None:
            if fast is None:
                fast = _known_scale_validation_handlers(context.scene)
            if fast and _provably_fixed_fk_scale(arm, names, paths):
                # Keep the entry-frame validation even when no frame walk is needed.
                for index, name in enumerate(names):
                    bone_world_frame_scale(arm, arm.data.bones[name])
                    if chunked:
                        yield ("Validating fixed bone scales: {done}/{total} bones", index + 1, len(names))
                continue
        for index, name in enumerate(names):
            sources[(arm.name, name)] = (arm, arm.data.bones[name], bone_world_frame_scale(arm, arm.data.bones[name])[1])
            if chunked:
                yield ("Reading bone scales: {done}/{total} bones", index + 1, len(names))
    return sources.values() if sample_needed and not explicit_only else ()


def _validate_pose_scales_at_frame(sources, frame):
    from ...models.bone_bindings import bone_world_frame_scale
    for arm, bone, initial in sources:
        scale = bone_world_frame_scale(arm, bone)[1]
        if abs(scale / initial - 1.) > 1.e-5:
            raise ValueError(f'{bone.name}: animated pose scale is unsupported; frozen author scale changed at frame {frame}')


def _validate_static_pose_scales_steps(context, state, start_frame, *, explicit_only=False):
    from ...models.bone_bindings import bone_frame_cache
    sources = _pose_scale_sources(context, explicit_only=explicit_only)
    if not sources:
        return
    if not explicit_only and (_scale_sources_scale_static_proof(sources)
                              or _scale_sources_worlds_static_proof(sources)):
        # The single frame read inside _pose_scale_sources already covers a
        # proven static/scale-invariant pose; skip the per-frame frame_set walk.
        return
    from ..frame_time import set_scene_frame
    from .sampling_scope import needs_view_layer_update, sampling_fast_scope
    scene = context.scene
    previous, subframe = scene.frame_current, scene.frame_subframe
    rest_cache = {}
    try:
        for offset in range(int(state.frame_count)):
            frame = start_frame + offset
            with sampling_fast_scope(context):
                scene.frame_set(frame)
                if needs_view_layer_update():
                    context.view_layer.update()
                active_rest_cache = rest_cache if _known_scale_validation_handlers(scene) else {}
                with bone_frame_cache({"rest": active_rest_cache}):
                    _validate_pose_scales_at_frame(sources, frame)
            yield ("Validating bone scales: {done}/{total} frames", offset + 1, int(state.frame_count))
    finally:
        set_scene_frame(scene, previous, subframe)
        context.view_layer.update()


def _validate_static_pose_scales(context, state, start_frame, *, explicit_only=False):
    from ..utils import finish_encode_steps
    return finish_encode_steps(_validate_static_pose_scales_steps(context, state, start_frame, explicit_only=explicit_only))


def read_evaluated_bone_frame(armature, bone_name):
    """Read a rigid world matrix at the caller's current evaluated frame.

    This is a read only; no frame set, graph evaluation, persistent cache, or
    playback mode change. The caller owns author-pose evaluation and may wrap
    a batch of reads in bone_frame_cache(), never across timeline steps.
    """
    from ...models.bone_bindings import bone_world_matrix
    return bone_world_matrix(armature, armature.data.bones[bone_name])


def _transport_rigid_rows(matrix, label):
    """Project only when Blender's rigid matrix exceeds the wire tolerance."""
    from ...models.bone_bindings import rigid_matrix
    rigid_matrix(matrix, label)
    result = np.asarray(matrix, dtype=np.float64).copy()
    if not np.allclose(result[3], [0., 0., 0., 1.], atol=1.e-8, rtol=0.):
        raise ValueError(f"{label}: expected an affine rigid frame")
    rotation = result[:3, :3]
    determinant = np.linalg.det(rotation)
    if determinant <= 0.:
        raise ValueError(f"{label}: reflected rigid frame")
    residual = np.max(np.abs(rotation.T @ rotation - np.eye(3)))
    if residual > 1.e-7 or abs(determinant - 1.) > 1.e-7:
        u, _, vt = np.linalg.svd(rotation)
        result[:3, :3] = u @ vt
        if np.linalg.det(result[:3, :3]) <= 0.:
            raise ValueError(f"{label}: reflected rigid frame")
    result[3] = [0., 0., 0., 1.]
    return result.tolist()


def try_sample_fast_fk(context, plan, start, count, fps):
    """Fill a supported root-only plan without moving the scene timeline."""
    from .fast_fk import sample_roots
    from mathutils import Matrix
    if context.scene.frame_current != start or context.scene.frame_subframe != 0.:
        return False
    sampled = sample_roots(context, plan, start, count)
    if sampled is None:
        return False
    staged = []
    for arm, name, _row, root, _source in plan[4]:
        matrices = sampled[(arm.as_pointer(), name)]
        keys = []
        for offset, matrix in enumerate(matrices):
            if root['mode'] == 'static' and offset > 0 and not root.get('control_events'):
                continue
            label = f"root {name} frame {start + offset}"
            if offset == 0:
                frame = root['initial_frame']
            else:
                world = Matrix(matrix.tolist())
                frame = _frame(_transport_rigid_rows(world, label), label)
            keys.append({'time_s': offset / float(fps),
                         'center_world_m': frame['translation_m'],
                         'rotation_world_wxyz': frame['quaternion_wxyz']})
        staged.append((root, keys))
    for root, keys in staged:
        root['keys'].extend(keys)
    return True


def sample_transport_bone_frame(scale_sources, anchors, roots, offset, fps, sample_frame, *, rest_cache=None):
    """Consume one already-evaluated frame inside the existing Transfer preflight.

    Preserve validation order and the exact initial-frame overrides. The
    request containers are transaction-owned and their Blender references
    must not survive a graph replacement, scene reload, or separate capture.
    """
    from ...models.bone_bindings import bone_frame_cache
    from .automatic_parent_anchors import sample_parent_track
    cache = {"rest": rest_cache} if rest_cache is not None else None
    with bone_frame_cache(cache):
        _validate_pose_scales_at_frame(scale_sources, sample_frame)
        for request in anchors:
            sample_parent_track(request, offset, fps,
                                request['anchors'][0]['parent_world_matrix_blender'],
                                sample_frame)
        for arm, bone_name, row, root, source_mode in roots:
            if root["mode"] == "static" and offset > 0 and not root.get("control_events"):
                continue
            if source_mode == "POSE":
                world = read_evaluated_bone_frame(arm, bone_name)
            else:
                proxy = arm.data.bones[bone_name].s1_bone_physics.proxy
                if proxy is None:
                    raise ValueError("BLENDER_BONE_INVALID: missing root proxy motion source")
                world = proxy.matrix_world
            label = f"root {bone_name} frame {sample_frame}"
            frame = root["initial_frame"] if offset == 0 else _frame(_transport_rigid_rows(world, label), label)
            root["keys"].append({"time_s": offset / float(fps),
                                  "center_world_m": frame["translation_m"],
                                  "rotation_world_wxyz": frame["quaternion_wxyz"]})


def prepare_transport_bones(context, state, fps, start_frame, *, cone_restoring_joint_ids=None,
                 mmd_automatic_channels=None):
    """Prepare a transaction-local plan at the evaluated solver start frame."""
    from ...models.bone_bindings import bone_frame_cache
    from ..utils import finish_encode_steps
    with bone_frame_cache():
        return finish_encode_steps(prepare_transport_bones_steps(
            context, state, fps, start_frame,
            cone_restoring_joint_ids=cone_restoring_joint_ids,
            mmd_automatic_channels=mmd_automatic_channels,
        ))


def prepare_transport_bones_steps(context, state, fps, start_frame, *, cone_restoring_joint_ids=None,
                 mmd_automatic_channels=None, chunked=False):
    """Chunked bone-plan preparation; the sync wrapper drives the same steps."""
    from ...models.bone_bindings import _collect_bindings_steps, collect_body_controls_contract
    from .automatic_parent_anchors import prepare_parent_track
    from ...models.restoring_curves import mmd_automatic_angular_channels
    source = yield from _collect_bindings_steps(
        context, project_author_pose=True, chunked=chunked)
    from ..cross_links import encode as encode_cross_links, collision_pairs
    cross_links = encode_cross_links(context, source['bindings'])
    cross_collision_pairs = collision_pairs(context, source['bindings'])
    if not source["bindings"]:
        return None
    scale_sources = yield from _pose_scale_sources_steps(context, chunked=chunked)
    if source.get("schema") != SCHEMA or source.get("coordinate_space") != "BLENDER_Z_UP":
        raise ValueError("BLENDER_BONE_INVALID: unsupported authoring schema/coordinates")
    if source.get("scene_unit_scale_m", 1.) != 1.:
        raise ValueError("BLENDER_BONE_INVALID: original mesh transport requires scene unit scale 1 for bones")
    if float(state.world_scaling) != 1.:
        raise ValueError("BLENDER_BONE_INVALID: native joint scenes require world scaling exactly 1")
    if chunked:
        yield ("Preparing bone plan: {done}/{total} steps", 1, 3)
    result = {"schema": SCHEMA, "armatures": deepcopy(source["armatures"]),
              "bindings": deepcopy(source["bindings"]), "start_frame": int(start_frame),
              "fps": float(fps), "world_scaling": 1.}
    if cross_links is not None:
        result['cross_links_v1'] = cross_links
    from .pmx_joints import encode as encode_pmx_joints
    pmx_joints = encode_pmx_joints(context, source['bindings'])
    if pmx_joints:
        result['pmx_joints_v1'] = pmx_joints
    if cross_collision_pairs:
        result['cross_link_collision_pairs_v1'] = cross_collision_pairs
    if 'bone_mass_intent_v1' in source:
        result['bone_mass_intent_v1']=deepcopy(source['bone_mass_intent_v1'])
    if chunked:
        yield ("Preparing bone plan: {done}/{total} steps", 2, 3)
    author_intent = collect_body_controls_contract(context)
    if author_intent['body_controls_v1']:
        result['body_controls_v1']=True
        result['body_controls_author_intent_v1'] = deepcopy(author_intent)
    if "collision_filter_v1" in source:
        result["collision_filter_v1"] = deepcopy(source["collision_filter_v1"])
    armatures = {a["armature_uuid"]: context.scene.objects.get(a["object_name"]) for a in source["armatures"]}
    # Blender RNA iteration is expensive in a deep rig. Preserve first
    # match semantics of the old UUID search, but index each armature once.
    # Plans remain invocation-local; no evaluated pose or index survives it.
    bone_index = {}
    physical_ids, rigid_ids, fem_control_ids = set(), set(), set()
    for arm_uuid, arm in armatures.items():
        if arm is None:
            continue
        arm_index = bone_index[arm_uuid] = {}
        for bone in arm.data.bones:
            settings = bone.s1_bone_physics
            arm_index.setdefault(settings.bone_uuid, bone)
            kind = settings.physical_model
            body_id = settings.body_uuid
            if kind == 'SOFT' and settings.root_control_events:
                fem_control_ids.add(body_id)
            if settings.enabled and kind in ('RIGID', 'SOFT'):
                physical_ids.add(body_id)
                if kind == 'RIGID':
                    rigid_ids.add(body_id)
    fem_event_scene = any(r.get('enabled') and r['body_uuid'] in fem_control_ids
                          for r in result['bindings'])
    roots = []
    sampled_auto_anchors = {}
    total_bindings = max(1, len(result["bindings"]))
    for done_binding, row in enumerate(result["bindings"], start=1):
        _frame(row["bone_world_matrix_blender"], row["bone_name"])
        _frame(row["proxy_world_matrix_blender"], row["bone_name"] + " proxy")
        arm = armatures[row["armature_uuid"]]
        if arm is None or arm.s1_armature_uuid != row["armature_uuid"]:
            raise ValueError("BLENDER_BONE_INVALID: armature UUID cannot be resolved")
        bone = bone_index[row["armature_uuid"]].get(row["bone_uuid"])
        if bone is None:
            raise ValueError("BLENDER_BONE_INVALID: root bone UUID cannot be resolved")
        has_joint = bool(row.get('parent_body_uuid') or row.get('automatic_parent_anchor_v1'))
        settings = bone.s1_bone_physics
        if (cone_restoring_joint_ids is not None and has_joint
                and settings.angular_restoring_mode == 'CONE'):
            cone_restoring_joint_ids.add(row['joint_uuid'])
        if mmd_automatic_channels is not None and has_joint:
            mmd_automatic_channels.extend((row['joint_uuid'], channel)
                                          for channel in mmd_automatic_angular_channels(settings))
        drives = _drives(settings, start_frame, fps) if has_joint else None
        if drives:
            if any('angular_hard_hinge_v1' in r['physics'] or 'joint_d6_hard_v1' in r['physics'] for r in result['bindings']):
                raise ValueError('Hard joints cannot be combined with angular drive channels')
            row['physics']['angular_drives_v1'] = drives
        _select_joint_coordinate_model(row, physical_ids, rigid_ids)
        anchor = row.get('automatic_parent_anchor_v1')
        if anchor is not None:
            cache_key = anchor['anchor_body_uuid']
            if cache_key not in sampled_auto_anchors:
                sampled_auto_anchors[cache_key] = prepare_parent_track(arm, anchor['parent_bone_name'])
            sampled_auto_anchors[cache_key].setdefault('anchors', []).append(anchor)
        mode = row["root_mode"]
        events = _root_events(bone.s1_bone_physics, start_frame, fps)
        if mode == "FREE" and not events:
            if chunked:
                yield ("Preparing bone roots: {done}/{total} bones", done_binding, total_bindings)
            continue
        if mode not in ("KINEMATIC", "STATIC", "FREE"):
            raise ValueError("BLENDER_BONE_INVALID: unsupported root mode %s" % (mode,))
        source_mode = getattr(bone.s1_bone_physics, "root_motion_source", "POSE")
        if source_mode not in ("POSE", "OBJECT"):
            raise ValueError("BLENDER_BONE_INVALID: unsupported root motion source %s" % (source_mode,))
        initial = _frame(row["bone_world_matrix_blender"] if source_mode == "POSE" else row["proxy_world_matrix_blender"], "root initial")
        root = {"body_uuid": row["body_uuid"], "mode": "dynamic" if mode == "FREE" else mode.lower(), "authoring": "object_world_trs",
                "initial_frame": initial, "keys": []}
        if events:
            root["control_events"] = events
        row["root_motion"] = root
        if bone.s1_bone_physics.physical_model == "SOFT":
            row['fem_root_control_events_v1' if fem_event_scene else 'fem_root_control_v1'] = True
        if result.get('body_controls_v1'):
            row['root_motion_source'] = source_mode
        roots.append((arm, bone.name, row, root, source_mode))
        if chunked:
            yield ("Preparing bone roots: {done}/{total} bones", done_binding, total_bindings)
    if sampled_auto_anchors and int(state.frame_count) < 2:
        raise ValueError("BLENDER_BONE_INVALID: automatic parent follow requires at least two sampled frames")
    _merge_per_armature_collision_exclusions(context, state, result)
    if bool(getattr(state, "mmd_exempt_initial_overlap", False)):
        if chunked:
            yield ("Applying initial overlap exemptions...", 0, 1)
        from .mmd_overlap_exempt import apply_mmd_initial_overlap_exemptions
        apply_mmd_initial_overlap_exemptions(context, state, result, bone_index)
        if chunked:
            yield ("Initial overlap exemptions checked", 1, 1)
    _exempt_permanently_fixed_pairs(result)
    if chunked:
        yield ("Bone plan ready", 1, 1)
    return result, bone_index, tuple(scale_sources), sampled_auto_anchors, roots


def _merge_per_armature_collision_exclusions(context, state, result):
    """Merge per-armature overflow exclusions before overlap/fixed-pair overlays."""
    if not bool(getattr(state, "collision_groups_per_armature", False)):
        return
    from ...models.bone_collision import collect_per_armature_excluded_pairs
    extra = collect_per_armature_excluded_pairs(context)
    if not extra:
        return
    from .mmd_overlap_exempt import MAX_COLLISION_PAIRS
    merged = set()
    for pair in result.get("cross_link_collision_pairs_v1") or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] != pair[1]:
            a, b = pair[0], pair[1]
            merged.add((a, b) if a < b else (b, a))
    for pair in extra:
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] != pair[1]:
            a, b = pair[0], pair[1]
            merged.add((a, b) if a < b else (b, a))
    if len(merged) > MAX_COLLISION_PAIRS:
        raise ValueError(
            f"碰撞组仅在各自骨架内生效：合入溢出排除对后共 {len(merged)} 对，"
            f"超过求解器碰撞排除对上限 {MAX_COLLISION_PAIRS}；已拒绝传输，"
            "请合并空闲碰撞组层、减少单角色无效过滤对，或关闭该开关"
        )
    result["cross_link_collision_pairs_v1"] = [[a, b] for a, b in sorted(merged)]


def _exempt_permanently_fixed_pairs(result):
    """Exempt permanently KINEMATIC/STATIC bone body pairs from colliding with each other.

    Two prescribed rigid bodies cannot yield to IPC contact barriers; letting
    their animated meshes collide causes Zeno CCD stalling (toi -> 1e-6).
    Dynamic-vs-kinematic and dynamic-vs-dynamic contacts remain 100% untouched.
    Reads ``collision_filter_v1["objects"]`` using the exact symmetric group/mask
    rule, and refuses incomplete transport if the exclusion table would exceed
    ``MAX_COLLISION_PAIRS``.
    """
    from .mmd_overlap_exempt import MAX_COLLISION_PAIRS, _pack_collision_filter
    fixed_set = set()
    for row in result.get("bindings") or ():
        if not row.get("enabled"):
            continue
        if (row.get("root_mode") in ("KINEMATIC", "STATIC")
                and not (row.get("root_motion") or {}).get("control_events")):
            uid = row.get("body_uuid")
            if isinstance(uid, str) and uid:
                fixed_set.add(uid)
    if len(fixed_set) < 2:
        return
    fixed_uuids = sorted(fixed_set)
    cf_raw = result.get("collision_filter_v1")
    if isinstance(cf_raw, dict) and isinstance(cf_raw.get("objects"), dict):
        cf_objects = cf_raw["objects"]
    elif isinstance(cf_raw, dict) and "objects" not in cf_raw:
        cf_objects = cf_raw
    else:
        cf_objects = {}
    packed = {}
    for uid in fixed_uuids:
        rec = cf_objects.get(uid)
        p = _pack_collision_filter(rec) if isinstance(rec, dict) else 0
        packed[uid] = 0xFFFFFFFF if p == 0 else p
    existing = set()
    for pair in result.get("cross_link_collision_pairs_v1") or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = pair[0], pair[1]
            if a != b:
                existing.add((a, b) if a < b else (b, a))
    new_pairs = []
    for i in range(len(fixed_uuids)):
        u1 = fixed_uuids[i]
        p1 = packed[u1]
        g1, m1 = p1 & 0xFFFF, (p1 >> 16) & 0xFFFF
        for j in range(i + 1, len(fixed_uuids)):
            u2 = fixed_uuids[j]
            p2 = packed[u2]
            if not ((g1 & ((p2 >> 16) & 0xFFFF)) and ((p2 & 0xFFFF) & m1)):
                continue
            key = (u1, u2)
            if key not in existing:
                new_pairs.append(key)
    total = len(existing) + len(new_pairs)
    if total > MAX_COLLISION_PAIRS:
        raise ValueError(
            f"永久运动学/静态刚体互撞自动豁免后碰撞排除对数 ({total}) 超过协议上限 {MAX_COLLISION_PAIRS}，"
            "已拒绝不完整传输；请先通过碰撞组隔离运动学刚体层"
        )
    if new_pairs:
        existing.update(new_pairs)
        result["cross_link_collision_pairs_v1"] = [[a, b] for a, b in sorted(existing)]


def finish_transport_bones(plan):
    from .automatic_parent_anchors import finish_parent_track
    result, bone_index, _, sampled_auto_anchors, _ = plan
    for request in sampled_auto_anchors.values():
        key, value = finish_parent_track(request, request['anchors'][0]['parent_world_matrix_blender'])
        for anchor in request['anchors']:
            anchor[key] = deepcopy(value)
    # Author-only intent; installers remove it before the unchanged native wire.
    by_body={row['body_uuid']:row for row in result['bindings']}
    def _is_permanently_fixed(row):
        return (row is not None
                and row.get('root_mode') in ('KINEMATIC','STATIC')
                and not (row.get('root_motion') or {}).get('control_events'))
    def _parent_permanently_fixed(row):
        parent_id=row.get('parent_body_uuid')
        if parent_id:
            return _is_permanently_fixed(by_body.get(parent_id))
        anchor=row.get('automatic_parent_anchor_v1')
        if isinstance(anchor,dict):
            if 'physical_ancestor_bridge_v1' in anchor:
                anc_id=anchor['physical_ancestor_bridge_v1'].get('ancestor_body_uuid')
                return _is_permanently_fixed(by_body.get(anc_id))
            if 'root_motion' in anchor:
                return not (anchor['root_motion'] or {}).get('control_events')
        return False
    limit_intent=[]
    for row in result['bindings']:
        if not (row.get('parent_body_uuid') or row.get('automatic_parent_anchor_v1')):continue
        if _is_permanently_fixed(row) and _parent_permanently_fixed(row):continue
        bone=bone_index[row['armature_uuid']][row['bone_uuid']]
        settings=bone.s1_bone_physics
        if settings.soft_limit_policy!='AUTO_INERTIA' or not (any(settings.soft_limits_enabled) or settings.soft_limit_mode=='CONE'):continue
        if settings.joint_mode not in {'SOFT','BALL_FIXED'}:raise ValueError('SOFT_LIMIT_AUTO_UNSUPPORTED: compliant joint required')
        frequency=float(settings.soft_limit_frequency_hz);strength=float(settings.soft_limit_strength)
        if not math.isfinite(frequency) or frequency<=0 or not math.isfinite(strength) or strength<0:
            raise ValueError('SOFT_LIMIT_AUTO_INVALID: finite positive frequency/nonnegative strength required')
        cone=settings.soft_limit_mode=='CONE'
        flags=[bool(v) for v in settings.soft_limits_enabled]
        if cone:flags[1:]=[False,False]
        spec=dict(joint_uuid=row['joint_uuid'],frequency_hz=frequency,strength=strength,enabled_axes=flags)
        if cone:spec['swing_cone']=True
        limit_intent.append(spec)
    if limit_intent:result['soft_limit_auto_v1']={'version':1,'joints':limit_intent}
    return result


def has_sampled_bone_motion(anchors, roots):
    return bool(anchors) or any(root[3]["mode"] != "static" or root[3].get("control_events")
                                for root in roots)


def encode_bones_steps(context, state, fps, start_frame, *, cone_restoring_joint_ids=None,
                 mmd_automatic_channels=None):
    """Capture authoring at start and root motion at the original frame times."""
    plan = prepare_transport_bones(
        context, state, fps, start_frame,
        cone_restoring_joint_ids=cone_restoring_joint_ids,
        mmd_automatic_channels=mmd_automatic_channels,
    )
    if plan is None:
        return None
    return (yield from sample_prepared_bones_steps(context, state, fps, start_frame, plan))


def sample_prepared_bones_steps(context, state, fps, start_frame, plan, *, chunked=False):
    _, _, scale_sources, anchors, roots = plan
    needs_motion_samples = has_sampled_bone_motion(anchors, roots)
    frame_count = int(state.frame_count)
    if roots and not needs_motion_samples:
        sample_transport_bone_frame(scale_sources, anchors.values(), roots, 0, fps, start_frame)
        return finish_transport_bones(plan)
    if needs_motion_samples:
        if try_sample_fast_fk(context, plan, start_frame, frame_count, fps):
            if chunked:
                yield ("Sampling bone motion: {done}/{total} frames", frame_count, frame_count)
            return finish_transport_bones(plan)
        static_roots, static_anchors = _plan_sampling_static_sets(plan)
        all_root_ids = {id(root) for _arm, _bone, _row, root, _mode in roots}
        all_anchor_ids = {id(request) for request in anchors.values()}
        scale_static = _scale_sources_scale_static_proof(scale_sources)
        sample_scales = () if scale_static else scale_sources
        all_static = (all_root_ids <= static_roots
                      and all_anchor_ids <= static_anchors
                      and (scale_static
                           or _scale_sources_worlds_static_proof(scale_sources)))
        if all_static:
            # Proven time-invariant pose: sample the start frame once, then
            # replicate its constant keys in memory. No further frame_set or
            # graph evaluation; the output keys match a per-frame walk exactly.
            sample_transport_bone_frame(sample_scales, anchors.values(), roots, 0, fps, start_frame)
            _fill_constant_keys(plan, frame_count, fps)
            if chunked:
                yield ("Sampling bone motion: {done}/{total} frames", frame_count, frame_count)
            return finish_transport_bones(plan)
        from ..frame_time import set_scene_frame
        from .sampling_scope import IsolationBudget, needs_view_layer_update, sampling_fast_scope
        scene = context.scene
        previous, subframe = scene.frame_current, scene.frame_subframe
        rest_cache = {}
        isolation_budget = IsolationBudget()
        dynamic_anchors = [request for request in anchors.values()
                           if id(request) not in static_anchors]
        dynamic_roots = [entry for entry in roots if id(entry[3]) not in static_roots]
        try:
            for offset in range(frame_count):
                sample_frame = start_frame + offset
                if chunked:
                    yield ("Sampling bone motion: {done}/{total} frames", offset, frame_count)
                # Transfer and Run must evaluate every frame in exactly the same
                # isolation scope: display modifiers are hidden only around
                # this single evaluated frame and restored immediately after.
                with sampling_fast_scope(context, isolate_display=True, isolation_budget=isolation_budget):
                    scene.frame_set(sample_frame)
                    if needs_view_layer_update():
                        context.view_layer.update()
                    active_rest_cache = rest_cache if _known_scale_validation_handlers(scene) else None
                    if offset == 0:
                        sample_transport_bone_frame(
                            sample_scales, anchors.values(), roots, 0, fps,
                            sample_frame, rest_cache=active_rest_cache)
                    else:
                        sample_transport_bone_frame(
                            sample_scales, dynamic_anchors, dynamic_roots,
                            offset, fps, sample_frame, rest_cache=active_rest_cache)
                if chunked:
                    yield ("Sampling bone motion: {done}/{total} frames", offset + 1, frame_count)
            _fill_constant_keys(plan, frame_count, fps,
                                only_roots=static_roots, only_anchors=static_anchors)
        finally:
            set_scene_frame(scene, previous, subframe)
            context.view_layer.update()
    return finish_transport_bones(plan)


def encode_bones(context, state, fps, start_frame, **options):
    from ..utils import finish_encode_steps
    return finish_encode_steps(encode_bones_steps(context, state, fps, start_frame, **options))

