"""Conservative F-Curve pre-read for simple pose-only transport roots."""
from __future__ import annotations

import numpy as np


def sample_roots(context, plan, start, count):
    """Return root world matrices by offset, or None when evaluation is needed."""
    from .bones import _action_curves, _known_scale_validation_handlers
    from ...models.bone_bindings import bone_world_matrix

    _result, _frames, scales, anchors, roots = plan
    if (count < 1 or not roots or anchors or scales or not _known_scale_validation_handlers(context.scene)
            or any(source != 'POSE' for _arm, _name, _row, _root, source in roots)):
        return None
    by_arm = {}
    for arm, name, _row, _root, _source in roots:
        by_arm.setdefault(arm, set()).add(name)
    output = {}
    for arm, names in by_arm.items():
        if arm.parent or arm.constraints or arm.data.animation_data:
            return None
        ad = arm.animation_data
        if (ad is None or ad.action is None or ad.drivers or ad.nla_tracks
                or ad.use_tweak_mode or ad.action_blend_type != 'REPLACE'
                or ad.action_influence != 1.0 or ad.action_extrapolation != 'HOLD'):
            return None
        action = ad.action
        layers = getattr(action, 'layers', ())
        if len(layers) > 1 or any(len(layer.strips) != 1 for layer in layers):
            return None
        if getattr(action, 'is_action_layered', False) and getattr(ad, 'action_slot', None) is None:
            return None
        from ...models.bone_bindings import _rest_frame_for_drift
        pose_bones = list(arm.pose.bones)
        if any(pb.constraints for pb in pose_bones):
            return None
        chain = {}
        for name in names:
            pb = arm.pose.bones.get(name)
            if pb is None:
                return None
            while pb is not None and pb.name not in chain:
                b = pb.bone
                rest_info = _rest_frame_for_drift(b.matrix_local)
                if rest_info is None or rest_info[1] > 5.e-7:
                    return None
                if (pb.rotation_mode != 'XYZ' or b.use_connect or not b.use_local_location
                        or not b.use_inherit_rotation or b.inherit_scale != 'FULL'
                        or any(abs(float(x) - 1.) > 1.e-7 for x in pb.scale)):
                    return None
                chain[pb.name] = pb
                pb = pb.parent
        ordered = sorted(chain.values(), key=lambda pb: len(pb.parent_recursive))
        translated_chain = any(pb.parent is not None for pb in ordered)
        if translated_chain and any(len(pb.parent_recursive) >= 3 for pb in ordered):
            return None
        paths = {}
        values = {}
        for pb in ordered:
            for field in ('location', 'rotation_euler'):
                path = pb.path_from_id(field)
                paths[path] = (pb.name, field)
                values[(pb.name, field)] = np.tile(np.asarray(getattr(pb, field), dtype=np.float64), (count, 1))
        used = set()
        for curve in _action_curves(action, getattr(ad, 'action_slot', None)):
            if curve.mute:
                continue
            if curve.group is not None and curve.group.mute:
                return None
            target = paths.get(curve.data_path)
            if target is None or not 0 <= curve.array_index < 3 or curve.modifiers:
                return None
            key = (curve.data_path, curve.array_index)
            if key in used:
                return None
            used.add(key)
            values[target][:, curve.array_index] = [curve.evaluate(start + i) for i in range(count)]
        world = np.asarray(arm.matrix_world, dtype=np.float64)
        if (not np.isfinite(world).all() or
                not np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1.e-7, rtol=0.) or
                abs(np.linalg.det(world[:3, :3]) - 1.) > 1.e-7):
            return None
        if translated_chain:
            # With depth <= 3 and each rest/pose component <= 0.1, the
            # absolute coordinate stays <= 0.4. Fewer than ten float32
            # additions each round by at most 2**-25 in this range, keeping
            # the accumulated error below 3e-7, before wire conversion.
            # All other chains use Depsgraph.
            if not np.array_equal(world, np.eye(4)):
                return None
            for pb in ordered:
                rest = np.asarray(pb.bone.matrix_local, dtype=np.float64)
                loc = values[(pb.name, 'location')]
                rot = values[(pb.name, 'rotation_euler')]
                if (any(float(value) != 1. for value in pb.scale)
                        or not np.isfinite(pb.bone.head).all()
                        or not np.isfinite(pb.bone.tail).all()
                        or max(abs(float(v)) for v in (*pb.bone.head, *pb.bone.tail)) > 0.1
                        or not np.isfinite(pb.bone.length) or pb.bone.length > 0.1
                        or not np.array_equal(rest[:3, :3], np.eye(3))
                        or not np.isfinite(rest).all()
                        or np.max(np.abs(rest[:3, 3])) > 0.1
                        or not np.isfinite(loc).all()
                        or np.max(np.abs(loc)) > 0.1
                        or not np.isfinite(rot).all()
                        or np.any(rot != 0.)):
                    return None
            offsets = {}
            for pb in ordered:
                parent_offset = offsets[pb.parent.name] if pb.parent else 0.
                offsets[pb.name] = parent_offset + values[(pb.name, 'location')]
            for name in names:
                result = np.tile(np.eye(4), (count, 1, 1))
                result[:, :3, 3] = (np.asarray(arm.data.bones[name].matrix_local.translation)
                                      + offsets[name])
                actual = np.asarray(bone_world_matrix(arm, arm.data.bones[name]), dtype=np.float64)
                if not np.allclose(actual, result[0], atol=5.e-7, rtol=0.):
                    return None
                output[(arm.as_pointer(), name)] = result
            continue
        # Use Blender's own conversion operation for pose composition. This
        # keeps its float32 parent and inheritance semantics while the F-Curve
        # values are still read without moving or evaluating the timeline.
        from mathutils import Euler, Matrix, Vector
        from ...models.bone_bindings import similarity_frame_scale, rigid_matrix
        world_frame, _ = similarity_frame_scale(arm.matrix_world, arm.name)
        result_by_name = {name: [] for name in names}
        for offset in range(count):
            matrices = {}
            for pb in ordered:
                loc = values[(pb.name, 'location')][offset]
                rot = values[(pb.name, 'rotation_euler')][offset]
                if not np.isfinite(loc).all() or not np.isfinite(rot).all():
                    return None
                basis = Matrix.LocRotScale(Vector(loc), Euler(rot, 'XYZ'), None)
                bone = pb.bone
                matrices[pb.name] = bone.convert_local_to_pose(basis, bone.matrix_local)
            for name in names:
                pose = matrices[name]
                pose_frame, _ = similarity_frame_scale(pose, name)
                rotation = (world_frame.to_quaternion() @ pose_frame.to_quaternion()).normalized()
                frame = rotation.to_matrix().to_4x4()
                frame.translation = arm.matrix_world @ pose.translation
                result_by_name[name].append(np.asarray(rigid_matrix(frame, name), dtype=np.float64))
        for name in names:
            result = np.asarray(result_by_name[name])
            if not np.isfinite(result).all():
                return None
            actual = np.asarray(bone_world_matrix(arm, arm.data.bones[name]), dtype=np.float64)
            if not np.allclose(actual, result[0], atol=5.e-7, rtol=0.):
                return None
            output[(arm.as_pointer(), name)] = result
    return output
