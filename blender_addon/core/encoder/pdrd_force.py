"""Encode authored PDRD object force drives in Blender coordinates."""
from math import isfinite

from ..uuid_registry import resolve_assigned
from .pdrd_reference import resolve_reference

KEY = "pdrd-object-force-v1"


def _curves(assigned, scene, start_frame, frame_count):
    from .pdrd_animation import _action_curves
    animation = scene.animation_data
    if animation is None:
        return None
    paths = [assigned.path_from_id("pdrd_force_vector"), assigned.path_from_id("pdrd_torque_vector")]
    from .pdrd_animation import _active_curves
    if any(strip is not None and curve.data_path in paths for curve, strip in _active_curves(animation, start_frame, start_frame + frame_count - 1)):
        raise ValueError("Force Drive curves in NLA are not supported; use the active action")
    result = [None] * 6
    end = start_frame + frame_count
    for curve in _action_curves(animation.action, getattr(animation, "action_slot", None)):
        if curve.mute or curve.data_path not in paths:
            continue
        if any(not modifier.mute for modifier in curve.modifiers):
            raise ValueError("Force Drive F-curve modifiers are unsupported; bake them to continuous keys")
        if curve.sampled_points:
            raise ValueError("Force Drive sampled F-curves are unsupported; convert samples to keyframes")
        if not curve.keyframe_points:
            continue
        axis = paths.index(curve.data_path) * 3 + curve.array_index
        keys = list(curve.keyframe_points)
        times = {float(start_frame), float(end)}
        times.update(float(k.co.x) for k in keys if start_frame <= k.co.x <= end)
        # Refine against three interior evaluations; bound work for pathological curves.
        def refine(a, b, depth=0):
            va, vb = float(curve.evaluate(a)), float(curve.evaluate(b))
            probes = [(a + (b-a)*f, f) for f in (0.25, 0.5, 0.75)]
            scale = max(1.0, abs(va), abs(vb))
            if any(abs(float(curve.evaluate(t)) - (va + (vb-va)*f)) > 1e-4*scale for t, f in probes):
                if depth >= 16:
                    raise ValueError("Force Drive curve cannot be sampled to tolerance; bake the curve")
                mid = (a+b)*0.5
                times.add(mid)
                refine(a, mid, depth+1)
                refine(mid, b, depth+1)
        boundaries = sorted(times)
        for a, b in zip(boundaries, boundaries[1:]):
            # A constant segment has an explicit discontinuity at its next key.
            segment = next((keys[i] for i in range(len(keys)-1) if keys[i].co.x <= a and b <= keys[i+1].co.x), None)
            if segment is None or segment.interpolation != "CONSTANT":
                refine(a, b)
        jumps = {float(keys[i + 1].co.x): float(keys[i].co.y)
                 for i in range(len(keys) - 1) if keys[i].interpolation == "CONSTANT"}
        samples = []
        for t in sorted(times):
            value = float(curve.evaluate(t))
            sample = [t - start_frame, value]
            if t in jumps and jumps[t] != value:
                sample.append(jumps[t])
            samples.append(sample)
        result[axis] = samples
    return result if any(x is not None for x in result) else None


def encode(groups, start_frame, scene=None, frame_count=1, *, depsgraph=None, preview=False):
    result = {}
    for group in groups:
        if group.object_type != "PDRD":
            continue
        for assigned in group.assigned_objects:
            if not assigned.included or assigned.pdrd_motion_mode != "FORCE":
                continue
            obj = resolve_assigned(assigned)
            if obj is None:
                raise ValueError(f"Force Drive object '{assigned.name}' is missing")
            if assigned.uuid in result:
                raise ValueError(f"Force Drive object '{assigned.name}' has a duplicate UUID")
            start, end = int(assigned.pdrd_force_frame_start), int(assigned.pdrd_force_frame_end)
            if start > end:
                raise ValueError(f"Force Drive on '{obj.name}': start frame exceeds end frame")
            force = [float(x) for x in assigned.pdrd_force_vector]
            torque = [float(x) for x in assigned.pdrd_torque_vector]
            rotation = [float(x) for x in obj.matrix_world.to_quaternion()]
            if not all(isfinite(x) for x in force + torque + rotation):
                raise ValueError(f"Force Drive on '{obj.name}': values must be finite")
            curves = _curves(assigned, scene, start_frame, frame_count) if scene is not None else None
            result[assigned.uuid] = {
                "space": assigned.pdrd_force_basis,
                "force_n": force,
                "torque_nm": torque,
                "start_frame_offset": start - start_frame,
                "end_frame_offset": end - start_frame,
                "rest_rotation_world_wxyz": rotation,
            }
            if assigned.pdrd_force_basis == "REFERENCE":
                reference = resolve_reference(groups, assigned, obj, required=True)
                if reference.body_uuid:
                    result[assigned.uuid]["reference_body_uuid"] = reference.body_uuid
                    if not preview:
                        _, rotation = reference.sample(depsgraph)
                        result[assigned.uuid]["reference_rotation_world_wxyz"] = list(rotation)
                else:
                    result[assigned.uuid]["reference_frame_id"] = reference.key
            if curves is not None:
                result[assigned.uuid]["curves"] = curves
    return result
