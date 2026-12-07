"""Capture the authored scalar transform channels of dynamic PDRD bodies."""

from math import ceil, floor, isfinite

from mathutils import Matrix, Quaternion  # pyright: ignore

from ..frame_time import set_scene_frame
from .pdrd_reference import ReferencePlan, resolve_reference
from ..transform import zup_to_yup
from ..uuid_registry import resolve_assigned
from ..utils import _may_move


CHANNELS_KEY = "pdrd-animation-channels"
SPRING_KEY = "pdrd-object-spring-v1"
WORLD_SCALING_KEY = "pdrd-animation-world-scaling"
EULER_ORDERS = frozenset(("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"))
# Match the Blender curve in physical length units and radians between output
# frames. The relative term covers the precision of Blender's float RNA.
_LOCATION_TOLERANCE_M = 1e-4
_ROTATION_TOLERANCE_RAD = 1e-4
_MIN_INTERVAL_FRAMES = 2 ** -14
_TRANSFORM_PATHS = frozenset((
    "location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle",
    "rotation_mode", "scale", "delta_location", "delta_rotation_euler",
    "delta_rotation_quaternion", "delta_scale", "matrix_parent_inverse",
))


def _action_curves(action, slot):
    if action is None:
        return
    if getattr(action, "is_action_layered", bool(getattr(action, "layers", ()))):
        if slot is not None:
            for layer in action.layers:
                for strip in layer.strips:
                    channelbag = getattr(strip, "channelbag", None)
                    bag = channelbag(slot) if channelbag is not None else None
                    if bag is not None:
                        yield from bag.fcurves
        return
    yield from getattr(action, "fcurves", ())


def _zero_influence(strip):
    if not strip.use_animated_influence:
        # Without animated influence Blender computes weight from the strip
        # and blend timing; the RNA value alone can be zero on a live clip.
        return False
    for curve in strip.fcurves:
        if curve.data_path != "influence" or curve.mute:
            continue
        points = curve.keyframe_points
        if points and not curve.modifiers:
            if len(points) == 1:
                return points[0].co.y <= 0.0
            return all(max(point.co.y, point.handle_left.y, point.handle_right.y) <= 0.0
                       for point in points) and curve.extrapolation == "CONSTANT"
        return False
    return strip.influence <= 0.0


def _nla_curves(strips, start, end):
    for strip in strips:
        if strip.mute or _zero_influence(strip):
            continue
        if start > strip.frame_end and strip.extrapolation == "NOTHING":
            continue
        if end < strip.frame_start and strip.extrapolation != "HOLD":
            continue
        if strip.type == "META":
            yield from _nla_curves(strip.strips, start, end)
        elif strip.type == "CLIP":
            for curve in _action_curves(strip.action, getattr(strip, "action_slot", None)):
                yield curve, strip


def _active_curves(animation, start, end):
    tracks = [track for track in animation.nla_tracks if not track.mute] if animation.use_nla else []
    solo = [track for track in tracks if track.is_solo]
    if not solo and (not tracks or animation.action_influence != 0.0):
        for curve in _action_curves(animation.action, getattr(animation, "action_slot", None)):
            yield curve, None
    for track in solo or tracks:
        yield from _nla_curves(track.strips, start, end)


def _fail(obj, reason):
    raise ValueError(f"PDRD Animation Mode on '{obj.name}': {reason}")


def _source_key_times(keys, strip, start, end):
    if strip is None:
        yield from (key for key in keys if start <= key <= end)
        return
    first, last = max(start, strip.frame_start), min(end, strip.frame_end)
    if first > last:
        return
    action_start, action_end = strip.action_frame_start, strip.action_frame_end
    period = (action_end - action_start) * strip.scale
    if period <= 0.0:
        return
    for key in keys:
        if not action_start <= key <= action_end:
            continue
        delta = (action_end - key) if strip.use_reverse else (key - action_start)
        base = strip.frame_start + delta * strip.scale
        min_repeat = max(0, ceil((first - base) / period))
        max_repeat = floor((last - base) / period)
        for repeat in range(min_repeat, max_repeat + 1):
            yield float(base + repeat * period)


def _constant_jumps(points):
    return (point.co.x for previous, point in zip(points, points[1:])
            if previous.interpolation == "CONSTANT" and previous.co.y != point.co.y)


def _key_times(obj, curve, strip, start, end):
    if any(not modifier.mute for modifier in curve.modifiers):
        _fail(obj, "transform F-curve modifiers are unsupported. Bake them to continuous keys")
    points = list(curve.keyframe_points)
    if any(point.interpolation == "ELASTIC" for point in points[:-1]):
        _fail(obj, "Elastic interpolation is unsupported. Bake it to continuous keys")
    if strip is not None:
        if strip.use_animated_time:
            _fail(obj, "animated NLA strip time is unsupported. Bake it to continuous keys")
        if strip.use_animated_influence:
            for weight in strip.fcurves:
                if weight.data_path == "influence" and not weight.mute:
                    if (any(not modifier.mute for modifier in weight.modifiers)
                            or any(point.interpolation == "ELASTIC" for point in weight.keyframe_points)):
                        _fail(obj, "oscillating NLA influence is unsupported. Bake it to continuous keys")
                    weights = list(weight.keyframe_points)
                    for jump in _constant_jumps(weights):
                        if start < jump <= end:
                            _fail(obj, f"discontinuous NLA influence at Blender frame {jump:g}. "
                                       "Use continuous influence curves.")
                    yield from (float(point.co.x) for point in weights if start <= point.co.x <= end)

    for jump in _source_key_times(_constant_jumps(points), strip, start, end):
        in_range = start <= jump < end if strip is not None and strip.use_reverse else start < jump <= end
        if in_range:
            _fail(obj, f"discontinuous CONSTANT key at Blender frame {jump:g}. "
                       "Use continuous transform interpolation")

    keys = (point.co.x for point in points)
    yield from _source_key_times(keys, strip, start, end)
    # The evaluator handles blend and extrapolation at each scheduled instant.
    if strip is not None:
        for boundary in (strip.frame_start, strip.frame_end):
            if start <= boundary <= end:
                yield float(boundary)


def _keyed_channels(obj, start, end):
    animation = obj.animation_data
    if animation is None:
        return 0, 0, ()
    channels = {}
    keyed = []
    for curve, strip in _active_curves(animation, start, end):
        if (curve.mute or (curve.group is not None and curve.group.mute)
                or not curve.keyframe_points or curve.data_path not in _TRANSFORM_PATHS):
            continue
        channels[curve.data_path] = channels.get(curve.data_path, 0) | (1 << curve.array_index)
        keyed.append((curve, strip))

    mode = obj.rotation_mode
    rotation_path = (
        "rotation_quaternion" if mode == "QUATERNION" else
        "rotation_axis_angle" if mode == "AXIS_ANGLE" else "rotation_euler"
    )
    if channels.get("rotation_mode"):
        _fail(obj, "animated rotation mode is unsupported")
    if mode not in EULER_ORDERS and channels.get(rotation_path):
        _fail(obj, "keyed quaternion or axis-angle rotation requires an Euler rotation mode")
    translation_mask = channels.get("location", 0)
    rotation_mask = channels.get("rotation_euler", 0) if mode in EULER_ORDERS else 0
    if translation_mask or rotation_mask:
        if animation.use_tweak_mode:
            _fail(obj, "exit NLA Tweak Mode before encoding")
        if any(name == "scale" or name.startswith("delta_") or name == "matrix_parent_inverse"
               for name in channels):
            _fail(obj, "keyed scale, delta transforms or parent inverse are unsupported")
        if any(not fc.mute and fc.data_path in _TRANSFORM_PATHS for fc in animation.drivers):
            _fail(obj, "object transform drivers are unsupported")
    times = {time for curve, strip in keyed
             if curve.data_path == "location"
             or (rotation_mask and curve.data_path == "rotation_euler")
             for time in _key_times(obj, curve, strip, start, end)}
    return translation_mask, rotation_mask, times


def _reference(obj, reference):
    if any(not item.mute for item in obj.constraints):
        _fail(obj, "object transform constraints are unsupported")
    if obj.rigid_body is not None:
        _fail(obj, "remove the Blender Rigid Body component before using PPF Animation Mode")
    if obj.parent is None:
        matrix = Matrix.Identity(4)
    else:
        if obj.parent_type != "OBJECT" or (obj.parent.original != (reference.obj if reference else None) and _may_move(obj.parent.original)):
            _fail(obj, "the parent reference must be a static Object parent")
        ancestor = obj.parent
        while ancestor is not None:
            if ancestor.rigid_body is not None or (ancestor.parent and ancestor.parent_type != "OBJECT"):
                _fail(obj, "the parent reference must be a static Object parent")
            ancestor = ancestor.parent
        matrix = obj.parent.matrix_world @ obj.matrix_parent_inverse

    solver_matrix = zup_to_yup() @ matrix
    origin, orientation, scale = solver_matrix.decompose()
    uniform = sum(scale) / 3.0
    rebuilt = Matrix.LocRotScale(origin, orientation, (uniform,) * 3)
    if (not isfinite(uniform) or uniform <= 0.0
            or not all(isfinite(value) for row in solver_matrix for value in row)
            or max(abs(solver_matrix[i][j] - rebuilt[i][j])
                   for i in range(3) for j in range(3)) > uniform * 1e-5):
        _fail(obj, "the parent reference must have positive uniform scale and no shear")
    return list(origin), list(orientation), uniform


def _local_channels(obj, order, uniform):
    if (obj.delta_location.length_squared > 1e-12
            or any(abs(value - 1.0) > 1e-6 for value in obj.delta_scale)
            or sum(value * value for value in obj.delta_rotation_euler) > 1e-12
            or sum(value * value for value in obj.delta_rotation_quaternion[1:]) > 1e-12):
        _fail(obj, "reset delta transforms before using Animation Mode")
    mode = obj.rotation_mode
    if mode == "QUATERNION":
        euler = obj.rotation_quaternion.to_euler(order)
    elif mode == "AXIS_ANGLE":
        euler = obj.rotation_axis_angle
        euler = Quaternion(euler[1:], euler[0]).to_euler(order)
    else:
        euler = obj.rotation_euler
    return [float(value) * uniform for value in obj.location], list(euler)


def _read_current_samples(context, bodies, frame, initial, depsgraph):
    samples = []
    for index, (obj, basis, mode, record) in enumerate(bodies):
        evaluated = obj.evaluated_get(depsgraph)
        if evaluated.rotation_mode != mode:
            _fail(obj, f"rotation mode changes at frame {frame}")
        if initial is None:
            origin, quaternion, uniform = _reference(evaluated, basis)
            record.update(reference_origin=origin, reference_quaternion=quaternion)
            if basis is not None and basis.body_uuid:
                _, reference_rotation = basis.sample(depsgraph)
                record["reference_body_rotation_world_wxyz"] = list(reference_rotation)
            bodies[index] = obj, uniform, mode, record
        else:
            uniform = basis
        translation, rotation = _local_channels(evaluated, record["euler_order"], uniform)
        if not all(isfinite(value) for value in translation + rotation):
            _fail(obj, f"nonfinite transform at frame {frame}")
        if initial is not None:
            for axis in range(3):
                if not (record["translation_mask"] & (1 << axis)):
                    translation[axis] = initial[index][0][axis]
                if not (record["rotation_mask"] & (1 << axis)):
                    rotation[axis] = initial[index][1][axis]
        samples.append((translation, rotation))
    return samples


def _linear_error(bodies, before, after, samples, ratio, location_tolerance):
    for index, ((_, _, _, record), start, end, actual) in enumerate(zip(bodies, before, after, samples)):
        for kind, (first, last, values) in enumerate(zip(start, end, actual)):
            mask = record["rotation_mask" if kind else "translation_mask"]
            tolerance = _ROTATION_TOLERANCE_RAD if kind else location_tolerance
            for axis in range(3):
                if mask & (1 << axis):
                    expected = first[axis] + (last[axis] - first[axis]) * ratio
                    rounding = 2e-7 * max(abs(first[axis]), abs(last[axis]), abs(values[axis]))
                    if abs(expected - values[axis]) > tolerance + rounding:
                        return index
    return None


def _linearized_ends(bodies, references, low, high, before, after, location_tolerance, evaluate):
    cache = {low: before, high: after}

    def split(first, last):
        left, right = cache[first], cache[last]
        failed_index = None
        failed_reference = None
        for ratio in (0.25, 0.5, 0.75):
            check = first + (last - first) * ratio
            if check not in cache:
                cache[check] = evaluate(check)
            channels, frames = cache[check]
            failed = _linear_error(bodies, left[0], right[0], channels, ratio, location_tolerance)
            if failed is not None:
                failed_index = failed
            reference = references.linear_error(left[1], right[1], frames, ratio, location_tolerance)
            if reference is not None:
                failed_reference = reference
        if failed_index is None and failed_reference is None:
            yield last, right
            return
        if last - first <= _MIN_INTERVAL_FRAMES:
            if failed_reference is not None:
                raise ValueError(
                    f"PDRD drive reference '{failed_reference.label}' is discontinuous near frame {last:.6f}"
                )
            _fail(bodies[failed_index][0],
                  f"discontinuous or too steep near Blender frame {last:.6f}. "
                  "Use continuous transform curves and NLA transitions")
        middle = first + (last - first) * 0.5
        yield from split(first, middle)
        yield from split(middle, last)

    yield from split(low, high)


def _append_samples(bodies, frame_offset, samples):
    for (_, _, _, record), (translation, rotation) in zip(bodies, samples):
        record["samples"].append(dict(frame_offset=frame_offset, translation=translation,
                                      rotation=rotation))


def spring_coefficients(assigned):
    coefficients = dict(
        linear_stiffness_n_m=assigned.pdrd_spring_linear_stiffness,
        linear_damping_ns_m=assigned.pdrd_spring_linear_damping,
        angular_stiffness_nm_rad=assigned.pdrd_spring_angular_stiffness,
        angular_damping_nms_rad=assigned.pdrd_spring_angular_damping,
    )
    if any(not isfinite(value) or value < 0.0 for value in coefficients.values()):
        raise ValueError(f"PDRD drive on '{assigned.name}': spring stiffness and damping must be finite and nonnegative")
    return dict(axis_space=assigned.pdrd_spring_axis_space, **coefficients)


def _collect_animation(groups, start_frame, count, *, include_springs):
    bodies, output, frames = [], {}, set()
    references = ReferencePlan()
    for group in groups:
        if group.object_type != "PDRD":
            continue
        for assigned in group.assigned_objects:
            motion = assigned.pdrd_motion_mode
            if not assigned.included:
                continue
            if motion == "FORCE":
                if include_springs and assigned.pdrd_force_basis == "REFERENCE":
                    obj = resolve_assigned(assigned)
                    if obj is None:
                        raise ValueError(f"Force Drive object '{assigned.name}' is missing")
                    reference = resolve_reference(groups, assigned, obj, required=True)
                    if reference.body_uuid:
                        references.initial_only[reference.key] = reference
                    else:
                        references.add(reference)
                continue
            if motion not in ("KEYFRAMED", "SPRING"):
                continue
            if motion == "SPRING" and not include_springs:
                continue
            obj = resolve_assigned(assigned)
            if obj is None:
                raise ValueError(f"PDRD Animation Mode object '{assigned.name}' is missing")
            reference = resolve_reference(groups, assigned, obj)
            translation_mask, rotation_mask, key_times = _keyed_channels(
                obj, start_frame, start_frame + count - 1,
            )
            if not (translation_mask or rotation_mask):
                continue
            mode = obj.rotation_mode
            order = mode if mode in EULER_ORDERS else "XYZ"
            if assigned.uuid in output:
                _fail(obj, "duplicate PPF object UUID")
            record = dict(euler_order=order, translation_mask=translation_mask,
                          rotation_mask=rotation_mask, samples=[])
            if reference is not None:
                if reference.body_uuid:
                    record["reference_body_uuid"] = reference.body_uuid
                else:
                    references.add(reference)
                    record["reference_frame_id"] = reference.key
            if motion == "SPRING":
                if reference is None:
                    record["reference_body_uuid"] = None
                record.update(spring_coefficients(assigned))
            output[assigned.uuid] = record
            bodies.append((obj, reference, mode, record))
            frames.update(key_times)

    return bodies, output, frames, references


def sample_animation_channels_steps(context, groups, start_frame, frame_count, *,
                                    world_scaling=1.0, spring_output=None, reference_output=None,
                                    sample_frame=None):
    """Batch frame evaluation. The native solver applies only the keyed mask."""
    scene = context.scene
    saved = scene.frame_current, scene.frame_subframe
    plan = CapturePlan(context, groups, start_frame, frame_count, world_scaling,
                       include_springs=spring_output is not None)
    if sample_frame is not None:
        plan.integer_frames.update(range(plan.start, plan.start + plan.count))
    try:
        while not plan.finished or plan.integer_frames:
            at = plan.pending_integer
            integer = at is not None
            if not integer:
                at = plan.advance(context)
                if at is False:
                    continue
                if at is None:
                    break
            whole = floor(at)
            if (scene.frame_current, scene.frame_subframe) != (whole, at - whole):
                scene.frame_set(whole, subframe=at - whole)
            if integer and sample_frame is not None:
                sample_frame(int(at))
            plan.sample_current(context, context.evaluated_depsgraph_get(), at)
            if integer and not plan.finished:
                yield "Sampling rigid-body animation: {done}/{total} frames", (
                    plan.count - len(plan.integer_frames)), plan.count
    finally:
        if (scene.frame_current, scene.frame_subframe) != saved:
            set_scene_frame(scene, *saved)
    from .captured_pdrd_motion import stage_refresh
    if spring_output is not None:
        stage_refresh(context, plan)
    output = plan.output.copy()
    if reference_output is not None:
        reference_output.update(plan.references.output)
    if spring_output is not None:
        spring_ids = [uuid for uuid, record in output.items() if "axis_space" in record]
        for uuid in spring_ids:
            spring_output[uuid] = output.pop(uuid)
    return output

class _NeedSample(Exception):
    def __init__(self, frame):
        self.frame = frame


class CapturePlan:
    """Transaction-local preview using the same refinement as Transfer."""
    def __init__(self, context, groups, start_frame, frame_count, world_scaling=1.0, *, include_springs=True):
        self.start = int(start_frame)
        self.count = max(1, int(frame_count))
        self.bodies, self.output, frames, self.references = _collect_animation(
            groups, self.start, self.count, include_springs=include_springs)
        if self.bodies or self.references.references:
            frames.update(range(self.start, self.start + self.count))
        elif self.references.frozen or self.references.initial_only:
            frames.add(self.start)
        self.frames = sorted(frames)
        self.cache = {}
        self.initial = None
        self._initial_written = False
        self.tolerance = _LOCATION_TOLERANCE_M / world_scaling
        self.interval = 0
        self.finished = not self.frames
        self.integer_frames = {frame for frame in self.frames if float(frame).is_integer()}

    @property
    def pending_integer(self):
        return min(self.integer_frames, default=None)

    def sample_current(self, context, depsgraph, at):
        at = float(at)
        if at in self.cache:
            self.integer_frames.discard(int(at)) if at.is_integer() else None
            return
        if self.finished:
            self.integer_frames.discard(int(at))
            return
        if self.initial is None and at != self.start:
            raise RuntimeError('Rigid animation start frame was not sampled first')
        channels = _read_current_samples(context, self.bodies, at, self.initial, depsgraph)
        values = self.references.sample(depsgraph, self.initial is None)
        self.cache[at] = channels, values
        if at == self.start:
            self.initial = channels
        if at.is_integer():
            self.integer_frames.discard(int(at))

    def _at(self, at):
        if at not in self.cache:
            raise _NeedSample(at)
        return self.cache[at]

    def advance(self, context):
        """Return missing frame, or None when done; never changes the timeline."""
        if self.finished:
            return None
        try:
            if not self._initial_written:
                if self.initial is None:
                    self._at(self.start)
                channels, values = self.cache[self.start]
                _append_samples(self.bodies, 0, channels)
                self.references.append(0, values)
                self._initial_written = True
            if self.interval >= len(self.frames) - 1:
                self.finished = True
                return None
            low, high = self.frames[self.interval:self.interval + 2]
            before, after = self._at(low), self._at(high)
            ends = list(_linearized_ends(self.bodies, self.references, low, high,
                                        before, after, self.tolerance, self._at))
            for at, (channels, values) in ends:
                _append_samples(self.bodies, at - self.start, channels)
                self.references.append(at - self.start, values)
            self.interval += 1
            return self.advance(context) if self.interval >= len(self.frames)-1 else False
        except _NeedSample as missing:
            return missing.frame
