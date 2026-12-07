"""Bind Blender object motion to exported PDRD bodies."""

import json
import math
import os
from pathlib import Path
import subprocess
from typing import NamedTuple


PARAM = "pdrd-animation-channels"
SCALE = "pdrd-animation-world-scaling"
KIND = "ppf.pdrd_object_animation"
FEATURE = "pdrd_object_animation_v1"
FILE = "bin/pdrd_object_animation_v1.json"
SWITCH = "--pdrd-object-animation-capability-json"
REQUIRE = "--require-pdrd-object-animation-v1"
FORCE_PARAM = "pdrd-object-force-v1"
FORCE_KIND = "ppf.pdrd_object_force"
FORCE_FEATURE = "pdrd_object_force_v1"
FORCE_FILE = "bin/pdrd_object_force_v1.json"
FORCE_SWITCH = "--pdrd-object-force-capability-json"
FORCE_REQUIRE = "--require-pdrd-object-force-v1"
SPRING_PARAM = "pdrd-object-spring-v1"
FRAME_PARAM = "pdrd-reference-frames-v1"
_GAINS = ("linear_stiffness_n_m", "linear_damping_ns_m",
          "angular_stiffness_nm_rad", "angular_damping_nms_rad")


class _Input(NamedTuple):
    parameter: str
    attribute: str
    file: str
    kind: str
    feature: str
    probe: str
    require: str


_INPUTS = (
    _Input(PARAM, "_pdrd_object_animation_payload", FILE, KIND, FEATURE, SWITCH, REQUIRE),
    _Input(FORCE_PARAM, "_pdrd_object_force_payload", FORCE_FILE, FORCE_KIND, FORCE_FEATURE, FORCE_SWITCH, FORCE_REQUIRE),
    _Input(SPRING_PARAM, "_pdrd_object_spring_payload", "bin/pdrd_object_spring_v1.json",
           "ppf.pdrd_object_spring", "pdrd_object_spring_v1",
           "--pdrd-object-spring-capability-json", "--require-pdrd-object-spring-v1"),
)
PARAMETERS = tuple(item.parameter for item in _INPUTS)
PAYLOADS = tuple(item.attribute for item in _INPUTS)
FILES = tuple(item.file for item in _INPUTS)
_EULER_ORDERS = {"XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"}


def _fail(detail):
    raise ValueError(f"PDRD_OBJECT_MOTION_INVALID: {detail}")


def _number(value, label):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        _fail(f"{label} must be finite")
    return float(value)


def _vector(value, size, label, scale=1.0):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        _fail(f"{label} must contain {size} numbers")
    return [_number(_number(item, label) * scale, label) for item in value]


def _capability(contract, kind, feature, switch, *, curves=False, reference=False):
    """Ask the selected binary. Old products cannot consume the channel chart."""
    from ._r14_product_profile import build_feature_probe, solver_child_env

    profile = contract.profile
    message = f"PDRD_OBJECT_MOTION_CAPABILITY_UNAVAILABLE: select a solver that supports {feature} and Build again"

    def probe(env):
        result = subprocess.run(
            [str(contract.exe_path), switch], cwd=profile.runtime_dir, env=env,
            capture_output=True, timeout=30, check=True,
        )
        return json.loads(result.stdout)

    try:
        document = build_feature_probe(profile, switch, solver_child_env(profile, os.environ), probe)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ValueError(message) from exc
    if (not isinstance(document, dict) or document.get("kind") != kind + ".capability"
            or type(document.get("version")) is not int or document["version"] != 1
            or document.get("required_feature") != feature or document.get("supported") is not True):
        raise ValueError(message)
    if curves and document.get("supports_force_curves") is not True:
        raise ValueError("PDRD_OBJECT_MOTION_CAPABILITY_UNAVAILABLE: select a solver that supports force and torque curves and Build again")
    if reference and document.get("supports_reference_body") is not True:
        raise ValueError("PDRD_OBJECT_MOTION_CAPABILITY_UNAVAILABLE: select a solver supporting motion references and Build again")


def capability(contract, *, data=None, fixed=None, path=None):
    for item in _INPUTS:
        if ((data is not None and item.parameter in data)
                or getattr(fixed, item.attribute, None) is not None
                or (path is not None and (Path(path) / item.file).is_file())):
            authored, native = _capability_rows(item, data, fixed, path)
            curves = item.parameter == FORCE_PARAM and (
                any("curves" in row for row in authored) or any("wrench_curves" in row for row in native))
            reference = (any(row.get("reference_body_uuid") or row.get("reference_frame_id") for row in authored)
                         or any(row.get("reference_body_index") is not None or row.get("reference_fem_body_uuid")
                                or row.get("reference_frames") for row in native))
            _capability(contract, item.kind, item.feature, item.probe, curves=curves, reference=reference)


def _capability_rows(item, data, fixed, path):
    authored = (data or {}).get(item.parameter)
    native = getattr(fixed, item.attribute, None)
    if native is None and path is not None:
        sidecar = Path(path) / item.file
        if sidecar.is_file():
            try:
                native = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError("PDRD_OBJECT_MOTION_INVALID: malformed drive input") from exc
    bodies = native.get("bodies") if isinstance(native, dict) else None
    return ([row for row in authored.values() if isinstance(row, dict)] if isinstance(authored, dict) else [],
            [row for row in bodies if isinstance(row, dict)] if isinstance(bodies, list) else [])


def install(fixed, data):
    if not any(param in data for param in PARAMETERS):
        return
    fps = _number(data["scene"]["fps"], "scene.fps")
    if fps <= 0:
        _fail("solver FPS must be positive")
    bindings = {row["body_uuid"]: row["runtime_body_index"] for row in fixed._pdrd_body_bindings}
    fem_scene = getattr(fixed, "_fem_bone_joint_payload", None) or {}
    materials = {row["body_uuid"] for row in fem_scene.get("bodies", ()) if row["kind"] == "FEM_TET_MATERIAL"}
    pdrd_groups = {uid for group in data["group"] if len(group) > 2 and group[0].get("model") == "pdrd"
                   for uid in group[2]}
    authored_frames = data.get(FRAME_PARAM, {})
    if not isinstance(authored_frames, dict):
        _fail("reference frames must be indexed by ID")
    frame_cache = {}
    seen = set()
    for item in _INPUTS:
        param = item.parameter
        if param not in data:
            continue
        authored = data[param]
        if not isinstance(authored, dict) or not authored:
            _fail(f"{param} must map PDRD object UUIDs to records")
        scale = _number(data.get(SCALE), SCALE) if param != FORCE_PARAM or authored_frames else 1.0
        if scale <= 0:
            _fail("world scaling must be positive")
        bodies = []
        for uid, row in authored.items():
            if uid not in pdrd_groups or uid not in bindings:
                _fail(f"{uid}: object does not resolve to an exported PDRD body")
            if uid in seen or not isinstance(row, dict):
                _fail(f"{uid}: invalid or conflicting drive")
            seen.add(uid)
            channels = dict(row)
            reference = _bind_reference(uid, channels, bindings, materials, authored_frames, frame_cache, scale, fps, param)
            if param == FORCE_PARAM:
                source = row.get("space")
                if (source == "REFERENCE") != bool(reference):
                    _fail(f"{uid}: reference force must select exactly one frame")
                body = _force_body(uid, channels, bindings[uid], fps)
            elif param == SPRING_PARAM:
                axis = channels.pop("axis_space", None)
                if axis not in ("WORLD", "LOCAL"):
                    _fail(f"{uid}: invalid spring axis space")
                gains = {key: _number(channels.pop(key, None), f"{uid}: {key}") for key in _GAINS}
                if any(v < 0 for v in gains.values()):
                    _fail(f"{uid}: spring coefficients must be nonnegative")
                body = _animation_body(uid, channels, bindings[uid], scale, fps)
                body.update(gains, axis_space=axis)
            else:
                body = _animation_body(uid, channels, bindings[uid], scale, fps)
            body.update(reference)
            bodies.append(body)
        bodies.sort(key=lambda row: row["runtime_body_index"])
        setattr(fixed, item.attribute, {"version": 1, "kind": item.kind, "bodies": bodies})
    if set(authored_frames) != set(frame_cache):
        _fail("reference table contains a frame unused by any drive")


def _reference_orientation(q, label):
    # Left-multiply by the Blender world Z-up to solver Y-up rotation.
    # The columns still represent Blender local X, Y and Z.
    w, x, y, z = _vector(q, 4, label)
    if abs(math.hypot(w, x, y, z) - 1.) > 1e-6:
        _fail(f"{label} must have unit length")
    s = math.sqrt(0.5)
    return [s*(w+x), s*(x-w), s*(y+z), s*(z-y)]


def _reference_samples(uid, record, scale, fps):
    if not isinstance(record, dict) or set(record) != {"samples"}:
        _fail(f"{uid}: expected reference frame samples")
    rows = record["samples"]
    if not isinstance(rows, list) or not rows:
        _fail(f"{uid}: empty reference frame track")
    result = []
    for sample in rows:
        if not isinstance(sample, dict) or set(sample) != {"frame_offset", "origin_world_xyz", "rotation_world_wxyz"}:
            _fail(f"{uid}: invalid reference frame sample")
        time_s = _number(_number(sample["frame_offset"], "reference frame offset") / fps, "reference time")
        if (not result and time_s != 0.) or (result and time_s <= result[-1]["time_s"]):
            _fail(f"{uid}: reference samples must begin at zero and increase")
        x, y, z = _vector(sample["origin_world_xyz"], 3, "reference origin", scale)
        rotation = _reference_orientation(sample["rotation_world_wxyz"], "reference rotation")
        result.append(dict(time_s=time_s, origin_world_m=[x, z, -y], rotation_world_wxyz=rotation))
    return result


def _bind_reference(uid, channels, bindings, materials, frames, cache, scale, fps, param):
    body_id = channels.pop("reference_body_uuid", None)
    frame_id = channels.pop("reference_frame_id", None)
    if body_id is None and frame_id is None:
        return {}
    if body_id is not None and frame_id is not None:
        _fail(f"{uid}: cannot combine a physical and captured reference")
    if body_id is not None:
        if not isinstance(body_id, str) or body_id == uid or ((body_id in bindings) == (body_id in materials)):
            _fail(f"{uid}: invalid physical reference {body_id}")
        binding = ({"reference_body_index": bindings[body_id]} if body_id in bindings
                   else {"reference_fem_body_uuid": body_id})
        key = "reference_rotation_world_wxyz" if param == FORCE_PARAM else "reference_body_rotation_world_wxyz"
        q = channels.pop(key, None)
        converted = _reference_orientation(q, f"{uid}: initial reference orientation")
        if param != FORCE_PARAM:
            binding["reference_body_rotation_world_wxyz"] = converted
    else:
        if not isinstance(frame_id, str) or frame_id not in frames:
            _fail(f"{uid}: missing captured reference {frame_id}")
        if frame_id not in cache:
            cache[frame_id] = _reference_samples(frame_id, frames[frame_id], scale, fps)
        binding = {"reference_frames": cache[frame_id]}
        q = frames[frame_id]["samples"][0]["rotation_world_wxyz"]
    if param == FORCE_PARAM:
        channels["rest_rotation_world_wxyz"] = q
    return binding


def _animation_body(uid, row, runtime_index, scale, fps):
    expected = {"euler_order", "translation_mask", "rotation_mask",
                "reference_origin", "reference_quaternion", "samples"}
    if not isinstance(row, dict) or set(row) != expected:
        _fail(f"{uid}: expected Euler order, masks, reference frame and samples")
    order = row["euler_order"]
    if not isinstance(order, str) or order not in _EULER_ORDERS:
        _fail(f"{uid}: unknown Euler order")
    translation, rotation = row["translation_mask"], row["rotation_mask"]
    if (any(type(mask) is not int or not 0 <= mask <= 7 for mask in (translation, rotation))
            or (translation | rotation) == 0):
        _fail(f"{uid}: invalid or empty channel mask")
    origin = _vector(row["reference_origin"], 3, f"{uid}: reference origin", scale)
    quaternion = _vector(row["reference_quaternion"], 4, f"{uid}: reference quaternion")
    if abs(math.hypot(*quaternion) - 1.0) > 1e-6:
        _fail(f"{uid}: reference quaternion must be unit length")
    samples = row["samples"]
    if not isinstance(samples, list) or not samples:
        _fail(f"{uid}: expected at least one sample")
    keys = []
    for sample in samples:
        if not isinstance(sample, dict) or set(sample) != {"frame_offset", "translation", "rotation"}:
            _fail(f"{uid}: invalid animation sample")
        time = _number(_number(sample["frame_offset"], f"{uid}: frame offset") / fps,
                       f"{uid}: physical sample time")
        if (keys and time <= keys[-1]["time_s"]) or (not keys and time != 0):
            _fail(f"{uid}: samples must start at zero and increase in time")
        keys.append({
            "time_s": time,
            "location_m": _vector(sample["translation"], 3, f"{uid}: translation", scale),
            "euler_rad": _vector(sample["rotation"], 3, f"{uid}: Euler rotation"),
        })
    return {
        "runtime_body_index": runtime_index,
        "location_mask": [bool(translation & bit) for bit in (1, 2, 4)],
        "rotation_mask": [bool(rotation & bit) for bit in (1, 2, 4)],
        "euler_order": order,
        "reference_origin_world_m": origin,
        "reference_rotation_world_wxyz": quaternion,
        "keys": keys,
    }


def _force_body(uid, row, runtime_index, fps):
    expected = {"space", "force_n", "torque_nm", "start_frame_offset",
                "end_frame_offset", "rest_rotation_world_wxyz"}
    if (not isinstance(row, dict) or set(row) - {"curves"} != expected
            or row["space"] not in ("WORLD", "LOCAL", "REFERENCE")):
        _fail(f"{uid}: invalid PDRD force/torque record")
    force = _vector(row["force_n"], 3, f"{uid}: force")
    torque = _vector(row["torque_nm"], 3, f"{uid}: torque")
    first = _number(row["start_frame_offset"], f"{uid}: force start")
    last = _number(row["end_frame_offset"], f"{uid}: force end")
    if last < first:
        _fail(f"{uid}: force end must be at or after force start")
    start = _number(first / fps, f"{uid}: physical force start")
    # The UI's last frame is inclusive. The solver integrates a half-open interval.
    end = _number((last + 1) / fps, f"{uid}: physical force end")
    if end <= start:
        _fail(f"{uid}: empty force interval")
    quaternion = _vector(row["rest_rotation_world_wxyz"], 4, f"{uid}: rest quaternion")
    if abs(math.hypot(*quaternion) - 1.0) > 1e-6:
        _fail(f"{uid}: rest quaternion must be unit length")
    curves = _force_curves(uid, row["curves"], fps) if "curves" in row else None
    if curves is not None:
        # The existing native vectors carry the unkeyed contributions. The
        # native integrator adds separately rotated samples for the keyed axes.
        for vector, axes in ((force, curves[:3]), (torque, curves[3:])):
            for axis, curve in enumerate(axes):
                if curve is not None:
                    vector[axis] = 0.0
    basis = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    if row["space"] in ("LOCAL", "REFERENCE"):
        from ._pdrd_native_frames_ import _quat, _rotation
        matrix = _rotation(_quat(quaternion, f"{uid}: rest quaternion"))
        force = (matrix @ force).tolist()
        torque = (matrix @ torque).tolist()
        basis = [matrix[0].tolist(), matrix[2].tolist(), (-matrix[1]).tolist()]

    result = {"runtime_body_index": runtime_index, "space": row["space"],
              "force_n": [force[0], force[2], -force[1]],
              "torque_nm": [torque[0], torque[2], -torque[1]],
              "start_time_s": start, "end_time_s": end}
    if curves is not None:
        result["wrench_curves"] = {"basis_to_native": basis, "force_n": curves[:3], "torque_nm": curves[3:]}
    return result


def _force_curves(uid, axes, fps):
    if not isinstance(axes, list) or len(axes) != 6 or all(axis is None for axis in axes):
        _fail(f"{uid}: expected six force/torque curve slots with at least one keyed component")
    curves = []
    for axis in axes:
        if axis is None:
            curves.append(None)
            continue
        if not isinstance(axis, list) or not axis:
            _fail(f"{uid}: expected a nonempty component curve")
        samples = []
        for row in axis:
            if not isinstance(row, list) or len(row) not in (2, 3):
                _fail(f"{uid}: invalid force/torque curve sample")
            offset, value, *left = _vector(row, len(row), f"{uid}: force/torque curve sample")
            time = _number(offset / fps, f"{uid}: physical sample time")
            if samples and time <= samples[-1]["time_s"]:
                _fail(f"{uid}: force/torque samples must increase in time")
            sample = {"time_s": time, "value": value}
            if left:
                sample["left_limit"] = left[0]
            samples.append(sample)
        curves.append(samples)
    return curves


def write_sidecars(fixed, path):
    for item in _INPUTS:
        target = Path(path) / item.file
        payload = getattr(fixed, item.attribute, None)
        if payload is None:
            target.unlink(missing_ok=True)
        else:
            target.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def require_command(fixed, path):
    flags = [item.require.encode("ascii") for item in _INPUTS
             if getattr(fixed, item.attribute, None) is not None]
    if not flags:
        return
    command = Path(path)
    lines = command.read_bytes().splitlines(keepends=True)
    solver_lines = [i for i, line in enumerate(lines) if b'--path ' in line]
    if len(solver_lines) != 1:
        _fail("expected one solver command")
    index = solver_lines[0]
    line = lines[index]
    body = line.rstrip(b"\r\n")
    flags = [flag for flag in flags if flag not in body.split()]
    lines[index] = body + b"".join(b" " + flag for flag in flags) + line[len(body):]
    command.write_bytes(b"".join(lines))


def validate_preserved(fixed, path):
    """A retained physical state is bound to the authored motion and loads."""
    for item in _INPUTS:
        target = Path(path) / item.file
        new = getattr(fixed, item.attribute, None)
        try:
            old = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else None
        except (OSError, ValueError) as exc:
            raise ValueError("PDRD_OBJECT_MOTION_RESUME_INVALID: malformed prior motion input") from exc
        if new != old:
            raise ValueError("PDRD_OBJECT_MOTION_RESUME_CHANGED: run a fresh simulation after changing object motion")
