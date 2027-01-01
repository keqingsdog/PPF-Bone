"""Decode explicitly authored per-object relative contact distances."""

import math


FIELD = "contact-lengths-by-object-v1"
_RATIO_FIELDS = {"contact-gap": "gap_ratio", "contact-offset": "offset_ratio"}
_REQUIRED = {"version", "diagonal_by_uuid", *_RATIO_FIELDS.values()}


def _number(value, *, allow_zero=False):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError("Object contact lengths require finite positive diagonals/gaps and nonnegative offsets")
    return float(value)


def decode(params, object_uuids, times):
    if FIELD not in params:
        return None
    doc = params[FIELD]
    if (not isinstance(doc, dict) or not _REQUIRED <= doc.keys() <= _REQUIRED | {"ratio_schedules"}
            or type(doc["version"]) is not int or doc["version"] != 1):
        raise ValueError("Invalid per-object contact length settings; re-transfer the scene")
    ordinary_anim = params.get("param-anim", {})
    if (not isinstance(ordinary_anim, dict) or _RATIO_FIELDS.keys() & params.keys()
            or _RATIO_FIELDS.keys() & ordinary_anim.keys()):
        raise ValueError("Per-object contact lengths cannot also carry group contact lengths")
    scales = doc["diagonal_by_uuid"]
    if not isinstance(scales, dict) or scales.keys() != set(object_uuids) or len(scales) != len(object_uuids):
        raise ValueError("Per-object contact lengths must name each object in the group exactly once")
    ratios = {key: _number(doc[name], allow_zero=key == "contact-offset")
              for key, name in _RATIO_FIELDS.items()}
    schedules_raw = doc.get("ratio_schedules", {})
    if not isinstance(schedules_raw, dict) or not schedules_raw.keys() <= _RATIO_FIELDS.keys():
        raise ValueError("Invalid per-object contact animation")
    schedules = {}
    for key, samples in schedules_raw.items():
        if not times or not isinstance(samples, list) or len(samples) != len(times):
            raise ValueError("Per-object contact animation needs one sample per material time")
        schedules[key] = [_number(sample, allow_zero=key == "contact-offset") for sample in samples]

    return {uid: (_number(distance), ratios, schedules) for uid, distance in scales.items()}


def apply(obj, data):
    scale, ratios, schedules = data
    if schedules and (obj.static or obj.obj_type == "rod"):
        raise ValueError("Static and Rod contact lengths cannot use an animated material schedule")
    for key, ratio in ratios.items():
        obj.param.set(key, _number(ratio * scale, allow_zero=key == "contact-offset"))
    for key, samples in schedules.items():
        obj.set_param_anim(key, [_number(ratio * scale, allow_zero=key == "contact-offset")
                                 for ratio in samples])
