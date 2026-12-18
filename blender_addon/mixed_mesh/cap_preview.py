"""GPU-only construction preview: never creates or edits any Blender mesh."""
from collections import OrderedDict

import numpy as np

_CACHE = OrderedDict()
_TAG = "solid_cap_preview_v1"
_FILL = (0.10, 0.73, 1.0, 0.20)
_WIRE = (0.15, 0.80, 1.0, 0.56)


def clear_caps():
    _CACHE.clear()


def enabled_for(record, obj, context):
    if obj is None or obj.type != "MESH" or obj.name not in context.view_layer.objects:
        return False
    if obj.hide_viewport or not obj.visible_get(view_layer=context.view_layer, viewport=context.space_data):
        return False
    cfg = getattr(obj, "ppfmix_settings", None)
    if cfg is None:
        return False
    for slot in cfg.material_slots:
        if (slot.uid == record.get("slot") and slot.kind == "SOLID"
                and slot.solid_open_base and slot.solid_cap_preview):
            if slot.solid_base_mode != record.get("mode"):
                return False
            depth = record.get("depth")
            return depth is None or abs(float(slot.solid_base_depth) - float(depth)) <= 1e-9
    return False


def _arrays(rec):
    # Backend returns indexed world-space solver Y-up geometry.
    xyz = np.asarray(rec.get("vertices", ()), dtype=np.float32)
    ix = np.asarray(rec.get("faces", ()))
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) > 36000 or not np.isfinite(xyz).all()
            or ix.ndim != 2 or ix.shape[1] != 3 or not 0 < len(ix) <= 12000
            or ix.dtype.kind not in "iu" or int(ix.min()) < 0 or int(ix.max()) >= len(xyz)):
        return None
    pos = xyz[:, [0, 2, 1]].copy()
    pos[:, 1] *= -1
    edge = np.unique(np.sort(np.vstack((ix[:,[0,1]], ix[:,[1,2]], ix[:,[2,0]])), axis=1), axis=0)
    return pos, ix.astype(np.int32), edge.astype(np.int32)


def draw_caps(context):
    space = context.space_data
    if getattr(space, "type", None) != "VIEW_3D" or not space.overlay.show_overlays:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader
    from ..core.facade import communicator
    from ..core.uuid_registry import get_object_by_uuid

    records = communicator.info.exemptions
    key_prefix = context.window.as_pointer() if context.window else 0
    shader = None
    for rec in records:
        if not isinstance(rec, dict) or rec.get("type") != _TAG or rec.get("unavailable"):
            continue
        uid = rec.get("object_uuid")
        if not isinstance(uid, str) or not uid:
            continue
        try:
            if not enabled_for(rec, get_object_by_uuid(uid), context):
                continue
        except (ReferenceError, ValueError, RuntimeError):
            continue
        key = key_prefix, id(rec)
        rendered = _CACHE.get(key)
        if rendered is None:
            try:
                data = _arrays(rec)
                if data is None:
                    continue
                xyz, faces, edges = data
                shader = shader or gpu.shader.from_builtin("UNIFORM_COLOR")
                rendered = (rec, shader,
                            batch_for_shader(shader, "TRIS", {"pos": xyz}, indices=faces),
                            batch_for_shader(shader, "LINES", {"pos": xyz}, indices=edges))
                _CACHE[key] = rendered
                if len(_CACHE) > 24:
                    _CACHE.popitem(last=False)
            except (ValueError, TypeError, RuntimeError, OverflowError):
                continue
        _CACHE.move_to_end(key)
        _, sh, fill, wire = rendered
        previous = gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get()
        try:
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_test_set("NONE")  # internal caps must be visible
            gpu.state.depth_mask_set(False)
            sh.bind()
            sh.uniform_float("color", _FILL)
            fill.draw(sh)
            sh.uniform_float("color", _WIRE)
            wire.draw(sh)
        finally:
            blend, depth, mask = previous
            gpu.state.blend_set(blend)
            gpu.state.depth_test_set(depth)
            gpu.state.depth_mask_set(mask)
