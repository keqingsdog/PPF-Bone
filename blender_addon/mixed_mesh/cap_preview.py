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
    cfg = getattr(obj, "s1mix_settings", None)
    if cfg is None:
        return False
    return any((slot.shell_cap_preview if slot.kind == "SHELL" else slot.solid_cap_preview)
               and matches_slot(record,slot) for slot in cfg.material_slots)


def matches_slot(record,slot):
    kind=record.get("cap_kind","SOLID")
    if kind=="EMPTY":return False
    if slot.kind=="SHELL":
        return (kind=="SHELL" and slot.shell_open_base and slot.enable_pressure and slot.pressure > 0 and
                int(slot.uid) in record.get("shell_slots", ()))
    if slot.kind=="RIGID":
        return bool(record.get("rigid")) and (kind=="SHARED" or slot.rigid_open_base)
    if slot.kind!="SOLID":return False
    if kind=="SHARED":
        return int(slot.uid) in record.get("solid_slots",())
    if kind!="SOLID" or not slot.solid_open_base or int(slot.uid)!=record.get("slot"):
        return False
    depth=record.get("depth")
    return (slot.solid_base_mode==record.get("mode") and
            (depth is None or abs(float(slot.solid_base_depth)-float(depth))<=1e-9))


def preview_status(slot):
    from ..core.facade import communicator
    obj=slot.id_data
    uid=obj.get("_s1_solver_uuid") if obj else None
    records=[r for r in communicator.info.exemptions
             if isinstance(r,dict) and r.get("type")==_TAG and uid and r.get("object_uuid")==uid]
    if slot.kind == "SHELL":
        from ..i18n import iface
        matches = [r for r in records if matches_slot(r, slot)]
        if not matches:
            return iface("No matching pressure lid in the last Build; Transfer and Build if needed")
        count = sum(int(r.get("count", 0)) for r in matches if not r.get("unavailable"))
        if not count:
            return iface("Pressure lid built but exceeds the preview limit")
        label = iface("Pressure-only lid: {count} triangles").format(count=count)
        if any(r.get("unavailable") for r in matches):
            label += " · " + iface("Partial preview limit")
        return label
    if not records:
        return "尚无匹配的构建记录；请传输并构建，无需运行模拟"
    matches=[r for r in records if matches_slot(r,slot)]
    if not matches:
        if any(r.get("cap_kind")=="EMPTY" for r in records):
            return "上次构建没有生成封盖或共用接口"
        return "上次构建无匹配当前槽的盖面；调整后请重新传输构建"
    usable=[r for r in matches if not r.get("unavailable")]
    if not usable:return "盖面已构建，但超出预览传输上限"
    return ("上次构建："+"、".join({"SOLID":"实体外盖","RIGID":"刚体外盖","SHARED":"共用接口"}.get(k,k)+str(sum(r["count"] for r in usable if r.get("cap_kind","SOLID")==k))+" 面" for k in dict.fromkeys(r.get("cap_kind","SOLID") for r in usable))
            +("（部分超限）" if len(usable)!=len(matches) else ""))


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
            colors={"SHARED":((1.0,.56,.08,.34),(1.,.65,.12,.95)), "RIGID":((.72,.34,1.,.28),(.83,.48,1.,.85)),
                    "SHELL":((.03,.82,.85,.30),(.03,1.,.98,.85))}
            fill_color,wire_color=colors.get(rec.get("cap_kind"),(_FILL,_WIRE))
            sh.uniform_float("color", fill_color)
            fill.draw(sh)
            sh.uniform_float("color", wire_color)
            wire.draw(sh)
        finally:
            blend, depth, mask = previous
            gpu.state.blend_set(blend)
            gpu.state.depth_test_set(depth)
            gpu.state.depth_mask_set(mask)
