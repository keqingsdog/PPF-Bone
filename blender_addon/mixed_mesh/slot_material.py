"""Optional per-slot material terms for the normal Transfer/Update Params path.

The original numeric v1 stamp is also consumed by the old standalone writer.
Never append switches or strings to those rows. New settings stay on the slot
(even when its legacy Young/density owner is the parent settings object).
"""
import math

import bpy
import numpy as np


def _redraw_cap_preview(_self, context):
    wm = getattr(context, "window_manager", None)
    for window in wm.windows if wm else ():
        for area in window.screen.areas if window.screen else ():
            if area.type == "VIEW_3D":
                area.tag_redraw()


def fields():
    def number(label, default=0., minimum=0., **options):
        return bpy.props.FloatProperty(name=label, default=default, min=minimum,
                                       options=set(), **options)

    def flag(label, description="", default=False):
        return bpy.props.BoolProperty(name=label, description=description, default=default, options=set())

    arap = ("arap", "ARAP", "尽量保持局部刚性", 1)
    return {
        "solid_model": bpy.props.EnumProperty(name="材料模型", options=set(), items=(
            arap, ("snhk", "稳定 Neo-Hookean", "稳定 Neo-Hookean", 2))),
        "shell_model": bpy.props.EnumProperty(name="材料模型", options=set(), items=(
            arap, ("baraff-witkin", "Baraff–Witkin", "使用展开 UV 的经纬方向", 3))),
        "poisson": number("泊松比", .3, .0001, max=.4999, precision=4),
        "young_in_pa": flag("Pa", "勾选后按实际 Young 模量输入，传输时再除以密度；默认输入已归一化值"),
        "solid_shrink": number("静止尺寸倍率", 1., .0001, precision=4),
        "rigid_open_base": flag("开口临时封底", "PDRD 开口临时闭合，仅用于体积和惯性；不添加碰撞面。改动后重新传输"),
        "solid_open_base": flag("开口临时封底", "仅求解副本生成体积；不改变原表面碰撞。改动后请重新传输"),
        "shell_open_base": flag("Automatic temporary closure when inflating", "Only when inflation is enabled: use original boundary vertices for pressure only, never collision. Transfer again after changing.", default=True),
        "shell_cap_preview": bpy.props.BoolProperty(
            name="Preview pressure closure", description="Show the last successfully built pressure-only lid in cyan-blue. Never edit the source mesh.",
            default=False, options=set(), update=_redraw_cap_preview),
        "solid_cap_preview": bpy.props.BoolProperty(
            name="预览封底", description="显示上次成功构建的实际外盖和共用接口；无需启动解算，不改模型",
            default=False, options=set(), update=_redraw_cap_preview),
        "solid_base_mode": bpy.props.EnumProperty(name="封底方向", options=set(), default="AUTO", items=(
            ("AUTO", "自动", "按原版保原网格流程逐岛选择封盖或加厚。闭合母体校验内侧；开放母体方向按几何与绕序判断。", 1),
            ("IN", "只向母体内加厚", "需完整闭合的母体；仅支持可沿一个方向投影的局部面", 2),
            ("-Z", "世界 −Z（向下）", "沿世界负 Z 加厚，不推测开放地形内外", 3),
            ("+Z", "世界 +Z（向上）", "沿世界正 Z 加厚", 4),
            ("-X", "世界 −X", "沿世界负 X 加厚", 5),
            ("+X", "世界 +X", "沿世界正 X 加厚", 6),
            ("-Y", "世界 −Y", "沿世界负 Y 加厚", 7),
            ("+Y", "世界 +Y", "沿世界正 Y 加厚", 8))),
        "solid_base_depth": number("加厚距离", .01, .000001, subtype="DISTANCE", precision=6,
                                   description="世界空间单侧厚度。仅加厚时生效，平口盖不使用此值。不自动缩薄"),
        "shrink_x": number("U 倍率", 1., .0001, precision=4),
        "shrink_y": number("V 倍率", 1., .0001, precision=4),
        "length_factor": number("静止长度倍率", 1., .0001, precision=4),
        "rod_bend": number("弯曲系数", precision=5),
        "bend_warp": number("经向附加", precision=5),
        "bend_weft": number("纬向附加", precision=5),
        "bend_initial": flag("以初始形状为弯曲静止形状"),
        "enable_limit": flag("限制拉伸", "Shell 启用时 U / V 倍率须同时为 1"),
        "strain_percent": number("允许拉伸", 5., .0001, subtype="PERCENTAGE", precision=3),
        "enable_pressure": flag("充气", "Every connected Shell needs uniform pressure and outward normals; open shells require valid temporary pressure closure."),
        "pressure": number("气压 (Pa)", 1., .000001, precision=5),
        "use_damping": flag("自定形变阻尼", "关闭时使用该材质原有阻尼或组默认值"),
        "deform_damping": number("形变阻尼 (s)", precision=6),
        "bend_damping": number("弯曲阻尼 (s)", precision=6),
        "use_plastic": flag("拉伸塑性"),
        "plasticity": number("速率 (1/s)", .5, .000001, precision=5),
        "plasticity_threshold": number("阈值", precision=5),
        "use_bend_plastic": flag("弯曲塑性"),
        "bend_plasticity": number("速率 (1/s)", .5, .000001, precision=5),
        "bend_plasticity_threshold": number("角阈值", subtype="ANGLE", precision=5),
        "use_friction": flag("自定摩擦"),
        "friction": number("摩擦系数", .5, precision=4),
        "use_contact": flag("自定接触距离", "绝对场景长度，使用世界缩放；关闭沿用原设置"),
        "contact_gap": number("间隙", .001, .0000001, subtype="DISTANCE", precision=6),
        "contact_offset": number("偏移", 0., subtype="DISTANCE", precision=6),
    }


def draw(body, slot, owner, base):
    """Only parameters used by this slot. No new panel or extra settings level."""
    kind = slot.kind
    surface = kind in {"SHELL", "SOLID"}
    bent = kind in {"SHELL", "ROD"}

    def pair(a, b):
        row = body.row(align=True)
        row.prop(slot, a)
        row.prop(slot, b)

    def gated(gate, *keys):
        row = body.row(align=True)
        row.prop(slot, gate)
        if len(keys) == 1:
            value = row.row(align=True)
            value.enabled = getattr(slot, gate)
            value.prop(slot, keys[0])
        elif getattr(slot, gate):
            pair(*keys)

    if surface:
        body.prop(slot, kind.lower() + "_model")
    for key in base:
        row = body.row(align=True)
        if key == "plate_stiffness":
            row.enabled = owner.s1mix_soft_plates
        if key.endswith("young"):
            row.prop(owner, "s1mix_" + key, text="Young 模量" if slot.young_in_pa else "Young / 密度")
            row.prop(slot, "young_in_pa")
        else:
            row.prop(owner, "s1mix_" + key)
    if surface:
        body.prop(slot, "poisson")
    if kind == "RIGID":
        row=body.row(align=True)
        row.prop(slot, "rigid_open_base")
        row.prop(slot, "solid_cap_preview", text="预览封底", toggle=True)
    if kind == "ROD":
        body.prop(slot, "rod_bend")
        body.prop(slot, "length_factor")
    if kind == "SOLID":
        body.prop(slot, "solid_shrink")
        row = body.row(align=True)
        row.prop(slot, "solid_open_base")
        preview = row.row(align=True)
        preview.prop(slot, "solid_cap_preview", text="预览封底", toggle=True)
        if slot.solid_open_base:
            body.prop(slot, "solid_base_mode")
            body.prop(slot, "solid_base_depth", text="加厚距离（平盖不用）" if slot.solid_base_mode == "AUTO" else "加厚距离")
            body.label(text="自动逐岛判断；方向与距离修改后请重新传输", icon="INFO")
    if kind in {"SOLID","RIGID"} and slot.solid_cap_preview:
        from .cap_preview import preview_status
        body.label(text=preview_status(slot), icon="INFO")
        space=getattr(bpy.context,"space_data",None)
        if getattr(space,"type",None)=="VIEW_3D" and not space.overlay.show_overlays:
            body.label(text="当前视图已关闭叠加层，请打开后查看", icon="HIDE_ON")
    if kind == "SHELL":
        gated("enable_pressure", "pressure")
        if slot.enable_pressure:
            row = body.row(align=True)
            row.prop(slot, "shell_open_base")
            row.prop(slot, "shell_cap_preview", toggle=True)
            if slot.shell_open_base:
                body.label(text="Pressure-only virtual lid; source and collision mesh are unchanged", icon="INFO")
            body.label(text="Uniform pressure on the whole shell; outward normals required", icon="INFO")
            if slot.shell_cap_preview:
                from .cap_preview import preview_status
                body.label(text=preview_status(slot), icon="INFO")
                space=getattr(bpy.context,"space_data",None)
                if getattr(space,"type",None)=="VIEW_3D" and not space.overlay.show_overlays:
                    body.label(text="当前视图已关闭叠加层，请打开后查看", icon="HIDE_ON")
        pair("shrink_x", "shrink_y")
        pair("bend_warp", "bend_weft")
        if (slot.shell_model == "baraff-witkin" or slot.bend_warp or slot.bend_weft
                or slot.shrink_x != slot.shrink_y):
            body.label(text="使用活动 UV；首次启用须重新传输", icon="INFO")
    if bent:
        gated("enable_limit", "strain_percent")
        body.prop(slot, "bend_initial")
    if surface or bent:
        gated("use_damping", "deform_damping")
    if bent:
        body.prop(slot, "bend_damping")
    if surface:
        gated("use_plastic", "plasticity", "plasticity_threshold")
    if bent:
        gated("use_bend_plastic", "bend_plasticity", "bend_plasticity_threshold")
    if kind in {"SHELL", "SOLID", "ROD", "RIGID", "FIXED_FACE"}:
        gated("use_friction", "friction")
        gated("use_contact", "contact_gap", "contact_offset")


def extra(slot, entry, owner):
    """Sparse native units. Never disturb default v1 records or inherited settings."""
    kind = slot.kind
    if kind not in {"SOLID", "SHELL", "ROD", "RIGID", "FIXED_FACE"}:
        return {}
    result = {}

    def optional(key, value, default=0.):
        if value != float(np.float32(default)):
            result[key] = value

    if kind in {"SHELL", "SOLID"}:
        model = getattr(slot, kind.lower() + "_model")
        if model != "arap":
            result["model"] = model
        optional("poiss-rat", slot.poisson, .3)
        if slot.use_plastic:
            result.update({"plasticity": slot.plasticity,
                           "plasticity-threshold": slot.plasticity_threshold})
    if kind == "SOLID":
        optional("shrink", slot.solid_shrink, 1.)
    if kind == "ROD":
        optional("bend", slot.rod_bend)
        optional("length-factor", slot.length_factor, 1.)
    if kind == "SHELL":
        optional("shrink-x", slot.shrink_x, 1.)
        optional("shrink-y", slot.shrink_y, 1.)
        optional("bend-warp", slot.bend_warp)
        optional("bend-weft", slot.bend_weft)
        if slot.enable_pressure:
            result["pressure"] = slot.pressure
        if slot.enable_limit and (slot.shrink_x != 1. or slot.shrink_y != 1.):
            raise ValueError(f"{slot.name}: 启用限制拉伸时，U、V 倍率必须均为 1")
    if kind in {"SHELL", "ROD"}:
        if slot.enable_limit:
            result["strain-limit"] = slot.strain_percent * .01
        if slot.use_bend_plastic:
            result.update({"bend-plasticity": slot.bend_plasticity,
                           "bend-plasticity-threshold": slot.bend_plasticity_threshold})
        if slot.bend_initial:
            result["bend-rest-from-geometry"] = 1.
        optional("bending-damping", slot.bend_damping)
    if kind in {"SHELL", "SOLID", "ROD"}:
        if slot.use_damping:
            result["deformation-damping"] = slot.deform_damping
        if slot.young_in_pa:
            key = "young" if kind == "SOLID" else kind.lower() + "_young"
            density = entry[kind.lower() + "_density"]
            if getattr(owner, "s1mix_" + key) <= 0 or density <= 0:
                raise ValueError(f"{slot.name}: 按 Pa 输入时须明确填写正的 Young 模量和密度")
            entry[key] /= density
    if slot.use_friction:
        result["friction"] = slot.friction
    if slot.use_contact:
        result.update({"contact-gap": slot.contact_gap, "contact-offset": slot.contact_offset})
    for key, value in result.items():
        if key != "model" and not math.isfinite(value):
            raise ValueError(f"{slot.name}: {key} 不是有效数值")
    return result


def needs_uv(terms):
    return (terms.get("model") == "baraff-witkin" or terms.get("bend-warp", 0.)
            or terms.get("bend-weft", 0.) or terms.get("shrink-x", 1.) != terms.get("shrink-y", 1.))


def shell_uv(mesh, features, selected):
    """Per-loop UV, not per vertex: seams and mirror islands survive triangulation."""
    uv_slots = features.get("map_uv_slots", ())
    used = np.asarray([i in uv_slots or needs_uv(features["slots"][int(i)].get("material_v2", {}))
                       for i in features["shell_ids"]], dtype=bool)
    if not used.any():
        return None
    layer = mesh.uv_layers.active
    if not layer:
        raise ValueError("Shell 的方向性材料需有效的活动 UV 贴图；请展开后重新传输")
    loops = np.asarray([t.loops[:] for t in mesh.loop_triangles], dtype=int)[selected]
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)[loops]
    # Keep arbitrary unused islands (including non-finite data) out of the
    # solver payload. A switch to a new directional region requires Transfer.
    uv[~used] = 0.
    return uv
