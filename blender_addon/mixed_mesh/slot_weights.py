"""Per-slot material maps for the integrated mixed-mesh workflow.

The slot UID owns the map, not the object-level group and not a render material.
The wire carries only source weights, in original vertex order. Time samples
are explicit changes of named sources, with the same semantics as normal maps.
"""
import math

import bpy
import numpy as np

from ..models.material_maps import MATERIAL_MAP_BASE_PROP, MATERIAL_MAP_KEYS


_LABELS = {"young-mod": "Young 模量", "bend": "弯曲系数", "friction": "摩擦",
           "deformation-damping": "形变阻尼", "bending-damping": "弯曲阻尼",
           "strain-limit": "限制拉伸 (%)", "plasticity": "拉伸塑性",
           "bend-plasticity": "弯曲塑性", "bend-warp": "经向附加", "bend-weft": "纬向附加"}
_TYPES = {kind: tuple((key, _LABELS[key], info, number)
                      for key, _, info, number in MATERIAL_MAP_KEYS
                      if key in _LABELS and kind in MATERIAL_MAP_BASE_PROP.get(key, {}))
          for kind in ("SHELL", "SOLID")}
_SOURCES = (("VERTEX_GROUP", "顶点组", "未分配的点权重为 0", 1),
            ("ATTRIBUTE", "点属性", "起始帧求值后的 POINT 域浮点或整数属性", 2))
_GATES = {"strain-limit": ("enable_limit", "限制拉伸"),
          "plasticity": ("use_plastic", "拉伸塑性"),
          "bend-plasticity": ("use_bend_plastic", "弯曲塑性")}


def _choices(self, context):
    # Snapshot the owning kind in RNA. Looking up active_material_index here
    # would silently remap another slot during reload or a background export.
    return _TYPES["SOLID" if self.solid else "SHELL"]


def _source_type():
    return bpy.props.EnumProperty(name="来源", items=_SOURCES, options=set())


def _source_name():
    return bpy.props.StringProperty(name="权重来源", options=set())


class PPFMIX_PG_WeightSample(bpy.types.PropertyGroup):
    frame: bpy.props.IntProperty(name="帧", default=2, min=-1048574, max=1048574, options=set())
    source_type: _source_type()
    source_name: _source_name()


class PPFMIX_PG_Weight(bpy.types.PropertyGroup):
    solid: bpy.props.BoolProperty(options={"HIDDEN"})
    enabled: bpy.props.BoolProperty(name="启用", default=True, options=set())
    parameter: bpy.props.EnumProperty(name="参数", items=_choices, default=1, options=set())
    source_type: _source_type()
    source_name: _source_name()
    target_value: bpy.props.FloatProperty(name="目标值", min=0., default=1., precision=6,
                    description="权重为 0 取本槽原值，1 取目标，之间线性混合", options=set())
    samples: bpy.props.CollectionProperty(type=PPFMIX_PG_WeightSample)


def snapshot(slot):
    return [(m.solid, m.enabled, m.parameter, m.source_type, m.source_name, m.target_value,
             [(s.frame, s.source_type, s.source_name) for s in m.samples])
            for m in slot.material_maps]


def restore(slot, rows):
    for solid, enabled, key, typ, name, target, samples in rows:
        m = slot.material_maps.add()
        m.solid = solid
        m.enabled, m.parameter, m.source_type, m.source_name, m.target_value = enabled, key, typ, name, target
        for frame, source, label in samples:
            s = m.samples.add()
            s.frame, s.source_type, s.source_name = frame, source, label


class PPFMIX_OT_slot_weight(bpy.types.Operator):
    bl_idname = "ppf_mix.slot_weight"
    bl_label = "编辑本槽材质权重"
    bl_description = "为当前物理槽添加、移除参数映射，或添加、移除 Shell 权重采样"
    bl_options = {"REGISTER", "UNDO"}

    action: bpy.props.EnumProperty(items=(("ADD", "添加权重", ""), ("REMOVE", "移除权重", ""),
                                          ("SAMPLE", "添加采样", ""), ("DROP", "移除采样", "")))
    uid: bpy.props.IntProperty(options={"SKIP_SAVE"})
    index: bpy.props.IntProperty(default=-1, options={"SKIP_SAVE"})
    sample: bpy.props.IntProperty(default=-1, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        from .material_slots import _editable
        return _editable(context)

    def execute(self, context):
        from .slot_data import active, parameter_owner
        cfg = context.active_object.ppfmix_settings
        slot = active(cfg)
        if not slot or slot.uid != self.uid or slot.kind not in _TYPES:
            self.report({"ERROR"}, "请先选中原网格对应的 Shell 或 Solid 槽")
            return {"CANCELLED"}
        rows = slot.material_maps
        if self.action == "ADD":
            used = {m.parameter for m in rows}
            key = next((r[0] for r in _TYPES[slot.kind] if r[0] not in used), None)
            if key is None:
                self.report({"WARNING"}, "本槽所有可映射参数均已添加")
                return {"CANCELLED"}
            row = rows.add()
            row.solid = slot.kind == "SOLID"
            row.parameter = key
            if key == "young-mod":
                owner = parameter_owner(cfg, slot)
                row.target_value = owner.ppfmix_young if row.solid else owner.ppfmix_shell_young
            vg = context.active_object.vertex_groups.active
            if vg is not None:
                row.source_name = vg.name
        elif not 0 <= self.index < len(rows):
            return {"CANCELLED"}
        elif self.action == "REMOVE":
            rows.remove(self.index)
        else:
            m = rows[self.index]
            if slot.kind != "SHELL":
                return {"CANCELLED"}
            if self.action == "SAMPLE":
                from ..core.encoder import resolve_start_frame_or_default
                first = resolve_start_frame_or_default(context.scene)
                frame = max(first + 1, context.scene.frame_current,
                            max((s.frame + 1 for s in m.samples), default=first+1))
                if frame > 1048574:
                    self.report({"ERROR"}, "采样帧超出范围")
                    return {"CANCELLED"}
                s = m.samples.add()
                s.frame, s.source_type = frame, m.source_type
            elif 0 <= self.sample < len(m.samples):
                m.samples.remove(self.sample)
            else:
                return {"CANCELLED"}
        return {"FINISHED"}


CLASSES = (PPFMIX_PG_WeightSample, PPFMIX_PG_Weight, PPFMIX_OT_slot_weight)


def draw(body, slot):
    if slot.kind not in _TYPES:
        return
    obj = slot.id_data

    def button(row, action, icon, i=-1, j=-1, text=""):
        op = row.operator("ppf_mix.slot_weight", text=text, icon=icon)
        op.uid, op.action, op.index, op.sample = slot.uid, action, i, j

    def source(row, item):
        row.prop(item, "source_type", text="")
        if item.source_type == "VERTEX_GROUP":
            row.prop_search(item, "source_name", obj, "vertex_groups", text="")
        else:
            # Allow typed names for evaluated Geometry Nodes outputs.
            row.prop_search(item, "source_name", obj.data, "attributes", text="", results_are_suggestions=True)

    head = body.row(align=True)
    head.label(text="材质权重")
    button(head, "ADD", "ADD")
    for i, m in enumerate(slot.material_maps):
        box = body.box()
        head = box.row(align=True)
        head.prop(m, "enabled", text="")
        head.prop(m, "parameter", text="")
        button(head, "REMOVE", "X", i)
        if not m.enabled:
            continue
        label = "目标"
        if m.parameter == "young-mod":
            label += " (Pa)" if slot.young_in_pa else " (Pa/ρ)"
        if m.parameter == "strain-limit":
            label += " (%)"
        row = box.row(align=True)
        row.prop(m, "target_value", text=label)
        if slot.kind == "SHELL":
            button(row, "SAMPLE", "ADD", i, text="采样")
        row = box.row(align=True)
        if m.samples:
            row.label(text="起始帧")
        source(row, m)
        for j, s in enumerate(m.samples):
            row = box.row(align=True)
            row.prop(s, "frame", text="")
            source(row, s)
            button(row, "DROP", "X", i, j)
        gate = _GATES.get(m.parameter)
        if gate and not getattr(slot, gate[0]):
            box.label(text="请先开启" + gate[1], icon="ERROR")
        if m.parameter in ("bend-warp", "bend-weft") and m.target_value > 0:
            box.label(text="需要活动 UV；首次使用请重新传输", icon="INFO")
        if m.samples:
            box.label(text="按帧线性混合各来源，末帧后保持", icon="INFO")


def _target(slot, entry, m):
    key = m.parameter
    value = float(m.target_value)
    if key not in {r[0] for r in _TYPES[slot.kind]}:
        raise ValueError(f"{slot.name}: 此材质不支持 {key} 权重，请重新添加")
    gate = _GATES.get(key)
    if gate and not getattr(slot, gate[0]):
        raise ValueError(f"{slot.name}: 请先开启{gate[1]}，或停用对应权重")
    if key == "strain-limit":
        value *= .01
    if key == "young-mod" and slot.young_in_pa:
        density = float(entry[slot.kind.lower() + "_density"])
        if density <= 0:
            raise ValueError(f"{slot.name}: 按 Pa 输入时须填写明确的密度")
        value /= density
    if (not math.isfinite(value) or value < 0 or value > np.finfo("f4").max
            or (key == "young-mod" and not value) or (value and not np.float32(value))):
        raise ValueError(f"{slot.name}: {_LABELS[key]} 目标值无效")
    return value


def _read(context, obj, typ, name):
    # Ordinary maps use the base group's sparse membership and the evaluated
    # POINT domain for attributes. Refuse modifier rewiring even at equal count.
    from ..core.encoder.material_maps import _clamped_weights, _read_weights
    if typ == "VERTEX_GROUP":
        group = obj.vertex_groups.get(name)
        if group is None:
            raise ValueError(f"找不到顶点组 {name}")
        # Membership, not vg.weight(i), avoids a Blender error message
        # for each intentionally unpainted vertex in a large sparse group.
        index = group.index
        values = [0.] * len(obj.data.vertices)
        for v in obj.data.vertices:
            for elem in v.groups:
                if elem.group == index:
                    values[v.index] = float(elem.weight)
                    break
        return _clamped_weights(values, obj.name, name)
    if typ == "ATTRIBUTE":
        ev = obj.evaluated_get(context.evaluated_depsgraph_get())
        src, dst = obj.data, ev.data
        if (len(src.vertices) != len(dst.vertices) or len(src.polygons) != len(dst.polygons)
                or len(src.loops) != len(dst.loops) or len(src.edges) != len(dst.edges)):
            raise ValueError(f"{obj.name}: 点属性 {name} 的求值网格拓扑已改变，无法匹配原网格")
        for part, field, width in (("loops", "vertex_index", 1), ("edges", "vertices", 2),
                                   ("polygons", "loop_start", 1)):
            a = np.empty(len(getattr(src, part))*width, "i4")
            b = np.empty_like(a)
            getattr(src, part).foreach_get(field, a)
            getattr(dst, part).foreach_get(field, b)
            if not np.array_equal(a, b):
                raise ValueError(f"{obj.name}: 点属性 {name} 的求值拓扑与原始索引不一致")
    if typ != "ATTRIBUTE":
        raise ValueError(f"{obj.name}: 无效的权重来源")
    return _read_weights(obj, typ, name, context)


def encode(context, obj, features, fps, start_frame, *, uv_only=False):
    from ..core.encoder import frame_to_time
    from ..core.encoder.material_maps import _sample_sources
    used = {kind: set(features[kind.lower() + "_ids"]) for kind in _TYPES}
    payload = {}
    cache = {}
    for slot in obj.ppfmix_settings.material_slots:
        if slot.kind not in _TYPES or slot.uid not in used[slot.kind]:
            continue
        rows = {}
        seen = set()
        for m in slot.material_maps:
            if not m.enabled:
                continue
            key = m.parameter
            if uv_only and key not in ("bend-warp", "bend-weft"):
                continue
            if key in seen:
                raise ValueError(f"{slot.name}：同一参数不能重复添加权重")
            seen.add(key)
            target = _target(slot, features["slots"][slot.uid], m)
            if not m.source_name:
                raise ValueError(f"{slot.name}：请选择 {_LABELS[key]} 权重来源")
            if m.samples and slot.kind != "SHELL":
                raise ValueError(f"{slot.name}：Solid 只支持静态权重")
            sources = _sample_sources(slot, m, start_frame)
            frames, times = [], []
            for frame, typ, name in sources:
                if (typ, name) not in cache:
                    try:
                        cache[typ, name] = _read(context, obj, typ, name)
                    except ValueError as exc:
                        raise ValueError(f"{obj.name} / {slot.name} / {name}: {exc}") from exc
                frames.append(cache[typ, name])
                times.append(frame_to_time(frame, fps, start_frame))
            # A zero field has no effect, including no UV / animation side-effects.
            if slot.kind == "SHELL":
                ids = features["shell_ids"] == slot.uid
                nodes = np.unique(features["shell_faces"][ids])
                varies = [np.asarray(w)[nodes] for w in frames]
            else:
                varies = frames
            if not any(np.any(w) for w in varies):
                continue
            if all(np.array_equal(w, varies[0]) for w in varies[1:]):
                times, frames = times[:1], frames[:1]
            rows[key] = dict(target=target, times=times, weights=frames)
        if rows:
            payload[str(slot.uid)] = rows
    return payload


def merge_times(mixed, times, groups):
    """Union, never replace the existing (possibly decimated) time axis.

    Extra samples split the same piecewise linear functions. Non-mixed
    scenes and mixed scenes with only static maps pay no wire cost.
    """
    keys = {t for data in mixed.values() for maps in data.get("material_maps_v1", {}).values()
            for row in maps.values() if len(row["times"]) > 1 for t in row["times"]}
    if not keys:
        return times, groups
    axis = sorted(keys.union(times))
    if list(times) == axis:
        return times, groups
    return axis, {uid: {k: np.interp(axis, times, values).tolist() for k, values in rows.items()}
                  for uid, rows in groups.items()}

