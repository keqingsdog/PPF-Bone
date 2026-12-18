"""Blender-native material-slot operations on the mixed mesh authoring object."""
from dataclasses import dataclass, field

import bmesh
import bpy
import numpy as np

from . import integration as mode, slot_data as data

_DOMAIN = ("点", "独立边", "面")
_FACE_KINDS = ("SHELL", "SOLID", "FIXED_FACE", "RIGID", "STATIC_VOLUME")
_ACTIONS = (
    ("ASSIGN", "指定", "将当前槽指定给所选元素，不改渲染材质"),
    ("SELECT", "选择", "追加选择当前槽的可见元素"),
    ("DESELECT", "取消选择", "只取消当前槽的可见元素选择"),
    ("CLEAR", "清除", "只清除选中元素的当前物理材质，不删除网格"),
)


@dataclass
class State:
    can_add: bool = False
    can_remove: bool = False
    can_copy: bool = False
    can_edit: bool = False
    domain: int = -1
    actions: dict = field(default_factory=dict)
    pieces: list = field(default_factory=list)
    message: str = "点 + 新建物理材质"


def _editable(context):
    obj = context.active_object
    return bool(obj and mode.editable(context) and context.mode in {"OBJECT", "EDIT_MESH"}
                and not obj.library and not obj.data.library and not obj.hide_select
                and obj.data.users - int(obj.data.use_fake_user) == 1
                and (context.mode == "OBJECT" or len(context.objects_in_mode) == 1))


def _closed(mesh, chosen, rigid):
    """Identify whole connected shells, never label an isolated face a volume."""
    parent = {int(i): int(i) for i in chosen}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    incidence = {}
    for i in parent:
        for key in mesh.polygons[i].edge_keys:
            if key not in incidence:
                incidence[key] = i
                continue
            other = incidence[key]
            if other is None:
                return []
            parent[root(i)] = root(other)
            incidence[key] = None
    if any(v is not None for v in incidence.values()):
        return []
    parts = {}
    for i in parent:
        parts.setdefault(root(i), []).append(i)
    if rigid and len(parts) != 1:
        return []
    return list(parts.values())


def _can_replace(roles, owners, selected):
    if len(selected) == 0:
        return ""
    occupied = np.zeros(len(owners), dtype=bool)
    occupied[selected] = True
    # Never break a pre-authored internal interface or an overlaid legacy
    # surface when changing a single assignment in the ordinary slot list.
    count = (owners != 0).sum(axis=1)
    for kind in ("SHELL", "FIXED_FACE", "RIGID"):
        count += roles[kind]
    if np.any(count[selected] > 1):
        return "旧版共面分区只读，不会覆盖两侧原有标记"
    regions = np.unique(owners[selected])
    if np.isin(owners[~occupied], regions[regions < 0]).any():
        return "请选完整体区；只固定部分点请使用 Pin"
    return ""


def _assign_issue(obj, mesh, state, kind, selected, allowed):
    if state.domain == 1:
        if not allowed:
            return "Rod 只能指定给不属于面的独立边"
    elif state.domain == 2:
        owners = data.sides(mesh)
        roles = {k: data.tags(obj, mesh, k, owners) for k in _FACE_KINDS}
        for name in ("SHELL", "SOLID"):
            data.indices(mesh, name)  # Validate both ID domains before writing.
        issue = _can_replace(roles, owners, selected)
        if issue:
            return issue
        if kind == "STATIC_VOLUME":
            state.pieces = _closed(mesh, selected, False)
            if not state.pieces:
                return "Static 体区需要完整闭合外壳"
        if kind == "RIGID":
            fixed = data.tags(obj, mesh, "FIXED")
            if fixed.any() and any(fixed[list(mesh.polygons[int(i)].vertices)].any() for i in selected):
                return "刚体与 PPF Fixed 冲突，请在 Pin 中设置刚体锚点"
    return ""


def _inspect(context, state, slot, mesh):
    obj = context.active_object
    cfg = obj.ppfmix_settings
    kind = slot.kind
    domain = state.domain = data.DOMAIN[kind]
    mask = data.tags(obj, mesh, kind)
    values = data.indices(mesh, kind) if kind in data.IDS else None
    used = data.members(cfg, slot, mask, values)
    count = int(used.sum())
    state.can_remove = count == 0
    state.can_copy = kind in data.IDS
    state.message = f"已指定 {count} {_DOMAIN[domain]} · 进入编辑模式选择{_DOMAIN[domain]}"
    if context.mode != "EDIT_MESH":
        return
    modes = [i for i, on in enumerate(context.tool_settings.mesh_select_mode) if on]
    if domain == 0:
        state.message = "点约束请使用 Pin"
        return
    if modes != [domain]:
        # The mesh must be in one selection domain, not merely include it.
        if domain == 2:
            state.message = ("当前点选。按面分配，请只开启面选。" if modes == [0] else
                             "当前边选。按面分配，请只开启面选。" if modes == [1] else
                             "当前混选。按面分配，请只开启面选。")
        else:
            state.message = ("当前点选。Rod 按边分配，请只开启边选。" if modes == [0] else
                             "当前面选。Rod 按边分配，请只开启边选。" if modes == [2] else
                             "当前混选。Rod 按边分配，请只开启边选。")
        return
    bm = bmesh.from_edit_mesh(obj.data)
    rows = (bm.verts, bm.edges, bm.faces)[domain]
    if len(rows) != len(mask):
        raise ValueError("编辑网格编号已变化，请重新选择")
    visible = np.fromiter((not r.hide for r in rows), count=len(rows), dtype=bool)
    sel = np.fromiter((r.select for r in rows), count=len(rows), dtype=bool) & visible
    selected = np.flatnonzero(sel)
    add = np.flatnonzero(used & visible & ~sel)
    remove = np.flatnonzero(used & sel)
    if len(add):
        state.actions["SELECT"] = add
    if len(remove):
        state.actions["DESELECT"] = remove
        rejection = ""
        if domain == 2:
            owners = data.sides(mesh)
            roles = {k: data.tags(obj, mesh, k, owners) for k in _FACE_KINDS}
            rejection = _can_replace(roles, owners, remove)
        if not rejection:
            state.actions["CLEAR"] = remove
    state.message = f"已选 {len(selected)} {_DOMAIN[domain]} · 当前材质 {count} {_DOMAIN[domain]}"
    if not len(selected):
        return
    loose = domain != 1 or all(not edge.link_faces for edge in rows if edge.select and not edge.hide)
    issue = _assign_issue(obj, mesh, state, kind, selected, loose)
    if issue:
        state.message = issue
    elif len(remove) != len(selected):
        state.actions["ASSIGN"] = selected


def inspect(context):
    state = State()
    if not _editable(context):
        if context.active_object and mode.source_of(context.active_object) != context.active_object:
            state.message = "解算表面 · 点编辑分区返回原网格"
        elif len(context.objects_in_mode or ()) > 1:
            state.message = "请只编辑一个分区网格"
        else:
            state.message = "请选择可编辑的独立原网格"
        return state
    obj = context.active_object
    cfg = obj.ppfmix_settings
    state.can_edit = state.can_add = True
    try:
        data.validate_registry(cfg)
        slot = data.active(cfg)
        if slot:
            with data.live_mesh(obj) as mesh:
                _inspect(context, state, slot, mesh)
    except (ValueError, RuntimeError, KeyError) as exc:
        return State(message=str(exc))
    return state


def _write(mesh, domain, index, changes):
    specs = []
    for key, (kind, value) in changes.items():
        values = data.read_attr(mesh, key, domain, kind)
        values[index] = value
        if values.any() or key in mesh.attributes or (key in data.SIDES and
                any(np.any(changes[k][1]) for k in data.SIDES)):
            specs.append((key, kind, values))
    for key, kind, values in specs:
        attr = mesh.attributes.get(key)
        if attr is None:
            attr = mesh.attributes.new(key, kind, domain)
        attr.data.foreach_set("value", values)


def _assign_faces(obj, slot, index, pieces, clear):
    mesh = obj.data
    kind = None if clear else slot.kind
    labels = np.zeros(len(mesh.polygons), dtype=np.int32)
    if kind == "SOLID":
        # The material belongs to the picked faces; the volume mesher checks
        # closure of their union, never the closure of each material alone.
        old = data.sides(mesh).max(axis=1)
        labels[index] = np.maximum(1, old[index])
    elif kind == "STATIC_VOLUME":
        # A slot can cover multiple disconnected closed regions. Give each
        # region a separate cell number and retain the shared material ID.
        original = data.sides(mesh)
        original[index] = 0
        occupied = set(np.abs(np.unique(original)))
        number = 1
        for part in pieces:
            while number in occupied:
                number += 1
            labels[part] = -number
            number += 1
    changes = {data.SIDES[0]: ("INT", labels[index]), data.SIDES[1]: ("INT", 0)}
    changes.update({data.MASKS[k]: ("BOOLEAN", kind == k)
                    for k in ("SHELL", "FIXED_FACE", "RIGID")})
    changes.update({data.IDS[k]: ("INT", slot.uid if kind == k else 0)
                    for k in ("SHELL", "SOLID")})
    _write(mesh, "FACE", index, changes)


def _assign(context, slot, state, index, clear):
    obj = context.active_object
    kind = slot.kind
    bm = bmesh.from_edit_mesh(obj.data)
    (bm.verts, bm.edges, bm.faces)[state.domain].index_update()
    # BOOLEAN attributes aren't available as BMesh layers in Blender 4.3.
    # Flush once on an explicit assignment, never on redraw or selection.
    if bpy.ops.object.mode_set(mode="OBJECT") != {"FINISHED"}:
        raise ValueError("未能同步编辑网格")
    try:
        if state.domain == 2:
            _assign_faces(obj, slot, index, state.pieces, clear)
        elif state.domain == 1:
            _write(obj.data, "EDGE", index,
                   {data.MASKS[kind]: ("BOOLEAN", not clear),
                    data.IDS[kind]: ("INT", 0 if clear else slot.uid)})
        obj.data.update()
    finally:
        bpy.ops.object.mode_set(mode="EDIT")


def _selection(obj, domain, index, select):
    bm = bmesh.from_edit_mesh(obj.data)
    elements = (bm.verts, bm.edges, bm.faces)[domain]
    elements.ensure_lookup_table()
    for i in index:
        elements[i].select_set(select)
    bm.select_flush_mode()
    bm.select_history.validate()
    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)


class PPFMIX_OT_slot_add(bpy.types.Operator):
    bl_idname = "ppf_mix.slot_add"
    bl_label = "添加物理材质槽"
    bl_description = "新增物理材质；可在尚未指定时更改类型"
    bl_options = {"UNDO"}
    kind: bpy.props.EnumProperty(items=(("AUTO", "自动", "按选择模式给出初始类型", 0), *data.MATERIAL_ITEMS),
                                 default="AUTO")

    @classmethod
    def poll(cls, context):
        return _editable(context)

    def execute(self, context):
        obj = context.active_object
        cfg = obj.ppfmix_settings
        try:
            data.validate_registry(cfg)
            data.hydrate(obj)
            kind = self.kind
            if kind == "AUTO":
                flags = context.tool_settings.mesh_select_mode if context.mode == "EDIT_MESH" else (0, 0, 1)
                kind = "ROD" if flags[1] else "SHELL"
            data.add(cfg, kind)
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class PPFMIX_OT_slot_copy(bpy.types.Operator):
    bl_idname = "ppf_mix.slot_copy"
    bl_label = "复制物理材质"
    bl_description = "复制参数到独立材质，不移动已指定的元素；仅限 Shell、Rod 和 Solid"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return _editable(context)

    def execute(self, context):
        cfg = context.active_object.ppfmix_settings
        slot = data.active(cfg)
        if not slot or not inspect(context).can_copy:
            self.report({"ERROR"}, "只能复制 Shell、Rod 和 Solid 材质")
            return {"CANCELLED"}
        data.add(cfg, slot.kind, copy=slot)
        return {"FINISHED"}


class PPFMIX_OT_slot_remove(bpy.types.Operator):
    bl_idname = "ppf_mix.slot_remove"
    bl_label = "删除空材质槽"
    bl_description = "仅删除未使用的槽；已指定的元素需先明确改派或清除"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return _editable(context)

    def execute(self, context):
        cfg = context.active_object.ppfmix_settings
        if not inspect(context).can_remove:
            self.report({"ERROR"}, "当前槽不可删除，请先改派或清除已指定元素")
            return {"CANCELLED"}
        i = cfg.active_material_index
        cfg.material_slots.remove(i)
        cfg.active_material_index = data.visible_index(cfg, i)
        return {"FINISHED"}


class PPFMIX_OT_slot_action(bpy.types.Operator):
    bl_idname = "ppf_mix.slot_action"
    bl_label = "编辑物理材质指派"
    bl_options = {"UNDO"}
    action: bpy.props.EnumProperty(items=_ACTIONS)

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and _editable(context)

    @classmethod
    def description(cls, context, properties):
        return next((s for code, _, s in _ACTIONS if properties.action == code), cls.bl_label)

    def execute(self, context):
        state = inspect(context)
        indices = state.actions.get(self.action)
        if indices is None or not len(indices):
            self.report({"ERROR"}, state.message)
            return {"CANCELLED"}
        try:
            obj = context.active_object
            indices = indices.tolist()
            if self.action in {"ASSIGN", "CLEAR"}:
                _assign(context, data.active(obj.ppfmix_settings), state, indices, self.action == "CLEAR")
            else:
                _selection(obj, state.domain, indices, self.action == "SELECT")
        except (ValueError, RuntimeError, IndexError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class PPFMIX_OT_select_unassigned_faces(bpy.types.Operator):
    bl_idname = "ppf_mix.select_unassigned_faces"
    bl_label = "选择未分配材质的面"
    bl_description = "切到面选择，只选当前编辑网格中可见且未指定随心配物理材质的面，不修改材质"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH" and _editable(context)

    def execute(self, context):
        obj = context.active_object
        try:
            with data.live_mesh(obj) as mesh:
                owners = data.sides(mesh)
                assigned = np.logical_or.reduce(
                    [data.tags(obj, mesh, kind, owners) for kind in _FACE_KINDS])
            bm = bmesh.from_edit_mesh(obj.data)
            if len(bm.faces) != len(assigned):
                raise ValueError("编辑网格已变化，请重试")
            if (tuple(context.tool_settings.mesh_select_mode) != (False, False, True)
                    and bpy.ops.mesh.select_mode(type="FACE") != {"FINISHED"}):
                raise RuntimeError("无法切换到面选择")
            bpy.ops.mesh.select_all(action="DESELECT")
            count = 0
            for face, has_material in zip(bm.faces, assigned):
                if not face.hide and not has_material:
                    face.select_set(True)
                    count += 1
            bm.select_flush_mode()
            bm.select_history.validate()
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        except (ValueError, RuntimeError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"已选中 {count} 个未分配物理材质的面")
        return {"FINISHED"}


class PPFMIX_UL_material_slots(bpy.types.UIList):
    def filter_items(self, context, cfg, propname):
        # Filter rather than delete: older files may own point rows with
        # saved IDs/name/parameters. Geometry/Pin membership is independent.
        return [0 if item.kind in data.POINT_GROUPS else self.bitflag_filter_item
                for item in getattr(cfg, propname)], []

    def draw_item(self, context, layout, cfg, item, icon, active_data, active_propname, index):
        icons = {"SHELL": "FACESEL", "SOLID": "MESH_CUBE", "ROD": "EDGESEL", "RIGID": "MESH_ICOSPHERE",
                 "STATIC": "VERTEXSEL", "FIXED": "LOCKED", "FIXED_FACE": "MOD_PHYSICS",
                 "STATIC_VOLUME": "MESH_CUBE"}
        row = layout.row(align=True)
        row.prop(item, "display_name", text="", emboss=False, icon=icons[item.kind])
        if item.name != item.auto_name:
            row.label(text=data.LABEL[item.kind])
        swatch = row.row(align=True)
        swatch.ui_units_x = 1.55
        swatch.prop(item, "preview_color", text="")


def _button(layout, enabled, operator, **kw):
    row = layout.row(align=True)
    row.enabled = bool(enabled)
    return row.operator("ppf_mix." + operator, **kw)


def draw(layout, context, cfg, group):
    if cfg is None:
        cfg = context.window_manager.ppfmix_empty_settings
        state = State(message="请添加并选中本组的网格")
    else:
        state = inspect(context)
    slot = data.active(cfg)
    line = layout.row()
    line.enabled = state.can_edit
    line.template_list("PPFMIX_UL_material_slots", group.uuid, cfg, "material_slots",
                       cfg, "active_material_index", rows=3, maxrows=3)
    col = line.column(align=True)
    for name, icon, enabled in (("slot_add", "ADD", state.can_add),
                                ("slot_remove", "REMOVE", state.can_remove),
                                ("slot_copy", "DUPLICATE", state.can_copy)):
        _button(col, enabled, name, text="", icon=icon)
    actions = layout.row(align=True)
    for action, title, _ in _ACTIONS:
        _button(actions, action in state.actions, "slot_action", text=title).action = action
    _button(layout, state.can_edit and context.mode == "EDIT_MESH",
            "select_unassigned_faces", icon="FACESEL")
    layout.label(text=state.message, icon="INFO")
    if not slot:
        return
    body = layout.column(align=True)
    body.enabled = state.can_edit
    row = body.row()
    row.enabled = state.can_remove and slot.kind != "STATIC_VOLUME" and not len(slot.material_maps)
    row.prop(slot, "kind", text="类型")
    from . import slot_material
    slot_material.draw(body, slot, data.parameter_owner(cfg, slot), data.PARAMETERS.get(slot.kind, ()))
    from . import slot_weights
    slot_weights.draw(body, slot)


CLASSES = (PPFMIX_OT_slot_add, PPFMIX_OT_slot_copy, PPFMIX_OT_slot_remove,
           PPFMIX_OT_slot_action, PPFMIX_OT_select_unassigned_faces,
           PPFMIX_UL_material_slots)
