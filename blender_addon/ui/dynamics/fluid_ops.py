# File: ui/dynamics/fluid_ops.py
# License: Apache v2.0

"""Clean-room operators for Fluid Simulator, Air Nozzles, and Flow View."""

import math
import os
import bmesh  # pyright: ignore
import bpy  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from bpy_extras import view3d_utils  # pyright: ignore
from mathutils import Euler, Matrix, Vector  # pyright: ignore

from ...core.fluid_cache import get_fluid_frame_for_blender_frame, mark_preview_dirty
from ...core.utils import redraw_all_areas
from ...core.uuid_registry import get_or_create_object_uuid
from ...i18n.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, StringProperty
from ...models.fluid_sim import (
    _unique_sim_name,
    get_groups_for_fluid_sim,
    resolve_emitter_object,
)
from ...models.groups import get_addon_data, iterate_active_object_groups
from .fluid_view_overlay import compute_nozzle_handles

# Remember previous viewport orientation for Look at Slice toggle
_saved_slice_view = {}


def _build_nozzle_mesh(mesh, shape: str, radius: float, width: float, height: float, depth: float = 0.08):
    """Build a closed, outward-oriented nozzle mesh centered at origin, opening facing +Z."""
    bm = bmesh.new()
    try:
        if shape == "SLOT":
            hw = max(float(width) * 0.5, 0.005)
            hh = max(float(height) * 0.5, 0.005)
            hd = max(float(depth) * 0.5, 0.005)
            bmesh.ops.create_cube(bm, size=2.0)
            for v in bm.verts:
                v.co.x *= hw
                v.co.y *= hh
                v.co.z *= hd
        else:
            r = max(float(radius), 0.005)
            d = max(float(depth), 0.005)
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=32,
                radius1=r,
                radius2=r,
                depth=d,
            )
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def _create_nozzle_object(context, sim, shape: str, radius=0.15, width=0.30, height=0.08):
    base = "圆形风嘴" if shape == "ROUND" else "条形风嘴"
    mesh = bpy.data.meshes.new(base)
    _build_nozzle_mesh(mesh, shape, radius, width, height)
    obj = bpy.data.objects.new(base, mesh)
    context.collection.objects.link(obj)
    obj.location = context.scene.cursor.location.copy()
    # Blow along +X by default: rotate local +Z onto world +X (+90 deg around Y)
    obj.rotation_euler = Euler((0.0, math.pi * 0.5, 0.0), "XYZ")
    obj.display_type = "WIRE"

    uid = get_or_create_object_uuid(obj)
    em = sim.emitters.add()
    em.obj_uuid = uid
    em.name = obj.name
    em.aim = "OBJECT_AXIS"
    em.speed = 5.0
    em.nozzle_shape = shape
    em.nozzle_radius = float(radius)
    em.nozzle_width = float(width)
    em.nozzle_height = float(height)
    sim.emitters_index = len(sim.emitters) - 1
    return obj, em


class SCENE_OT_FluidSimAdd(Operator):
    bl_idname = "s1_scene.fluid_sim_add"
    bl_label = "添加流体模拟器"
    bl_description = "向当前场景添加一个新的双向耦合空气流体模拟器"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        name = _unique_sim_name(state.fluid_sims, "Air")
        sim = state.fluid_sims.add()
        sim["_prev_name"] = name
        sim.name = name
        state.fluid_sims_index = len(state.fluid_sims) - 1
        mark_preview_dirty()
        redraw_all_areas(context)
        return {"FINISHED"}


class SCENE_OT_FluidSimRemove(Operator):
    bl_idname = "s1_scene.fluid_sim_remove"
    bl_label = "移除流体模拟器"
    bl_description = "移除选中的流体模拟器及其发射器条目（保留场景中的网格物体）"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        idx = int(state.fluid_sims_index)
        if not (0 <= idx < len(state.fluid_sims)):
            return {"CANCELLED"}
        removed_name = state.fluid_sims[idx].name
        groups_using = get_groups_for_fluid_sim(context.scene, removed_name)
        state.fluid_sims.remove(idx)
        state.fluid_sims_index = min(idx, len(state.fluid_sims) - 1)
        if groups_using:
            self.report(
                {"WARNING"},
                f"有 {len(groups_using)} 个物理组仍引用流体模拟器 '{removed_name}'，请在材质参数中重新选择或清空",
            )
        mark_preview_dirty()
        redraw_all_areas(context)
        return {"FINISHED"}


class SCENE_OT_FluidEmitterAdd(Operator):
    bl_idname = "s1_scene.fluid_emitter_add"
    bl_label = "添加选中网格为发射器"
    bl_description = "将当前选中的封闭网格物体添加为流体发射器"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        idx = int(state.fluid_sims_index)
        if not (0 <= idx < len(state.fluid_sims)):
            self.report({"ERROR"}, "请先添加一个流体模拟器")
            return {"CANCELLED"}
        sim = state.fluid_sims[idx]
        selected = [o for o in context.selected_objects if o.type == "MESH"]
        if not selected:
            self.report({"WARNING"}, "请先选中一个或多个封闭网格物体")
            return {"CANCELLED"}
        existing = {e.obj_uuid for e in sim.emitters if e.obj_uuid}
        added = 0
        for obj in selected:
            uid = get_or_create_object_uuid(obj)
            if uid in existing:
                continue
            em = sim.emitters.add()
            em.obj_uuid = uid
            em.name = obj.name
            em.aim = "WORLD"
            existing.add(uid)
            added += 1
        if added:
            sim.emitters_index = len(sim.emitters) - 1
            mark_preview_dirty()
            redraw_all_areas(context)
        return {"FINISHED"}


class SCENE_OT_FluidEmitterRemove(Operator):
    bl_idname = "s1_scene.fluid_emitter_remove"
    bl_label = "移除发射器"
    bl_description = "从当前流体模拟器列表移除选中的发射器（不删除场景物体）"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        idx = int(state.fluid_sims_index)
        if not (0 <= idx < len(state.fluid_sims)):
            return {"CANCELLED"}
        sim = state.fluid_sims[idx]
        eidx = int(sim.emitters_index)
        if not (0 <= eidx < len(sim.emitters)):
            return {"CANCELLED"}
        sim.emitters.remove(eidx)
        sim.emitters_index = min(eidx, len(sim.emitters) - 1)
        mark_preview_dirty()
        redraw_all_areas(context)
        return {"FINISHED"}


class SCENE_OT_FluidNozzleAdd(Operator):
    bl_idname = "s1_scene.fluid_nozzle_add"
    bl_label = "添加空气风嘴"
    bl_description = "在 3D 游标处创建圆形或条形风嘴发射器，默认沿 +X 方向吹风"
    bl_options = {"REGISTER", "UNDO"}

    shape: EnumProperty(
        name="风嘴形状",
        items=[("ROUND", "圆形风嘴", "圆形截面喷嘴"), ("SLOT", "条形风嘴", "矩形条缝喷嘴")],
        default="ROUND",
    )  # pyright: ignore

    def execute(self, context):
        if context.mode != "OBJECT":
            self.report({"WARNING"}, "请在物体模式下添加风嘴")
            return {"CANCELLED"}
        state = get_addon_data(context.scene).state
        if not state.fluid_sims:
            bpy.ops.scene.fluid_sim_add()
        idx = max(0, min(int(state.fluid_sims_index), len(state.fluid_sims) - 1))
        sim = state.fluid_sims[idx]
        obj, _ = _create_nozzle_object(context, sim, self.shape)
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        mark_preview_dirty()
        redraw_all_areas(context)
        return {"FINISHED"}


class SCENE_OT_FluidNozzleDrag(Operator):
    bl_idname = "s1_scene.fluid_nozzle_drag"
    bl_label = "拖拽调整风嘴"
    bl_description = "在视口拖拽调整选中风嘴的风速（蓝点）或口径尺寸（橙点），按住 Ctrl 吸附、Esc 取消"
    bl_options = {"REGISTER", "UNDO"}

    what: EnumProperty(
        name="调整目标",
        items=[
            ("SPEED", "风速（蓝点）", "拖拽蓝点调整风嘴风速"),
            ("SIZE", "口径（橙点）", "拖拽橙点调整风嘴半径/宽度"),
        ],
        default="SPEED",
    )  # pyright: ignore

    def invoke(self, context, event):
        state = get_addon_data(context.scene).state
        if not (0 <= state.fluid_sims_index < len(state.fluid_sims)):
            self.report({"WARNING"}, "没有选中的流体模拟器")
            return {"CANCELLED"}
        sim = state.fluid_sims[state.fluid_sims_index]
        if not (0 <= sim.emitters_index < len(sim.emitters)):
            self.report({"WARNING"}, "请先在发射器列表中选中一个风嘴")
            return {"CANCELLED"}
        em = sim.emitters[sim.emitters_index]
        obj = resolve_emitter_object(em)
        if obj is None or em.aim != "OBJECT_AXIS":
            self.report({"WARNING"}, "仅支持对“物体 Z 轴”吹风方式的风嘴进行拖拽")
            return {"CANCELLED"}
        self._sim_idx = int(state.fluid_sims_index)
        self._em_idx = int(sim.emitters_index)
        self._obj_name = obj.name
        self._scene_pointer = context.scene.as_pointer()
        self._sim_pointer = sim.as_pointer()
        self._emitter_pointer = em.as_pointer()
        self._emitter_uuid = str(em.obj_uuid)
        self._emitter_name = str(em.name)
        self._object_session_uid = int(obj.session_uid)
        self._orig_speed = float(em.speed)
        self._orig_radius = float(em.nozzle_radius)
        self._orig_width = float(em.nozzle_width)
        self._orig_height = float(em.nozzle_height)
        self._orig_scale = obj.scale.copy()
        self._start_mouse_x = event.mouse_region_x
        context.window_manager.modal_handler_add(self)
        context.area.header_text_set(
            "左右拖动调整" + ("风速" if self.what == "SPEED" else "口径") + " | Ctrl 吸附 | 左键确认 | Esc 取消"
        )
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        # Undo, redo, scene changes and list edits may invalidate an index or
        # leave it pointing at a different entry. Never edit a replacement.
        try:
            state = get_addon_data(context.scene).state
            valid = context.scene.as_pointer() == self._scene_pointer
            valid = valid and 0 <= self._sim_idx < len(state.fluid_sims)
            sim = state.fluid_sims[self._sim_idx] if valid else None
            valid = valid and sim.as_pointer() == self._sim_pointer
            valid = valid and 0 <= self._em_idx < len(sim.emitters)
            em = sim.emitters[self._em_idx] if valid else None
            valid = valid and em.as_pointer() == self._emitter_pointer
            valid = valid and str(em.obj_uuid) == self._emitter_uuid and str(em.name) == self._emitter_name
            obj = bpy.data.objects.get(self._obj_name) if valid else None
            valid = valid and obj is not None and int(obj.session_uid) == self._object_session_uid
        except (AttributeError, IndexError, ReferenceError, RuntimeError):
            valid = False
        if not valid:
            if context.area is not None:
                context.area.header_text_set(None)
            self.report({"WARNING"}, "风嘴或模拟器已改变，拖拽已结束")
            return {"CANCELLED"}

        if event.type == "MOUSEMOVE":
            dx = float(event.mouse_region_x - self._start_mouse_x)
            if self.what == "SPEED":
                val = self._orig_speed + dx * 0.05
                if event.ctrl:
                    val = round(val * 2.0) / 2.0
                em.speed = max(-100.0, min(100.0, val))
                context.area.header_text_set(f"风嘴风速: {em.speed:.2f} m/s（左键确认 / Esc 取消）")
            else:
                factor = max(0.05, 1.0 + dx * 0.005)
                if em.nozzle_shape == "SLOT":
                    w = max(0.01, self._orig_width * factor)
                    if event.ctrl:
                        w = round(w, 2)
                    em.nozzle_width = w
                    _build_nozzle_mesh(obj.data, "SLOT", em.nozzle_radius, em.nozzle_width, em.nozzle_height)
                    context.area.header_text_set(f"条缝宽度: {em.nozzle_width:.3f} m（左键确认 / Esc 取消）")
                elif em.nozzle_shape == "ROUND":
                    r = max(0.005, self._orig_radius * factor)
                    if event.ctrl:
                        r = round(r, 2)
                    em.nozzle_radius = r
                    _build_nozzle_mesh(obj.data, "ROUND", em.nozzle_radius, em.nozzle_width, em.nozzle_height)
                    context.area.header_text_set(f"风嘴半径: {em.nozzle_radius:.3f} m（左键确认 / Esc 取消）")
                else:
                    obj.scale = (self._orig_scale.x * factor, self._orig_scale.y * factor, self._orig_scale.z)
                    context.area.header_text_set(f"发射器缩放倍率: {factor:.2f}x（左键确认 / Esc 取消）")
            mark_preview_dirty()
            redraw_all_areas(context)
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            context.area.header_text_set(None)
            return {"FINISHED"}

        if event.type in {"RIGHTMOUSE", "ESC"}:
            em.speed = self._orig_speed
            em.nozzle_radius = self._orig_radius
            em.nozzle_width = self._orig_width
            em.nozzle_height = self._orig_height
            if em.nozzle_shape in {"ROUND", "SLOT"}:
                _build_nozzle_mesh(obj.data, em.nozzle_shape, em.nozzle_radius, em.nozzle_width, em.nozzle_height)
            else:
                obj.scale = self._orig_scale
            context.area.header_text_set(None)
            mark_preview_dirty()
            redraw_all_areas(context)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}


class SCENE_OT_FluidNozzleAim(Operator):
    bl_idname = "s1_scene.fluid_nozzle_aim"
    bl_label = "瞄准点击处"
    bl_description = "点击场景中任意物体表面，将当前风嘴自动转向对准该点"
    bl_options = {"REGISTER", "UNDO"}

    point: FloatVectorProperty(name="目标点", size=3, default=(0.0, 0.0, 0.0))  # pyright: ignore
    use_point: BoolProperty(name="直接瞄准坐标", default=False)  # pyright: ignore

    def _aim_object_at(self, obj, target_pt: Vector):
        direction = target_pt - obj.matrix_world.translation
        if direction.length < 1e-6:
            return False
        quat = direction.normalized().to_track_quat("Z", "Y")
        obj.rotation_euler = quat.to_euler(obj.rotation_mode if obj.rotation_mode != "QUATERNION" else "XYZ")
        if obj.rotation_mode == "QUATERNION":
            obj.rotation_quaternion = quat
        return True

    def execute(self, context):
        state = get_addon_data(context.scene).state
        if not (0 <= state.fluid_sims_index < len(state.fluid_sims)):
            return {"CANCELLED"}
        sim = state.fluid_sims[state.fluid_sims_index]
        if not (0 <= sim.emitters_index < len(sim.emitters)):
            return {"CANCELLED"}
        em = sim.emitters[sim.emitters_index]
        obj = resolve_emitter_object(em)
        if obj is None or em.aim != "OBJECT_AXIS":
            self.report({"WARNING"}, "仅支持瞄准“物体 Z 轴”模式的风嘴")
            return {"CANCELLED"}
        if obj.parent is not None or len(obj.constraints) > 0:
            self.report({"WARNING"}, "风嘴受父级或约束控制，无法直接旋转瞄准")
            return {"CANCELLED"}
        self._aim_object_at(obj, Vector(self.point))
        mark_preview_dirty()
        redraw_all_areas(context)
        return {"FINISHED"}

    def invoke(self, context, event):
        if self.use_point:
            return self.execute(context)
        state = get_addon_data(context.scene).state
        if not (0 <= state.fluid_sims_index < len(state.fluid_sims)):
            return {"CANCELLED"}
        sim = state.fluid_sims[state.fluid_sims_index]
        if not (0 <= sim.emitters_index < len(sim.emitters)):
            return {"CANCELLED"}
        em = sim.emitters[sim.emitters_index]
        obj = resolve_emitter_object(em)
        if obj is None or em.aim != "OBJECT_AXIS":
            self.report({"WARNING"}, "请先选中一个“物体 Z 轴”风嘴")
            return {"CANCELLED"}
        if obj.parent is not None or len(obj.constraints) > 0:
            self.report({"WARNING"}, "风嘴受父级或约束控制，无法直接旋转瞄准")
            return {"CANCELLED"}
        self._obj_name = obj.name
        context.window_manager.modal_handler_add(self)
        context.area.header_text_set("在 3D 视口左键点击目标表面以瞄准风嘴 | Esc 取消")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"RIGHTMOUSE", "ESC"}:
            context.area.header_text_set(None)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            region = context.region
            rv3d = context.region_data
            coord = (event.mouse_region_x, event.mouse_region_y)
            origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
            ray_dir = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
            depsgraph = context.evaluated_depsgraph_get()
            hit, loc, _norm, _idx, _obj, _mat = context.scene.ray_cast(depsgraph, origin, ray_dir)
            if not hit:
                # Fall back to intersection with plane at origin
                t = max(1.0, (Vector((0.0, 0.0, 0.0)) - origin).dot(ray_dir))
                loc = origin + ray_dir * t
            obj = bpy.data.objects.get(self._obj_name)
            if obj is not None:
                self._aim_object_at(obj, loc)
            context.area.header_text_set(None)
            mark_preview_dirty()
            redraw_all_areas(context)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class FLOW_OT_LookAtSlice(Operator):
    bl_idname = "s1_flow.look_at_slice"
    bl_label = "正视切片"
    bl_description = "将 3D 视口正对当前流场切片（再次点击可恢复原视角）"
    bl_options = {"REGISTER"}

    def execute(self, context):
        rv3d = None
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                rv3d = area.spaces.active.region_3d
                break
        if rv3d is None:
            self.report({"WARNING"}, "未找到 3D 视图")
            return {"CANCELLED"}

        ptr = rv3d.as_pointer()
        if ptr in _saved_slice_view:
            loc, rot, dist, persp = _saved_slice_view.pop(ptr)
            rv3d.view_location = loc
            rv3d.view_rotation = rot
            rv3d.view_distance = dist
            rv3d.view_perspective = persp
            redraw_all_areas(context)
            return {"FINISHED"}

        _saved_slice_view[ptr] = (
            rv3d.view_location.copy(),
            rv3d.view_rotation.copy(),
            float(rv3d.view_distance),
            rv3d.view_perspective,
        )
        state = get_addon_data(context.scene).state
        axis = state.flow_view_axis
        start_frame = int(getattr(state, "start_frame", 1))
        by_sim, _, _ = get_fluid_frame_for_blender_frame(context.scene.frame_current, start_frame)
        center = Vector((0.0, 0.0, 0.0))
        dist = 3.0
        if by_sim:
            frm = next(iter(by_sim.values()))
            lo, hi = frm.bounds_blender()
            center = Vector(((lo + hi) * 0.5).tolist())
            dist = max(1.0, float((hi - lo).max()) * 1.6)

        if axis == "Z":
            rot = Euler((0.0, 0.0, 0.0), "XYZ").to_quaternion()  # Top
        elif axis == "Y":
            rot = Euler((math.pi * 0.5, 0.0, 0.0), "XYZ").to_quaternion()  # Front
        else:
            rot = Euler((math.pi * 0.5, 0.0, math.pi * 0.5), "XYZ").to_quaternion()  # Right

        rv3d.view_location = center
        rv3d.view_rotation = rot
        rv3d.view_distance = dist
        rv3d.view_perspective = "ORTHO"
        redraw_all_areas(context)
        return {"FINISHED"}


class FLOW_OT_SavePictures(Operator):
    bl_idname = "s1_flow.save_pictures"
    bl_label = "保存流场画面"
    bl_description = "将包含流场叠加层与图例的 3D 视口画面保存为图片或动画序列"
    bl_options = {"REGISTER"}

    animation: BoolProperty(name="导出整段动画", default=False)  # pyright: ignore
    filepath: StringProperty(name="输出路径", default="", subtype="FILE_PATH")  # pyright: ignore

    def execute(self, context):
        scene = context.scene
        fmt = scene.render.image_settings.file_format
        if not self.animation and fmt == "FFMPEG":
            self.report({"ERROR"}, "当前输出格式为视频（FFmpeg），保存单张图请先在输出属性改为 PNG/JPEG")
            return {"CANCELLED"}
        orig_path = scene.render.filepath
        if self.filepath:
            scene.render.filepath = self.filepath
        try:
            bpy.ops.render.opengl(animation=bool(self.animation), write_still=not bool(self.animation), view_context=True)
            out_dir = bpy.path.abspath(scene.render.filepath)
            self.report({"INFO"}, f"已导出流场画面至 {out_dir}")
        except Exception as exc:
            self.report({"ERROR"}, f"导出流场画面失败: {exc}")
            return {"CANCELLED"}
        finally:
            scene.render.filepath = orig_path
        return {"FINISHED"}


class GROUP_OT_ClearFluidSim(Operator):
    bl_idname = "s1_object.group_clear_fluid_sim"
    bl_label = "清除流体关联"
    bl_description = "断开当前物理组与流体模拟器的耦合"
    bl_options = {"REGISTER", "UNDO"}

    group_uuid: StringProperty(default="")  # pyright: ignore

    def execute(self, context):
        for grp in iterate_active_object_groups(context.scene):
            if grp.uuid == self.group_uuid:
                grp.fluid_sim = ""
                mark_preview_dirty()
                redraw_all_areas(context)
                return {"FINISHED"}
        return {"CANCELLED"}


def slice_view_is_saved(context) -> bool:
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            return area.spaces.active.region_3d.as_pointer() in _saved_slice_view
    return False


classes = (
    SCENE_OT_FluidSimAdd,
    SCENE_OT_FluidSimRemove,
    SCENE_OT_FluidEmitterAdd,
    SCENE_OT_FluidEmitterRemove,
    SCENE_OT_FluidNozzleAdd,
    SCENE_OT_FluidNozzleDrag,
    SCENE_OT_FluidNozzleAim,
    FLOW_OT_LookAtSlice,
    FLOW_OT_SavePictures,
    GROUP_OT_ClearFluidSim,
)


def register():
    from ... import i18n as _ppf_i18n
    for cls in classes:
        _ppf_i18n.register_class(cls)


def unregister():
    _saved_slice_view.clear()
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
