# File: ui/dynamics/fluid_panel.py
# License: Apache v2.0

"""Clean-room UI panels for Fluid Simulator (`FLUIDSIM_PT_FluidSimulator`)
and Flow View (`FLOWVIEW_PT_FlowView`)."""

import bpy  # pyright: ignore
from bpy.types import Panel, UIList  # pyright: ignore

from ...core.fluid_cache import (
    get_fetched_fluid_frames,
    get_fluid_frame_for_blender_frame,
    get_last_run_stats,
    get_tracer_engine,
)
from ...core.utils import get_category_name
from ...models.fluid_sim import (
    BYTES_PER_CELL_ESTIMATE,
    collect_sim_geometry_stats,
    emitter_cells_across,
    emitter_is_idle,
    get_groups_for_fluid_sim,
    resolve_effective_cell_size,
    resolve_emitter_object,
    validate_emitter_item,
)
from ...models.groups import get_addon_data, has_addon_data, iterate_active_object_groups
from .fluid_ops import slice_view_is_saved


class SCENE_UL_FluidSims(UIList):
    bl_idname = "S1_SCENE_UL_FluidSims"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.prop(item, "name", text="", emboss=False, icon="FORCE_WIND")
            groups = get_groups_for_fluid_sim(context.scene, item.name)
            row.label(text=f"{len(groups)} 组")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.name, icon="FORCE_WIND")


class SCENE_UL_FluidEmitters(UIList):
    bl_idname = "S1_SCENE_UL_FluidEmitters"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            obj = resolve_emitter_object(item)
            ok, _err = validate_emitter_item(context, item, data)
            ic = "ERROR" if not ok else ("CONE" if item.nozzle_shape != "NONE" else "MESH_DATA")
            label = obj.name if obj is not None else (item.name or "缺失物体")
            row.label(text=label, icon=ic)
            if item.aim == "OBJECT_AXIS":
                row.label(text=f"{item.speed:g} m/s")
            else:
                v = item.velocity
                spd = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5
                row.label(text=f"{spd:.1f} m/s")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.name)


class FLUIDSIM_PT_FluidSimulator(Panel):
    @classmethod
    def poll(cls, context):
        from ..layout import classic_visible
        return classic_visible(context) and cls.content_poll(context)

    @classmethod
    def content_poll(cls, context):
        return has_addon_data(context.scene)

    bl_label = "流体模拟器"
    bl_idname = "S1_FLUIDSIM_PT_FluidSimulator"
    bl_order = 15
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        if not has_addon_data(context.scene):
            return
        state = get_addon_data(context.scene).state

        # Multi-sim list + add/remove
        row = layout.row()
        row.template_list(
            "S1_SCENE_UL_FluidSims",
            "",
            state,
            "fluid_sims",
            state,
            "fluid_sims_index",
            rows=2,
        )
        col = row.column(align=True)
        col.operator("s1_scene.fluid_sim_add", icon="ADD", text="")
        col.operator("s1_scene.fluid_sim_remove", icon="REMOVE", text="")

        if not state.fluid_sims or not (0 <= state.fluid_sims_index < len(state.fluid_sims)):
            layout.label(text="点击 + 添加流体模拟器，并在动力学组中绑定", icon="INFO")
            return

        sim = state.fluid_sims[state.fluid_sims_index]
        groups = get_groups_for_fluid_sim(context.scene, sim.name)
        if groups:
            names = "、".join(g.name for g in groups[:6])
            if len(groups) > 6:
                names += f" 等 {len(groups)} 个组"
            layout.label(text=f"影响物理组：{names}", icon="OUTLINER_COLLECTION")
        else:
            layout.label(text="动力学组 → 材质参数 → 流体模拟器", icon="INFO")

        # --- Grid Box ---
        grid_box = layout.box()
        grid_box.label(text="网格设置（自适应八叉树）", icon="MESH_GRID")
        grid_box.prop(sim, "cell_from")
        if sim.cell_from == "VALUE":
            grid_box.prop(sim, "cell_size")
        else:
            grid_box.prop(sim, "cells_per_edge")
            grid_box.prop(sim, "smallest_cell")
            grid_box.prop(sim, "object_share")
        grid_box.prop(sim, "max_cells")

        geometry_stats = collect_sim_geometry_stats(context, sim)
        eff_cell, reason, est_cells, max_mb = resolve_effective_cell_size(context, sim, geometry_stats=geometry_stats)
        has_geometry = len(geometry_stats[0]) > 0
        if sim.cell_from == "SMALLEST_TRIANGLE":
            grid_box.label(text=f"推导单元尺寸：{eff_cell:.4f} m（{reason}）", icon="INFO")
        if has_geometry:
            grid_box.label(text=f"最大显存上限估算：~{max_mb:.0f} MB（初始约 {est_cells:,} 单元）")
        else:
            grid_box.label(text="暂无网格，请绑定物体或添加风嘴", icon="INFO")
        if has_geometry and est_cells > int(sim.max_cells):
            warn_row = grid_box.row()
            warn_row.alert = True
            warn_row.label(text="初始表面细单元超过最大单元数，求解时将被迫粗化", icon="ERROR")

        # Pre-run Grid Preview toggle
        prev_row = grid_box.row(align=True)
        prev_row.prop(state, "fluid_grid_show", text="显示初始网格（运行前预览）", icon="GRID")
        if state.fluid_grid_show:
            s_row = grid_box.row(align=True)
            s_row.prop(state, "fluid_grid_axis", expand=True)
            grid_box.prop(state, "fluid_grid_position", slider=True)

        # Collapsible Advanced Grid
        adv_hdr = grid_box.row()
        adv_hdr.prop(
            state,
            "show_fluid_grid_expert",
            icon="TRIA_DOWN" if state.show_fluid_grid_expert else "TRIA_RIGHT",
            text="高级网格设置",
            emboss=False,
        )
        if state.show_fluid_grid_expert:
            col_a = grid_box.column(align=True)
            col_a.prop(sim, "detail")
            col_a.prop(sim, "surface_cells")
            col_a.prop(sim, "levels")
            col_a.prop(sim, "rebuild_every")

        # --- Air Physics Box ---
        air_box = layout.box()
        air_box.label(text="空气物理参数", icon="FORCE_WIND")
        air_box.prop(sim, "air_density")
        air_box.prop(sim, "wind")
        air_box.prop(sim, "vorticity", slider=True)
        air_box.prop(sim, "two_way")

        # --- Emitters & Air Nozzles Box ---
        em_box = layout.box()
        em_box.label(text="吹风发射器与风嘴", icon="PARTICLES")
        noz_row = em_box.row(align=True)
        op_r = noz_row.operator("s1_scene.fluid_nozzle_add", text="添加圆形风嘴", icon="MESH_CIRCLE")
        op_r.shape = "ROUND"
        op_s = noz_row.operator("s1_scene.fluid_nozzle_add", text="添加条形风嘴", icon="MESH_PLANE")
        op_s.shape = "SLOT"

        list_row = em_box.row()
        list_row.template_list(
            "S1_SCENE_UL_FluidEmitters",
            "",
            sim,
            "emitters",
            sim,
            "emitters_index",
            rows=2,
        )
        ecol = list_row.column(align=True)
        ecol.operator("s1_scene.fluid_emitter_add", icon="ADD", text="")
        ecol.operator("s1_scene.fluid_emitter_remove", icon="REMOVE", text="")

        if 0 <= sim.emitters_index < len(sim.emitters):
            em = sim.emitters[sim.emitters_index]
            obj = resolve_emitter_object(em)
            ok, err = validate_emitter_item(context, em, sim)
            if not ok:
                w = em_box.row()
                w.alert = True
                w.label(text=err, icon="ERROR")
            elif emitter_is_idle(em, obj):
                em_box.label(text="提示：当前发射器静止且风速为 0，不会产生吹风", icon="INFO")

            em_box.prop(em, "aim")
            if em.aim == "OBJECT_AXIS":
                em_box.prop(em, "speed")
                tool_row = em_box.row(align=True)
                op_spd = tool_row.operator("s1_scene.fluid_nozzle_drag", text="拖风速(蓝)", icon="EMPTY_SINGLE_ARROW")
                op_spd.what = "SPEED"
                op_sz = tool_row.operator("s1_scene.fluid_nozzle_drag", text="拖口径(橙)", icon="FULLSCREEN_ENTER")
                op_sz.what = "SIZE"
                tool_row.operator("s1_scene.fluid_nozzle_aim", text="瞄准点击处", icon="PIVOT_CURSOR")
                cells_w = emitter_cells_across(obj, eff_cell)
                if cells_w is not None and cells_w < 8.0:
                    em_box.label(text=f"提示：风嘴口径仅约 {cells_w:.1f} 个单元（建议 ≥ 8 单元）", icon="INFO")
            else:
                em_box.prop(em, "velocity")

            em_box.prop(em, "use_frame_range")
            if em.use_frame_range:
                fr = em_box.row(align=True)
                fr.prop(em, "frame_start")
                fr.prop(em, "frame_end")

        # --- Pressure Solver Box ---
        p_box = layout.box()
        p_hdr = p_box.row()
        p_hdr.prop(
            state,
            "show_fluid_pressure",
            icon="TRIA_DOWN" if state.show_fluid_pressure else "TRIA_RIGHT",
            text="压力求解器设置",
            emboss=False,
        )
        if state.show_fluid_pressure:
            col_p = p_box.column(align=True)
            col_p.prop(sim, "max_iterations")
            col_p.prop(sim, "residual")
            col_p.prop(sim, "residual_speed")
            col_p.prop(sim, "sweeps")
            col_p.prop(sim, "stop_unsolved")

        # --- Last Run Diagnostics ---
        stats = get_last_run_stats(sim.name)
        if stats is not None:
            w_box = layout.box()
            w_hdr = w_box.row()
            w_hdr.prop(
                state,
                "show_fluid_work",
                icon="TRIA_DOWN" if state.show_fluid_work else "TRIA_RIGHT",
                text=f"上次运行统计（已拉取 {stats['fetched_count']} 帧）",
                emboss=False,
            )
            if state.show_fluid_work:
                w_box.label(text=f"压力迭代：末步 {stats['last_iterations']} / 峰值 {stats['most_iterations']}")
                w_box.label(text=f"相对残差：末步 {stats['last_residual']:.2e} / 峰值 {stats['most_residual']:.2e}")
                if stats["cut_short"] > 0:
                    wr = w_box.row()
                    wr.alert = True
                    wr.label(text=f"达到迭代上限步数：{stats['cut_short']}", icon="ERROR")
                w_box.label(text=f"总网格单元：{stats['cells']:,}（~{stats['mem_mb']:.0f} MB）")
                w_box.label(text=f"流体单步耗时：{stats['seconds'] * 1000.0:.1f} ms")


class FLOWVIEW_PT_FlowView(Panel):
    @classmethod
    def poll(cls, context):
        from ..layout import classic_visible
        return classic_visible(context) and cls.content_poll(context)

    @classmethod
    def content_poll(cls, context):
        return has_addon_data(context.scene)

    bl_label = "流场视图"
    bl_idname = "S1_FLOWVIEW_PT_FlowView"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_parent_id = "S1_FLUIDSIM_PT_FluidSimulator"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        if not has_addon_data(context.scene):
            return
        state = get_addon_data(context.scene).state
        self.layout.prop(state, "flow_view_show", text="")

    def draw(self, context):
        layout = self.layout
        if not has_addon_data(context.scene):
            return
        state = get_addon_data(context.scene).state
        fetched = get_fetched_fluid_frames()

        if not fetched:
            layout.label(text="尚未拉取流体帧：请传输运行后点击拉取动画", icon="INFO")
            return

        layout.enabled = bool(state.flow_view_show)
        layout.prop(state, "flow_view_kind")

        kind = state.flow_view_kind
        if kind == "COLORS":
            layout.prop(state, "flow_view_quantity")

        if kind in {"COLORS", "ARROWS", "CELLS"}:
            ax_row = layout.row(align=True)
            ax_row.prop(state, "flow_view_axis", expand=True)
            layout.prop(state, "flow_view_position", slider=True)
            # Show physical coordinate of slice
            start_frame = int(getattr(state, "start_frame", 1))
            by_sim, _, _ = get_fluid_frame_for_blender_frame(context.scene.frame_current, start_frame)
            if by_sim:
                frm = next(iter(by_sim.values()))
                lo, hi = frm.bounds_blender()
                ai = {"X": 0, "Y": 1, "Z": 2}[state.flow_view_axis]
                coord = float(lo[ai] + state.flow_view_position * (hi[ai] - lo[ai]))
                layout.label(text=f"切片位置：{state.flow_view_axis} = {coord:.3f} m")
            look_label = "恢复原视角" if slice_view_is_saved(context) else "正视切片"
            layout.operator("s1_flow.look_at_slice", text=look_label, icon="VIEW_ORTHO")

        if kind in {"STREAMLINES", "ARROWS"}:
            layout.prop(state, "flow_view_density", slider=True)
        if kind == "COLORS":
            layout.prop(state, "flow_view_opacity", slider=True)
        if kind != "CELLS":
            layout.prop(state, "flow_view_auto_range")
            if not state.flow_view_auto_range:
                layout.prop(state, "flow_view_top")

        if kind == "TRACERS":
            t_box = layout.box()
            t_box.label(text="示踪粒子设置", icon="PARTICLES")
            t_box.prop(state, "flow_tracer_release")
            if state.flow_tracer_release == "OBJECT_BOX":
                t_box.prop(state, "flow_tracer_object")
            t_box.prop(state, "flow_tracer_steady")
            if not state.flow_tracer_steady:
                t_box.prop(state, "flow_tracer_frame")
            t_box.prop(state, "flow_tracer_count")
            t_box.prop(state, "flow_tracer_life")
            t_box.prop(state, "flow_tracer_trail")
            done, total = get_tracer_engine().progress()
            if total > 0 and done < total:
                t_box.label(text=f"正在追踪示踪粒子：{done} / {total} 帧", icon="TIME")

        # Save Picture / Save Animation
        out_row = layout.row(align=True)
        op_img = out_row.operator("s1_flow.save_pictures", text="保存当前图", icon="IMAGE_DATA")
        op_img.animation = False
        op_vid = out_row.operator("s1_flow.save_pictures", text="导出流场动画", icon="RENDER_ANIMATION")
        op_vid.animation = True


classes = (
    SCENE_UL_FluidSims,
    SCENE_UL_FluidEmitters,
    FLUIDSIM_PT_FluidSimulator,
    FLOWVIEW_PT_FlowView,
)


def register():
    from ... import i18n as _ppf_i18n
    for cls in classes:
        _ppf_i18n.register_class(cls)


def unregister():
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
