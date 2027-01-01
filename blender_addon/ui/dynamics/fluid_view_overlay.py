# File: ui/dynamics/fluid_view_overlay.py
# License: Apache v2.0

"""Clean-room GPU viewport overlay for Fluid Simulator (Show Grid, Nozzle handles)
and Flow View (Streamlines, Arrows, Colors, Cells, Tracers + 2D HUD colorbar/legend).

Compatible with Blender 4.2–5.2 (including 4.3 Goo Engine) via `ui.gpu_compat`.
"""

import math
from typing import Optional
import numpy as np
import bpy  # pyright: ignore
import blf  # pyright: ignore
import gpu  # pyright: ignore
from gpu_extras.batch import batch_for_shader  # pyright: ignore
from mathutils import Vector  # pyright: ignore

from ...core.fluid_cache import (
    build_flow_arrows_slice,
    build_flow_cells_slice,
    build_flow_colors_slice,
    build_flow_streamlines,
    build_preview_grid_slice,
    get_cache_versions,
    get_fluid_frame_for_blender_frame,
    get_global_range,
    get_tracer_engine,
    level_color,
    map_scalar_colors,
)
from ...models.fluid_sim import resolve_emitter_object
from ...models.groups import get_addon_data, has_addon_data
from ..gpu_compat import bind_shader, point_uniform_shader

_draw_handler_view = None
_draw_handler_pixel = None
_tracer_timer_active = False

# Cached GPU draw data so redraws stay fast while orbiting
_preview_cache = {"key": None, "data": None}
_flow_cache = {"key": None, "data": None}
_hud_state = {"colorbar": None, "grid_legend": None, "notice": "", "time_str": ""}

_AXIS_MAP = {"X": 0, "Y": 1, "Z": 2}
_AXIS_NAMES = ("X", "Y", "Z")


def invalidate_fluid_overlay():
    """Discard only the pre-run grid; fetched flow and tracer caches stay intact."""
    _preview_cache["key"] = None
    _preview_cache["data"] = None
    _hud_state["grid_legend"] = None


def _line_shader(smooth: bool = False):
    name = "SMOOTH_COLOR" if smooth else "UNIFORM_COLOR"
    try:
        return gpu.shader.from_builtin(name)
    except Exception:
        return gpu.shader.from_builtin("3D_SMOOTH_COLOR" if smooth else "3D_UNIFORM_COLOR")


def _flat_2d_shader(smooth: bool = False):
    name = "SMOOTH_COLOR" if smooth else "UNIFORM_COLOR"
    try:
        return gpu.shader.from_builtin(name)
    except Exception:
        return gpu.shader.from_builtin("2D_SMOOTH_COLOR" if smooth else "2D_UNIFORM_COLOR")


def compute_nozzle_handles(obj, emitter_item) -> Optional[dict]:
    """Compute 3D world-space nozzle rim, jet tip (blue dot), and rim handle (orange dot)."""
    if obj is None or emitter_item.aim != "OBJECT_AXIS":
        return None
    M = obj.matrix_world
    origin = M.translation.copy()
    z_axis = (M.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    x_axis = (M.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
    y_axis = (M.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
    dims = obj.dimensions
    # Half-length along local Z to place rim at front opening
    front_offset = 0.5 * float(dims.z)
    center_front = origin + z_axis * front_offset
    speed = float(emitter_item.speed)
    jet_len = max(0.15, min(3.0, 0.12 * abs(speed))) * (1.0 if speed >= 0.0 else -1.0)
    tip = center_front + z_axis * jet_len

    rim_pts = []
    if emitter_item.nozzle_shape == "SLOT":
        hw = 0.5 * max(float(dims.x), 0.01)
        hh = 0.5 * max(float(dims.y), 0.01)
        corners = [
            center_front + x_axis * hw + y_axis * hh,
            center_front - x_axis * hw + y_axis * hh,
            center_front - x_axis * hw - y_axis * hh,
            center_front + x_axis * hw - y_axis * hh,
        ]
        for k in range(4):
            rim_pts.append(corners[k])
            rim_pts.append(corners[(k + 1) % 4])
        rim_dot = center_front + x_axis * hw
        rim_radius = hw
    else:
        r = 0.5 * max(float(dims.x), float(dims.y), 0.01)
        segs = 32
        ring = [
            center_front + (x_axis * math.cos(2.0 * math.pi * k / segs) + y_axis * math.sin(2.0 * math.pi * k / segs)) * r
            for k in range(segs)
        ]
        for k in range(segs):
            rim_pts.append(ring[k])
            rim_pts.append(ring[(k + 1) % segs])
        rim_dot = center_front + x_axis * r
        rim_radius = r

    return {
        "origin": origin,
        "center_front": center_front,
        "z_axis": z_axis,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "tip": tip,
        "rim_dot": rim_dot,
        "rim_radius": rim_radius,
        "rim_lines": rim_pts,
    }


def _draw_nozzles(context, state):
    """Draw viewport guides & interactive dots for OBJECT_AXIS emitters/nozzles."""
    if not state.fluid_sims:
        return
    shader_u = _line_shader(False)
    pt_shader = point_uniform_shader()

    for sim in state.fluid_sims:
        for em in sim.emitters:
            obj = resolve_emitter_object(em)
            if obj is None or obj.hide_viewport or obj.name not in context.scene.objects:
                continue
            handles = compute_nozzle_handles(obj, em)
            if handles is None:
                continue
            # Rim loop (cyan-white)
            rim_co = [tuple(p) for p in handles["rim_lines"]]
            if rim_co:
                batch = batch_for_shader(shader_u, "LINES", {"pos": rim_co})
                shader_u.bind()
                shader_u.uniform_float("color", (0.25, 0.85, 1.0, 0.85))
                gpu.state.line_width_set(1.8)
                batch.draw(shader_u)
            # Jet arrow shaft + barbs
            cf = handles["center_front"]
            tip = handles["tip"]
            z_dir = (tip - cf)
            z_len = z_dir.length
            jet_lines = [tuple(cf), tuple(tip)]
            if z_len > 1e-4:
                zn = z_dir / z_len
                back = tip - zn * min(0.18 * z_len, 0.12)
                wing = min(0.10 * z_len, 0.06)
                for side in (handles["x_axis"], -handles["x_axis"], handles["y_axis"], -handles["y_axis"]):
                    jet_lines.append(tuple(tip))
                    jet_lines.append(tuple(back + side * wing))
            batch_j = batch_for_shader(shader_u, "LINES", {"pos": jet_lines})
            shader_u.bind()
            shader_u.uniform_float("color", (0.20, 0.65, 1.0, 0.95))
            gpu.state.line_width_set(2.2)
            batch_j.draw(shader_u)

            # Blue dot at tip (speed handle) + Orange dot on rim (size handle)
            gpu.state.program_point_size_set(True)
            for pt_pos, col in ((tip, (0.15, 0.55, 1.0, 1.0)), (handles["rim_dot"], (1.0, 0.55, 0.12, 1.0))):
                b_pt = batch_for_shader(pt_shader, "POINTS", {"pos": [tuple(pt_pos)]})
                bind_shader(pt_shader)
                pt_shader.uniform_float("color", col)
                try:
                    pt_shader.uniform_float("size", 10.0)
                except Exception:
                    gpu.state.point_size_set(10.0)
                b_pt.draw(pt_shader)
            gpu.state.program_point_size_set(False)


def _draw_preview_grid(context, state):
    if not state.fluid_grid_show or not state.fluid_sims:
        return None
    idx = max(0, min(int(state.fluid_sims_index), len(state.fluid_sims) - 1))
    sim = state.fluid_sims[idx]
    axis_idx = _AXIS_MAP.get(state.fluid_grid_axis, 1)
    frac = float(state.fluid_grid_position)
    _, pv, _ = get_cache_versions()
    key = (
        context.scene.as_pointer(),
        int(state.overlay_version),
        sim.as_pointer(),
        sim.name,
        sim.cell_from,
        round(float(sim.cell_size), 6),
        round(float(sim.cells_per_edge), 4),
        round(float(sim.smallest_cell), 6),
        round(float(sim.object_share), 4),
        int(sim.max_cells),
        int(sim.surface_cells),
        int(sim.levels),
        axis_idx,
        round(frac, 4),
        context.scene.frame_current,
        pv,
    )
    if _preview_cache["key"] != key:
        _preview_cache["data"] = build_preview_grid_slice(context, sim, axis_idx, frac)
        _preview_cache["key"] = key
    data = _preview_cache["data"]
    if not data:
        return None

    shader_u = _line_shader(False)
    gpu.state.line_width_set(1.2)
    for lvl in sorted(data["lines_by_level"].keys(), reverse=True):
        verts = data["lines_by_level"][lvl]
        if len(verts) == 0:
            continue
        batch = batch_for_shader(shader_u, "LINES", {"pos": verts})
        shader_u.bind()
        shader_u.uniform_float("color", level_color(lvl))
        batch.draw(shader_u)

    return {
        "title": f"初始网格预览 ({sim.name})",
        "cell_size": data["cell_size"],
        "counts": data["counts_by_level"],
        "total": data["total_cells"],
        "mem_mb": data["mem_mb"],
        "slice_info": f"{_AXIS_NAMES[axis_idx]} = {data['slice_coord']:.3f} m",
    }


def _ensure_tracer_timer():
    global _tracer_timer_active
    if _tracer_timer_active:
        return
    _tracer_timer_active = True

    def _tick():
        global _tracer_timer_active
        try:
            scene = getattr(bpy.context, "scene", None)
            if scene is None or not has_addon_data(scene):
                _tracer_timer_active = False
                return None
            state = get_addon_data(scene).state
            if not (state.flow_view_show and state.flow_view_kind == "TRACERS"):
                _tracer_timer_active = False
                return None
            eng = get_tracer_engine()
            done, total = eng.progress()
            if total > 0 and done >= total:
                _tracer_timer_active = False
                return None
            from ...core.utils import redraw_all_areas
            redraw_all_areas(bpy.context)
            return 0.08
        except Exception:
            _tracer_timer_active = False
            return None

    bpy.app.timers.register(_tick, first_interval=0.05)


def _draw_flow_view(context, state):
    _hud_state["colorbar"] = None
    _hud_state["notice"] = ""
    _hud_state["time_str"] = ""
    if not state.flow_view_show:
        return None

    start_frame = int(getattr(state, "start_frame", 1))
    bl_frame = int(context.scene.frame_current)
    by_sim, shown_sf, req_sf = get_fluid_frame_for_blender_frame(bl_frame, start_frame)
    if not by_sim:
        return None

    if shown_sf != req_sf:
        _hud_state["notice"] = f"第 {req_sf + start_frame} 帧尚未拉取，暂显示第 {shown_sf + start_frame} 帧"

    # Choose active simulator(s)
    sim_names = list(by_sim.keys())
    if state.fluid_sims and 0 <= state.fluid_sims_index < len(state.fluid_sims):
        preferred = state.fluid_sims[state.fluid_sims_index].name
        if preferred in by_sim:
            sim_names = [preferred]

    kind = state.flow_view_kind
    axis_idx = _AXIS_MAP.get(state.flow_view_axis, 1)
    frac = float(state.flow_view_position)
    density = float(state.flow_view_density)
    opacity = float(state.flow_view_opacity)
    auto_range = bool(state.flow_view_auto_range)
    manual_top = float(state.flow_view_top)
    quantity = state.flow_view_quantity
    fv, _, tv = get_cache_versions()

    grid_legend = None
    shader_s = _line_shader(True)
    shader_u = _line_shader(False)

    for sname in sim_names:
        frm = by_sim[sname]
        _hud_state["time_str"] = f"t = {frm.time:.3f} s"

        if kind == "TRACERS":
            eng = get_tracer_engine()
            box_bounds = None
            if state.flow_tracer_release == "OBJECT_BOX" and state.flow_tracer_object is not None:
                o = state.flow_tracer_object
                M = np.asarray(o.matrix_world, dtype=np.float64)
                bb = np.asarray([list(c) for c in o.bound_box], dtype=np.float64)
                wb = bb @ M[:3, :3].T + M[:3, 3]
                box_bounds = (wb.min(axis=0), wb.max(axis=0))
            fps = float(getattr(state, "frame_rate", 60) or 60)
            eng.ensure_and_step(
                sname,
                fps,
                state.flow_tracer_release,
                box_bounds,
                axis_idx,
                frac,
                bool(state.flow_tracer_steady),
                int(state.flow_tracer_frame),
                int(state.flow_tracer_count),
                int(state.flow_tracer_life),
                int(state.flow_tracer_trail),
                max_steps_per_call=3,
            )
            done, total = eng.progress()
            if total > 0 and done < total:
                _ensure_tracer_timer()
            snap = eng.get_frame(shown_sf)
            top = get_global_range(sname, "SPEED", frm) if auto_range else manual_top
            _hud_state["colorbar"] = {"label": "风速 (m/s)", "top": top, "diverging": False}
            if snap is not None:
                pts, hist, sp = snap
                # Draw trail lines
                T, N, _ = hist.shape
                if T >= 2 and N > 0:
                    p0 = hist[:-1].reshape(-1, 3)
                    p1 = hist[1:].reshape(-1, 3)
                    step_i = np.repeat(np.arange(T - 1, dtype=np.float32), N)
                    a0 = np.clip(0.90 * (1.0 - step_i / max(T - 1, 1)), 0.05, 0.90)
                    a1 = np.clip(0.90 * (1.0 - (step_i + 1.0) / max(T - 1, 1)), 0.02, 0.90)
                    sp_rep = np.tile(sp, T - 1)
                    dlen = np.linalg.norm(p1 - p0, axis=1)
                    valid = (dlen > 1e-6) & (dlen < frm.cell * 40.0)
                    if np.any(valid):
                        col = map_scalar_colors(sp_rep[valid], top, False, 1.0)
                        c0, c1 = col.copy(), col.copy()
                        c0[:, 3] = a0[valid]
                        c1[:, 3] = a1[valid]
                        M = int(valid.sum())
                        lv = np.empty((M * 2, 3), dtype=np.float32)
                        lc = np.empty((M * 2, 4), dtype=np.float32)
                        lv[0::2], lv[1::2] = p0[valid], p1[valid]
                        lc[0::2], lc[1::2] = c0, c1
                        b = batch_for_shader(shader_s, "LINES", {"pos": lv, "color": lc})
                        shader_s.bind()
                        gpu.state.line_width_set(1.5)
                        b.draw(shader_s)
                # Draw tracer head dots
                if len(pts) > 0:
                    pt_cols = map_scalar_colors(sp, top, False, 0.95)
                    b_pts = batch_for_shader(shader_s, "POINTS", {"pos": pts, "color": pt_cols})
                    shader_s.bind()
                    gpu.state.point_size_set(4.0)
                    b_pts.draw(shader_s)
            continue

        key = (
            sname,
            shown_sf,
            kind,
            quantity,
            axis_idx,
            round(frac, 4),
            round(density, 3),
            round(opacity, 3),
            auto_range,
            round(manual_top, 5),
            fv,
        )
        if _flow_cache["key"] != key:
            if kind == "COLORS":
                _flow_cache["data"] = build_flow_colors_slice(
                    context, sname, frm, axis_idx, frac, quantity, opacity, auto_range, manual_top
                )
            elif kind == "ARROWS":
                _flow_cache["data"] = build_flow_arrows_slice(
                    context, sname, frm, axis_idx, frac, density, auto_range, manual_top
                )
            elif kind == "STREAMLINES":
                _flow_cache["data"] = build_flow_streamlines(
                    sname, frm, density, auto_range, manual_top
                )
            elif kind == "CELLS":
                _flow_cache["data"] = build_flow_cells_slice(
                    context, sname, frm, axis_idx, frac
                )
            else:
                _flow_cache["data"] = None
            _flow_cache["key"] = key

        d = _flow_cache["data"]
        if not d:
            continue

        if kind == "COLORS":
            if len(d["indices"]) > 0:
                b = batch_for_shader(
                    shader_s,
                    "TRIS",
                    {"pos": d["verts"], "color": d["colors"]},
                    indices=d["indices"],
                )
                shader_s.bind()
                b.draw(shader_s)
            if len(d["contours"]) > 0:
                bc = batch_for_shader(shader_u, "LINES", {"pos": d["contours"]})
                shader_u.bind()
                shader_u.uniform_float("color", (1.0, 1.0, 1.0, 0.95))
                gpu.state.line_width_set(2.0)
                bc.draw(shader_u)
            _hud_state["colorbar"] = {"label": d["label"], "top": d["top"], "diverging": d["diverging"]}

        elif kind in ("ARROWS", "STREAMLINES"):
            if len(d["line_verts"]) > 0:
                b = batch_for_shader(
                    shader_s,
                    "LINES",
                    {"pos": d["line_verts"], "color": d["line_colors"]},
                )
                shader_s.bind()
                gpu.state.line_width_set(1.8 if kind == "ARROWS" else 1.5)
                b.draw(shader_s)
            contours = d.get("contours")
            if contours is not None and len(contours) > 0:
                bc = batch_for_shader(shader_u, "LINES", {"pos": contours})
                shader_u.bind()
                shader_u.uniform_float("color", (1.0, 1.0, 1.0, 0.9))
                gpu.state.line_width_set(1.8)
                bc.draw(shader_u)
            _hud_state["colorbar"] = {"label": d["label"], "top": d["top"], "diverging": d["diverging"]}

        elif kind == "CELLS":
            gpu.state.line_width_set(1.2)
            for lvl in sorted(d["lines_by_level"].keys(), reverse=True):
                verts = d["lines_by_level"][lvl]
                if len(verts) == 0:
                    continue
                b = batch_for_shader(shader_u, "LINES", {"pos": verts})
                shader_u.bind()
                shader_u.uniform_float("color", level_color(lvl))
                b.draw(shader_u)
            if len(d["contours"]) > 0:
                bc = batch_for_shader(shader_u, "LINES", {"pos": d["contours"]})
                shader_u.bind()
                shader_u.uniform_float("color", (1.0, 1.0, 1.0, 0.95))
                gpu.state.line_width_set(2.0)
                bc.draw(shader_u)
            grid_legend = {
                "title": f"实算八叉树网格 ({sname})",
                "cell_size": d["cell_size"],
                "counts": d["counts_by_level"],
                "total": d["total_cells"],
                "mem_mb": (d["total_cells"] * 96.0) / (1024.0 * 1024.0),
                "slice_info": f"{_AXIS_NAMES[axis_idx]} = {d['slice_coord']:.3f} m",
            }

    return grid_legend


def _draw_3d_callback():
    context = bpy.context
    scene = getattr(context, "scene", None)
    if scene is None or not has_addon_data(scene):
        return
    state = get_addon_data(scene).state
    if not state.fluid_sims and not state.flow_view_show:
        return

    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    try:
        _draw_nozzles(context, state)
        grid_legend = _draw_flow_view(context, state)
        if grid_legend is None:
            grid_legend = _draw_preview_grid(context, state)
        _hud_state["grid_legend"] = grid_legend
    except Exception:
        pass
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


def _draw_2d_rect(shader, x0, y0, x1, y1, color):
    verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]
    b = batch_for_shader(shader, "TRIS", {"pos": verts})
    shader.bind()
    shader.uniform_float("color", color)
    b.draw(shader)


def _draw_2d_callback():
    context = bpy.context
    scene = getattr(context, "scene", None)
    if scene is None or not has_addon_data(scene):
        return
    state = get_addon_data(scene).state
    if not state.fluid_grid_show and not state.flow_view_show:
        return

    cb = _hud_state.get("colorbar") if state.flow_view_show else None
    gl = _hud_state.get("grid_legend")
    notice = _hud_state.get("notice") if state.flow_view_show else ""
    time_str = _hud_state.get("time_str") if state.flow_view_show else ""
    if not cb and not gl and not notice:
        return

    gpu.state.blend_set("ALPHA")
    shader_u = _flat_2d_shader(False)
    shader_s = _flat_2d_shader(True)
    font_id = 0
    blf.size(font_id, 12)
    blf.color(font_id, 0.95, 0.95, 0.97, 1.0)

    x_base = 24.0
    y_base = 28.0

    try:
        if cb:
            bar_w, bar_h = 200.0, 14.0
            _draw_2d_rect(shader_u, x_base - 8, y_base - 8, x_base + bar_w + 16, y_base + bar_h + 38, (0.06, 0.07, 0.09, 0.72))
            # Draw horizontal color bar in 32 gradient quads
            n_seg = 32
            top = cb["top"]
            div = cb["diverging"]
            vals = np.linspace(-top if div else 0.0, top, n_seg + 1, dtype=np.float32)
            cols = map_scalar_colors(vals, top, diverging=div, alpha=1.0)
            pos_v = []
            col_v = []
            for k in range(n_seg):
                xa = x_base + bar_w * (k / n_seg)
                xb = x_base + bar_w * ((k + 1) / n_seg)
                ca = tuple(cols[k])
                cb_c = tuple(cols[k + 1])
                pos_v.extend([(xa, y_base + 14), (xb, y_base + 14), (xb, y_base + 14 + bar_h),
                              (xa, y_base + 14), (xb, y_base + 14 + bar_h), (xa, y_base + 14 + bar_h)])
                col_v.extend([ca, cb_c, cb_c, ca, cb_c, ca])
            b_bar = batch_for_shader(shader_s, "TRIS", {"pos": pos_v, "color": col_v})
            shader_s.bind()
            b_bar.draw(shader_s)

            blf.position(font_id, x_base, y_base + bar_h + 20, 0)
            blf.draw(font_id, f"{cb['label']}   {time_str}".strip())
            blf.position(font_id, x_base, y_base - 1, 0)
            blf.draw(font_id, f"{-top:g}" if div else "0")
            if div:
                blf.position(font_id, x_base + bar_w * 0.46, y_base - 1, 0)
                blf.draw(font_id, "0")
            top_txt = f"{top:g}"
            blf.position(font_id, x_base + bar_w - len(top_txt) * 7.0, y_base - 1, 0)
            blf.draw(font_id, top_txt)
            y_base += bar_h + 52.0

        if gl:
            counts = gl["counts"]
            rows = sorted(counts.keys())[:7]
            box_h = 48.0 + 17.0 * len(rows)
            box_w = 235.0
            _draw_2d_rect(shader_u, x_base - 8, y_base - 8, x_base + box_w, y_base + box_h, (0.06, 0.07, 0.09, 0.75))
            blf.position(font_id, x_base, y_base + box_h - 18, 0)
            blf.draw(font_id, f"{gl['title']}  ({gl['slice_info']})")
            y_row = y_base + box_h - 36
            for lvl in rows:
                c = level_color(lvl)
                _draw_2d_rect(shader_u, x_base, y_row, x_base + 11, y_row + 11, c)
                h_mm = gl["cell_size"] * (2 ** lvl) * 1000.0
                blf.position(font_id, x_base + 17, y_row + 1, 0)
                blf.draw(font_id, f"L{lvl} ({h_mm:.1f} mm): {counts[lvl]:,}")
                y_row -= 17.0
            blf.position(font_id, x_base, y_base - 1, 0)
            blf.draw(font_id, f"总单元: {gl['total']:,}  (~{gl['mem_mb']:.0f} MB)")
            y_base += box_h + 14.0

        if notice:
            blf.color(font_id, 1.0, 0.82, 0.30, 1.0)
            blf.position(font_id, x_base, y_base, 0)
            blf.draw(font_id, notice)
    except Exception:
        pass
    finally:
        gpu.state.blend_set("NONE")


def register():
    global _draw_handler_view, _draw_handler_pixel
    if _draw_handler_view is None:
        _draw_handler_view = bpy.types.SpaceView3D.draw_handler_add(
            _draw_3d_callback, (), "WINDOW", "POST_VIEW"
        )
    if _draw_handler_pixel is None:
        _draw_handler_pixel = bpy.types.SpaceView3D.draw_handler_add(
            _draw_2d_callback, (), "WINDOW", "POST_PIXEL"
        )


def unregister():
    global _draw_handler_view, _draw_handler_pixel
    if _draw_handler_view is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_draw_handler_view, "WINDOW")
        except Exception:
            pass
        _draw_handler_view = None
    if _draw_handler_pixel is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_draw_handler_pixel, "WINDOW")
        except Exception:
            pass
        _draw_handler_pixel = None
    _preview_cache["key"] = None
    _preview_cache["data"] = None
    _flow_cache["key"] = None
    _flow_cache["data"] = None
