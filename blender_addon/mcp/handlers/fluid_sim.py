# License: Apache v2.0
# Clean-room MCP and scripting handlers for Two-Way Fluid Simulator & Flow View.

import math
from typing import Optional

import bpy  # pyright: ignore
from mathutils import Euler, Vector  # pyright: ignore

from ..decorators import MCPError, ValidationError, mcp_handler
from ...core.fluid_cache import mark_preview_dirty
from ...core.utils import redraw_all_areas
from ...core.uuid_registry import get_or_create_object_uuid
from ...models.groups import get_addon_data, iterate_active_object_groups
from ...models.fluid_sim import (
    _unique_sim_name,
    resolve_emitter_object,
    validate_emitter_item,
)
from ...ui.dynamics.fluid_ops import (
    _build_nozzle_mesh,
    _create_nozzle_object,
)


def _find_sim(state, name: str):
    for sim in state.fluid_sims:
        if sim.name == name:
            return sim
    raise MCPError(f"Fluid simulator '{name}' not found")


def _aim_object_z_toward(obj, target: Vector) -> None:
    direction = target - obj.matrix_world.translation
    if direction.length < 1e-6:
        raise ValidationError("target coincides with nozzle location")
    quat = direction.normalized().to_track_quat("Z", "Y")
    obj.rotation_euler = quat.to_euler(obj.rotation_mode if obj.rotation_mode != "QUATERNION" else "XYZ")
    if obj.rotation_mode == "QUATERNION":
        obj.rotation_quaternion = quat


def _serialize_sim(context, sim) -> dict:
    emitters = []
    for em in sim.emitters:
        obj = resolve_emitter_object(em)
        ok, msg = validate_emitter_item(context, em, sim)
        emitters.append({
            "object": obj.name if obj else None,
            "name": em.name,
            "aim": em.aim,
            "speed": float(em.speed),
            "velocity": [float(v) for v in em.velocity],
            "use_frame_range": bool(em.use_frame_range),
            "frame_start": int(em.frame_start),
            "frame_end": int(em.frame_end),
            "nozzle_shape": em.nozzle_shape,
            "nozzle_radius": float(em.nozzle_radius),
            "nozzle_width": float(em.nozzle_width),
            "nozzle_height": float(em.nozzle_height),
            "valid": ok,
            "validation_message": msg,
        })
    return {
        "name": sim.name,
        "cell_from": sim.cell_from,
        "cell_size": float(sim.cell_size),
        "cells_per_edge": float(sim.cells_per_edge),
        "smallest_cell": float(sim.smallest_cell),
        "object_share": float(sim.object_share),
        "max_cells": int(sim.max_cells),
        "air_density": float(sim.air_density),
        "wind": [float(v) for v in sim.wind],
        "vorticity": float(sim.vorticity),
        "two_way": bool(sim.two_way),
        "detail": float(sim.detail),
        "surface_cells": int(sim.surface_cells),
        "levels": int(sim.levels),
        "rebuild_every": int(sim.rebuild_every),
        "max_iterations": int(sim.max_iterations),
        "residual": float(sim.residual),
        "residual_speed": float(sim.residual_speed),
        "sweeps": int(sim.sweeps),
        "emitters": emitters,
    }


@mcp_handler
def get_fluid_sims():
    """List all fluid simulators configured in the current scene."""
    context = bpy.context
    state = get_addon_data(context.scene).state
    return {
        "active_index": int(state.fluid_sims_index),
        "sims": [_serialize_sim(context, s) for s in state.fluid_sims],
    }


@mcp_handler
def add_fluid_sim(
    name: Optional[str] = None,
    cell_from: str = "VALUE",
    cell_size: float = 0.02,
    cells_per_edge: float = 1.0,
    smallest_cell: float = 0.005,
    object_share: float = 0.33,
    max_cells: int = 4_000_000,
    air_density: float = 1.2,
    wind: Optional[list[float]] = None,
    vorticity: float = 0.0,
    two_way: bool = True,
    detail: float = 1.0,
    surface_cells: int = 4,
    levels: int = 11,
    rebuild_every: int = 4,
    max_iterations: int = 200,
    residual: float = 1e-4,
    residual_speed: float = 0.0,
    sweeps: int = 2,
):
    """Create a new two-way fluid simulator in the current scene."""
    context = bpy.context
    state = get_addon_data(context.scene).state
    unique = _unique_sim_name(state.fluid_sims, name or "Air")
    sim = state.fluid_sims.add()
    sim["_prev_name"] = unique
    sim.name = unique
    sim.cell_from = cell_from.upper()
    sim.cell_size = float(cell_size)
    sim.cells_per_edge = float(cells_per_edge)
    sim.smallest_cell = float(smallest_cell)
    sim.object_share = float(object_share)
    sim.max_cells = int(max_cells)
    sim.air_density = float(air_density)
    if wind is not None:
        if len(wind) != 3:
            raise ValidationError("wind must be a 3-element [x, y, z] vector")
        sim.wind = (float(wind[0]), float(wind[1]), float(wind[2]))
    sim.vorticity = float(vorticity)
    sim.two_way = bool(two_way)
    sim.detail = float(detail)
    sim.surface_cells = int(surface_cells)
    sim.levels = int(levels)
    sim.rebuild_every = int(rebuild_every)
    sim.max_iterations = int(max_iterations)
    sim.residual = float(residual)
    sim.residual_speed = float(residual_speed)
    sim.sweeps = int(sweeps)
    state.fluid_sims_index = len(state.fluid_sims) - 1
    mark_preview_dirty()
    redraw_all_areas(context)
    return {"message": f"Added fluid simulator '{sim.name}'", "sim": _serialize_sim(context, sim)}


@mcp_handler
def set_fluid_sim(
    name: str,
    new_name: Optional[str] = None,
    cell_from: Optional[str] = None,
    cell_size: Optional[float] = None,
    cells_per_edge: Optional[float] = None,
    smallest_cell: Optional[float] = None,
    object_share: Optional[float] = None,
    max_cells: Optional[int] = None,
    air_density: Optional[float] = None,
    wind: Optional[list[float]] = None,
    vorticity: Optional[float] = None,
    two_way: Optional[bool] = None,
    detail: Optional[float] = None,
    surface_cells: Optional[int] = None,
    levels: Optional[int] = None,
    rebuild_every: Optional[int] = None,
    max_iterations: Optional[int] = None,
    residual: Optional[float] = None,
    residual_speed: Optional[float] = None,
    sweeps: Optional[int] = None,
):
    """Modify parameters of an existing fluid simulator."""
    context = bpy.context
    state = get_addon_data(context.scene).state
    sim = _find_sim(state, name)
    if new_name is not None and new_name != sim.name:
        sim.name = new_name
    if cell_from is not None:
        sim.cell_from = cell_from.upper()
    if cell_size is not None:
        sim.cell_size = float(cell_size)
    if cells_per_edge is not None:
        sim.cells_per_edge = float(cells_per_edge)
    if smallest_cell is not None:
        sim.smallest_cell = float(smallest_cell)
    if object_share is not None:
        sim.object_share = float(object_share)
    if max_cells is not None:
        sim.max_cells = int(max_cells)
    if air_density is not None:
        sim.air_density = float(air_density)
    if wind is not None:
        if len(wind) != 3:
            raise ValidationError("wind must be a 3-element [x, y, z] vector")
        sim.wind = (float(wind[0]), float(wind[1]), float(wind[2]))
    if vorticity is not None:
        sim.vorticity = float(vorticity)
    if two_way is not None:
        sim.two_way = bool(two_way)
    if detail is not None:
        sim.detail = float(detail)
    if surface_cells is not None:
        sim.surface_cells = int(surface_cells)
    if levels is not None:
        sim.levels = int(levels)
    if rebuild_every is not None:
        sim.rebuild_every = int(rebuild_every)
    if max_iterations is not None:
        sim.max_iterations = int(max_iterations)
    if residual is not None:
        sim.residual = float(residual)
    if residual_speed is not None:
        sim.residual_speed = float(residual_speed)
    if sweeps is not None:
        sim.sweeps = int(sweeps)
    mark_preview_dirty()
    redraw_all_areas(context)
    return {"message": f"Updated fluid simulator '{sim.name}'", "sim": _serialize_sim(context, sim)}


@mcp_handler
def remove_fluid_sim(name: str):
    """Remove a fluid simulator by name and unbind any object groups referencing it."""
    context = bpy.context
    scene = context.scene
    state = get_addon_data(scene).state
    idx = -1
    for i, sim in enumerate(state.fluid_sims):
        if sim.name == name:
            idx = i
            break
    if idx < 0:
        raise MCPError(f"Fluid simulator '{name}' not found")
    for group in iterate_active_object_groups(scene):
        if getattr(group, "fluid_sim", "") == name:
            group.fluid_sim = ""
    state.fluid_sims.remove(idx)
    state.fluid_sims_index = min(max(0, idx - 1), len(state.fluid_sims) - 1) if len(state.fluid_sims) else -1
    mark_preview_dirty()
    redraw_all_areas(context)
    return {"message": f"Removed fluid simulator '{name}'"}


@mcp_handler
def set_fluid_emitter(
    sim_name: str,
    object_name: str,
    aim: str = "WORLD",
    speed: float = 5.0,
    velocity: Optional[list[float]] = None,
    use_frame_range: bool = False,
    frame_start: int = 1,
    frame_end: int = 120,
):
    """Add or update a closed-mesh emitter on a fluid simulator."""
    context = bpy.context
    state = get_addon_data(context.scene).state
    sim = _find_sim(state, sim_name)
    obj = bpy.data.objects.get(object_name)
    if obj is None or obj.type != "MESH":
        raise MCPError(f"Mesh object '{object_name}' not found")
    uid = get_or_create_object_uuid(obj)
    em = None
    for item in sim.emitters:
        if item.obj_uuid == uid or resolve_emitter_object(item) == obj:
            em = item
            break
    if em is None:
        em = sim.emitters.add()
        em.obj_uuid = uid
        em.name = obj.name
    em.aim = aim.upper()
    em.speed = float(speed)
    if velocity is not None:
        if len(velocity) != 3:
            raise ValidationError("velocity must be a 3-element [x, y, z] vector")
        em.velocity = (float(velocity[0]), float(velocity[1]), float(velocity[2]))
    em.use_frame_range = bool(use_frame_range)
    em.frame_start = int(frame_start)
    em.frame_end = int(frame_end)
    ok, msg = validate_emitter_item(context, em, sim)
    mark_preview_dirty()
    redraw_all_areas(context)
    return {
        "message": f"Configured emitter '{object_name}' on '{sim.name}'",
        "valid": ok,
        "validation_message": msg,
        "sim": _serialize_sim(context, sim),
    }


@mcp_handler
def remove_fluid_emitter(sim_name: str, object_name: str):
    """Remove an emitter object from a fluid simulator."""
    context = bpy.context
    state = get_addon_data(context.scene).state
    sim = _find_sim(state, sim_name)
    for i, item in enumerate(sim.emitters):
        obj = resolve_emitter_object(item)
        if (obj is not None and obj.name == object_name) or item.name == object_name:
            sim.emitters.remove(i)
            mark_preview_dirty()
            redraw_all_areas(context)
            return {"message": f"Removed emitter '{object_name}' from '{sim.name}'"}
    raise MCPError(f"Emitter '{object_name}' not found on fluid simulator '{sim.name}'")


@mcp_handler
def add_air_nozzle(
    sim_name: str,
    shape: str = "ROUND",
    name: Optional[str] = None,
    location: Optional[list[float]] = None,
    aim_at: Optional[list[float]] = None,
    speed: float = 10.0,
    radius: float = 0.15,
    width: float = 0.30,
    height: float = 0.08,
):
    """Create a closed Round or Slot air nozzle mesh and register it as an OBJECT_AXIS emitter."""
    context = bpy.context
    state = get_addon_data(context.scene).state
    sim = _find_sim(state, sim_name)
    obj, em = _create_nozzle_object(
        context,
        sim,
        shape=shape.upper(),
        radius=float(radius),
        width=float(width),
        height=float(height),
    )
    if name:
        obj.name = name
        em.name = obj.name
    if location is not None and len(location) == 3:
        obj.location = Vector((float(location[0]), float(location[1]), float(location[2])))
    if aim_at is not None and len(aim_at) == 3:
        _aim_object_z_toward(obj, Vector((float(aim_at[0]), float(aim_at[1]), float(aim_at[2]))))
    em.speed = float(speed)
    mark_preview_dirty()
    redraw_all_areas(context)
    return {
        "message": f"Added air nozzle '{obj.name}' to '{sim.name}'",
        "object": obj.name,
        "sim": _serialize_sim(context, sim),
    }


@mcp_handler
def aim_air_nozzle(object_name: str, target: list[float]):
    """Point a nozzle object's local +Z emission axis toward a world-space point."""
    obj = bpy.data.objects.get(object_name)
    if obj is None:
        raise MCPError(f"Object '{object_name}' not found")
    if len(target) != 3:
        raise ValidationError("target must be a 3-element [x, y, z] point")
    _aim_object_z_toward(obj, Vector((float(target[0]), float(target[1]), float(target[2]))))
    mark_preview_dirty()
    redraw_all_areas(bpy.context)
    return {"message": f"Aimed '{object_name}' at {target}"}


@mcp_handler
def resize_air_nozzle(
    object_name: str,
    radius: Optional[float] = None,
    width: Optional[float] = None,
    height: Optional[float] = None,
    scale_xy: Optional[float] = None,
    scale_z: Optional[float] = None,
):
    """Resize an air nozzle by rebuilding its geometry or positively scaling it."""
    context = bpy.context
    obj = bpy.data.objects.get(object_name)
    if obj is None or obj.type != "MESH":
        raise MCPError(f"Mesh object '{object_name}' not found")
    state = get_addon_data(context.scene).state
    em_found = None
    for sim in state.fluid_sims:
        for em in sim.emitters:
            if resolve_emitter_object(em) == obj:
                em_found = em
                break
        if em_found is not None:
            break
    if em_found is not None and em_found.nozzle_shape != "NONE" and any(v is not None for v in (radius, width, height)):
        if radius is not None:
            em_found.nozzle_radius = max(0.005, float(radius))
        if width is not None:
            em_found.nozzle_width = max(0.005, float(width))
        if height is not None:
            em_found.nozzle_height = max(0.005, float(height))
        _build_nozzle_mesh(
            obj.data,
            em_found.nozzle_shape,
            em_found.nozzle_radius,
            em_found.nozzle_width,
            em_found.nozzle_height,
        )
    if scale_xy is not None:
        if scale_xy <= 0.0:
            raise ValidationError("scale_xy must be strictly positive")
        obj.scale.x *= float(scale_xy)
        obj.scale.y *= float(scale_xy)
    if scale_z is not None:
        if scale_z <= 0.0:
            raise ValidationError("scale_z must be strictly positive")
        obj.scale.z *= float(scale_z)
    mark_preview_dirty()
    redraw_all_areas(context)
    return {"message": f"Resized '{object_name}'", "scale": [float(v) for v in obj.scale]}


@mcp_handler
def get_flow_view_settings():
    """Return current Flow View and pre-run Show Grid visualization settings."""
    state = get_addon_data(bpy.context.scene).state
    return {
        "fluid_grid_show": bool(state.fluid_grid_show),
        "fluid_grid_axis": state.fluid_grid_axis,
        "fluid_grid_position": float(state.fluid_grid_position),
        "flow_view_show": bool(state.flow_view_show),
        "flow_view_kind": state.flow_view_kind,
        "flow_view_quantity": state.flow_view_quantity,
        "flow_view_axis": state.flow_view_axis,
        "flow_view_position": float(state.flow_view_position),
        "flow_view_density": float(state.flow_view_density),
        "flow_view_opacity": float(state.flow_view_opacity),
        "flow_view_auto_range": bool(state.flow_view_auto_range),
        "flow_view_top": float(state.flow_view_top),
        "flow_tracer_release": state.flow_tracer_release,
        "flow_tracer_object": state.flow_tracer_object.name if state.flow_tracer_object else None,
        "flow_tracer_count": int(state.flow_tracer_count),
        "flow_tracer_life": int(state.flow_tracer_life),
        "flow_tracer_trail": int(state.flow_tracer_trail),
        "flow_tracer_steady": bool(state.flow_tracer_steady),
        "flow_tracer_frame": int(state.flow_tracer_frame),
    }


@mcp_handler
def set_flow_view_settings(
    fluid_grid_show: Optional[bool] = None,
    fluid_grid_axis: Optional[str] = None,
    fluid_grid_position: Optional[float] = None,
    flow_view_show: Optional[bool] = None,
    flow_view_kind: Optional[str] = None,
    flow_view_quantity: Optional[str] = None,
    flow_view_axis: Optional[str] = None,
    flow_view_position: Optional[float] = None,
    flow_view_density: Optional[float] = None,
    flow_view_opacity: Optional[float] = None,
    flow_view_auto_range: Optional[bool] = None,
    flow_view_top: Optional[float] = None,
    flow_tracer_release: Optional[str] = None,
    flow_tracer_object: Optional[str] = None,
    flow_tracer_count: Optional[int] = None,
    flow_tracer_life: Optional[int] = None,
    flow_tracer_trail: Optional[int] = None,
    flow_tracer_steady: Optional[bool] = None,
    flow_tracer_frame: Optional[int] = None,
):
    """Configure Flow View and pre-run Show Grid overlay parameters."""
    state = get_addon_data(bpy.context.scene).state
    if fluid_grid_show is not None:
        state.fluid_grid_show = bool(fluid_grid_show)
    if fluid_grid_axis is not None:
        state.fluid_grid_axis = fluid_grid_axis.upper()
    if fluid_grid_position is not None:
        state.fluid_grid_position = float(fluid_grid_position)
    if flow_view_show is not None:
        state.flow_view_show = bool(flow_view_show)
    if flow_view_kind is not None:
        state.flow_view_kind = flow_view_kind.upper()
    if flow_view_quantity is not None:
        state.flow_view_quantity = flow_view_quantity.upper()
    if flow_view_axis is not None:
        state.flow_view_axis = flow_view_axis.upper()
    if flow_view_position is not None:
        state.flow_view_position = float(flow_view_position)
    if flow_view_density is not None:
        state.flow_view_density = float(flow_view_density)
    if flow_view_opacity is not None:
        state.flow_view_opacity = float(flow_view_opacity)
    if flow_view_auto_range is not None:
        state.flow_view_auto_range = bool(flow_view_auto_range)
    if flow_view_top is not None:
        state.flow_view_top = float(flow_view_top)
    if flow_tracer_release is not None:
        state.flow_tracer_release = flow_tracer_release.upper()
    if flow_tracer_object is not None:
        if flow_tracer_object == "":
            state.flow_tracer_object = None
        else:
            obj = bpy.data.objects.get(flow_tracer_object)
            if obj is None:
                raise MCPError(f"Object '{flow_tracer_object}' not found")
            state.flow_tracer_object = obj
    if flow_tracer_count is not None:
        state.flow_tracer_count = int(flow_tracer_count)
    if flow_tracer_life is not None:
        state.flow_tracer_life = int(flow_tracer_life)
    if flow_tracer_trail is not None:
        state.flow_tracer_trail = int(flow_tracer_trail)
    if flow_tracer_steady is not None:
        state.flow_tracer_steady = bool(flow_tracer_steady)
    if flow_tracer_frame is not None:
        state.flow_tracer_frame = int(flow_tracer_frame)
    return {"message": "Updated Flow View settings", "settings": get_flow_view_settings()}
