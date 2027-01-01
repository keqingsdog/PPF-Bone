"""Per-object PDRD force controls and viewport direction indicators."""
import math

import bpy
import blf
from bpy_extras.view3d_utils import location_3d_to_region_2d
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Quaternion, Vector

from ...core.uuid_registry import resolve_assigned
from ...core.encoder.pdrd_reference import resolve_reference
from ...i18n import iface
from ...models.groups import iterate_object_groups_unordered
from ..state import iterate_active_object_groups

_handler = None
_pixel_handler = None
# POST_VIEW and POST_PIXEL run in sequence for a region redraw. The label
# payload is consumed once by the pixel pass and never retained afterwards.
_pending_labels = {}


def _clear_pending_labels():
    _pending_labels.clear()
    return None


def _draw_key(context):
    def pointer(value):
        return value.as_pointer() if value is not None else 0
    scene = getattr(context, 'scene', None)
    if scene is None:
        return None
    from ...models.groups import get_addon_data, has_addon_data
    state = get_addon_data(scene).state if has_addon_data(scene) else None
    return (pointer(getattr(context, 'window', None)),
            pointer(getattr(context, 'area', None)),
            pointer(getattr(context, 'region', None)),
            pointer(scene), pointer(getattr(context, 'view_layer', None)),
            scene.frame_current, scene.frame_subframe,
            int(getattr(state, 'overlay_version', 0)) if state else 0)


def _cache_playback_active(obj):
    return any(mod.type == "MESH_CACHE" and mod.show_viewport for mod in obj.modifiers)


def _draw_reference(layout, assigned):
    layout.prop(assigned, "pdrd_motion_reference")
    reference = assigned.pdrd_motion_reference
    if reference is not None and reference.type == "ARMATURE":
        layout.prop_search(assigned, "pdrd_motion_reference_bone", reference.data, "bones")


def draw_motion_mode(layout, assigned):
    layout.prop(assigned, "pdrd_motion_mode")
    mode = assigned.pdrd_motion_mode
    if mode == "FORCE":
        draw_force_mode(layout, assigned)
    elif mode in {"KEYFRAMED", "SPRING"}:
        _draw_reference(layout, assigned)
        if mode == "SPRING":
            axis_label = "Spring Axes"
            if assigned.pdrd_motion_reference and assigned.pdrd_spring_axis_space == "WORLD":
                axis_label = "Spring Axes (Reference Body)"
            layout.prop(assigned, "pdrd_spring_axis_space", text=iface(axis_label))
            for prop in ("linear_stiffness", "linear_damping", "angular_stiffness", "angular_damping"):
                layout.prop(assigned, "pdrd_spring_" + prop)


def draw_force_mode(layout, assigned):
    layout.label(text="Straight arrow: configured force; arc: configured torque; hidden during cache playback", icon="INFO")
    layout.prop(assigned, "pdrd_force_basis", expand=True)
    if assigned.pdrd_force_basis == "REFERENCE":
        _draw_reference(layout, assigned)
    layout.prop(assigned, "pdrd_force_vector", text="Force (N)")
    layout.prop(assigned, "pdrd_torque_vector", text="Torque (N·m)")
    row = layout.row(align=True)
    row.prop(assigned, "pdrd_force_frame_start", text="Start")
    row.prop(assigned, "pdrd_force_frame_end", text="End")


def _arrow(lines, start, direction, size):
    if direction.length < 1e-10:
        return
    d = direction.normalized()
    side = d.cross(Vector((0, 0, 1)))
    if side.length < 1e-6:
        side = d.cross(Vector((0, 1, 0)))
    side.normalize()
    tip = start + d * size
    lines.extend((start, tip, tip, tip - d * size * .2 + side * size * .1,
                  tip, tip - d * size * .2 - side * size * .1))


def _arc(lines, center, axis, size):
    if axis.length < 1e-10:
        return
    n = axis.normalized()
    u = n.cross(Vector((0, 0, 1)))
    if u.length < 1e-6:
        u = n.cross(Vector((0, 1, 0)))
    u.normalize()
    v = n.cross(u)
    points = [center + size * (u * math.cos(i * math.pi * 1.5 / 24) +
                                v * math.sin(i * math.pi * 1.5 / 24)) for i in range(25)]
    for a, b in zip(points, points[1:]):
        lines.extend((a, b))
    tangent = (points[-1] - points[-2]).normalized()
    tip = points[-1]
    lines.extend((tip, tip - tangent * size * .23 + (tip-center).normalized() * size * .13,
                  tip, tip - tangent * size * .23 - (tip-center).normalized() * size * .13))


def _basis_rotation(obj, space, reference=None):
    if space == "LOCAL":
        return obj.matrix_world.to_quaternion()
    if reference is not None:
        return reference.matrix().to_quaternion()
    return Quaternion()


def _indicators():
    context = bpy.context
    if not context.scene or not context.space_data or not context.space_data.overlay.show_overlays:
        return [], [], [], []
    force_lines, torque_lines, labels = [], [], []
    axis_lines = [[], [], []]
    # The indicator order does not matter for an empty result. Avoid sorting
    # hundreds of material groups in the common no-force/no-spring case.
    if not any(
        assigned.included and assigned.pdrd_motion_mode in {"FORCE", "SPRING"}
        for group in iterate_object_groups_unordered(context.scene)
        if group.active and group.object_type == "PDRD"
        for assigned in group.assigned_objects
    ):
        return force_lines, torque_lines, labels, axis_lines
    groups = list(iterate_active_object_groups(context.scene))
    for group in groups:
        if group.object_type != "PDRD":
            continue
        for assigned in group.assigned_objects:
            mode = assigned.pdrd_motion_mode
            if not assigned.included or mode not in {"FORCE", "SPRING"}:
                continue
            if mode == "FORCE":
                frame = context.scene.frame_current + context.scene.frame_subframe
                if not assigned.pdrd_force_frame_start <= frame < assigned.pdrd_force_frame_end + 1:
                    continue
            try:
                obj = resolve_assigned(assigned)
            except ValueError:
                continue
            if obj is None or not obj.visible_get() or _cache_playback_active(obj):
                continue
            center = obj.matrix_world.translation
            corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            diagonals = [corners[i] - corners[j] for i, j in ((0, 6), (1, 7), (2, 4), (3, 5))]
            size = max(d.length for d in diagonals) * .35
            space = assigned.pdrd_spring_axis_space if mode == "SPRING" else assigned.pdrd_force_basis
            reference = None
            if mode == "SPRING" or space == "REFERENCE":
                try:
                    reference = resolve_reference(groups, assigned, obj, required=space == "REFERENCE")
                except ValueError:
                    continue
            rotation = _basis_rotation(obj, space, reference)
            if mode == "SPRING":
                for index, direction in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
                    _arrow(axis_lines[index], center, rotation @ Vector(direction), size)
                continue
            force = rotation @ Vector(assigned.pdrd_force_vector)
            torque = rotation @ Vector(assigned.pdrd_torque_vector)
            _arrow(force_lines, center, force, size)
            if force.length > 1e-10:
                labels.append((center + force.normalized() * size, f"{force.length:.3g} N", (1, .35, .05, 1)))
            if torque.length > 1e-10:
                axis = torque.normalized()
                radial = max((d - axis * d.dot(axis)).length for d in diagonals) * .25
                _arc(torque_lines, center, torque, radial)
                u = axis.cross(Vector((0, 0, 1)))
                if u.length < 1e-6: u = axis.cross(Vector((0, 1, 0)))
                u.normalize()
                labels.append((center - axis.cross(u) * radial, f"{torque.length:.3g} N·m", (.2, .7, 1, 1)))
    return force_lines, torque_lines, labels, axis_lines


def _draw():
    context = bpy.context
    _pending_labels.clear()
    force_lines, torque_lines, labels, axis_lines = _indicators()
    key = _draw_key(context)
    if key is not None:
        # Retain only the current region until its pixel pass or the next
        # event-loop turn, whichever comes first.
        _pending_labels[key] = labels
        from ...core import on_demand
        on_demand.arm(_clear_pending_labels, 0.0)
    if not force_lines and not torque_lines and not any(axis_lines):
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    axes = zip(axis_lines, ((1, .3, .3, 1), (.35, .85, .3, 1), (.3, .55, 1, 1)))
    for lines, color in ((force_lines, (1, .35, .05, 1)), (torque_lines, (.2, .7, 1, 1)), *axes):
        if lines:
            shader.bind()
            shader.uniform_float("color", color)
            batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)


def _draw_labels():
    context = bpy.context
    if (not context.region or not context.region_data or not context.space_data
            or not context.space_data.overlay.show_overlays):
        _pending_labels.clear()
        return
    key = _draw_key(context)
    labels = _pending_labels.pop(key, None)
    if labels is None:
        _pending_labels.clear()
        _, _, labels, _ = _indicators()
    for position, text, color in labels:
        point = location_3d_to_region_2d(context.region, context.region_data, position)
        if point is None: continue
        blf.size(0, 12)
        blf.color(0, *color)
        blf.position(0, point.x + 5, point.y + 5, 0)
        blf.draw(0, text)


def register():
    global _handler, _pixel_handler
    if _handler is None:
        _handler = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")
    if _pixel_handler is None:
        _pixel_handler = bpy.types.SpaceView3D.draw_handler_add(_draw_labels, (), "WINDOW", "POST_PIXEL")


def unregister():
    from ...core import on_demand
    on_demand.disarm(_clear_pending_labels)
    global _handler, _pixel_handler
    if _pixel_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_pixel_handler, "WINDOW")
        _pixel_handler = None
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
        _handler = None
    _pending_labels.clear()
