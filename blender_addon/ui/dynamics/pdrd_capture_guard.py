"""Capture-scoped invalidation of rigid and force authoring inputs."""
from contextlib import contextmanager
import bpy
from ...core.encoder import resolve_solver_fps, resolve_start_frame, pdrd_animation
from ...models.groups import get_addon_data, iterate_active_object_groups
from ...core.uuid_registry import resolve_assigned


def _curve_stamp(source):
    curves = []
    for curve in source:
        curves.append((curve.data_path, curve.array_index, curve.mute,
                       curve.group.mute if curve.group else False,
                       tuple((tuple(k.co), tuple(k.handle_left), tuple(k.handle_right), k.interpolation,
                              k.handle_left_type, k.handle_right_type) for k in curve.keyframe_points),
                       tuple((m.type, m.mute) for m in curve.modifiers)))
    return tuple(curves)


def _action_stamp(action, slot):
    return _curve_stamp(pdrd_animation._action_curves(action, slot)) if action else ()


def _curves(animation):
    if animation is None:
        return None
    action = animation.action
    slot = getattr(animation, 'action_slot', None)
    curves = _action_stamp(action, slot)
    tracks = tuple((t.as_pointer(), t.mute, t.is_solo,
                    tuple((x.as_pointer(), x.mute, x.frame_start, x.frame_end, x.action_frame_start,
                           x.action_frame_end, x.scale, x.repeat, x.use_animated_influence,
                           None if x.use_animated_influence else x.influence, _curve_stamp(x.fcurves),
                           x.action.as_pointer() if x.action else 0,
                           _action_stamp(x.action, getattr(x, 'action_slot', None))) for x in t.strips))
                   for t in animation.nla_tracks)
    return (action.as_pointer() if action else 0, slot.as_pointer() if slot else 0,
            animation.use_nla, animation.use_tweak_mode, animation.action_influence,
            animation.action_blend_type, tuple(curves), tracks,
            tuple((c.data_path, c.array_index, c.mute) for c in animation.drivers))


def snapshot(context):
    scene=context.scene; state=get_addon_data(scene).state
    groups=[]
    scene_animation = scene.animation_data
    active_force_curves = set()
    if scene_animation is not None:
        active_force_curves = {(curve.data_path, curve.array_index) for curve in
                               pdrd_animation._action_curves(scene_animation.action,
                                   getattr(scene_animation, 'action_slot', None)) if not curve.mute}
    for group in iterate_active_object_groups(scene):
        if group.object_type != 'PDRD': continue
        available = tuple((item.uuid, item.included) for item in group.assigned_objects)
        assigned_rows=[]
        for item in group.assigned_objects:
            if not item.included or item.pdrd_motion_mode not in {'FORCE', 'KEYFRAMED', 'SPRING'}: continue
            obj=resolve_assigned(item)
            if obj is None: raise RuntimeError('Rigid capture object is missing')
            constants = tuple((name, axis, float(getattr(item, name)[axis]))
                              for name in ('pdrd_force_vector', 'pdrd_torque_vector')
                              for axis in range(3)
                              if (item.path_from_id(name), axis) not in active_force_curves)
            reference = item.pdrd_motion_reference
            spring = (item.pdrd_spring_axis_space, item.pdrd_spring_linear_stiffness,
                      item.pdrd_spring_linear_damping, item.pdrd_spring_angular_stiffness,
                      item.pdrd_spring_angular_damping)
            assigned_rows.append((item.uuid, item.as_pointer(), item.included, item.pdrd_motion_mode,
                                  reference.as_pointer() if reference else 0,
                                  item.pdrd_motion_reference_bone, spring,
                                  item.pdrd_force_basis, item.pdrd_force_frame_start, item.pdrd_force_frame_end,
                                  constants,
                                  obj.as_pointer(), obj.parent.as_pointer() if obj.parent else 0,
                                  obj.rotation_mode, _curves(obj.animation_data)))
        groups.append((group.as_pointer(), available, tuple(assigned_rows)))
    return (scene.as_pointer(), context.view_layer.as_pointer(),resolve_start_frame(state),
            int(state.frame_count), float(state.world_scaling), resolve_solver_fps(state),
            _curves(scene.animation_data), tuple(groups))


class CaptureGuard:
    def __init__(self, context):
        self.context=context; self.valid=True; self.depth=0
        self.stamp=snapshot(context)
        from ...core.encoder.captured_bone_motion import goo_render_notification_only, irrelevant_object_shading
        from ...core.encoder.captured_pdrd_motion import capture_dependencies
        _, dependencies, unknown, shading_sources = capture_dependencies(context)

        def changed(scene, graph):
            if self.depth or (unknown and goo_render_notification_only(graph, shading_sources)):
                return
            try:
                from ...core.capture_origin import is_timeline_batch_active
                if is_timeline_batch_active():
                    return
            except Exception:
                pass
            for update in graph.updates:
                obj = getattr(update.id, "original", update.id)
                if unknown or (obj.as_pointer() in dependencies
                               and not irrelevant_object_shading(update, obj, shading_sources)):
                    self.valid = False
                    return
        self._callback=changed
        bpy.app.handlers.depsgraph_update_post.append(changed)
    def require_valid(self):
        if not self.valid or snapshot(self.context)!=self.stamp:
            raise RuntimeError('Rigid or force capture source changed; capture cancelled')
    @contextmanager
    def evaluating(self):
        self.depth+=1
        try: yield
        finally: self.depth-=1
    def close(self):
        handlers=bpy.app.handlers.depsgraph_update_post
        if self._callback in handlers: handlers.remove(self._callback)
