"""Guarded sampling helpers for synchronous frame evaluation."""
from contextlib import contextmanager
import os

import bpy
from bpy.app.handlers import persistent

from .. import capture_origin
from ..uuid_registry import suspend_depsgraph_uuid_sync

_ROOT = __package__.split('.core.', 1)[0]
_DISPLAY_TYPES = frozenset({
    'ARMATURE', 'SUBSURF', 'MULTIRES', 'SOLIDIFY', 'NODES', 'SHRINKWRAP',
    'SURFACE_DEFORM', 'MESH_DEFORM', 'DISPLACE', 'BEVEL', 'DECIMATE',
    'SMOOTH', 'CORRECTIVE_SMOOTH',
})
_SIMULATION_TYPES = frozenset({
    'CLOTH', 'SOFT_BODY', 'FLUID', 'DYNAMIC_PAINT', 'PARTICLE_SYSTEM',
    'OCEAN', 'WAVE',
})
_scopes = []


def needs_view_layer_update():
    """Keep the extra sync when another add-on observes frame changes."""
    return any(
        not getattr(callback, '__module__', '').startswith(_ROOT + '.')
        for handlers in (bpy.app.handlers.frame_change_pre,
                         bpy.app.handlers.frame_change_post)
        for callback in handlers
    )


def _restore(scope, *, flush=True):
    errors = []
    restored = False
    while scope['modifiers']:
        modifier = scope['modifiers'].pop()
        restored = True
        try:
            modifier.show_viewport = True
        except ReferenceError:
            pass
        except Exception as exc:
            errors.append(exc)
    if restored and flush:
        context = scope.get('context')
        if context is not None:
            try:
                context.view_layer.update()
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                pass
    if errors:
        raise errors[0]


@persistent
def _restore_before_save(_unused):
    errors = []
    for scope in reversed(_scopes):
        scope['interrupted'] = True
        try:
            _restore(scope, flush=False)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise errors[0]


def _stateless_nodes(group, seen=None):
    if group is None:
        return False
    seen = set() if seen is None else seen
    pointer = group.as_pointer()
    if pointer in seen:
        return False
    seen.add(pointer)
    try:
        for node in group.nodes:
            if node.bl_idname in {'GeometryNodeSimulationInput', 'GeometryNodeSimulationOutput', 'GeometryNodeBake'}:
                return False
            if node.bl_idname in {'GeometryNodeGroup', 'ShaderNodeGroup'}:
                if not _stateless_nodes(node.node_tree, seen):
                    return False
        return True
    finally:
        seen.remove(pointer)


def _protected_dependency_pointers(scene, dependencies):
    """Objects/modifiers that must stay un-isolated during bone sampling."""
    try:
        from .selection import iter_export_groups
        from ..uuid_registry import resolve_assigned
        exported = set()
        for group in iter_export_groups(scene):
            for assigned in group.assigned_objects:
                if not assigned.included:
                    continue
                obj = resolve_assigned(assigned)
                if obj is not None:
                    exported.add(obj.as_pointer())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        # If export membership cannot be established safely, skip isolation
        # instead of toggling a modifier on geometry that participates in it.
        return None
    protected = set(dependencies) | exported

    def add_target(target):
        if target is None:
            return
        try:
            protected.add(target.as_pointer())
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass

    for obj in scene.objects:
        try:
            for constraint in obj.constraints:
                add_target(getattr(constraint, 'target', None))
                add_target(getattr(constraint, 'pole_target', None))
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        try:
            for modifier in obj.modifiers:
                for attr in ('target', 'object', 'mirror_object', 'offset_object',
                             'auxiliary_target'):
                    add_target(getattr(modifier, attr, None))
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        if obj.type == 'ARMATURE':
            try:
                for pose_bone in obj.pose.bones:
                    for constraint in pose_bone.constraints:
                        add_target(getattr(constraint, 'target', None))
                        add_target(getattr(constraint, 'pole_target', None))
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                pass
    return protected


def _isolate(context, scope):
    if os.environ.get('PPF_DISABLE_BONE_MODIFIER_ISOLATION', '').lower() in {'1', 'true', 'yes', 'on'}:
        return
    scene = context.scene
    if needs_view_layer_update() or (scene.rigidbody_world and scene.rigidbody_world.enabled):
        return
    from .captured_bone_motion import _motion_dependencies
    dependencies, unknown = _motion_dependencies(scene)
    if unknown or not dependencies:
        return
    protected = _protected_dependency_pointers(scene, dependencies)
    if protected is None:
        return
    for obj in scene.objects:
        if (obj.type != 'MESH' or obj.as_pointer() in protected
                or obj.library is not None or obj.override_library is not None):
            continue
        # Visibility may itself be animated. Do not overwrite its authored value.
        if obj.animation_data and (obj.animation_data.action or obj.animation_data.drivers or obj.animation_data.nla_tracks):
            continue
        if any(mod.show_viewport and (mod.type in _SIMULATION_TYPES
                   or (mod.type == 'NODES' and not _stateless_nodes(mod.node_group)))
               for mod in obj.modifiers):
            continue
        for modifier in obj.modifiers:
            if (modifier.show_viewport and modifier.type in _DISPLAY_TYPES
                    and not modifier.is_property_readonly('show_viewport')
                    and (modifier.type != 'NODES' or _stateless_nodes(modifier.node_group))):
                try:
                    modifier.show_viewport = False
                except (AttributeError, TypeError, RuntimeError):
                    _restore(scope)
                    return
                scope['modifiers'].append(modifier)


@contextmanager
def sampling_fast_scope(context, *, isolate_display=False):
    """Silence internal observers for a sampling slice and restore its state."""
    scope = {'modifiers': [], 'interrupted': False, 'context': context}
    _scopes.append(scope)
    if len(_scopes) == 1:
        bpy.app.handlers.save_pre.append(_restore_before_save)
    try:
        with capture_origin.timeline_batch(), suspend_depsgraph_uuid_sync():
            try:
                if isolate_display:
                    _isolate(context, scope)
                yield
            finally:
                _restore(scope)
    finally:
        assert _scopes[-1] is scope
        _scopes.pop()
        if not _scopes and _restore_before_save in bpy.app.handlers.save_pre:
            bpy.app.handlers.save_pre.remove(_restore_before_save)
    if scope['interrupted']:
        raise RuntimeError('Bone sampling interrupted by a file save; start it again')
