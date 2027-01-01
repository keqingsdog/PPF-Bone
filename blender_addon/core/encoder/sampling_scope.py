"""Guarded sampling helpers for synchronous frame evaluation."""
from contextlib import contextmanager
import os
import time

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


class _IsolationBudgetExceeded(Exception):
    pass


class IsolationBudget:
    """Stop optional isolation for one capture after an expensive scan."""
    def __init__(self, seconds=0.020):
        self.seconds = seconds
        self.disabled = False

    def start(self):
        deadline = time.perf_counter() + self.seconds

        def checkpoint():
            if time.perf_counter() >= deadline:
                self.disabled = True
                raise _IsolationBudgetExceeded()

        return checkpoint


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


def _stateless_nodes(group, seen=None, checkpoint=None):
    if group is None:
        return False
    seen = set() if seen is None else seen
    pointer = group.as_pointer()
    if pointer in seen:
        return False
    seen.add(pointer)
    try:
        for node in group.nodes:
            if checkpoint is not None:
                checkpoint()
            if node.bl_idname in {'GeometryNodeSimulationInput', 'GeometryNodeSimulationOutput', 'GeometryNodeBake'}:
                return False
            if node.bl_idname in {'GeometryNodeGroup', 'ShaderNodeGroup'}:
                if not _stateless_nodes(node.node_tree, seen, checkpoint):
                    return False
        return True
    finally:
        seen.remove(pointer)


def _protected_dependency_pointers(scene, dependencies, checkpoint=None):
    """Objects/modifiers that must stay un-isolated during bone sampling."""
    try:
        from ...models.groups import iterate_object_groups
        # This is only a conservative isolation guard. Include inactive groups
        # too, and avoid the export resolver's name-synchronization side effects.
        # Ambiguous, missing or unlinked assignments disable isolation.
        objects_by_uuid = {}
        for obj in bpy.data.objects:
            if checkpoint is not None:
                checkpoint()
            uid = str(obj.get('_s1_solver_uuid', '') or '')
            if uid:
                objects_by_uuid.setdefault(uid, []).append(obj)
        exported = set()
        for group in iterate_object_groups(scene):
            if checkpoint is not None:
                checkpoint()
            for assigned in group.assigned_objects:
                if checkpoint is not None:
                    checkpoint()
                if not assigned.included:
                    continue
                matches = objects_by_uuid.get(str(assigned.uuid or ''), ())
                if len(matches) != 1 or scene.objects.get(matches[0].name) is not matches[0]:
                    return None
                exported.add(matches[0].as_pointer())
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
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
        if checkpoint is not None:
            checkpoint()
        try:
            for constraint in obj.constraints:
                if checkpoint is not None:
                    checkpoint()
                add_target(getattr(constraint, 'target', None))
                add_target(getattr(constraint, 'pole_target', None))
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        try:
            for modifier in obj.modifiers:
                if checkpoint is not None:
                    checkpoint()
                for attr in ('target', 'object', 'mirror_object', 'offset_object',
                             'auxiliary_target'):
                    add_target(getattr(modifier, attr, None))
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        if obj.type == 'ARMATURE':
            try:
                for pose_bone in obj.pose.bones:
                    if checkpoint is not None:
                        checkpoint()
                    for constraint in pose_bone.constraints:
                        if checkpoint is not None:
                            checkpoint()
                        add_target(getattr(constraint, 'target', None))
                        add_target(getattr(constraint, 'pole_target', None))
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                pass
    return protected


def _isolate(context, scope, budget=None):
    if os.environ.get('PPF_DISABLE_BONE_MODIFIER_ISOLATION', '').lower() in {'1', 'true', 'yes', 'on'}:
        return
    scene = context.scene
    if budget is not None and budget.disabled:
        return
    if needs_view_layer_update() or (scene.rigidbody_world and scene.rigidbody_world.enabled):
        return
    from .captured_bone_motion import _motion_dependencies
    checkpoint = budget.start() if budget is not None else None
    try:
        if checkpoint is None:
            dependencies, unknown = _motion_dependencies(scene)
        else:
            dependencies, unknown = _motion_dependencies(scene, checkpoint=checkpoint)
        if unknown or not dependencies:
            return
        protected = _protected_dependency_pointers(scene, dependencies, checkpoint)
        if protected is None:
            return
        candidates = []
        for obj in scene.objects:
            if checkpoint is not None:
                checkpoint()
            if (obj.type != 'MESH' or obj.as_pointer() in protected
                    or obj.library is not None or obj.override_library is not None):
                continue
            # Visibility may itself be animated. Preserve its authored value.
            if obj.animation_data and (obj.animation_data.action or obj.animation_data.drivers or obj.animation_data.nla_tracks):
                continue
            unsafe = False
            for mod in obj.modifiers:
                if checkpoint is not None:
                    checkpoint()
                if mod.show_viewport and (mod.type in _SIMULATION_TYPES
                        or (mod.type == 'NODES' and not _stateless_nodes(mod.node_group, checkpoint=checkpoint))):
                    unsafe = True
                    break
            if unsafe:
                continue
            for modifier in obj.modifiers:
                if checkpoint is not None:
                    checkpoint()
                if (modifier.show_viewport and modifier.type in _DISPLAY_TYPES
                        and not modifier.is_property_readonly('show_viewport')
                        and (modifier.type != 'NODES' or _stateless_nodes(modifier.node_group, checkpoint=checkpoint))):
                    candidates.append(modifier)
        if checkpoint is not None:
            checkpoint()
    except _IsolationBudgetExceeded:
        return
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        # Isolation is optional. If a scan cannot establish safety, leave the
        # scene untouched and let Blender evaluate the complete graph.
        return
    for modifier in candidates:
        try:
            modifier.show_viewport = False
        except (AttributeError, TypeError, RuntimeError):
            _restore(scope)
            return
        scope['modifiers'].append(modifier)


@contextmanager
def sampling_fast_scope(context, *, isolate_display=False, isolation_budget=None):
    """Silence internal observers for a sampling slice and restore its state."""
    scope = {'modifiers': [], 'interrupted': False, 'context': context}
    _scopes.append(scope)
    if len(_scopes) == 1:
        bpy.app.handlers.save_pre.append(_restore_before_save)
    try:
        with capture_origin.timeline_batch(), suspend_depsgraph_uuid_sync():
            try:
                if isolate_display:
                    if isolation_budget is None:
                        _isolate(context, scope)
                    else:
                        _isolate(context, scope, isolation_budget)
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
