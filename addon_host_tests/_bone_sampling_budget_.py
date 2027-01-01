"""Focused Blender checks for optional, task-local sampling isolation.

Run in an isolated Blender process with --factory-startup --disable-autoexec
--python-exit-code 1 --python addon_host_tests/_bone_sampling_budget_.py.
"""
import importlib.util
import os
from pathlib import Path
import sys

import bpy

root = Path(__file__).resolve().parents[1] / 'blender_addon'
spec = importlib.util.spec_from_file_location(
    'shower1_contact_solver', root / '__init__.py', submodule_search_locations=[str(root)])
addon = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = addon
spec.loader.exec_module(addon)
addon.register()

from shower1_contact_solver.core.encoder import captured_bone_motion, sampling_scope as scope

bpy.ops.mesh.primitive_grid_add(x_subdivisions=30, y_subdivisions=30)
mesh = bpy.context.object
modifier = mesh.modifiers.new('Subdivision', 'SUBSURF')
modifier.levels = 3
assert modifier.show_viewport
context = bpy.context
original_motion = captured_bone_motion._motion_dependencies
original_protected = scope._protected_dependency_pointers
original_external = scope.needs_view_layer_update
previous_env = os.environ.pop('PPF_DISABLE_BONE_MODIFIER_ISOLATION', None)

try:
    scope.needs_view_layer_update = lambda: False
    calls = {'motion': 0, 'protected': 0}

    def motion(_scene, *, checkpoint=None):
        calls['motion'] += 1
        return {123}, False

    def protected(_scene, _dependencies, checkpoint=None):
        calls['protected'] += 1
        return set()

    captured_bone_motion._motion_dependencies = motion
    scope._protected_dependency_pointers = protected

    # A light scan still isolates the unrelated heavy display modifier.
    budget = scope.IsolationBudget(seconds=10.0)
    with scope.sampling_fast_scope(context, isolate_display=True, isolation_budget=budget):
        assert not modifier.show_viewport
    assert modifier.show_viewport and not budget.disabled

    # A user exception restores original display state and all bookkeeping.
    try:
        with scope.sampling_fast_scope(context, isolate_display=True, isolation_budget=budget):
            assert not modifier.show_viewport
            raise LookupError('test')
    except LookupError:
        pass
    else:
        raise AssertionError('exception swallowed')
    assert modifier.show_viewport and not scope._scopes

    # A save abort also restores the modifier before the scope exits.
    try:
        with scope.sampling_fast_scope(context, isolate_display=True, isolation_budget=budget):
            assert not modifier.show_viewport
            scope._restore_before_save(None)
            assert modifier.show_viewport
    except RuntimeError as error:
        assert 'interrupted by a file save' in str(error)
    else:
        raise AssertionError('save interruption was ignored')
    assert modifier.show_viewport and not scope._scopes

    # Exhaustion in the dependency scan never writes the modifier; the same
    # task must not attempt either scan on subsequent slices.
    calls.update(motion=0, protected=0)
    def slow_motion(_scene, *, checkpoint=None):
        calls['motion'] += 1
        checkpoint()
        return {123}, False
    captured_bone_motion._motion_dependencies = slow_motion
    exhausted = scope.IsolationBudget(seconds=0)
    for _ in range(2):
        with scope.sampling_fast_scope(context, isolate_display=True, isolation_budget=exhausted):
            assert modifier.show_viewport
    assert exhausted.disabled and calls == {'motion': 1, 'protected': 0}

    # Another task gets a new budget; exhaustion during the later protected
    # scan is also checked before any candidate modifier is changed.
    captured_bone_motion._motion_dependencies = motion
    def slow_protected(_scene, _dependencies, checkpoint=None):
        calls['protected'] += 1
        checkpoint()
        return set()
    scope._protected_dependency_pointers = slow_protected
    exhausted = scope.IsolationBudget(seconds=0)
    with scope.sampling_fast_scope(context, isolate_display=True, isolation_budget=exhausted):
        assert modifier.show_viewport
    assert exhausted.disabled and calls['protected'] == 1

    # An unknown dependency disables isolation without touching the modifier.
    captured_bone_motion._motion_dependencies = lambda _scene, **_kw: ({123}, True)
    with scope.sampling_fast_scope(context, isolate_display=True, isolation_budget=scope.IsolationBudget(10)):
        assert modifier.show_viewport
    assert modifier.show_viewport

    # No optional callback means all existing dependency callers remain valid.
    captured_bone_motion._motion_dependencies = original_motion
    assert isinstance(original_motion(context.scene), tuple)
    print('PASS sampling isolation budget and restore checks', flush=True)
finally:
    captured_bone_motion._motion_dependencies = original_motion
    scope._protected_dependency_pointers = original_protected
    scope.needs_view_layer_update = original_external
    if previous_env is not None:
        os.environ['PPF_DISABLE_BONE_MODIFIER_ISOLATION'] = previous_env

# End-to-end sampling of an animated POSE root and ordinary parent anchor.
from shower1_contact_solver.core.encoder import bones, automatic_parent_anchors
from shower1_contact_solver.models.bone_bindings import bone_world_matrix, _rigid_matrix_rows
import math

bpy.ops.object.armature_add()
arm = bpy.context.object
pose = arm.pose.bones[0]
pose.rotation_mode = 'XYZ'
pose.location = (0., 0., 0.)
pose.rotation_euler = (0., 0., 0.)
pose.keyframe_insert('location', frame=1)
pose.keyframe_insert('rotation_euler', frame=1)
pose.location = (1., 0., 0.)
pose.rotation_euler = (0., 0., 0.4)
pose.keyframe_insert('location', frame=2)
pose.keyframe_insert('rotation_euler', frame=2)
bpy.context.scene.frame_set(1)
rows = _rigid_matrix_rows(bone_world_matrix(arm, pose.bone), 'start')
initial = bones._frame(rows, 'start')

actual_dependencies = captured_bone_motion._motion_dependencies
saved_external = scope.needs_view_layer_update
saved_disabled = os.environ.pop('PPF_DISABLE_BONE_MODIFIER_ISOLATION', None)
try:
    def real_test_dependencies(scene, *, checkpoint=None):
        return actual_dependencies(scene, roots=[arm], checkpoint=checkpoint)

    captured_bone_motion._motion_dependencies = real_test_dependencies
    scope.needs_view_layer_update = lambda: False

    def collect(seconds):
        request = automatic_parent_anchors.prepare_parent_track(arm, pose.name)
        assert request['ancestor'] is None
        request['anchors'] = [{'parent_world_matrix_blender': rows}]
        root = {'mode': 'kinematic', 'initial_frame': initial, 'keys': []}
        budget = scope.IsolationBudget(seconds=seconds)
        isolated_frames = []
        for offset, frame in enumerate((1, 2)):
            with scope.sampling_fast_scope(context, isolate_display=True, isolation_budget=budget):
                isolated_frames.append(not modifier.show_viewport)
                context.scene.frame_set(frame)
                bones.sample_transport_bone_frame((), [request],
                    [(arm, pose.name, {}, root, 'POSE')], offset, 30., frame)
            assert modifier.show_viewport
        return root['keys'], request['keys'], isolated_frames, budget.disabled

    normal_root, normal_anchor, normal_isolated, normal_disabled = collect(10.)
    full_root, full_anchor, full_isolated, full_disabled = collect(0.)
    assert normal_isolated == [True, True] and not normal_disabled
    assert full_isolated == [False, False] and full_disabled
    for actual, expected in ((normal_root, full_root), (normal_anchor, full_anchor),
                             (normal_root, normal_anchor)):
        assert len(actual) == len(expected) == 2
        for left, right in zip(actual, expected):
            assert abs(left['time_s'] - right['time_s']) < 1.e-12
            for field in ('center_world_m', 'rotation_world_wxyz'):
                assert max(abs(a-b) for a, b in zip(left[field], right[field])) < 1.e-7
    assert normal_root[0]['time_s'] == 0.
    assert abs(normal_root[1]['time_s'] - 1./30.) < 1.e-12
    assert abs(normal_root[1]['center_world_m'][0] - normal_root[0]['center_world_m'][0] - 1.) < 1.e-6
    assert abs(normal_root[1]['rotation_world_wxyz'][0] - math.cos(0.2)) < 1.e-6
    assert abs(normal_root[1]['rotation_world_wxyz'][3] - math.sin(0.2)) < 1.e-6
    print('PASS root and parent animation samples, isolation and complete evaluation', flush=True)
finally:
    captured_bone_motion._motion_dependencies = actual_dependencies
    scope.needs_view_layer_update = saved_external
    if saved_disabled is not None:
        os.environ['PPF_DISABLE_BONE_MODIFIER_ISOLATION'] = saved_disabled
