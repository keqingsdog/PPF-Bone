"""Exercise axes display suspension with real Blender RNA and isolated state."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import bpy

root = Path(__file__).resolve().parents[1] / 'blender_addon'
spec = importlib.util.spec_from_file_location(
    'shower1_contact_solver', root / '__init__.py', submodule_search_locations=[str(root)])
addon = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = addon
spec.loader.exec_module(addon)
addon.register()

from shower1_contact_solver.ui import joint_axes_overlay as axes
from shower1_contact_solver.core import on_demand

original_arm = on_demand.arm
scheduled = []
on_demand.arm = lambda fn, delay=0.0: scheduled.append(fn)

class NoUpdates:
    @property
    def updates(self):
        raise AssertionError('disabled axes read depsgraph updates')

class CountUpdates:
    def __init__(self, updates):
        self.items = updates
        self.reads = 0

    @property
    def updates(self):
        self.reads += 1
        return self.items

scene = bpy.context.scene
display = scene.s1_bone_display
second = None
try:
    display.enabled = True
    display.show_joint_axes = True
    assert axes._axes_enabled()
    old = object()
    axes._legacy_offsets['keep'] = old
    axes._frames['old'] = old
    axes._sample_cache['old'] = old
    axes._pmx_cache['old'] = old
    axes._proxy_index['old'] = old
    axes._draw_selection_signature = 'old'
    display.enabled = False
    assert axes._axes_suspended
    assert not axes._frames and not axes._sample_cache and not axes._pmx_cache and not axes._proxy_index
    assert axes._draw_selection_signature is None
    assert axes._legacy_offsets['keep'] is old
    axes._invalidate_armature_index(scene, NoUpdates())
    axes._draw()

    scheduled.clear()
    display.enabled = True
    assert not axes._axes_suspended and axes._sample in scheduled
    armature = bpy.data.armatures.new('IsolatedAxesTest')
    axes._pmx_cache['old'] = old
    previous_revision = axes._pose_revision
    graph = CountUpdates([SimpleNamespace(id=armature, is_updated_geometry=True)])
    axes._invalidate_armature_index(scene, graph)
    assert graph.reads == 1 and axes._pose_revision == previous_revision + 1
    assert not axes._pmx_cache and axes._legacy_offsets['keep'] is old

    scheduled.clear()
    display.show_joint_axes = False
    assert axes._axes_suspended
    axes._invalidate_armature_index(scene, NoUpdates())
    axes._draw()
    display.show_joint_axes = True
    assert axes._sample in scheduled and not axes._axes_suspended

    # Sample the same selected bone again after a complete off/on cycle.
    # Frame computation is supplied explicitly to isolate display lifecycle.
    from mathutils import Matrix
    bpy.ops.object.armature_add()
    rig = bpy.context.object
    bpy.ops.object.mode_set(mode='POSE')
    bone = rig.data.bones[0]
    old_active = axes.active_armature
    old_selected = axes._selected_bones
    old_native = axes.native_frame
    old_pmx = axes.pmx_frame
    frame_x = [1.0]
    try:
        axes.active_armature = lambda _context: rig
        axes._selected_bones = lambda _context, _arm: (bone,)
        axes.native_frame = lambda *_args: Matrix.Translation((frame_x[0], 0, 0))
        axes.pmx_frame = axes.native_frame
        axes._sample()
        assert axes._frames
        assert next(iter(axes._frames.values()))[0][0][0] == 1.0
        display.enabled = False
        frame_x[0] = 3.0
        assert not axes._frames
        display.enabled = True
        axes._sample()
        assert axes._frames
        assert next(iter(axes._frames.values()))[0][0][0] == 3.0
    finally:
        axes.active_armature = old_active
        axes._selected_bones = old_selected
        axes.native_frame = old_native
        axes.pmx_frame = old_pmx
        bpy.ops.object.mode_set(mode='OBJECT')

    # A disabled current scene must not suspend a second enabled scene.
    second = bpy.data.scenes.new('AxesSecondScene')
    second.s1_bone_display.enabled = True
    second.s1_bone_display.show_joint_axes = True
    display.enabled = False
    assert axes._axes_enabled() and not axes._axes_suspended
    graph = CountUpdates([SimpleNamespace(id=armature, is_updated_geometry=True)])
    axes._invalidate_armature_index(scene, graph)
    assert graph.reads == 1
    second.s1_bone_display.enabled = False
    axes._invalidate_armature_index(scene, NoUpdates())
    second.s1_bone_display.enabled = True
    assert not axes._axes_suspended

    # Simulate the existing load/undo invalidation hook, then open axes.
    axes._reset_for_load()
    second.s1_bone_display.enabled = False
    axes._invalidate_armature_index(scene, NoUpdates())
    scheduled.clear()
    display.enabled = True
    assert axes._sample in scheduled and not axes._axes_suspended
    print('PASS axes idle, toggles, multi-scene, load/undo invalidation', flush=True)
finally:
    on_demand.arm = original_arm
    if second is not None:
        bpy.data.scenes.remove(second)
    addon.unregister()
