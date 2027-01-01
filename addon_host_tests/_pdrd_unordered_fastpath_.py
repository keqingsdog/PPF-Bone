"""Check unordered empty-result paths with real Blender group RNA."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import bpy
from mathutils import Matrix

root = Path(__file__).resolve().parents[1] / 'blender_addon'
spec = importlib.util.spec_from_file_location(
    'shower1_contact_solver', root / '__init__.py', submodule_search_locations=[str(root)])
addon = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = addon
spec.loader.exec_module(addon)
addon.register()

from shower1_contact_solver.models import groups
from shower1_contact_solver.ui.dynamics import group_ops, pdrd_force as force

scene = bpy.context.scene
data = groups.get_addon_data(scene)
slot = next(groups.iterate_user_object_groups(scene))
poll = group_ops.OBJECT_OT_DeleteAllGroups.poll
internal = data.bone_material_groups.add()
saved_ordered = force.iterate_active_object_groups
saved_resolve = force.resolve_assigned
saved_ref = force.resolve_reference
try:
    assert not poll(bpy.context)
    internal.active = True
    internal.object_type = 'PDRD'
    assert poll(bpy.context)
    internal.active = False
    slot.active = True
    assert poll(bpy.context)
    slot.active = False
    assert not poll(bpy.context)
    internal.active = True
    entry = internal.assigned_objects.add()
    entry.included = True
    entry.pdrd_motion_mode = 'NORMAL'

    window = bpy.context.window
    area = next(a for a in window.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    ordered_calls = []
    def ordered(source):
        ordered_calls.append(True)
        return saved_ordered(source)
    force.iterate_active_object_groups = ordered
    fake_obj = SimpleNamespace(
        visible_get=lambda: True, modifiers=(), matrix_world=Matrix.Identity(4),
        bound_box=[(-1,-1,-1),(-1,-1,1),(-1,1,1),(-1,1,-1),
                   (1,-1,-1),(1,-1,1),(1,1,1),(1,1,-1)])
    force.resolve_assigned = lambda _item: fake_obj
    force.resolve_reference = lambda *_args, **_kwargs: None

    with bpy.context.temp_override(window=window, area=area, region=region):
        assert force._indicators() == ([], [], [], [[], [], []])
        assert not ordered_calls
        entry.pdrd_motion_mode = 'FORCE'
        entry.pdrd_force_frame_start = -10
        entry.pdrd_force_frame_end = 10
        entry.pdrd_force_basis = 'WORLD'
        entry.pdrd_force_vector = (2, 0, 0)
        lines, _torque, labels, _axes = force._indicators()
        assert ordered_calls and lines and labels
        entry.pdrd_motion_mode = 'SPRING'
        entry.pdrd_spring_axis_space = 'LOCAL'
        _lines, _torque, _labels, axes = force._indicators()
        assert all(axes)
        entry.included = False
        ordered_calls.clear()
        assert force._indicators() == ([], [], [], [[], [], []])
        assert not ordered_calls
        entry.included = True
        internal.active = False
        assert force._indicators() == ([], [], [], [[], [], []])
        assert not ordered_calls
    print('PASS unordered group poll and internal PDRD force/spring indicators', flush=True)
finally:
    force.iterate_active_object_groups = saved_ordered
    force.resolve_assigned = saved_resolve
    force.resolve_reference = saved_ref
    addon.unregister()
