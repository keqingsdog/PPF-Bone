"""Exercise real RNA group slots and mixed draw selection without a viewport."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import bpy

root = Path(__file__).resolve().parents[1] / 'blender_addon'
vendor = os.environ.get('PPF_TEST_VENDOR')
if vendor:
    sys.path.insert(0, vendor)
spec = importlib.util.spec_from_file_location('shower1_contact_solver', root/'__init__.py', submodule_search_locations=[str(root)])
addon = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = addon
spec.loader.exec_module(addon)
addon.register()
from shower1_contact_solver.models import groups
from shower1_contact_solver.ui import group_cards
from shower1_contact_solver.mixed_mesh import region_overlay
from shower1_contact_solver.core import uuid_registry

scene = bpy.context.scene
data = groups.get_addon_data(scene)
slots = list(groups.iterate_user_object_groups(scene))
one, two = slots[:2]
one.uuid, one.active = 'first', True
two.uuid, two.active = 'second', True
legacy = data.bone_material_groups.add()
legacy.uuid, legacy.active = 'legacy', True
legacy['s1_bone_legacy_slot'] = 0

assert groups.get_group_by_uuid(scene, 'first') == one
assert groups.get_group_by_uuid(scene, 'legacy') == legacy
assert groups.get_group_by_uuid(scene, 'missing') is None
# Ambiguous group UUIDs, including the empty UUID, must preserve the exact
# existing canonical slot ordering and handle inactive/hidden material groups.
legacy.uuid = 'second'
assert groups.get_group_by_uuid(scene, 'second') == legacy
legacy.active = False
assert groups.get_group_by_uuid(scene, 'second') == legacy
legacy.uuid = ''
assert groups.get_group_by_uuid(scene, '') == next(g for g in groups.iterate_object_groups(scene) if g.uuid == '')
legacy.uuid, legacy.active = 'second', True
assert group_cards.placement(scene, []) == ({}, set())
assert group_cards.placement(scene, [(0, 0, one), (1, 1, two)])[1] == {'first'}
legacy.active = False
assert group_cards.placement(scene, [(0, 0, one), (1, 1, two)])[1] == {'first', 'second'}
data.bone_material_groups.remove(0)
assert groups.get_group_by_uuid(scene, 'second') == two

# With no eligible MIXED groups nothing is drawn or UUID-resolved. With one,
# selection uses canonical order, honors visibility and continues after delete.
state = SimpleNamespace(hide_overlay_colors=False)
space = SimpleNamespace(type='VIEW_3D', overlay=SimpleNamespace(show_overlays=True), shading=SimpleNamespace(type='SOLID'))
ctx = SimpleNamespace(scene=scene, space_data=space, area=SimpleNamespace(type='VIEW_3D'),
                      region=SimpleNamespace(type='WINDOW'), active_object=None, view_layer=None)
target = SimpleNamespace(type='MESH', mode='OBJECT', hide_viewport=False, visible_get=lambda **kw: True)
calls = []
old = uuid_registry.get_object_by_uuid
uuid_registry.get_object_by_uuid = lambda uid: calls.append(uid) or target
try:
    assert list(region_overlay.draw_targets(ctx, state)) == [] and calls == []
    one.object_type = 'MIXED'
    one.show_overlay_color = True
    ref = one.assigned_objects.add()
    ref.uuid, ref.included = 'mesh-uuid', True
    assert list(region_overlay.draw_targets(ctx, state)) == [target] and calls == ['mesh-uuid']
    calls.clear()
    one.show_overlay_color = False
    assert list(region_overlay.draw_targets(ctx, state)) == [] and calls == []
    one.show_overlay_color = True
    one.assigned_objects.remove(0)
    assert list(region_overlay.draw_targets(ctx, state)) == [] and calls == []
finally:
    uuid_registry.get_object_by_uuid = old
print('PASS group lookup, duplicate/empty/legacy identities, card placement and mixed draw', flush=True)
