"""Exercise actual Blender IDs in rename, group edit and ownership batches."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import sys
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
from shower1_contact_solver.core import uuid_registry as u

def update(obj, geom=False):
    return SimpleNamespace(id=obj, is_updated_geometry=geom)

def batch(*updates):
    u._on_depsgraph_update(bpy.context.scene, SimpleNamespace(updates=updates))

first = bpy.data.objects.new('one', bpy.data.meshes.new('one-mesh'))
second = bpy.data.objects.new('two', bpy.data.meshes.new('two-mesh'))
bpy.context.scene.collection.objects.link(first)
bpy.context.scene.collection.objects.link(second)
uid1 = u.get_or_create_object_uuid(first)
uid2 = u.get_or_create_object_uuid(second)
group1 = second.vertex_groups.new(name='old-group')
u._clear_uuid_runtime_identity()
batch(update(first, True), update(second, True))
assert u.get_object_by_uuid(uid1) == first and u.get_object_by_uuid(uid2) == second

# A changed object that requests a full ownership scan precedes a mesh with
# renamed vertex groups in the same update batch. Both must be processed.
events = []
old_queue, old_remember = u._queue_pin_name_reconciliation, u._remember_uuid_owner
def queue(): events.append('pin')
def remember(uid, obj): events.append('scan'); return old_remember(uid, obj)
u._queue_pin_name_reconciliation, u._remember_uuid_owner = queue, remember
first.name = 'one-renamed'
group1.name = 'new-group'
batch(update(first), update(second, True))
assert events and events[0] == 'pin' and 'scan' in events
assert u.get_object_by_uuid(uid1) == first
assert u._prev_names[uid1] == first.name == 'one-renamed'
assert u._vertex_group_names[second.session_uid] == ('new-group',)
u._queue_pin_name_reconciliation, u._remember_uuid_owner = old_queue, old_remember

# Copy has the same UUID. The known original keeps it; the copy loses it.
copy = first.copy()
copy.data = first.data.copy()
bpy.context.scene.collection.objects.link(copy)
assert copy.get('_s1_solver_uuid') == uid1
batch(update(copy, True), update(first, True))
assert first.get('_s1_solver_uuid') == uid1 and not copy.get('_s1_solver_uuid')
assert u.get_object_by_uuid(uid1) == first

# Undo/load discards session authority; unique surviving IDs are rediscovered.
u._clear_uuid_runtime_identity()
batch(update(first, True), update(second, True))
assert u.get_object_by_uuid(uid1) == first and u.get_object_by_uuid(uid2) == second

# On a cold ambiguous duplicate neither object is silently chosen.
copy['_s1_solver_uuid'] = uid1
u._clear_uuid_runtime_identity()
batch(update(copy, True), update(first, True))
assert copy.get('_s1_solver_uuid') == uid1 and first.get('_s1_solver_uuid') == uid1
try:
    u.get_object_by_uuid(uid1)
except u.UUIDOwnershipError:
    pass
else:
    raise AssertionError('cold duplicate was silently accepted')
print('PASS uuid rename, batch ordering, vertex groups, copy and undo/load reset', flush=True)
