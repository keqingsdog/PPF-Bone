"""Check PMX read reuse stays within one synchronous panel draw.

Run with Blender --factory-startup -b --disable-autoexec --python-exit-code 1
--python addon_host_tests/_pmx_draw_cache_.py.
"""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy

root = Path(__file__).resolve().parents[1] / 'blender_addon'
spec = importlib.util.spec_from_file_location('shower1_contact_solver', root / '__init__.py',
                                               submodule_search_locations=[str(root)])
addon = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = addon
spec.loader.exec_module(addon)
addon.register()

from shower1_contact_solver.core.bone_selection_parameters import draw_read_scope
from shower1_contact_solver.core import bone_author_follow
from shower1_contact_solver.ui import bone_physics as ui

bpy.ops.object.armature_add()
arm = bpy.context.object
bpy.ops.object.mode_set(mode='EDIT')
second = arm.data.edit_bones.new('Second')
second.head, second.tail = (0, 0, 0), (0, 1, 0)
bpy.ops.object.mode_set(mode='POSE')
first = arm.data.bones[0]
second = arm.data.bones['Second']
arm.data.bones.active = first
context = bpy.context
calls = []
live = ui._cached_pmx_record_live

def sample(ctx):
    calls.append((ctx.object.data.bones.active.name, ctx.object.get('test_value', 0)))
    return calls[-1]

ui._cached_pmx_record_live = sample
try:
    # Independent reads, such as RNA queries outside draw, remain fresh.
    ui._cached_pmx_record(context)
    ui._cached_pmx_record(context)
    assert len(calls) == 2
    with draw_read_scope(context):
        assert ui._cached_pmx_record(context) == ui._cached_pmx_record(context)
        assert len(calls) == 3
        # A write, including a refused one, invalidates any scoped record.
        ui._commit_pmx_record_edit(context, lambda _record: False)
        ui._cached_pmx_record(context)
        assert len(calls) == 4
        # A changed active bone makes the old context scope ineligible.
        arm.data.bones.active = second
        assert ui._cached_pmx_record(context)[0] == second.name
        assert len(calls) == 5
    arm['test_value'] = 7
    with draw_read_scope(context):
        assert ui._cached_pmx_record(context) == (second.name, 7)
        assert len(calls) == 6
    # Blender asks many RNA values after draw() returns. This reuse is
    # restricted to an actual POSE modal transform and one graph/timer event.
    transform = bone_author_follow._transform_active
    old_sig = ui._pmx_neighbor_state_signature
    modal_neighbor = ['neighbor']
    ui._pmx_neighbor_state_signature = lambda *_: tuple(modal_neighbor)
    payload = 'x' * 2048
    parsed_payload = ('_' + payload)[1:]
    assert parsed_payload == payload and parsed_payload is not payload
    ui._PMX_ROWS_CACHE['raw'] = parsed_payload
    ui._PMX_INLINE_CACHE['base_key'] = (payload,)
    ui._PMX_INLINE_CACHE['neighbor_sig'] = ('neighbor',)
    bone_author_follow._transform_active = lambda _scene: True
    try:
        with draw_read_scope(context):
            assert ui._cached_pmx_record(context) == (second.name, 7)
        assert ui._PMX_MODAL_READ['raw'] is parsed_payload
        count = len(calls)
        assert ui._cached_pmx_record(context) == (second.name, 7)
        assert len(calls) == count
        modal_neighbor[0] = 'changed'
        ui._cached_pmx_record(context)
        assert len(calls) == count + 1
        modal_neighbor[0] = 'neighbor'
        with draw_read_scope(context):
            ui._cached_pmx_record(context)
        count = len(calls)
        # The next graph or timer event drops it.
        ui._invalidate_pmx_index_depsgraph(context.scene, context.evaluated_depsgraph_get())
        ui._cached_pmx_record(context)
        assert len(calls) == count + 1
        with draw_read_scope(context):
            ui._cached_pmx_record(context)
        count = len(calls)
        context.window_manager.s1_display_pmx_joint = 'another_joint'
        ui._cached_pmx_record(context)
        assert len(calls) == count + 1
        # An edit clears the modal value before any target resolution.
        with draw_read_scope(context):
            ui._cached_pmx_record(context)
        assert ui._PMX_MODAL_READ['key'] is not None
        ui._commit_pmx_record_edit(context, lambda _record: False)
        assert ui._PMX_MODAL_READ['key'] is None
        assert bpy.app.timers.is_registered(ui._clear_pmx_modal_read)
    finally:
        bone_author_follow._transform_active = transform
        ui._pmx_neighbor_state_signature = old_sig
        ui._clear_pmx_modal_read()

    # Playback uses the same event-limited reads in OBJECT and POSE mode.
    # Each frame/subframe or pause must prevent the previous read from being
    # reused even before Blender's dependency-graph callback runs.
    old_playback = ui._pmx_window_playing
    old_sig = ui._pmx_neighbor_state_signature
    old_transform = bone_author_follow._transform_active
    playing = [True]
    ui._pmx_window_playing = lambda _context: playing[0]
    ui._pmx_neighbor_state_signature = lambda *_: ('neighbor',)
    bone_author_follow._transform_active = lambda _scene: False
    ui._PMX_INLINE_CACHE['base_key'] = (payload,)
    ui._PMX_INLINE_CACHE['neighbor_sig'] = ('neighbor',)
    try:
        for mode in ('OBJECT', 'POSE'):
            bpy.ops.object.mode_set(mode=mode)
            ui._PMX_INLINE_CACHE['base_key'] = (payload,)
            ui._PMX_INLINE_CACHE['neighbor_sig'] = ('neighbor',)
            with draw_read_scope(context):
                ui._cached_pmx_record(context)
            count = len(calls)
            ui._cached_pmx_record(context)
            assert len(calls) == count, mode
            old_key = ui._pmx_modal_read_key(context)
            context.scene.frame_set(context.scene.frame_current + 1)
            assert ui._pmx_modal_read_key(context) != old_key
            ui._cached_pmx_record(context)
            assert len(calls) == count + 1
            ui._PMX_INLINE_CACHE['base_key'] = (payload,)
            ui._PMX_INLINE_CACHE['neighbor_sig'] = ('neighbor',)
            with draw_read_scope(context):
                ui._cached_pmx_record(context)
            count = len(calls)
            old_key = ui._pmx_modal_read_key(context)
            context.scene.frame_set(context.scene.frame_current, subframe=.5)
            assert ui._pmx_modal_read_key(context) != old_key
            ui._cached_pmx_record(context)
            assert len(calls) == count + 1
            with draw_read_scope(context):
                ui._cached_pmx_record(context)
            count = len(calls)
            ui._commit_pmx_record_edit(context, lambda _record: False)
            assert ui._PMX_MODAL_READ['key'] is None
            ui._cached_pmx_record(context)
            assert len(calls) == count + 1
            ui._PMX_INLINE_CACHE['base_key'] = (payload,)
            ui._PMX_INLINE_CACHE['neighbor_sig'] = ('neighbor',)
            with draw_read_scope(context):
                ui._cached_pmx_record(context)
            count = len(calls)
            assert ui._PMX_MODAL_READ['key'] is not None
            playing[0] = False
            assert ui._pmx_modal_read_key(context) is None
            ui._cached_pmx_record(context)
            assert len(calls) == count + 1
            assert ui._PMX_MODAL_READ['key'] is None
            playing[0] = True
            ui._cached_pmx_record(context)
            assert len(calls) == count + 2
            # Changing a selection and then changing it back must not revive
            # the first event's stale row.
            with draw_read_scope(context):
                ui._cached_pmx_record(context)
            original_joint = context.window_manager.s1_display_pmx_joint
            count = len(calls)
            context.window_manager.s1_display_pmx_joint = 'other_joint'
            ui._cached_pmx_record(context)
            assert len(calls) == count + 1
            assert ui._PMX_MODAL_READ['key'] is None
            context.window_manager.s1_display_pmx_joint = original_joint
            ui._cached_pmx_record(context)
            assert len(calls) == count + 2
        # The same bone in a different area/window view cannot share rows.
        class Pointer:
            def __init__(self, pointer): self.pointer = pointer
            def as_pointer(self): return self.pointer
        fake_window = SimpleNamespace(screen=Pointer(100), as_pointer=lambda: 101)
        fake = SimpleNamespace(mode='OBJECT', window=fake_window,
                               scene=context.scene, view_layer=Pointer(102),
                               object=arm, window_manager=context.window_manager)
        a = ui._pmx_modal_read_key(fake)
        fake_window.screen = Pointer(103)
        b = ui._pmx_modal_read_key(fake)
        fake.view_layer = Pointer(104)
        c = ui._pmx_modal_read_key(fake)
        assert a != b and b != c
        fake.object = None
        assert ui._pmx_modal_read_key(fake) is None
        print('PMX_PLAYBACK_EVENT_SCOPE_PASS', flush=True)
    finally:
        ui._pmx_window_playing = old_playback
        ui._pmx_neighbor_state_signature = old_sig
        bone_author_follow._transform_active = old_transform
        ui._clear_pmx_modal_read()
        context.scene.frame_set(1)
    # Undo/load hooks invalidate all underlying PMX indices.
    ui._PMX_INLINE_CACHE['base_key'] = 'stale'
    ui._invalidate_pmx_ui_caches()
    assert ui._PMX_INLINE_CACHE['base_key'] is None
    print('PMX_DRAW_CACHE_PASS', flush=True)
finally:
    ui._cached_pmx_record_live = live

# Reads outside a draw track changed joint data and neighbouring endpoints.
originals = (ui.active_armature, ui.active_bone, ui._pmx_connections,
             ui._pmx_neighbor_state_signature)
class Arm:
    raw = '[{"joint_uuid":"first"}]'
    def as_pointer(self): return 123
    def get(self, _key, default=None): return self.raw
armature = Arm()
settings = SimpleNamespace(body_uuid='body', enabled=True, proxy=None,
                           joint_control_mode='MMD', physical_model='RIGID',
                           pmx_parent_joint_enabled=True)
bone = SimpleNamespace(name='bone', s1_bone_physics=settings)
neighbour = {'enabled': True}
ui.active_armature = lambda _ctx: armature
ui.active_bone = lambda _ctx: bone
ui._pmx_neighbor_state_signature = lambda _a, _b, _r: (neighbour['enabled'],)
ui._pmx_connections = lambda _a, _b, rows: [(0, 'parent', bone, row) for row in rows] if neighbour['enabled'] else []
try:
    ui._invalidate_pmx_ui_caches()
    assert ui._cached_pmx_record(context)['joint_uuid'] == 'first'
    armature.raw = json.dumps([{'joint_uuid': 'second'}])
    assert ui._cached_pmx_record(context)['joint_uuid'] == 'second'
    neighbour['enabled'] = False
    assert ui._cached_pmx_record(context) is None
    neighbour['enabled'] = True
    assert ui._cached_pmx_record(context)['joint_uuid'] == 'second'
    ui._invalidate_pmx_index_persistent()
    ui._invalidate_pmx_ui_caches()
    assert ui._cached_pmx_record(context)['joint_uuid'] == 'second'
    print('PMX_LIVE_INVALIDATION_PASS', flush=True)
finally:
    (ui.active_armature, ui.active_bone, ui._pmx_connections,
     ui._pmx_neighbor_state_signature) = originals

# The panel and selection widgets must share one fully validated owned group
# per draw. A rejected group must never be exposed by the cached model label.
from shower1_contact_solver.core import bone_selection_parameters as selection
from shower1_contact_solver.core import bone_proxy_visibility as visibility
from shower1_contact_solver.ops import bone_proxy
orig_owned, orig_proxy = bone_proxy.owned_bone_material, visibility.owned_proxy
owned_calls = []
valid_group = SimpleNamespace(uuid='group', object_type='PDRD')
fake_proxy = SimpleNamespace(as_pointer=lambda: 345)
fake_bone = SimpleNamespace(name='fake', s1_bone_physics=SimpleNamespace(
    proxy=fake_proxy, body_uuid='body', group_uuid='group', physical_model='RIGID'))
def owned(*_args):
    owned_calls.append(True)
    return valid_group
bone_proxy.owned_bone_material = owned
visibility.owned_proxy = lambda *_args: True
try:
    ui._ACTUAL_MODEL_CACHE.update(key=None, ts=0., result=None)
    with draw_read_scope(context):
        assert ui.actual_physical_model(context, arm, fake_bone) == ('RIGID', valid_group, '刚体')
        assert selection._group(context, arm, fake_bone) is valid_group
        assert len(owned_calls) == 1
    # A fresh draw revalidates ownership even while the model label is cached.
    bone_proxy.owned_bone_material = lambda *_args: None
    with draw_read_scope(context):
        assert ui.actual_physical_model(context, arm, fake_bone) == (None, None, '绑定待修复')
    print('PMX_OWNED_GROUP_SCOPE_PASS', flush=True)
finally:
    bone_proxy.owned_bone_material, visibility.owned_proxy = orig_owned, orig_proxy
    addon.unregister()
    assert not bpy.app.timers.is_registered(ui._clear_pmx_modal_read)
