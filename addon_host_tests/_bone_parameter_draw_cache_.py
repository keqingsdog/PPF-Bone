"""Exercise draw-scope RNA caching and its live-write boundary in Blender."""
import importlib.util
from pathlib import Path
import sys
import bpy

root = Path(__file__).resolve().parents[1] / 'blender_addon'
name = 'shower1_contact_solver'
spec = importlib.util.spec_from_file_location(name, root/'__init__.py', submodule_search_locations=[str(root)])
addon = importlib.util.module_from_spec(spec)
sys.modules[name] = addon
spec.loader.exec_module(addon)
addon.register()
from shower1_contact_solver.core import bone_selection_parameters as p, idle_guard

class Item:
    def __init__(self, **kw): self.__dict__.update(kw)
    def as_pointer(self): return id(self)

class Bones(list):
    active = None

proxy=dict(s1_bone_proxy_owned=True, _s1_solver_uuid='body', s1_bone_uuid='bone', s1_armature_uuid='arm')
settings=Item(proxy=proxy, body_uuid='body', bone_uuid='bone', group_uuid='group')
bone=Item(name='bone', s1_bone_physics=settings)
bones=Bones([bone]); bones.active=bone
arm=Item(type='ARMATURE', data=Item(bones=bones), s1_armature_uuid='arm')
scene=Item(frame_current=1,frame_subframe=0.0)
screen=Item(is_animation_playing=False)
window=Item(scene=scene,screen=screen)
context=Item(scene=scene, view_layer=Item(), window=window, region=Item(), mode='POSE', object=arm)
group=Item(uuid='group', active=True, object_type='PDRD', assigned_objects=[Item(uuid='body')])
previous=p._group_live
previous_transform=idle_guard.transform_active
reads=[]
def live(*args):
    reads.append(args)
    return group

try:
    p._group_live=live
    idle_guard.transform_active=lambda:True
    with p.draw_read_scope(context):
        assert p._group(context,arm,bone) is group
        assert p._group(context,arm,bone) is group
    assert len(reads)==1
    assert p._group(context,arm,bone) is group
    assert len(reads)==1
    group.uuid='changed'
    p._group(context,arm,bone)
    assert len(reads)==2
    group.uuid='group'
    with p._live_read_scope():
        p._group(context,arm,bone)
    assert len(reads)==3 and not p._deferred_group_reads
    with p.draw_read_scope(context):
        p._group(context,arm,bone)
    assert bpy.app.timers.is_registered(p._clear_deferred_group_reads)
    p._clear_deferred_group_reads()
    p._group(context,arm,bone)
    assert len(reads)==5
    # Playback caches remain isolated to this window, frame and active bone.
    idle_guard.transform_active=lambda:False
    for mode in ('OBJECT','POSE'):
        context.mode=mode
        screen.is_animation_playing=True
        with p.draw_read_scope(context):p._group(context,arm,bone)
        count=len(reads)
        assert p._group(context,arm,bone) is group and len(reads)==count
        group.friction=0.4
        assert p._group(context,arm,bone).friction==0.4
        group.friction=0.7
        assert p._group(context,arm,bone).friction==0.7 and len(reads)==count
        scene.frame_subframe=0.5
        p._group(context,arm,bone)
        assert len(reads)==count+1 and not p._deferred_group_reads
        scene.frame_subframe=0.0
        other_window=Item(scene=scene,screen=screen)
        context.window=other_window
        p._group(context,arm,bone)
        assert len(reads)==count+2
        context.window=window
        scene.frame_current+=1
        p._group(context,arm,bone)
        assert len(reads)==count+3
        scene.frame_current-=1
        different_bone=Item(name='other',s1_bone_physics=settings)
        bones.active=different_bone
        p._group(context,arm,different_bone)
        assert len(reads)==count+4
        bones.active=bone
        screen.is_animation_playing=False
        p._group(context,arm,bone)
        assert len(reads)==count+5 and not p._deferred_group_reads
    idle_guard.transform_active=lambda:True
    context.mode='POSE'
    with p.draw_read_scope(context):
        p._group(context,arm,bone)
    from shower1_contact_solver.models import bone_bindings
    # The proxy update callback must clear the saved identity before any
    # subsequent getter can observe a copied/shared ownership.
    original_mark = sys.modules[name+'.core.bone_mass'].mark_settings
    sys.modules[name+'.core.bone_mass'].mark_settings = lambda *_:None
    try:
        bone_bindings._mark_mass_dirty(settings,context)
        assert not p._deferred_group_reads
    finally:
        sys.modules[name+'.core.bone_mass'].mark_settings = original_mark
    with p.draw_read_scope(context):p._group(context,arm,bone)
    p._invalidate_deferred_groups()
    assert not p._deferred_group_reads
    bpy.ops.object.armature_add()
    test_arm=bpy.context.object
    test_bone=test_arm.data.bones[0]
    mesh=bpy.data.meshes.new('temporary_proxy')
    test_proxy=bpy.data.objects.new('temporary_proxy',mesh)
    bpy.context.scene.collection.objects.link(test_proxy)
    p._deferred_group_reads['existing-read']=(group,(0,0))
    test_bone.s1_bone_physics.proxy=test_proxy
    assert not p._deferred_group_reads, 'real proxy RNA update failed to invalidate'
    print('PASS draw cache, live identity, write boundary and expiry')
finally:
    p._group_live=previous
    idle_guard.transform_active=previous_transform
    addon.unregister()
