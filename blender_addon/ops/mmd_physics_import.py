"""Import selected MMD bodies as PPF bone proxies, with explicit approximations."""
import copy
import math
import json
import struct
import uuid
from contextlib import contextmanager
import bpy
from ..i18n import pgettext_iface as iface_
from ..i18n.props import BoolProperty, FloatProperty, StringProperty, EnumProperty
from mathutils import Matrix, Vector
from . import bone_proxy
from ..models.bone_bindings import bone_world_matrix
from ..models.groups import get_addon_data, has_addon_data
from .. import i18n as _i18n


_RIGID_TYPE_LABELS = {
    '0': '静态碰撞体',
    '1': '动态刚体',
    '2': '混合刚体',
}

_IMPORT_WARNING_TEXT = "计算中请勿切模式、撤销或删改对象（ESC 取消）"

_active_modal_job = None
_pending_mass_dialog = None


@contextmanager
def _internal_mode_guard(job):
    if job is None:
        yield
        return
    prev = bool(job.get('internal_mode_switch', False))
    job['internal_mode_switch'] = True
    try:
        yield
    finally:
        job['internal_mode_switch'] = prev
        try:
            job['expected_mode'] = bpy.context.mode
        except Exception:
            pass


def _on_mmd_import_undo_pre(*_args):
    if _active_modal_job is not None:
        _active_modal_job['undo_triggered'] = True


def _on_mmd_import_redo_pre(*_args):
    if _active_modal_job is not None:
        _active_modal_job['redo_triggered'] = True


def _on_mmd_import_load_pre(*_args):
    if _active_modal_job is not None:
        _active_modal_job['load_triggered'] = True


def _register_modal_handlers():
    from ..core.handler_utils import register_handler
    for handler_list, callback in (
        (bpy.app.handlers.undo_pre, _on_mmd_import_undo_pre),
        (bpy.app.handlers.redo_pre, _on_mmd_import_redo_pre),
        (bpy.app.handlers.load_pre, _on_mmd_import_load_pre),
    ):
        register_handler(handler_list, callback)


def _unregister_modal_handlers():
    from ..core.handler_utils import unregister_handler
    for handler_list, callback in (
        (bpy.app.handlers.undo_pre, _on_mmd_import_undo_pre),
        (bpy.app.handlers.redo_pre, _on_mmd_import_redo_pre),
        (bpy.app.handlers.load_pre, _on_mmd_import_load_pre),
    ):
        unregister_handler(handler_list, callback)


def _find_origin_scene(job):
    """Locate the original scene in bpy.data.scenes if still alive in the current file."""
    origin_ptr = job.get('origin_scene_ptr')
    if not origin_ptr:
        return None
    try:
        for sc in bpy.data.scenes:
            if sc.as_pointer() == origin_ptr:
                return sc
    except (ReferenceError, AttributeError, RuntimeError):
        return None
    return None


def _detect_job_violation(job, context):
    """Detect user cancellation or unsafe scene/mode/data mutations during modal."""
    from ..core import encode_progress

    if encode_progress.is_cancel_requested():
        return ('CANCEL', '用户取消了导入')
    if job.get('load_triggered'):
        return ('FILE_LOAD', '加载了其他文件')
    try:
        if bpy.data.filepath != job['origin_filepath']:
            return ('FILE_LOAD', '加载了其他文件')
        origin_scene = _find_origin_scene(job)
        if origin_scene is None:
            return ('FILE_LOAD', '原场景已失效或加载了其他文件')
        scene = getattr(context, 'scene', None)
        if scene is None or scene.as_pointer() != job['origin_scene_ptr']:
            return ('SCENE_SWITCH', '切换了当前场景')
    except (ReferenceError, AttributeError, RuntimeError):
        return ('FILE_LOAD', '加载了其他文件')

    if job.get('undo_triggered') or job.get('redo_triggered'):
        return ('UNDO_REDO', '计算期间触发了撤销/重做')
    if not job.get('internal_mode_switch') and getattr(context, 'mode', None) != job.get('expected_mode'):
        return ('MODE', '计算期间切换了交互模式')

    try:
        arm = scene.objects.get(job['arm_name'])
        root = scene.objects.get(job['root_name'])
        if (arm is None or arm.as_pointer() != job['arm_ptr']
                or getattr(arm, 'data', None) is None
                or arm.data.as_pointer() != job['arm_data_ptr']):
            return ('ARMATURE_BONE', '计算期间删改了骨架或骨骼')
        if root is None or root.as_pointer() != job['root_ptr']:
            return ('ARMATURE_BONE', '计算期间删改了骨架或骨骼')
        if len(arm.data.bones) != job['expected_bone_count']:
            return ('ARMATURE_BONE', '计算期间删改了骨架或骨骼')
        current_ptrs = {o.as_pointer() for o in scene.objects}
        if current_ptrs != job['expected_scene_obj_ptrs']:
            return ('SCENE_OBJECTS', '计算期间在场景中新增或删除了对象')
        if getattr(arm, 's1_armature_uuid', '') != job.get('expected_arm_uuid', ''):
            return ('IDENTITY', '计算期间修改了源刚体或骨架标识')
        for obj_name, obj_ptr in job.get('source_rigid_ptrs', ()):
            obj = scene.objects.get(obj_name)
            if obj is None or obj.as_pointer() != obj_ptr:
                return ('IDENTITY', '计算期间修改了源刚体或骨架标识')
    except (ReferenceError, AttributeError, RuntimeError):
        return ('ARMATURE_BONE', '计算期间删改了骨架或骨骼')
    return None


def _intercept_modal_event(job, context, event):
    """Intercept destructive shortcuts before Blender processes them."""
    etype = getattr(event, 'type', '')
    evalue = getattr(event, 'value', '')
    if evalue != 'PRESS':
        return None
    if etype == 'ESC':
        return ('CANCEL', '用户按 ESC 取消了导入')
    if etype == 'Z' and (getattr(event, 'ctrl', False) or getattr(event, 'oskey', False)):
        return ('UNDO_REDO', '计算期间触发了撤销/重做')
    if etype == 'Y' and getattr(event, 'ctrl', False):
        return ('UNDO_REDO', '计算期间触发了撤销/重做')
    area_type = getattr(getattr(context, 'area', None), 'type', '')
    if etype == 'TAB' and area_type in {'VIEW_3D', 'OUTLINER', ''}:
        return ('MODE', '计算期间切换了交互模式')
    if etype in {'X', 'DEL'} and area_type in {'VIEW_3D', 'OUTLINER'}:
        return ('DELETE_KEY', '计算期间试图删除对象或骨骼')
    return None


def _rollback_job_state(job, context, *, skip_scene_mutations=False, target_scene=None):
    """Roll back all mutations tracked by ``job`` cleanly and safely.

    Returns ``True`` iff scene/datablock mutations were actually rolled back.
    """
    proxy_session = job.get('proxy_session')
    if skip_scene_mutations:
        if proxy_session is not None:
            proxy_session.rollback(context, skip_scene_mutations=True)
        temp_meshes = job.get('temp_meshes')
        if temp_meshes is not None:
            temp_meshes.clear()
        return False

    scene = target_scene if target_scene is not None else getattr(context, 'scene', None)
    if scene is None:
        if proxy_session is not None:
            proxy_session.rollback(context, skip_scene_mutations=True)
        return False
    same_active_scene = (
        getattr(context, 'scene', None) is not None
        and context.scene.as_pointer() == scene.as_pointer()
    )

    for mesh in list(job.get('temp_meshes') or ()):
        try:
            if mesh is not None and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        except ReferenceError:
            pass
    if 'temp_meshes' in job and job['temp_meshes'] is not None:
        job['temp_meshes'].clear()

    if proxy_session is not None:
        proxy_session.rollback(context, scene=scene)
        proxy_session.cleanup_backups()

    arm_obj = scene.objects.get(job['arm_name'])
    if arm_obj is not None and arm_obj.as_pointer() == job['arm_ptr']:
        from ..core import cross_links
        cross_links._replace(arm_obj, job.get('old_cross_links', []))
        old_json = job.get('old_joint_json')
        if old_json is None:
            if 's1_mmd_joints_v1' in arm_obj:
                del arm_obj['s1_mmd_joints_v1']
        else:
            arm_obj['s1_mmd_joints_v1'] = old_json
        old_sources = job.get('old_joint_sources') or {}
        if old_sources:
            arm_obj['s1_mmd_joint_sources_v1'] = old_sources
        elif 's1_mmd_joint_sources_v1' in arm_obj:
            del arm_obj['s1_mmd_joint_sources_v1']

    from .restoring_curve_operators import restore_rna
    try:
        if job.get('curve_owner_snapshot') is not None:
            restore_rna(scene.s1_restoring_curves, job['curve_owner_snapshot'])
    except (ReferenceError, AttributeError):
        pass
    with bone_proxy._rollback_guard():
        if job.get('addon_data_snapshot') is not None and has_addon_data(scene):
            data = get_addon_data(scene)
            restore_rna(data, job['addon_data_snapshot'])
            if not job['addon_data_snapshot']['bone_material_groups'][0] and not data.bone_material_groups:
                data.property_unset('bone_material_groups')
        if arm_obj is not None and arm_obj.as_pointer() == job['arm_ptr']:
            for bone_name, snap in job.get('bone_snapshots', ()):
                bone_obj = arm_obj.data.bones.get(bone_name)
                if bone_obj is not None:
                    restore_rna(bone_obj.s1_bone_physics, snap)
            arm_obj.s1_armature_uuid = job.get('arm_uuid', '')
            if not job.get('arm_uuid_set', False):
                arm_obj.property_unset('s1_armature_uuid')

    if job.get('created_helper_bones') and arm_obj is not None and arm_obj.as_pointer() == job['arm_ptr']:
        from . import mmd_helper_bones
        with _internal_mode_guard(job):
            if same_active_scene:
                if context.view_layer.objects.active != arm_obj:
                    context.view_layer.objects.active = arm_obj
                    arm_obj.select_set(True)
                mmd_helper_bones.remove(context, arm_obj, job['created_helper_bones'])
            else:
                win = getattr(context, 'window', None)
                prev_win_scene = getattr(win, 'scene', None) if win is not None else None
                vl = scene.view_layers[0] if scene.view_layers else None
                try:
                    if win is not None and prev_win_scene is not scene:
                        win.scene = scene
                    if vl is not None:
                        vl.objects.active = arm_obj
                        arm_obj.select_set(True, view_layer=vl)
                        with bpy.context.temp_override(
                            scene=scene,
                            view_layer=vl,
                            active_object=arm_obj,
                            object=arm_obj,
                            selected_objects=[arm_obj],
                            selected_editable_objects=[arm_obj],
                        ):
                            mmd_helper_bones.remove(bpy.context, arm_obj, job['created_helper_bones'])
                    else:
                        mmd_helper_bones.remove(bpy.context, arm_obj, job['created_helper_bones'])
                finally:
                    if win is not None and prev_win_scene is not None and prev_win_scene != win.scene:
                        try:
                            win.scene = prev_win_scene
                        except Exception:
                            pass

    for obj in list(job.get('hidden_mmd_objects') or ()):
        try:
            obj.hide_viewport = False
        except ReferenceError:
            pass

    if same_active_scene and job.get('prev_selection') is not None:
        _restore_selection_state(context, *job['prev_selection'])
    return True


def _snapshot_selection_state(context):
    active = context.view_layer.objects.active
    return (
        active.name if active is not None else None,
        [obj.name for obj in context.selected_objects if obj is not None],
        context.mode,
    )


def _restore_selection_state(context, prev_active_name, prev_selected_names, prev_mode):
    try:
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        scene_objects = context.scene.objects
        for obj in list(context.selected_objects):
            obj.select_set(False)
        for name in prev_selected_names:
            obj = scene_objects.get(name)
            if obj is not None:
                obj.select_set(True)
        restored_active = scene_objects.get(prev_active_name) if prev_active_name is not None else None
        if restored_active is not None:
            context.view_layer.objects.active = restored_active
        if prev_mode == 'POSE' and restored_active is not None and restored_active.type == 'ARMATURE':
            bpy.ops.object.mode_set(mode='POSE')
    except Exception:
        pass


def _root(obj):
    while obj:
        if getattr(obj, 'mmd_type', None) == 'ROOT':
            return obj
        obj = obj.parent
    return None


def _root_cached(obj, cache):
    if obj is None:
        return None
    if obj in cache:
        return cache[obj]
    chain = []
    cur = obj
    found = None
    while cur is not None:
        if cur in cache:
            found = cache[cur]
            break
        if getattr(cur, 'mmd_type', None) == 'ROOT':
            found = cur
            break
        chain.append(cur)
        cur = cur.parent
    for node in chain:
        cache[node] = found
    return found


def _scan_mmd_scene_objects(scene, root, *, include_joints=True, root_cache=None):
    """Single-pass scan of MMD rigid bodies and joints belonging to root."""
    cache = root_cache if root_cache is not None else {}
    rigid_bodies = []
    joints = []
    for obj in scene.objects:
        if _root_cached(obj, cache) != root:
            continue
        typ = getattr(obj, 'mmd_type', '')
        if typ == 'RIGID_BODY':
            rigid_bodies.append(obj)
        elif include_joints and typ == 'JOINT' and obj.rigid_body_constraint:
            joints.append(obj)
    rigid_bodies.sort(key=lambda o: o.name)
    joints.sort(key=lambda o: o.name)
    return rigid_bodies, joints


def _mmd_armature_for_root(scene, root, *, root_cache=None):
    if root is None:
        return None
    cache = root_cache if root_cache is not None else {}
    for obj in scene.objects:
        if obj.type == 'ARMATURE' and _root_cached(obj, cache) == root:
            return obj
    return None


def find_mmd_model_in_context(context):
    """Return (root, armature) for the active/selected MMD model, or (None, None)."""
    scene = getattr(context, 'scene', None)
    view_layer = getattr(context, 'view_layer', None)
    if scene is None or view_layer is None:
        return None, None
    candidates = []
    active = view_layer.objects.active
    if active is not None:
        candidates.append(active)
    for obj in getattr(context, 'selected_objects', ()) or ():
        if obj is not None and obj not in candidates:
            candidates.append(obj)
    root_cache = {}
    for obj in candidates:
        root = _root_cached(obj, root_cache)
        if root is not None:
            arm = obj if obj.type == 'ARMATURE' else _mmd_armature_for_root(scene, root, root_cache=root_cache)
            if arm is not None:
                return root, arm
    return None, None


@contextmanager
def _mmd_armature_context(context, *, all_mmd_bodies=False):
    """Ensure the MMD armature is active when all_mmd_bodies is used, restoring on exit."""
    if not all_mmd_bodies:
        yield
        return
    prev_active_name, prev_selected_names, prev_mode = _snapshot_selection_state(context)
    prev_active = context.view_layer.objects.active
    root, arm = find_mmd_model_in_context(context)
    if root is None or arm is None:
        raise ValueError('Active object is not inside an MMD model')
    switched = prev_active != arm or prev_mode not in {'OBJECT', 'POSE'}
    if switched:
        if prev_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        context.view_layer.objects.active = arm
        arm.select_set(True)
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        if not succeeded and switched:
            _restore_selection_state(context, prev_active_name, prev_selected_names, prev_mode)


def _resolve_target_bones(context, *, all_mmd_bodies=False, root=None, arm=None, mmd_bodies=None):
    if not all_mmd_bodies:
        return bone_proxy.selected_bones(context)
    if root is None or arm is None:
        root, arm = find_mmd_model_in_context(context)
    if root is None or arm is None:
        raise ValueError('Active armature is not inside an MMD model')
    if context.view_layer.objects.active != arm:
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        context.view_layer.objects.active = arm
        arm.select_set(True)
    if mmd_bodies is None:
        root_cache = {}
        mmd_bodies = [
            obj for obj in context.scene.objects
            if _root_cached(obj, root_cache) == root and getattr(obj, 'mmd_type', '') == 'RIGID_BODY'
        ]
    mmd_bone_names = {obj.mmd_rigid.bone for obj in mmd_bodies if obj.mmd_rigid.bone}
    bones = [b for b in arm.data.bones if b.name in mmd_bone_names]
    if not bones:
        raise ValueError('该 MMD 模型中未找到绑定到骨骼的刚体')
    return arm, bones


def _ensure_mmd_physics_clean(context, root, *, auto_clean=False):
    if not root.mmd_root.is_built:
        return
    if not auto_clean:
        raise ValueError('MMD 物理已构建；请先在 MMD Tools 中清理物理，再导入 PPF')
    root_name = root.name
    prev_active_name, prev_selected_names, prev_mode = _snapshot_selection_state(context)
    try:
        if prev_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for obj in list(context.selected_objects):
            obj.select_set(False)
        root.select_set(True)
        context.view_layer.objects.active = root
        mmd_ops = getattr(bpy.ops, 'mmd_tools', None)
        clean_op = (getattr(mmd_ops, 'clean_rig', None)
                    or getattr(mmd_ops, 'clean_rigid_bodies', None))
        if clean_op is None:
            raise ValueError('未找到 mmd_tools.clean_rig，请手动在 MMD Tools 中清理物理')
        if not clean_op.poll():
            raise ValueError('当前上下文无法执行 mmd_tools.clean_rig，请手动在 MMD Tools 中清理物理')
        clean_op()
    finally:
        # Store/restore by name because mmd_tools.clean_rig deletes rigid-body
        # and constraint objects; touching freed Object RNA causes UAF / 0x98 UTF-8 errors.
        _restore_selection_state(context, prev_active_name, prev_selected_names, prev_mode)
    root_after = context.scene.objects.get(root_name)
    if root_after is None:
        raise ValueError('自动清理 MMD 物理后未找到 MMD 根对象')
    if root_after.mmd_root.is_built:
        raise ValueError('自动清理 MMD 物理失败；请手动在 MMD Tools 中清理后再试')


def _hide_mmd_source_objects(scene, root, *, root_cache=None, hidden_out=None):
    hidden = 0
    cache = root_cache if root_cache is not None else {}
    for obj in scene.objects:
        if _root_cached(obj, cache) == root and getattr(obj, 'mmd_type', '') in {'RIGID_BODY', 'JOINT'}:
            if not obj.hide_viewport:
                obj.hide_viewport = True
                hidden += 1
                if hidden_out is not None:
                    hidden_out.append(obj)
    return hidden


def _joint_referenced_bodies(scene, root, *, joints=None):
    referenced = set()
    if joints is None:
        root_cache = {}
        joints = [
            obj for obj in scene.objects
            if _root_cached(obj, root_cache) == root
            and getattr(obj, 'mmd_type', '') == 'JOINT'
            and obj.rigid_body_constraint
        ]
    for obj in joints:
        c = obj.rigid_body_constraint
        if c.object1 is not None:
            referenced.add(c.object1)
        if c.object2 is not None:
            referenced.add(c.object2)
    return referenced


def _primary_mmd_body(arm, bone_name, objects, referenced):
    """Deterministic priority selection for bones carrying multiple MMD bodies
    when all_mmd_bodies tolerant mode is active."""
    original = arm.data.bones[bone_name].s1_bone_physics.custom_object
    type_rank = {'1': 0, '2': 1, '0': 2}
    return min(
        objects,
        key=lambda obj: (
            0 if obj == original else 1,
            0 if obj in referenced else 1,
            type_rank.get(str(obj.mmd_rigid.type), 3),
            obj.name,
        ),
    )


def _body_follows_bone_relaxed(obj, arm, bone_name):
    """Best-effort follow check used only when strict validation fails in tolerant mode."""
    if obj.parent_type == 'BONE' and obj.parent == arm and obj.parent_bone == bone_name:
        return True
    for c in obj.constraints:
        if c.mute or c.influence == 0:
            continue
        if c.type == 'CHILD_OF' and c.target == arm and c.subtarget == bone_name and c.is_valid:
            return True
    return False


def _frame(matrix):
    if abs(matrix.to_3x3().determinant()) < 1.e-12:
        raise ValueError('MMD transform is singular')
    return Matrix.Translation(matrix.translation) @ matrix.to_quaternion().to_matrix().to_4x4()


def _mmd_joint_limits(joint):
    """Read MMD Tools' already converted Blender-local bounds (metres/radians)."""
    c = joint.rigid_body_constraint
    result = {}
    for kind in ('lin', 'ang'):
        enabled, lower, upper = [], [], []
        for axis in 'xyz':
            prefix = f'{kind}_{axis}'
            lo = float(getattr(c, f'limit_{prefix}_lower'))
            hi = float(getattr(c, f'limit_{prefix}_upper'))
            use = bool(getattr(c, f'use_limit_{prefix}'))
            if not math.isfinite(lo) or not math.isfinite(hi):
                raise ValueError('MMD 关节限制无效：' + joint.name)
            enabled.append(use and lo <= hi)
            lower.append(lo)
            upper.append(hi)
        result[kind] = (tuple(enabled), tuple(lower), tuple(upper))
    return result


_MMD_TRANSLATION_LOCK_MARKER = 's1_mmd_joint_zero_width_lock_v2'


def repair_zero_width_translation_locks(arm):
    """One-time repair for scenes imported before zero-width locks were fixed.

    Older builds mapped every zero-width PMX axis to ``free``. For translation
    that removed the positional lock; for rotation it removed the angular lock
    too (e.g. chest root ``000_J.右胸`` has 0/0 limits on all three angular
    axes and zero spring, so the free chest body collapsed under gravity).
    Rebuild both translation and rotation rules from the original MMD joint
    objects, preserving non-empty intervals and disabled axes.
    """
    if arm is None or arm.type != 'ARMATURE' or arm.get(_MMD_TRANSLATION_LOCK_MARKER):
        return 0
    raw = arm.get('s1_mmd_joints_v1')
    sources = arm.get('s1_mmd_joint_sources_v1')
    if not raw or not sources:
        return 0
    try:
        rows = json.loads(raw)
    except (TypeError, ValueError):
        return 0
    if not isinstance(rows, list):
        return 0
    changed = 0
    unresolved = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        joint = sources.get(row.get('joint_uuid'))
        c = getattr(joint, 'rigid_body_constraint', None)
        if c is None:
            unresolved = True
            continue
        for group, prefix in (('translation', 'lin'), ('rotation', 'ang')):
            rules = row.get(group)
            if not isinstance(rules, dict):
                continue
            for axis in 'xyz':
                try:
                    use = bool(getattr(c, f'use_limit_{prefix}_{axis}'))
                    lo = float(getattr(c, f'limit_{prefix}_{axis}_lower'))
                    hi = float(getattr(c, f'limit_{prefix}_{axis}_upper'))
                except (AttributeError, TypeError, ValueError):
                    unresolved = True
                    continue
                if not math.isfinite(lo) or not math.isfinite(hi) or not use or lo > hi:
                    continue
                if lo == hi:
                    rule = {'mode': 'locked', 'value': float(lo)}
                else:
                    rule = {'mode': 'limited', 'lower': float(lo), 'upper': float(hi)}
                if rules.get(axis) != rule:
                    rules[axis] = rule
                    changed += 1
    if changed:
        arm['s1_mmd_joints_v1'] = json.dumps(rows, ensure_ascii=False)
    if not unresolved:
        arm[_MMD_TRANSLATION_LOCK_MARKER] = True
    return changed


def _mmd_import_scale(arm):
    from ..core.encoder.pmx_joints import MMD_DEFAULT_IMPORT_SCALE
    root = _root(arm)
    if root is not None and 'mmd_tools_version' in root:
        try:
            det = abs(float(root.matrix_world.to_3x3().determinant()))
            scale = float(root.empty_display_size) * 0.2 * (det ** (1.0 / 3.0))
            if math.isfinite(scale) and 1.0e-4 < scale < 1.0e3:
                return scale
        except (AttributeError, TypeError, ValueError):
            pass
    return MMD_DEFAULT_IMPORT_SCALE


def _derive_existing_mass_multiplier(arm, plans=()):
    from statistics import median
    src_by_bone = {}
    for _kind, joint, a, b, _child_name, _frames in plans:
        c = getattr(joint, 'rigid_body_constraint', None)
        if c is None:
            continue
        if c.object1 is not None:
            src_by_bone[a] = c.object1
        if c.object2 is not None:
            src_by_bone[b] = c.object2
    ratios = []
    for bone in arm.data.bones:
        s = bone.s1_bone_physics
        if not (s.enabled and s.proxy and s.root_mode == 'FREE' and s.mass_mode == 'MASS'):
            continue
        target_mass = float(s.target_mass_kg)
        if not math.isfinite(target_mass) or target_mass <= 0.0:
            continue
        src = src_by_bone.get(bone.name) or s.proxy.get('s1_mmd_source_object') or s.custom_object
        rb = getattr(src, 'rigid_body', None)
        src_mass = float(rb.mass) if rb is not None else 0.0
        if math.isfinite(src_mass) and src_mass > 0.0:
            ratio = target_mass / src_mass
            if math.isfinite(ratio) and ratio > 0.0:
                ratios.append(ratio)
    return float(median(ratios)) if ratios else 1.0


def _bone_body_endpoint(bone, volume_cache):
    s = bone.s1_bone_physics
    if s.root_mode != 'FREE':
        return (False, 0.0, 0.0)
    vol = volume_cache.get(bone.name)
    if vol is None:
        if s.mass_valid and float(s.mass_volume_m3) > 0.0:
            vol = float(s.mass_volume_m3)
        elif s.proxy is not None:
            from ..core.bone_mass import measure_volume
            vol = float(measure_volume(s.proxy.data, s.proxy.matrix_world, edit_mesh=False)['volume_m3'])
        else:
            vol = 1.0e-6
        volume_cache[bone.name] = vol
    if s.mass_mode == 'MASS' and float(s.target_mass_kg) > 0.0:
        mass_kg = float(s.target_mass_kg)
    elif s.mass_valid and float(s.mass_measured_kg) > 0.0:
        mass_kg = float(s.mass_measured_kg)
    else:
        mass_kg = float(s.density) * vol
    return (True, mass_kg, vol)


def _mmd_rigid_damping_alpha(bone, joint_obj):
    s = bone.s1_bone_physics
    src = joint_obj or s.custom_object or (s.proxy.get('s1_mmd_source_object') if s.proxy else None)
    rb = getattr(src, 'rigid_body', None)
    if rb is None:
        return (0.0, 0.0)
    return (float(rb.linear_damping), float(rb.angular_damping))


def _mmd_joint_record(joint, bone_a, bone_b, frames, joint_id, *,
                      mass_multiplier=1.0, import_scale=0.08, volume_cache=None):
    """Build an ordered independent joint row after both proxies exist."""
    from ..core.encoder.pmx_joints import convert_pmx_springs_and_damping
    limits = _mmd_joint_limits(joint)
    cache = volume_cache if volume_cache is not None else {}
    c = getattr(joint, 'rigid_body_constraint', None)
    body_a = _bone_body_endpoint(bone_a, cache)
    body_b = _bone_body_endpoint(bone_b, cache)
    alpha_a = _mmd_rigid_damping_alpha(bone_a, getattr(c, 'object1', None))
    alpha_b = _mmd_rigid_damping_alpha(bone_b, getattr(c, 'object2', None))
    lin_springs, ang_springs, lin_damping, ang_damping, clamped_count = convert_pmx_springs_and_damping(
        joint.mmd_joint.spring_linear,
        joint.mmd_joint.spring_angular,
        mass_multiplier,
        import_scale,
        body_a,
        body_b,
        alpha_a,
        alpha_b,
    )

    def axes(values, *, linear=False):
        # Zero-width translation limits are positional locks; zero-width
        # rotation limits stay rest-neutral free axes with their authored
        # spring. See core/encoder/mmd_joint_semantics.py.
        from ..core.encoder.mmd_joint_semantics import pmx_axes
        return pmx_axes(values, linear=linear)

    def local_frame(bone, world):
        local = _frame(bone.s1_bone_physics.proxy.matrix_world).inverted() @ world
        return {'translation_m': list(local.translation),
                'quaternion_wxyz': list(local.to_quaternion())}

    return ({'joint_uuid': str(joint_id),
             'body_a_uuid': bone_a.s1_bone_physics.body_uuid,
             'body_b_uuid': bone_b.s1_bone_physics.body_uuid,
             'frame_a': local_frame(bone_a, frames[0]),
             'frame_b': local_frame(bone_b, frames[1]),
             'translation': axes(limits['lin'], linear=True), 'rotation': axes(limits['ang']),
             'linear_spring_N_per_m': lin_springs,
             'angular_spring_Nm_per_rad': ang_springs,
             'linear_damping_Ns_per_m': lin_damping,
             'angular_damping_Nms_per_rad': ang_damping},
            clamped_count)


def _pose_delta(arm, bone_name, deps):
    evaluated = arm.evaluated_get(deps)
    pose = evaluated.pose.bones.get(bone_name)
    if pose is None:
        raise ValueError('MMD 骨骼不存在：' + bone_name)
    world = evaluated.matrix_world
    return world @ pose.matrix @ pose.bone.matrix_local.inverted() @ world.inverted()


def _body_follows_bone(obj, arm, bone_name):
    parent_follow = obj.parent_type == 'BONE'
    if parent_follow and (obj.parent != arm or obj.parent_bone != bone_name):
        raise ValueError('MMD 刚体有不支持的骨骼父级：' + obj.name)
    follows = parent_follow
    ancestor = obj.parent
    while ancestor and ancestor != arm:
        if ancestor.parent_type == 'BONE' and ancestor.parent == arm:
            raise ValueError('MMD 刚体经间接骨骼父级跟随，无法安全导入：' + obj.name)
        if any(not c.mute and c.influence != 0 and getattr(c, 'target', None) == arm for c in ancestor.constraints):
            raise ValueError('MMD 刚体经上级约束跟随骨架，无法安全导入：' + obj.name)
        ancestor = ancestor.parent
    for constraint in obj.constraints:
        if constraint.mute or constraint.influence == 0:
            continue
        if (constraint.type == 'CHILD_OF' and constraint.name == 'mmd_tools_rigid_parent'
                and constraint.target == arm and constraint.subtarget == bone_name
                and constraint.influence == 1. and not follows and constraint.is_valid
                and constraint.owner_space == 'WORLD' and constraint.target_space == 'WORLD'
                and all(getattr(constraint, 'use_' + component + '_' + axis)
                        for component in ('location', 'rotation', 'scale') for axis in 'xyz')):
            follows = True
        else:
            raise ValueError('MMD 刚体有无法安全解释的活动约束：' + obj.name)
    return follows


def _geometry(deps, obj, world=None):
    evaluated = obj.evaluated_get(deps)
    mesh = evaluated.to_mesh()
    try:
        world = evaluated.matrix_world.copy() if world is None else world
        frame = _frame(world)
        transform = frame.inverted() @ world
        vertices = [tuple(transform @ v.co) for v in mesh.vertices]
        faces = [tuple(p.vertices) for p in mesh.polygons]
        if not vertices or not faces:
            raise ValueError('MMD body has no mesh geometry: ' + obj.name)
        return vertices, faces, frame
    finally:
        evaluated.to_mesh_clear()


def _prepare_helper_bones_data(context, arm, root, rigid_bodies, names, *, all_mmd_bodies=False, mode_job=None):
    from . import mmd_helper_bones
    grouped = {}
    for obj in rigid_bodies:
        if obj.mmd_rigid.bone in names:
            grouped.setdefault(obj.mmd_rigid.bone, []).append(obj)
    extras = []
    for name, objects in grouped.items():
        if len(objects) < 2:
            continue
        if any(str(obj.mmd_rigid.type) != '0' for obj in objects):
            if all_mmd_bodies:
                continue
            detail = ', '.join(
                f"{obj.name}({_RIGID_TYPE_LABELS.get(str(obj.mmd_rigid.type), str(obj.mmd_rigid.type))})"
                for obj in objects
            )
            raise ValueError(f'同骨骼多个刚体（含动态或混合类型）暂不支持：{name} [{detail}]')
        objects.sort(key=lambda obj: obj.name)
        original = arm.data.bones[name].s1_bone_physics.custom_object
        primary = original if original in objects else objects[0]
        extras.extend((name, obj) for obj in objects if obj != primary)
    mapping = {}
    pending = []
    for name, obj in extras:
        existing = mmd_helper_bones.find(arm, name, obj)
        if existing:
            mapping[obj] = existing.name
        else:
            pending.append((name, obj))
    if pending:
        with _internal_mode_guard(mode_job):
            created = mmd_helper_bones.create(context, arm, pending)
    else:
        created = {}
    mapping.update(created)
    return mapping, created


@contextmanager
def _helper_scope(context, keep=False, *, all_mmd_bodies=False, auto_clean_built=False,
                  include_joints=True, prescan_out=None):
    from . import mmd_helper_bones
    with _mmd_armature_context(context, all_mmd_bodies=all_mmd_bodies):
        if all_mmd_bodies:
            selected_names = None
            root, arm = find_mmd_model_in_context(context)
            if root is None or arm is None:
                raise ValueError('Active armature is not inside an MMD model')
            if context.view_layer.objects.active != arm:
                if context.mode != 'OBJECT':
                    bpy.ops.object.mode_set(mode='OBJECT')
                context.view_layer.objects.active = arm
                arm.select_set(True)
        else:
            arm, bones = _resolve_target_bones(context, all_mmd_bodies=False)
            selected_names = {b.name for b in bones}
            root = _root(arm)
            if not root:
                raise ValueError('Active armature is not inside an MMD model')
        arm_name = arm.name
        root_name = root.name
        from ..core.bone_geometry_edit import preflight
        preflight(context)
        _ensure_mmd_physics_clean(context, root, auto_clean=auto_clean_built)
        arm = context.scene.objects.get(arm_name)
        root = context.scene.objects.get(root_name)
        if arm is None or root is None:
            raise ValueError('清理 MMD 物理后未找到骨架或根对象')
        scan_joints = include_joints or all_mmd_bodies
        rigid_bodies, joints = _scan_mmd_scene_objects(context.scene, root, include_joints=scan_joints)
        if prescan_out is not None:
            prescan_out['root_name'] = root_name
            prescan_out['arm_name'] = arm_name
            prescan_out['rigid_bodies'] = rigid_bodies
            prescan_out['joints'] = joints if scan_joints else None
        if all_mmd_bodies:
            arm, bones = _resolve_target_bones(context, all_mmd_bodies=True, root=root, arm=arm, mmd_bodies=rigid_bodies)
            names = {b.name for b in bones}
        else:
            names = {n for n in selected_names if n in arm.data.bones}
        mapping, created = _prepare_helper_bones_data(
            context, arm, root, rigid_bodies, names, all_mmd_bodies=all_mmd_bodies,
        )
        success = False
        try:
            yield mapping
            success = True
        finally:
            if created and (not keep or not success):
                arm_obj = context.scene.objects.get(arm_name)
                if arm_obj is not None:
                    mmd_helper_bones.remove(context, arm_obj, list(created.values()))


def _plan_collect(context, helpers=None, *, include_joints=True, matched=None, all_mmd_bodies=False,
                  diagnostics=None, prescan=None):
    if prescan is not None and 'rigid_bodies' in prescan:
        root = context.scene.objects.get(prescan.get('root_name', ''))
        arm = context.scene.objects.get(prescan.get('arm_name', ''))
        rigid_bodies = prescan['rigid_bodies']
        joints = prescan.get('joints') if include_joints else []
        if root is None or arm is None:
            root, arm = find_mmd_model_in_context(context) if all_mmd_bodies else (None, None)
            rigid_bodies = None
            joints = None
    else:
        root = arm = rigid_bodies = joints = None
    if rigid_bodies is None:
        if all_mmd_bodies:
            root, arm = find_mmd_model_in_context(context)
            if root is None or arm is None:
                raise ValueError('Active armature is not inside an MMD model')
        else:
            arm, bones = _resolve_target_bones(context, all_mmd_bodies=False)
            root = _root(arm)
            if not root:
                raise ValueError('Active armature is not inside an MMD model')
        scan_joints = include_joints or all_mmd_bodies
        rigid_bodies, joints = _scan_mmd_scene_objects(context.scene, root, include_joints=scan_joints)
    elif include_joints and joints is None:
        _unused_rb, joints = _scan_mmd_scene_objects(context.scene, root, include_joints=True)
    if all_mmd_bodies:
        arm, bones = _resolve_target_bones(context, all_mmd_bodies=True, root=root, arm=arm, mmd_bodies=rigid_bodies)
    else:
        arm, bones = _resolve_target_bones(context, all_mmd_bodies=False)
        root = _root(arm)
        if not root:
            raise ValueError('Active armature is not inside an MMD model')
    if root.mmd_root.is_built:
        raise ValueError('MMD 物理已构建；请先在 MMD Tools 中清理物理，再导入 PPF')
    names = {b.name for b in bones}
    helpers = helpers or {}
    original_names = set(names)
    bones.extend(arm.data.bones[n] for n in helpers.values())
    referenced = _joint_referenced_bodies(context.scene, root, joints=joints) if all_mmd_bodies else set()
    grouped_bodies = {}
    for obj in rigid_bodies:
        if obj.mmd_rigid.bone in names:
            name = helpers.get(obj, obj.mmd_rigid.bone)
            grouped_bodies.setdefault(name, []).append(obj)
    if not include_joints or joints is None:
        joints = []
    bodies = {}
    skipped_duplicates = []
    for name, candidates in grouped_bodies.items():
        if len(candidates) == 1:
            bodies[name] = candidates[0]
        elif all_mmd_bodies:
            primary = _primary_mmd_body(arm, name, candidates, referenced)
            bodies[name] = primary
            has_dynamic_or_hybrid = any(str(c.mmd_rigid.type) != '0' for c in candidates)
            reason = (
                '同骨存在动态/混合刚体，保守跳过以避免父子运动语义冲突'
                if has_dynamic_or_hybrid
                else '同骨存在多个刚体，已按优先级保留主刚体'
            )
            for dup in candidates:
                if dup != primary:
                    dup_type = _RIGID_TYPE_LABELS.get(str(dup.mmd_rigid.type), f'type={dup.mmd_rigid.type}')
                    skipped_duplicates.append((name, dup.name, primary.name, dup_type, reason))
        else:
            raise ValueError('多个刚体缺少独立辅助骨骼：' + name)
    if diagnostics is not None:
        diagnostics['skipped_duplicates'] = skipped_duplicates
        diagnostics['relaxed_bodies'] = []
        diagnostics['skipped_joints'] = []
    if matched is not None:
        matched.update(bodies.keys())
    missing = original_names - bodies.keys()
    bones = [b for b in bones if b.name in bodies]
    if not bones:
        return arm, [], {}, [], 0, len(missing), joints
    existing = []
    for bone in bones:
        s = bone.s1_bone_physics
        proxy = s.proxy
        if proxy is not None:
            if context.scene.objects.get(proxy.name) == proxy:
                existing.append(bone.name)
                continue
            if len(proxy.users_scene) > 0:
                raise ValueError(f'{bone.name}：骨骼代理位于其他场景，请切回原场景或先解除绑定')
            if bone_proxy.is_detached_owned_proxy(context.scene, arm, bone, proxy):
                continue
            raise ValueError(f'{bone.name}：骨骼代理不属于当前场景的受管代理，无法自动重建')
        if s.enabled:
            owners = [obj for obj in bpy.data.objects
                      if obj.get('_s1_solver_uuid') == s.body_uuid] if s.body_uuid else []
            if owners:
                raise ValueError('Existing PPF proxy conflicts with MMD body: ' + bone.name)
            s.enabled = False
    bones = [b for b in bones if b.name not in existing]
    by_obj = {obj: name for name, obj in bodies.items()}
    return arm, bones, bodies, by_obj, len(existing), len(missing), joints


def _build_body_row(deps, arm, bone, obj, all_mmd_bodies, joints, diagnostics):
    rigid = obj.mmd_rigid
    source_bone = rigid.bone
    group = int(rigid.collision_group_number)
    if not 0 <= group < 16:
        raise ValueError('Invalid MMD collision group: ' + obj.name)
    typ = str(rigid.type)
    if typ not in {'0', '1', '2'}:
        raise ValueError('Unknown MMD body type: ' + obj.name)
    follow_parent = typ in {'1', '2'} and bone.parent is not None
    settings = dict(
        shape='CUSTOM',
        custom_object=obj,
        physical_model='RIGID',
        new_binding_physical_model='RIGID',
        auto_follow_parent=follow_parent,
        use_hierarchy_joint=(typ != '0'),
        root_mode='KINEMATIC' if typ == '0' else 'FREE',
        root_motion_source='POSE',
        collision_filter_enabled=True,
        collision_group_layers=tuple(i == group for i in range(16)),
        collision_mask_layers=tuple(not v for v in rigid.collision_group_mask),
    )
    if typ != '0' and obj.rigid_body and obj.rigid_body.mass > 0:
        settings.update(mass_mode='MASS', target_mass_kg=obj.rigid_body.mass)
    else:
        settings.update(mass_mode='DENSITY')
    world = obj.evaluated_get(deps).matrix_world.copy()
    try:
        follows_bone = _body_follows_bone(obj, arm, source_bone)
    except ValueError as exc:
        if not all_mmd_bodies:
            raise
        follows_bone = _body_follows_bone_relaxed(obj, arm, source_bone)
        if diagnostics is not None:
            diagnostics['relaxed_bodies'].append((obj.name, str(exc)))
    if not follows_bone:
        world = _pose_delta(arm, source_bone, deps) @ world
    return {
        'settings': settings,
        'geometry': _geometry(deps, obj, world),
        'source': obj.name,
        'hybrid': typ == '2',
        'rigid_type': typ,
        'joints': joints,
    }


def _build_joint_plans(deps, arm, by_obj, joints, all_mmd_bodies, diagnostics):
    plans = []
    for joint in joints:
        c = joint.rigid_body_constraint
        if c.object1 not in by_obj or c.object2 not in by_obj:
            continue
        a, b = by_obj[c.object1], by_obj[c.object2]
        if a == b:
            continue
        if any(not math.isfinite(float(x)) or x < 0 for x in (*joint.mmd_joint.spring_linear, *joint.mmd_joint.spring_angular)):
            raise ValueError('MMD 关节弹簧刚度必须为有限非负值：' + joint.name)
        ba, bb = arm.data.bones[a], arm.data.bones[b]
        unsafe_reason = None
        if any(not con.mute and con.influence != 0 for con in joint.constraints):
            unsafe_reason = 'MMD 关节有无法安全解释的活动约束：' + joint.name
        if unsafe_reason is None:
            node = joint
            while node:
                if node.parent_type == 'BONE':
                    unsafe_reason = 'MMD 关节经骨骼父级跟随，无法安全导入：' + joint.name
                    break
                if node != joint and any(not con.mute and con.influence != 0 and getattr(con, 'target', None) == arm for con in node.constraints):
                    unsafe_reason = 'MMD 关节经上级约束跟随骨架，无法安全导入：' + joint.name
                    break
                node = node.parent
        if unsafe_reason is not None:
            if not all_mmd_bodies:
                raise ValueError(unsafe_reason)
            if diagnostics is not None:
                diagnostics['skipped_joints'].append((joint.name, unsafe_reason))
            continue
        joint_world = joint.evaluated_get(deps).matrix_world.copy()
        frames = (
            _frame(_pose_delta(arm, c.object1.mmd_rigid.bone, deps) @ joint_world),
            _frame(_pose_delta(arm, c.object2.mmd_rigid.bone, deps) @ joint_world),
        )
        child = bb if bb.parent == ba else ba if ba.parent == bb else None
        plans.append(('native', joint, a, b, child.name if child else None, frames))
    return plans


def _plan(context, helpers=None, *, include_joints=True, matched=None, all_mmd_bodies=False,
          diagnostics=None, prescan=None):
    arm, bones, bodies, by_obj, existing_count, missing_count, joints = _plan_collect(
        context, helpers, include_joints=include_joints, matched=matched,
        all_mmd_bodies=all_mmd_bodies, diagnostics=diagnostics, prescan=prescan,
    )
    # Existing proxies do not need body reconstruction, but an upgrade to
    # MMD still needs its real source joint plans (same as EXISTING_ONLY modal).
    if not bones and (not include_joints or not by_obj):
        return arm, [], {}, [], existing_count, missing_count
    deps = context.evaluated_depsgraph_get()
    rows = {
        bone.name: _build_body_row(deps, arm, bone, bodies[bone.name], all_mmd_bodies, joints, diagnostics)
        for bone in bones
    }
    plans = _build_joint_plans(deps, arm, by_obj, joints, all_mmd_bodies, diagnostics)
    return arm, bones, rows, plans, existing_count, missing_count


def _apply(context, arm, bones, rows, plans, mode_targets=(), *, mass_multiplier=None):
    from ..core import cross_links
    stored = json.loads(arm.get('s1_mmd_joints_v1', '[]'))
    sources = dict(arm.get('s1_mmd_joint_sources_v1', {}).items())
    source_ids = {obj: key for key, obj in sources.items() if obj is not None}
    indices = {r['joint_uuid']: i for i, r in enumerate(stored)}
    import_scale = _mmd_import_scale(arm)
    mu = float(mass_multiplier) if mass_multiplier is not None else _derive_existing_mass_multiplier(arm, plans)
    volume_cache = {}
    clamped_springs = 0
    additions = []
    disable_parent = []
    migrated_pairs = set()
    old_links = cross_links._records(arm)
    for _kind, joint, a, b, child_name, frames in plans:
        ba, bb = arm.data.bones[a], arm.data.bones[b]
        pair = (ba.s1_bone_physics.bone_uuid, bb.s1_bone_physics.bone_uuid)
        joint_id = source_ids.get(joint)
        if joint_id in indices:
            continue
        record, joint_clamped = _mmd_joint_record(
            joint, ba, bb, frames, joint_id or str(uuid.uuid4()),
            mass_multiplier=mu, import_scale=import_scale, volume_cache=volume_cache,
        )
        clamped_springs += joint_clamped
        child = arm.data.bones[child_name] if child_name else None
        # Preserve an author's manual disconnect on an already-imported NATIVE
        # bone when upgrading from native hierarchy mode to imported MMD joints.
        if (child is not None and child.s1_bone_physics.proxy is not None
                and child.s1_bone_physics.joint_control_mode == 'NATIVE'
                and not child.s1_bone_physics.use_hierarchy_joint):
            disable_parent.append(child.s1_bone_physics)
        migrated_pairs.add(frozenset(pair))
        additions.append(record)
        sources[record['joint_uuid']] = joint
        source_ids[joint] = record['joint_uuid']
    for bone in bones:
        proxy = bone.s1_bone_physics.proxy
        proxy['s1_mmd_source'] = rows[bone.name]['source']
        proxy['s1_mmd_source_object'] = rows[bone.name]['settings']['custom_object']
    retained = [r for r in old_links if not (r.get('source') == 'MMD_APPROX' and
                frozenset((r['bone_a_uuid'], r['bone_b_uuid'])) in migrated_pairs)]
    old_joint_json = arm.get('s1_mmd_joints_v1')
    old_sources = dict(arm.get('s1_mmd_joint_sources_v1', {}).items())
    old_lock_marker = arm.get(_MMD_TRANSLATION_LOCK_MARKER)
    old_parent = [(s, s.pmx_parent_joint_enabled, s.is_property_set('pmx_parent_joint_enabled')) for s in disable_parent]
    old_modes = [(s, s.joint_control_mode, s.is_property_set('joint_control_mode')) for s in mode_targets if s.enabled and s.proxy]
    mode_changed = any(value != 'MMD' for _, value, _ in old_modes)
    changed = bool(additions or len(retained) != len(old_links) or disable_parent or mode_changed)
    if not changed:
        return {'hierarchy': 0, 'cross': 0, 'skipped': len(plans), 'clamped_springs': 0, 'changed': False}
    try:
        for settings, _, _ in old_modes:
            if settings.joint_control_mode != 'MMD': settings.joint_control_mode = 'MMD'
        for settings, _, _ in old_parent:
            settings.pmx_parent_joint_enabled = False
        if len(retained) != len(old_links):
            cross_links._replace(arm, retained)
        arm['s1_mmd_joints_v1'] = json.dumps(stored + additions, ensure_ascii=False)
        arm['s1_mmd_joint_sources_v1'] = sources
        arm[_MMD_TRANSLATION_LOCK_MARKER] = True
    except Exception:
        for settings, value, was_set in old_modes:
            settings.joint_control_mode = value
            if not was_set: settings.property_unset('joint_control_mode')
        for settings, value, was_set in old_parent:
            if was_set: settings.pmx_parent_joint_enabled = value
            else: settings.property_unset('pmx_parent_joint_enabled')
        if old_joint_json is None:
            if 's1_mmd_joints_v1' in arm: del arm['s1_mmd_joints_v1']
        else:
            arm['s1_mmd_joints_v1'] = old_joint_json
        if old_sources:
            arm['s1_mmd_joint_sources_v1'] = old_sources
        elif 's1_mmd_joint_sources_v1' in arm:
            del arm['s1_mmd_joint_sources_v1']
        if old_lock_marker is None:
            if _MMD_TRANSLATION_LOCK_MARKER in arm:
                del arm[_MMD_TRANSLATION_LOCK_MARKER]
        else:
            arm[_MMD_TRANSLATION_LOCK_MARKER] = old_lock_marker
        if len(retained) != len(old_links):
            cross_links._replace(arm, old_links)
        raise
    return {'hierarchy': 0, 'cross': len(additions), 'skipped': len(plans) - len(additions),
            'clamped_springs': clamped_springs, 'changed': changed}

def _measure_mass_item(mesh, name, row, lower, upper):
    from ..core.bone_mass import measure_volume
    from ..core.bone_mass_math import DENSITY_MIN, DENSITY_MAX
    settings = row['settings']
    vertices, faces, frame = row['geometry']
    mesh.clear_geometry()
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    volume = measure_volume(mesh, frame, edit_mesh=False)['volume_m3']
    mass = float(settings['target_mass_kg'])
    density = mass / volume
    if not math.isfinite(density) or density <= 0:
        raise ValueError(f'{name}：质量或体积无效')
    lower = max(lower, DENSITY_MIN / density)
    upper = min(upper, DENSITY_MAX / density)
    return lower, upper, (name, mass, volume, density)


def _mass_analysis(context, rows):
    """Use the same strict closed-shell measurement as the proxy transaction."""
    if float(context.scene.unit_settings.scale_length) != 1.:
        raise ValueError('骨骼质量使用 SI 单位；场景单位缩放必须为 1')
    lower, upper = 0., float('inf')
    details = []
    mass_items = [(name, row) for name, row in rows.items() if row['settings'].get('mass_mode') == 'MASS']
    if not mass_items:
        return lower, upper, details
    # Reuse a single temporary mesh across bodies to avoid datablock churn;
    # always remove it in finally so the scene/datablocks remain clean.
    mesh = bpy.data.meshes.new('PPF_MMD_mass_preflight')
    try:
        for name, row in mass_items:
            lower, upper, detail = _measure_mass_item(mesh, name, row, lower, upper)
            details.append(detail)
    finally:
        bpy.data.meshes.remove(mesh)
    return lower, upper, details


def _mass_message(details, multiplier=1.):
    invalid = []
    for name, mass, volume, density in details:
        try:
            stored = struct.unpack('<f', struct.pack('<f', mass * multiplier))[0]
        except OverflowError:
            stored = float('inf')
        actual = stored / volume
        if not math.isfinite(actual) or not .01 <= actual <= 10000.:
            invalid.append(f'{name}: 质量 {mass:.6g} kg，体积 {volume:.6g} m³，密度 {actual:.6g} kg/m³')
    return '\n'.join(invalid)


def _suggest_mass_multiplier(arm, details, lower, upper, *, rows=None):
    from ..core.encoder.pmx_joints import suggest_mmd_mass_multiplier
    dynamic_names = None
    if rows is not None:
        dynamic_names = {
            name for name, row in rows.items()
            if row.get('rigid_type', '1' if row.get('settings', {}).get('root_mode') != 'KINEMATIC' else '0') in {'1', '2'}
        }
    multiplier, _preferred, _within = suggest_mmd_mass_multiplier(
        details, lower, upper, dynamic_names=dynamic_names,
    )
    return multiplier, '根据代理体积估算质量倍率（参考密度 800 kg/m³）'


def _apply_mass_resolution(rows, arm, details, lower, upper, *, auto_clamp_mass, mass_multiplier, preflight):
    """Apply scaling or auto-clamp to ``rows`` and return ``(multiplier, clamped_count, ratio_info)``."""
    from ..core.bone_mass_math import DENSITY_MIN, DENSITY_MAX
    from ..core.encoder.pmx_joints import compress_extreme_mmd_masses
    clamped_mass_count = 0
    ratio_info = None
    effective_multiplier = float(mass_multiplier)
    if auto_clamp_mass:
        if details:
            raw_masses = {name: float(mass) for name, mass, _vol, _dens in details}
            adjusted_masses, compressed_count, raw_ratio, new_ratio = compress_extreme_mmd_masses(raw_masses)
            if compressed_count > 0:
                ratio_info = (compressed_count, raw_ratio, new_ratio)
                rebuilt_details = []
                lower, upper = 0., float('inf')
                for name, _orig_mass, volume, _orig_dens in details:
                    new_mass = adjusted_masses[name]
                    new_dens = new_mass / volume if (math.isfinite(volume) and volume > 0.0) else 0.0
                    if not math.isfinite(new_dens) or new_dens <= 0.0:
                        raise ValueError(f'骨骼 {name} 压缩质量后密度无效（体积={volume}，质量={new_mass}）')
                    lower = max(lower, DENSITY_MIN / new_dens)
                    upper = min(upper, DENSITY_MAX / new_dens)
                    rebuilt_details.append((name, new_mass, volume, new_dens))
                details = rebuilt_details
                for name, new_mass in adjusted_masses.items():
                    row = rows.get(name)
                    if row is not None and row['settings'].get('mass_mode') == 'MASS':
                        row['settings']['target_mass_kg'] = new_mass
            if effective_multiplier == 1.:
                suggested, _basis = _suggest_mass_multiplier(arm, details, lower, upper, rows=rows)
                if math.isfinite(suggested) and 1.e-20 <= suggested <= 1.e20:
                    effective_multiplier = suggested
            by_name = {name: volume for name, _m, volume, _d in details}
            for name, row in rows.items():
                settings = row['settings']
                if settings.get('mass_mode') != 'MASS':
                    continue
                mass = float(settings['target_mass_kg']) * effective_multiplier
                volume = by_name.get(name)
                if volume and volume > 0:
                    min_m = volume * (DENSITY_MIN * 1.05)
                    max_m = volume * (DENSITY_MAX * 0.95)
                    clamped = min(max(mass, min_m), max_m)
                    stored = struct.unpack('<f', struct.pack('<f', clamped))[0]
                    if not (DENSITY_MIN <= stored / volume <= DENSITY_MAX):
                        clamped = min(max(clamped, volume * (DENSITY_MIN * 1.1)), volume * (DENSITY_MAX * 0.9))
                    if clamped != mass:
                        clamped_mass_count += 1
                        mass = clamped
                settings['target_mass_kg'] = mass
    else:
        if preflight:
            invalid = _mass_message(details, effective_multiplier)
            if invalid:
                if lower > upper:
                    raise ValueError('选中刚体不存在合规的统一质量倍率；请分别调整质量或体积。\n' + invalid)
                raise ValueError('密度超出 0.01–10000 kg/m³：\n' + invalid + f'\n合规统一质量倍率：{lower:.8g}–{upper:.8g}')
        for row in rows.values():
            settings = row['settings']
            if settings.get('mass_mode') == 'MASS':
                settings['target_mass_kg'] *= effective_multiplier
    return effective_multiplier, clamped_mass_count, ratio_info


def _capture_curve_boundary(context, bones):
    from .restoring_curve_operators import read_state
    from ..models import restoring_curves as restoring
    curve_owner = context.scene.s1_restoring_curves
    dormant = (
        curve_owner.mode == 'LEGACY'
        and bool(curve_owner.document_json or curve_owner.editor_target_json or len(curve_owner.nodes))
    )
    previous_curves = {'document': None} if dormant else read_state(context.scene)
    old_targets = {
        restoring.target_key(b['target'])
        for b in (previous_curves.get('document') or {}).get('bindings', [])
    }
    fresh_names = {
        bone.name for bone in bones
        if not bone.s1_bone_physics.enabled and not bone.s1_bone_physics.proxy
        and not any(getattr(bone.s1_bone_physics, k) for k in ('bone_uuid', 'body_uuid', 'joint_uuid', 'group_uuid'))
        and not any(bone.s1_bone_physics.is_property_set(k) for k in (
            'angular_stiffness', 'angular_damping', 'angular_restoring_multiplier',
            'angular_restoring_mode', 'swing_restoring_stiffness', 'swing_restoring_damping',
            'soft_limit_mode', 'swing_cone_half_angle', 'swing_cone_stiffness',
            'soft_limits_enabled', 'soft_lower', 'soft_upper', 'soft_stiffness',
            'soft_limit_policy', 'soft_limit_frequency_hz', 'soft_limit_strength',
            'anchor_stiffness', 'material_preset', 'mmd_auto_epoch'))
        and not (bone.is_property_set('s1_bone_restoring_controls') and any(
            bone.s1_bone_restoring_controls.is_property_set(k) for k in (
                'bend_strength', 'twist_strength', 'damping_ratio',
                'anchor_strength', 'anchor_damping_ratio')))
    }
    return dormant, old_targets, fresh_names


def _make_after_apply(context, import_mode, rows, plans, mode_targets, effective_multiplier,
                      dormant, old_targets, fresh_names, result_out):
    from .restoring_curve_operators import read_state, write_state
    from ..models import restoring_curves as restoring

    def after_apply(a, bs):
        if import_mode == 'MMD':
            result_out.update(_apply(context, a, bs, rows, plans, mode_targets, mass_multiplier=effective_multiplier))
        else:
            result_out.update({'cross': 0, 'skipped': 0, 'clamped_springs': 0})
        fresh_ids = set()
        for bone in bs:
            if bone.name not in fresh_names:
                continue
            settings = bone.s1_bone_physics
            settings.mmd_auto_epoch = 'MMD_AUTO_V2'
            if settings.proxy and not settings.proxy.get('s1_mmd_source'):
                settings.proxy['s1_mmd_source'] = rows[bone.name]['source']
            fresh_ids.add(settings.joint_uuid)
        state = {'document': None} if dormant else read_state(context.scene)
        document = state.get('document')
        changed = False
        if document:
            for binding in document['bindings']:
                target = binding['target']
                if (target.get('kind') == 'JOINT' and target.get('joint_uuid') in fresh_ids
                        and target.get('channel') in ('twist_x', 'swing_y', 'swing_z')
                        and restoring.target_key(target) not in old_targets
                        and binding.get('mode') == 'AUTO_FREQUENCY'
                        and binding.get('frequency_hz') == restoring.COMMON_ANGULAR_FREQUENCY_HZ):
                    binding['frequency_hz'] = restoring.MMD_DEFAULT_ANGULAR_FREQUENCY_HZ
                    changed = True
        if changed:
            write_state(context.scene, state)

    return after_apply


def _finalize_import_report(operator, context, arm_name, arm, bones, rows, result, existing, missing,
                            diagnostics, effective_multiplier, clamped_mass_count, *, hidden_out=None,
                            ratio_info=None):
    if operator.import_mode == 'MMD':
        from ..core.single_bake_restore import invalidate
        invalidate(context.scene)
    arm = context.scene.objects.get(arm_name) or arm
    hidden_count = (
        _hide_mmd_source_objects(context.scene, _root(arm), hidden_out=hidden_out)
        if operator.hide_mmd_sources else 0
    )
    overlap_exempt_enabled = False
    if operator.exempt_initial_overlap and has_addon_data(context.scene):
        get_addon_data(context.scene).state.mmd_exempt_initial_overlap = True
        overlap_exempt_enabled = True
    hybrid = sum(row['hybrid'] for row in rows.values())
    skipped_dups = diagnostics.get('skipped_duplicates') or []
    relaxed_bodies = diagnostics.get('relaxed_bodies') or []
    skipped_joints = diagnostics.get('skipped_joints') or []
    if skipped_dups or relaxed_bodies or skipped_joints:
        from ..models.console import console
        for item in skipped_dups:
            if len(item) == 5:
                bone_name, skipped_name, kept_name, dup_type, reason = item
                console.write(f"[MMD import] bone '{bone_name}': kept '{kept_name}', skipped duplicate '{skipped_name}' ({dup_type}) — {reason}")
            else:
                bone_name, skipped_name, kept_name = item
                console.write(f"[MMD import] bone '{bone_name}': kept '{kept_name}', skipped duplicate '{skipped_name}'")
        for body_name, reason in relaxed_bodies:
            console.write(f"[MMD import] relaxed follow check for '{body_name}': {reason}")
        for joint_name, reason in skipped_joints:
            console.write(f"[MMD import] skipped unsafe joint '{joint_name}': {reason}")
    extra_notes = []
    if ratio_info is not None:
        ratio_count, raw_ratio, new_ratio = ratio_info
        from ..models.console import console
        console.write(
            f"[MMD import] 检测到极端质量倍数（{raw_ratio:.1f}x），已平滑压缩至 {new_ratio:.1f}x（调整 {ratio_count} 个动态刚体，保留轻重层级）"
        )
        extra_notes.append(f"mass-ratio {raw_ratio:.0f}x->{new_ratio:.0f}x ({ratio_count} bodies)")
    if clamped_mass_count:
        extra_notes.append(f"{clamped_mass_count} mass-clamped")
    if result.get('clamped_springs'):
        extra_notes.append(f"{result['clamped_springs']} springs clamped")
    if hidden_count:
        extra_notes.append(f"{hidden_count} MMD sources hidden")
    if overlap_exempt_enabled:
        extra_notes.append("transfer-overlap-exempt ON")
    if skipped_dups:
        extra_notes.append(f"{len(skipped_dups)} duplicate bodies skipped (see console for types/reasons)")
    if relaxed_bodies:
        extra_notes.append(f"{len(relaxed_bodies)} relaxed body checks")
    if skipped_joints:
        extra_notes.append(f"{len(skipped_joints)} unsafe joints skipped")
    suffix = ("; " + ", ".join(extra_notes)) if extra_notes else ""
    report_level = {'WARNING'} if (skipped_dups or relaxed_bodies or skipped_joints) else {'INFO'}
    operator.report(
        report_level,
        f"MMD: {len(bones)} bodies, {result['cross']} joints, {result['skipped']} existing joints, "
        f"{hybrid} hybrid, {existing} existing bodies, {missing} unmatched bones; "
        f"mass multiplier {effective_multiplier:.8g}{suffix}",
    )


def _open_pending_mass_dialog():
    global _pending_mass_dialog
    payload = _pending_mass_dialog
    _pending_mass_dialog = None
    if not payload:
        return None
    wm = getattr(bpy.context, 'window_manager', None)
    if wm is None:
        return None
    win_ptr = payload.get('window_ptr')
    win = next((w for w in wm.windows if w.as_pointer() == win_ptr), None)
    if win is None and wm.windows:
        win = wm.windows[0]
    if win is None:
        return None
    area = next((a for a in win.screen.areas if a.type == 'VIEW_3D'), None)
    kwargs = dict(payload['op_kwargs'])
    kwargs['confirm_mass_dialog'] = True
    _pending_mass_dialog = payload
    try:
        if area is not None:
            with bpy.context.temp_override(window=win, screen=win.screen, area=area):
                bpy.ops.s1_ppf.import_mmd_physics('INVOKE_DEFAULT', **kwargs)
        else:
            with bpy.context.temp_override(window=win, screen=win.screen):
                bpy.ops.s1_ppf.import_mmd_physics('INVOKE_DEFAULT', **kwargs)
    except Exception:
        _pending_mass_dialog = None
    return None


def _selection_identity(context, arm, rows, *, all_mmd_bodies=False):
    _arm, selected = _resolve_target_bones(context, all_mmd_bodies=all_mmd_bodies)
    return (getattr(context.scene, 'session_uid', context.scene.as_pointer()), arm.as_pointer(), arm.data.as_pointer(),
            tuple(sorted(b.name for b in selected)), tuple(sorted((name, row['settings']['custom_object'].as_pointer())
                                           for name, row in rows.items())))


class PPF_OT_ImportMMDPhysics(bpy.types.Operator):
    bl_idname = 's1_ppf.import_mmd_physics'
    bl_label = '导入选中骨骼的 MMD 物理'
    bl_description = 'In Blender, enable MMD Tools and import a model with its original rigid bodies. Build PPF proxies for selected bones; + Joint also imports MMD joint constraints. If MMD physics is built, clean it in MMD Tools first.'
    bl_options = {'REGISTER', 'UNDO'}

    import_mode: EnumProperty(items=[('NATIVE', '原生', ''), ('MMD', 'MMD Joint', '')], default='NATIVE', options={'SKIP_SAVE'})
    all_mmd_bodies: BoolProperty(name='整套 MMD 模型', default=False, options={'SKIP_SAVE'},
        description='自动收集当前 MMD 模型下所有绑定到骨骼的刚体与关节，无需手动框选骨骼')
    auto_clean_built: BoolProperty(name='自动清理已构建 MMD 物理', default=False, options={'SKIP_SAVE'},
        description='若 MMD Tools 已构建物理，导入前自动清理')
    auto_clamp_mass: BoolProperty(name='越界质量自动钳制', default=False, options={'SKIP_SAVE'},
        description='自动平滑压缩极端 MMD 质量倍数（>100x），按模型尺度换算质量，并将仍超出 0.01–10000 kg/m³ 的个别刚体钳制到合法密度范围')
    hide_mmd_sources: BoolProperty(name='导入后隐藏原 MMD 刚体/关节', default=False, options={'SKIP_SAVE'},
        description='导入完成后在视口中隐藏 MMD 原生刚体与关节，避免与 PPF 代理重叠')
    exempt_initial_overlap: BoolProperty(
        name='传输时自动豁免 MMD 初始重叠对',
        default=False,
        options={'SKIP_SAVE'},
        description='导入完成后开启传输期初始重叠检测，仅在传输时单独豁免起始帧重叠的同骨架 MMD 代理体对，不修改原 16 层碰撞组',
    )
    mass_multiplier: FloatProperty(name='统一质量倍率', default=1., min=1.e-20, max=1.e20, precision=8, options={'SKIP_SAVE'},
        description='按同一倍率调整本次导入的 MMD 质量；源刚体和代理几何不变')
    mass_warning: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    confirm_mass_dialog: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    _timer = None
    _modal_job = None

    def invoke(self, context, event):
        global _pending_mass_dialog
        from ..core import encode_progress
        if self.confirm_mass_dialog:
            payload = _pending_mass_dialog
            _pending_mass_dialog = None
            if payload is not None:
                self.mass_multiplier = payload['mass_multiplier']
                self.mass_warning = payload['mass_warning']
                self._mmd_selection_identity = payload['selection_identity']
            return context.window_manager.invoke_props_dialog(self, width=640)
        if encode_progress.is_active():
            self.report({'ERROR'}, iface_("已有计算任务正在运行，请等待完成或先取消"))
            return {'CANCELLED'}
        if bpy.app.background or getattr(context, 'window', None) is None:
            return self.execute(context)
        return self._start_modal(context)

    def draw(self, context):
        layout = self.layout
        layout.label(text='以下刚体密度超出 0.01–10000 kg/m³：', icon='ERROR')
        for line in self.mass_warning.splitlines():
            layout.label(text=line)
        layout.label(text='确认后统一调整质量，保留相对质量；重量和运动将改变。')
        layout.label(text='源 MMD 刚体与代理几何不变。')
        layout.prop(self, 'mass_multiplier')

    def _run_sync(self, context, preflight):
        prescan = {}
        with _helper_scope(
            context,
            keep=True,
            all_mmd_bodies=self.all_mmd_bodies,
            auto_clean_built=self.auto_clean_built,
            include_joints=self.import_mode == 'MMD',
            prescan_out=prescan,
        ) as helpers:
            return self._run_impl(context, preflight, helpers, prescan=prescan)

    def _run_impl(self, context, preflight, helpers, *, prescan=None):
        bone_proxy.reconcile_deleted_proxies(context.scene, strict=False)
        matched = set()
        diagnostics = {}
        arm, bones, rows, plans, existing, missing = _plan(
            context, helpers, include_joints=self.import_mode == 'MMD',
            matched=matched, all_mmd_bodies=self.all_mmd_bodies, diagnostics=diagnostics,
            prescan=prescan,
        )
        arm_name = arm.name
        expected = getattr(self, '_mmd_selection_identity', None)
        if expected is not None and _selection_identity(context, arm, rows, all_mmd_bodies=self.all_mmd_bodies) != expected:
            raise ValueError('确认期间骨架、选中骨骼或 MMD 刚体已变化；请重新导入')
        mode_targets = [arm.data.bones[name].s1_bone_physics for name in matched]
        if not rows:
            if self.import_mode == 'MMD':
                com = bone_proxy._facade_communicator()
                com.assert_bone_body_switch_idle()
                if bone_proxy.stale_simulation_output(context):
                    raise ValueError('请先 Clear 已有模拟帧，再导入 MMD 关节')
                result = _apply(context, arm, [], {}, plans, mode_targets)
                if result['changed']:
                    from ..core.single_bake_restore import invalidate
                    invalidate(context.scene)
                    com.bone_physical_body_changed()
            else:
                result = {'cross': 0, 'skipped': 0}
            hidden_count = _hide_mmd_source_objects(context.scene, _root(arm)) if self.hide_mmd_sources else 0
            overlap_exempt_enabled = False
            if self.exempt_initial_overlap and has_addon_data(context.scene):
                get_addon_data(context.scene).state.mmd_exempt_initial_overlap = True
                overlap_exempt_enabled = True
            extra_parts = []
            if result.get('clamped_springs'):
                extra_parts.append(f"{result['clamped_springs']} springs clamped")
            if hidden_count:
                extra_parts.append(f"{hidden_count} MMD sources hidden")
            if overlap_exempt_enabled:
                extra_parts.append("transfer-overlap-exempt ON")
            extra = ("; " + ", ".join(extra_parts)) if extra_parts else ""
            self.report({'INFO'}, f"{existing} existing bodies; {result['cross']} joints added, {result['skipped']} already present{extra}")
            return {'FINISHED'}

        lower, upper, details = _mass_analysis(context, rows)
        effective_multiplier, clamped_mass_count, ratio_info = _apply_mass_resolution(
            rows, arm, details, lower, upper,
            auto_clamp_mass=self.auto_clamp_mass,
            mass_multiplier=self.mass_multiplier,
            preflight=preflight,
        )
        dormant, old_targets, fresh_names = _capture_curve_boundary(context, bones)
        result = {}
        after_apply = _make_after_apply(
            context, self.import_mode, rows, plans, mode_targets, effective_multiplier,
            dormant, old_targets, fresh_names, result,
        )
        authoring = {name: {'settings': row['settings'], 'geometry': row['geometry']} for name, row in rows.items()}
        from ..core import cross_links
        old_links = cross_links._records(arm)
        old_json = arm.get('s1_mmd_joints_v1')
        old_sources = dict(arm.get('s1_mmd_joint_sources_v1', {}).items())
        old_modes = [
            (name, s.joint_control_mode, s.is_property_set('joint_control_mode'),
             s.pmx_parent_joint_enabled, s.is_property_set('pmx_parent_joint_enabled'))
            for name in matched
            for s in (arm.data.bones[name].s1_bone_physics,)
        ]
        try:
            bone_proxy.update_proxies(
                context, all_bones=bool(helpers or self.all_mmd_bodies),
                rebuild=True, authoring_rows=authoring, after_apply=after_apply,
            )
        except Exception:
            arm_obj = context.scene.objects.get(arm_name)
            if arm_obj is not None:
                cross_links._replace(arm_obj, old_links)
                if old_json is None:
                    if 's1_mmd_joints_v1' in arm_obj:
                        del arm_obj['s1_mmd_joints_v1']
                else:
                    arm_obj['s1_mmd_joints_v1'] = old_json
                if old_sources:
                    arm_obj['s1_mmd_joint_sources_v1'] = old_sources
                elif 's1_mmd_joint_sources_v1' in arm_obj:
                    del arm_obj['s1_mmd_joint_sources_v1']
                for name, mode, mode_set, enabled, enabled_set in old_modes:
                    bone_obj = arm_obj.data.bones.get(name)
                    if bone_obj is None:
                        continue
                    settings = bone_obj.s1_bone_physics
                    settings.joint_control_mode = mode
                    if not mode_set:
                        settings.property_unset('joint_control_mode')
                    settings.pmx_parent_joint_enabled = enabled
                    if not enabled_set:
                        settings.property_unset('pmx_parent_joint_enabled')
            raise
        _finalize_import_report(
            self, context, arm_name, arm, bones, rows, result, existing, missing,
            diagnostics, effective_multiplier, clamped_mass_count,
            ratio_info=ratio_info,
        )
        return {'FINISHED'}

    def _cleanup_modal_hooks(self, context):
        global _active_modal_job
        _unregister_modal_handlers()
        _active_modal_job = None
        if self._timer is not None:
            wm = getattr(context, 'window_manager', None)
            if wm is not None:
                try:
                    wm.event_timer_remove(self._timer)
                except (RuntimeError, ReferenceError):
                    pass
            self._timer = None
        from ..core import encode_progress
        encode_progress.end()

    def _rollback_all(self, context, *, reason='', is_cancel=False, is_error=False, skip_scene_mutations=False, target_scene=None):
        job = self._modal_job
        self._modal_job = None
        self._cleanup_modal_hooks(context)
        rolled_back = False
        if job is not None:
            rolled_back = bool(_rollback_job_state(
                job, context, skip_scene_mutations=skip_scene_mutations, target_scene=target_scene,
            ))
        try:
            from ..core.utils import redraw_all_areas
            if getattr(context, 'screen', None) is not None:
                redraw_all_areas(context)
        except Exception:
            pass
        if is_error:
            if reason:
                self.report({'ERROR'}, reason)
        elif is_cancel:
            if rolled_back:
                self.report({'WARNING'}, iface_("已取消 MMD 物理导入，已自动撤回改动至操作前状态"))
            else:
                self.report({'WARNING'}, iface_("已取消 MMD 物理导入（原场景不可用，未执行场景回滚）"))
        elif reason:
            if rolled_back:
                self.report(
                    {'WARNING'},
                    iface_("检测到违规操作（{reason}），已自动停止并撤回改动至操作前状态").format(reason=iface_(reason)),
                )
            else:
                self.report(
                    {'WARNING'},
                    iface_("检测到操作中断（{reason}），已停止导入（原文件正卸载或原场景已失效，未修改原场景）").format(reason=iface_(reason)),
                )

    def _start_modal(self, context):
        global _active_modal_job
        from ..core import cross_links, encode_progress
        from ..core.utils import redraw_all_areas
        from .restoring_curve_operators import snapshot_rna

        if encode_progress.is_active():
            self.report({'ERROR'}, iface_("已有计算任务正在运行，请等待完成或先取消"))
            return {'CANCELLED'}

        prev_selection = _snapshot_selection_state(context)
        try:
            if self.all_mmd_bodies:
                root, arm = find_mmd_model_in_context(context)
                if root is None or arm is None:
                    raise ValueError('Active object is not inside an MMD model')
                selected_names = None
            else:
                arm, sel_bones = _resolve_target_bones(context, all_mmd_bodies=False)
                selected_names = {b.name for b in sel_bones}
                root = _root(arm)
                if not root:
                    raise ValueError('Active armature is not inside an MMD model')
            from ..core.bone_geometry_edit import preflight
            preflight(context)
            if self.all_mmd_bodies and (context.view_layer.objects.active != arm or context.mode not in {'OBJECT', 'POSE'}):
                if context.mode != 'OBJECT':
                    bpy.ops.object.mode_set(mode='OBJECT')
                context.view_layer.objects.active = arm
                arm.select_set(True)

            job = {
                'origin_scene_ptr': context.scene.as_pointer(),
                'origin_scene_name': context.scene.name,
                'origin_filepath': bpy.data.filepath,
                'prev_selection': prev_selection,
                'root_name': root.name,
                'root_ptr': root.as_pointer(),
                'arm_name': arm.name,
                'arm_ptr': arm.as_pointer(),
                'arm_data_ptr': arm.data.as_pointer(),
                'expected_arm_uuid': arm.s1_armature_uuid,
                'arm_uuid': arm.s1_armature_uuid,
                'arm_uuid_set': arm.is_property_set('s1_armature_uuid'),
                'expected_bone_count': len(arm.data.bones),
                'expected_mode': context.mode,
                'expected_scene_obj_ptrs': {o.as_pointer() for o in context.scene.objects},
                'source_rigid_ptrs': [],
                'old_joint_json': arm.get('s1_mmd_joints_v1'),
                'old_joint_sources': dict(arm.get('s1_mmd_joint_sources_v1', {}).items()),
                'old_cross_links': copy.deepcopy(cross_links._records(arm)),
                'curve_owner_snapshot': snapshot_rna(context.scene.s1_restoring_curves),
                'addon_data_snapshot': snapshot_rna(get_addon_data(context.scene)) if has_addon_data(context.scene) else None,
                'bone_snapshots': [],
                'created_helper_bones': [],
                'hidden_mmd_objects': [],
                'temp_meshes': [],
                'proxy_session': None,
                'internal_mode_switch': False,
                'undo_triggered': False,
                'redo_triggered': False,
                'load_triggered': False,
                'finished': False,
                'stage': 'INIT',
                'selected_names': selected_names,
            }
        except (ValueError, RuntimeError, TypeError) as exc:
            _restore_selection_state(context, *prev_selection)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        self._modal_job = job
        _active_modal_job = job
        _register_modal_handlers()
        encode_progress.begin(
            100,
            iface_("PPF: 正在导入 MMD 物理 (1/4 检查 MMD 模型与前置条件...)"),
            warning=_IMPORT_WARNING_TEXT,
            cancellable=True,
            scope="bone",
        )
        redraw_all_areas(context)
        self._timer = context.window_manager.event_timer_add(0.015, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _schedule_mass_dialog_from_modal(self, context, job, lower, upper, details):
        global _pending_mass_dialog
        arm = context.scene.objects[job['arm_name']]
        rows = job['rows']
        invalid = _mass_message(details, self.mass_multiplier)
        if not invalid:
            return False
        if lower > upper or upper < 1.e-20 or lower > 1.e20:
            raise ValueError('选中刚体不存在合规的统一质量倍率；请分别调整质量或体积。\n' + invalid)
        suggested, basis = _suggest_mass_multiplier(arm, details, lower, upper, rows=rows)
        if _mass_message(details, suggested):
            raise ValueError('统一质量倍率在数值精度限制下不可行；请分别调整质量或体积。\n' + invalid)
        warning_msg = invalid + f'\n{basis}\n合规倍率范围：{lower:.8g}–{upper:.8g}'
        sel_id = _selection_identity(context, arm, rows, all_mmd_bodies=self.all_mmd_bodies)
        win_ptr = context.window.as_pointer() if getattr(context, 'window', None) is not None else 0
        payload = {
            'mass_multiplier': suggested,
            'mass_warning': warning_msg,
            'selection_identity': sel_id,
            'window_ptr': win_ptr,
            'op_kwargs': {
                'import_mode': self.import_mode,
                'all_mmd_bodies': bool(self.all_mmd_bodies),
                'auto_clean_built': bool(self.auto_clean_built),
                'auto_clamp_mass': bool(self.auto_clamp_mass),
                'hide_mmd_sources': bool(self.hide_mmd_sources),
                'exempt_initial_overlap': bool(self.exempt_initial_overlap),
            },
        }
        self._rollback_all(context, reason='', is_cancel=False, skip_scene_mutations=False)
        _pending_mass_dialog = payload
        bpy.app.timers.register(_open_pending_mass_dialog, first_interval=0.01)
        return True

    def _step_modal(self, context, job):
        from ..core import encode_progress
        from ..core.bone_mass_math import DensityOutOfRange
        from ..core.uuid_registry import suspend_depsgraph_uuid_sync
        from ..ui.dynamics.overlay import defer_overlay_updates
        from .restoring_curve_operators import snapshot_rna

        stage = job['stage']
        scene = context.scene

        if stage == 'INIT':
            arm = scene.objects[job['arm_name']]
            root = scene.objects[job['root_name']]
            if root.mmd_root.is_built:
                if not self.auto_clean_built:
                    raise ValueError('MMD 物理已构建；请先在 MMD Tools 中清理物理，再导入 PPF')
                encode_progress.update(6, iface_("PPF: 正在导入 MMD 物理 (1/4 清理已构建的 MMD 物理...)"))
                with _internal_mode_guard(job):
                    _ensure_mmd_physics_clean(context, root, auto_clean=True)
                arm = scene.objects.get(job['arm_name'])
                root = scene.objects.get(job['root_name'])
                if arm is None or root is None:
                    raise ValueError('清理 MMD 物理后未找到骨架或根对象')
                job['arm_ptr'] = arm.as_pointer()
                job['arm_data_ptr'] = arm.data.as_pointer()
                job['root_ptr'] = root.as_pointer()
                job['expected_scene_obj_ptrs'] = {o.as_pointer() for o in scene.objects}
                job['expected_bone_count'] = len(arm.data.bones)
                job['expected_mode'] = context.mode

            include_joints = self.import_mode == 'MMD'
            scan_joints = include_joints or self.all_mmd_bodies
            rigid_bodies, joints = _scan_mmd_scene_objects(scene, root, include_joints=scan_joints)
            if self.all_mmd_bodies:
                with _internal_mode_guard(job):
                    arm, target_bones = _resolve_target_bones(
                        context, all_mmd_bodies=True, root=root, arm=arm, mmd_bodies=rigid_bodies,
                    )
                names = {b.name for b in target_bones}
            else:
                names = {n for n in (job['selected_names'] or ()) if n in arm.data.bones}

            # Clean manually deleted proxy collections/objects before planning
            # so stale bindings cannot be mistaken for live MMD conflicts.
            bone_proxy.reconcile_deleted_proxies(scene, strict=False)
            job['expected_scene_obj_ptrs'] = {o.as_pointer() for o in scene.objects}
            job['expected_bone_count'] = len(arm.data.bones)

            helpers, created_helpers = _prepare_helper_bones_data(
                context, arm, root, rigid_bodies, names, all_mmd_bodies=self.all_mmd_bodies, mode_job=job,
            )
            job['created_helper_bones'] = list(created_helpers.values())
            job['expected_bone_count'] = len(arm.data.bones)
            job['expected_mode'] = context.mode

            matched = set()
            diagnostics = {}
            prescan = {
                'root_name': root.name,
                'arm_name': arm.name,
                'rigid_bodies': rigid_bodies,
                'joints': joints if scan_joints else None,
            }
            arm, bones, bodies, by_obj, existing_count, missing_count, joints = _plan_collect(
                context, helpers, include_joints=include_joints, matched=matched,
                all_mmd_bodies=self.all_mmd_bodies, diagnostics=diagnostics, prescan=prescan,
            )
            job['helpers'] = helpers
            job['matched'] = matched
            job['diagnostics'] = diagnostics
            job['bone_names'] = [b.name for b in bones]
            job['body_names'] = {bname: obj.name for bname, obj in bodies.items()}
            job['by_obj_names'] = {obj.name: bname for obj, bname in by_obj.items()}
            job['joint_names'] = [j.name for j in joints]
            job['existing_count'] = existing_count
            job['missing_count'] = missing_count
            job['source_rigid_ptrs'] = [(obj.name, obj.as_pointer()) for obj in bodies.values()]
            job['bone_snapshots'] = [
                (name, snapshot_rna(arm.data.bones[name].s1_bone_physics))
                for name in matched if name in arm.data.bones
            ]
            job['rows'] = {}
            job['body_index'] = 0

            if not bones:
                job['plans'] = _build_joint_plans(
                    context.evaluated_depsgraph_get(), arm, by_obj, joints, self.all_mmd_bodies, diagnostics,
                )
                job['stage'] = 'EXISTING_ONLY'
                encode_progress.update(90, iface_("PPF: 正在导入 MMD 物理 (4/4 更新已有代理关节...)"))
                return None

            job['stage'] = 'PLAN_BODIES'
            encode_progress.update(16, iface_("PPF: 正在导入 MMD 物理 (2/4 收集刚体与关节...)"))
            return None

        if stage == 'EXISTING_ONLY':
            arm = scene.objects[job['arm_name']]
            matched = job['matched']
            plans = job['plans']
            existing = job['existing_count']
            mode_targets = [arm.data.bones[name].s1_bone_physics for name in matched]
            if self.import_mode == 'MMD':
                com = bone_proxy._facade_communicator()
                com.assert_bone_body_switch_idle()
                if bone_proxy.stale_simulation_output(context):
                    raise ValueError('请先 Clear 已有模拟帧，再导入 MMD 关节')
                result = _apply(context, arm, [], {}, plans, mode_targets)
                if result['changed']:
                    from ..core.single_bake_restore import invalidate
                    invalidate(scene)
                    com.bone_physical_body_changed()
            else:
                result = {'cross': 0, 'skipped': 0}
            hidden_count = (
                _hide_mmd_source_objects(scene, _root(arm), hidden_out=job['hidden_mmd_objects'])
                if self.hide_mmd_sources else 0
            )
            overlap_exempt_enabled = False
            if self.exempt_initial_overlap and has_addon_data(scene):
                get_addon_data(scene).state.mmd_exempt_initial_overlap = True
                overlap_exempt_enabled = True
            extra_parts = []
            if result.get('clamped_springs'):
                extra_parts.append(f"{result['clamped_springs']} springs clamped")
            if hidden_count:
                extra_parts.append(f"{hidden_count} MMD sources hidden")
            if overlap_exempt_enabled:
                extra_parts.append("transfer-overlap-exempt ON")
            extra = ("; " + ", ".join(extra_parts)) if extra_parts else ""
            encode_progress.update(100, iface_("PPF: MMD 物理导入完成"))
            job['finished'] = True
            self._modal_job = None
            self._cleanup_modal_hooks(context)
            self.report({'INFO'}, f"{existing} existing bodies; {result['cross']} joints added, {result['skipped']} already present{extra}")
            return {'FINISHED'}

        if stage == 'PLAN_BODIES':
            import time as _time
            arm = scene.objects[job['arm_name']]
            deps = context.evaluated_depsgraph_get()
            bone_names = job['bone_names']
            total = len(bone_names)
            i = job['body_index']
            joints = [scene.objects[n] for n in job['joint_names'] if n in scene.objects]
            deadline = _time.perf_counter() + 0.04
            while i < total:
                bname = bone_names[i]
                bone = arm.data.bones[bname]
                obj = scene.objects[job['body_names'][bname]]
                job['rows'][bname] = _build_body_row(
                    deps, arm, bone, obj, self.all_mmd_bodies, joints, job['diagnostics'],
                )
                i += 1
                if i < total and _time.perf_counter() >= deadline:
                    break
            job['body_index'] = i
            pct = 16 + (22 * i) // max(1, total)
            encode_progress.update(
                pct,
                iface_("PPF: 正在导入 MMD 物理 (2/4 提取刚体几何 {done}/{total}...)").format(done=i, total=total),
            )
            if i >= total:
                job['stage'] = 'PLAN_JOINTS'
            return None

        if stage == 'PLAN_JOINTS':
            arm = scene.objects[job['arm_name']]
            deps = context.evaluated_depsgraph_get()
            by_obj = {scene.objects[obj_name]: bname for obj_name, bname in job['by_obj_names'].items()}
            joints = [scene.objects[n] for n in job['joint_names'] if n in scene.objects]
            job['plans'] = _build_joint_plans(deps, arm, by_obj, joints, self.all_mmd_bodies, job['diagnostics'])
            expected = getattr(self, '_mmd_selection_identity', None)
            if expected is not None and _selection_identity(context, arm, job['rows'], all_mmd_bodies=self.all_mmd_bodies) != expected:
                raise ValueError('确认期间骨架、选中骨骼或 MMD 刚体已变化；请重新导入')
            if float(scene.unit_settings.scale_length) != 1.:
                raise ValueError('骨骼质量使用 SI 单位；场景单位缩放必须为 1')
            job['mass_items'] = [
                (name, row) for name, row in job['rows'].items() if row['settings'].get('mass_mode') == 'MASS'
            ]
            job['mass_index'] = 0
            job['mass_lower'] = 0.
            job['mass_upper'] = float('inf')
            job['mass_details'] = []
            if job['mass_items']:
                mesh = bpy.data.meshes.new('PPF_MMD_mass_preflight')
                job['mass_mesh'] = mesh
                job['temp_meshes'].append(mesh)
            else:
                job['mass_mesh'] = None
            job['stage'] = 'MASS_ANALYSIS'
            encode_progress.update(41, iface_("PPF: 正在导入 MMD 物理 (3/4 质量体积分析与尺度换算...)"))
            return None

        if stage == 'MASS_ANALYSIS':
            import time as _time
            mass_items = job['mass_items']
            total = len(mass_items)
            if total:
                i = job['mass_index']
                mesh = job['mass_mesh']
                lower = job['mass_lower']
                upper = job['mass_upper']
                deadline = _time.perf_counter() + 0.04
                while i < total:
                    name, row = mass_items[i]
                    lower, upper, detail = _measure_mass_item(mesh, name, row, lower, upper)
                    job['mass_details'].append(detail)
                    i += 1
                    if i < total and _time.perf_counter() >= deadline:
                        break
                job['mass_lower'] = lower
                job['mass_upper'] = upper
                job['mass_index'] = i
                pct = 42 + (11 * i) // total
                encode_progress.update(
                    pct,
                    iface_("PPF: 正在导入 MMD 物理 (3/4 分析质量体积 {done}/{total}...)").format(done=i, total=total),
                )
                if i < total:
                    return None
                if mesh is not None:
                    job['temp_meshes'] = [m for m in job['temp_meshes'] if m != mesh]
                    try:
                        bpy.data.meshes.remove(mesh)
                    except ReferenceError:
                        pass
                    job['mass_mesh'] = None

            arm = scene.objects[job['arm_name']]
            lower, upper, details = job['mass_lower'], job['mass_upper'], job['mass_details']
            if not self.auto_clamp_mass and getattr(self, '_mmd_selection_identity', None) is None:
                if _mass_message(details, self.mass_multiplier):
                    if self._schedule_mass_dialog_from_modal(context, job, lower, upper, details):
                        return {'CANCELLED'}
            effective_multiplier, clamped_mass_count, ratio_info = _apply_mass_resolution(
                job['rows'], arm, details, lower, upper,
                auto_clamp_mass=self.auto_clamp_mass,
                mass_multiplier=self.mass_multiplier,
                preflight=getattr(self, '_mmd_selection_identity', None) is not None,
            )
            job['effective_multiplier'] = effective_multiplier
            job['clamped_mass_count'] = clamped_mass_count
            job['ratio_info'] = ratio_info
            job['stage'] = 'PROXY_PREPARE_BEGIN'
            encode_progress.update(54, iface_("PPF: 正在导入 MMD 物理 (4/4 准备创建 PPF 代理...)"))
            return None

        if stage == 'PROXY_PREPARE_BEGIN':
            arm = scene.objects[job['arm_name']]
            bones = [arm.data.bones[name] for name in job['bone_names']]
            dormant, old_targets, fresh_names = _capture_curve_boundary(context, bones)
            job['dormant'] = dormant
            job['old_targets'] = old_targets
            job['fresh_names'] = fresh_names
            authoring = {
                name: {'settings': row['settings'], 'geometry': row['geometry']}
                for name, row in job['rows'].items()
            }
            session = bone_proxy.SlicedProxySession()
            job['proxy_session'] = session
            with defer_overlay_updates(), suspend_depsgraph_uuid_sync():
                session.begin(
                    context,
                    all_bones=bool(job['helpers'] or self.all_mmd_bodies),
                    rebuild=True,
                    authoring_rows=authoring,
                )
            job['stage'] = 'PROXY_PREPARE_STEP'
            encode_progress.update(56, iface_("PPF: 正在导入 MMD 物理 (4/4 验证与构建代理网格...)"))
            return None

        if stage == 'PROXY_PREPARE_STEP':
            import time as _time
            session = job['proxy_session']
            deadline = _time.perf_counter() + 0.04
            more = True
            with defer_overlay_updates(), suspend_depsgraph_uuid_sync():
                while more:
                    more = session.step_prepare(context, chunk_size=16)
                    if not more or _time.perf_counter() >= deadline:
                        break
            total = max(1, len(session.bone_names))
            done = len(session.prepared)
            pct = 56 + (12 * done) // total
            encode_progress.update(
                pct,
                iface_("PPF: 正在导入 MMD 物理 (4/4 构建代理网格 {done}/{total}...)").format(done=done, total=total),
            )
            if not more:
                job['stage'] = 'PROXY_COMMIT_PREPARE'
            return None

        if stage == 'PROXY_COMMIT_PREPARE':
            session = job['proxy_session']
            try:
                with defer_overlay_updates(), suspend_depsgraph_uuid_sync():
                    session.prepare_commit(context)
            except DensityOutOfRange as err:
                if (not self.auto_clamp_mass
                        and getattr(self, '_mmd_selection_identity', None) is None
                        and err.armature_name == job['arm_name']
                        and err.bone_name in job['rows']):
                    if self._schedule_mass_dialog_from_modal(
                        context, job, job['mass_lower'], job['mass_upper'], job['mass_details'],
                    ):
                        return {'CANCELLED'}
                raise
            arm = scene.objects[job['arm_name']]
            job['expected_arm_uuid'] = arm.s1_armature_uuid
            job['expected_scene_obj_ptrs'].update(session.created_object_pointers())
            job['stage'] = 'PROXY_CREATE_STEP'
            encode_progress.update(71, iface_("PPF: 正在导入 MMD 物理 (4/4 创建 PPF 代理对象...)"))
            return None

        if stage == 'PROXY_CREATE_STEP':
            import time as _time
            from ..ui.dynamics import overlay as _dyn_overlay
            session = job['proxy_session']
            arm = scene.objects[job['arm_name']]
            deadline = _time.perf_counter() + 0.04
            more = True
            with defer_overlay_updates(), suspend_depsgraph_uuid_sync():
                while more:
                    more = session.step_create(context, chunk_size=16)
                    if not more or _time.perf_counter() >= deadline:
                        break
                # Avoid running an O(N) apply_object_overlays() pass on every
                # intermediate modal chunk; FINALIZE flushes overlays once.
                _dyn_overlay._overlay_defer_dirty = False
            job['expected_scene_obj_ptrs'].update(session.created_object_pointers())
            job['expected_arm_uuid'] = arm.s1_armature_uuid
            total = max(1, len(session.prepared))
            done = session._create_index
            pct = 72 + (18 * done) // total
            encode_progress.update(
                pct,
                iface_("PPF: 正在导入 MMD 物理 (4/4 创建 PPF 代理 {done}/{total}...)").format(done=done, total=total),
            )
            if not more:
                job['stage'] = 'FINALIZE'
            return None

        if stage == 'FINALIZE':
            from ..models.bone_collision import collision_edit_batch
            session = job['proxy_session']
            arm = scene.objects[job['arm_name']]
            bones = [arm.data.bones[name] for name in job['bone_names']]
            mode_targets = [arm.data.bones[name].s1_bone_physics for name in job['matched']]
            result = {}
            after_apply = _make_after_apply(
                context, self.import_mode, job['rows'], job['plans'], mode_targets,
                job['effective_multiplier'], job['dormant'], job['old_targets'], job['fresh_names'], result,
            )
            with defer_overlay_updates(), suspend_depsgraph_uuid_sync(), collision_edit_batch():
                session.finish(context, after_apply=after_apply)
                session.cleanup_backups()
            _finalize_import_report(
                self, context, job['arm_name'], arm, bones, job['rows'], result,
                job['existing_count'], job['missing_count'], job['diagnostics'],
                job['effective_multiplier'], job['clamped_mass_count'],
                hidden_out=job['hidden_mmd_objects'],
                ratio_info=job.get('ratio_info'),
            )
            encode_progress.update(100, iface_("PPF: MMD 物理导入完成"))
            job['finished'] = True
            self._modal_job = None
            self._cleanup_modal_hooks(context)
            return {'FINISHED'}

        raise RuntimeError(f'Unknown MMD import modal stage: {stage}')

    def modal(self, context, event):
        from ..core.utils import redraw_all_areas

        job = self._modal_job
        if job is None or job.get('finished'):
            self._cleanup_modal_hooks(context)
            return {'CANCELLED'}

        intercepted = _intercept_modal_event(job, context, event)
        if intercepted is not None:
            kind, reason = intercepted
            self._rollback_all(context, reason=reason, is_cancel=(kind == 'CANCEL'), skip_scene_mutations=False)
            return {'CANCELLED'}

        if event.type != 'TIMER':
            if event.type != 'MOUSEMOVE':
                violation = _detect_job_violation(job, context)
                if violation is not None:
                    kind, reason = violation
                    origin_scene = _find_origin_scene(job) if kind == 'SCENE_SWITCH' else None
                    skip_mut = (kind == 'FILE_LOAD') or (kind == 'SCENE_SWITCH' and origin_scene is None)
                    self._rollback_all(
                        context,
                        reason=reason,
                        is_cancel=(kind == 'CANCEL'),
                        skip_scene_mutations=skip_mut,
                        target_scene=origin_scene,
                    )
                    return {'CANCELLED'}
            return {'PASS_THROUGH'}

        violation = _detect_job_violation(job, context)
        if violation is not None:
            kind, reason = violation
            origin_scene = _find_origin_scene(job) if kind == 'SCENE_SWITCH' else None
            skip_mut = (kind == 'FILE_LOAD') or (kind == 'SCENE_SWITCH' and origin_scene is None)
            self._rollback_all(
                context,
                reason=reason,
                is_cancel=(kind == 'CANCEL'),
                skip_scene_mutations=skip_mut,
                target_scene=origin_scene,
            )
            return {'CANCELLED'}

        try:
            outcome = self._step_modal(context, job)
        except Exception as exc:
            self._rollback_all(context, reason=str(exc), is_error=True, skip_scene_mutations=False)
            return {'CANCELLED'}

        try:
            screen = getattr(context, 'screen', None)
            if screen is not None:
                if outcome is not None:
                    redraw_all_areas(context)
                else:
                    # Only refresh sidebar UI panels for progress bar updates;
                    # skip full 3D viewport redraws during intermediate chunks.
                    for area in screen.areas:
                        if area.type == 'VIEW_3D':
                            for region in area.regions:
                                if region.type == 'UI':
                                    region.tag_redraw()
        except Exception:
            pass
        if outcome is not None:
            return outcome
        return {'PASS_THROUGH'}

    def cancel(self, context):
        job = getattr(self, '_modal_job', None)
        if job is not None and not job.get('finished'):
            self._rollback_all(context, reason='操作被外部中断', is_cancel=True, skip_scene_mutations=False)
        else:
            self._cleanup_modal_hooks(context)

    def execute(self, context):
        from ..core import encode_progress
        from ..core.bone_mass_math import DensityOutOfRange

        if (getattr(self, '_mmd_selection_identity', None) is not None
                and not bpy.app.background
                and getattr(context, 'window', None) is not None):
            if encode_progress.is_active():
                self.report({'ERROR'}, iface_("已有计算任务正在运行，请等待完成或先取消"))
                return {'CANCELLED'}
            return self._start_modal(context)

        try:
            return self._run_sync(context, preflight=getattr(self, '_mmd_selection_identity', None) is not None)
        except DensityOutOfRange as exc:
            try:
                with _helper_scope(context, all_mmd_bodies=self.all_mmd_bodies, auto_clean_built=False) as helpers:
                    arm, _bones, rows, _plans, _existing, _missing = _plan(context, helpers, include_joints=self.import_mode == 'MMD', all_mmd_bodies=self.all_mmd_bodies)
                    if exc.armature_name != arm.name or exc.bone_name not in rows:
                        raise ValueError(str(exc))
                    lower, upper, details = _mass_analysis(context, rows)
                    invalid = _mass_message(details, self.mass_multiplier)
                    if lower > upper:
                        raise ValueError('选中刚体不存在合规的统一质量倍率；请分别调整质量或体积。\n' + invalid)
                    raise ValueError('密度超出 0.01–10000 kg/m³：\n' + invalid + f'\n合规统一质量倍率：{lower:.8g}–{upper:.8g}')
            except (ValueError, RuntimeError, TypeError) as diagnostic:
                self.report({'ERROR'}, str(diagnostic))
                return {'CANCELLED'}
        except (ValueError, RuntimeError, TypeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


def register():
    _i18n.register_class(PPF_OT_ImportMMDPhysics)


def unregister():
    global _active_modal_job, _pending_mass_dialog
    _unregister_modal_handlers()
    if _active_modal_job is not None:
        from ..core import encode_progress
        encode_progress.end()
        _active_modal_job = None
    _pending_mass_dialog = None
    if bpy.app.timers.is_registered(_open_pending_mass_dialog):
        bpy.app.timers.unregister(_open_pending_mass_dialog)
    try:
        bpy.utils.unregister_class(PPF_OT_ImportMMDPhysics)
    except RuntimeError:
        pass

