"""Author-volume mass refresh and transactional producer/material gates.

Handlers only mark plain identifiers. Timer resolves live RNA anew, measures
base geometry (Edit BMesh copy included), then writes only uniquely owned groups.
"""
import math
import struct
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
import bpy
from bpy.app.handlers import persistent
from .bone_mass_cache import DirtyMassCache
from .bone_mass_math import DensityOutOfRange, resolve_mass, valid_density, valid_authored_density
from .bone_proxy_volume import measure_volume, matrix_determinant, author_geometry_bytes

CACHE = DirtyMassCache()
_indexes = {}
_snapshots = {}
_writing = 0
_inventory_dirty = True
_last_inventory_check = 0.0
_producer_depth = 0
_identity_rebuilding = False
_modes = None
_settle_until = 0.
_inventory_shape = None
_identity_names = {}
_scene_signatures = {}
_armature_recheck_names = set()
_timer_inventory = None
_timer_inventory_shape = None
DIAGNOSTIC_FIELDS = {'mass_volume_m3', 'mass_measured_kg', 'mass_valid', 'mass_status'}
TIMER_KEY = '_s1_bone_mass_timer'


def _any_window_playing():
    screen = getattr(bpy.context, 'screen', None)
    if screen is not None and getattr(screen, 'is_animation_playing', False):
        return True
    wm = getattr(bpy.context, 'window_manager', None)
    if wm is not None:
        for win in getattr(wm, 'windows', ()):
            if getattr(getattr(win, 'screen', None), 'is_animation_playing', False):
                return True
    return False


def _any_transform_active():
    wm = getattr(bpy.context, 'window_manager', None)
    if wm is None:
        return False
    for win in getattr(wm, 'windows', ()):
        for op in getattr(win, 'modal_operators', ()):
            idn = getattr(op, 'bl_idname', '') or ''
            rna_id = getattr(getattr(op, 'bl_rna', None), 'identifier', '') or ''
            if idn.startswith('TRANSFORM_OT_') or rna_id.startswith('TRANSFORM_OT_'):
                return True
    return False


def _pose_mode_active():
    """True while an armature is in Pose Mode: pose edits never change proxy
    base geometry, density or mass, so their depsgraph updates must not dirty
    the whole mass cache."""
    try:
        if bpy.context.mode == 'POSE':
            return True
    except Exception:
        pass
    scene = getattr(bpy.context, 'scene', None)
    if scene is not None:
        for obj in scene.objects:
            if obj.type == 'ARMATURE' and obj.mode == 'POSE':
                return True
    return False


@contextmanager
def material_write_guard():
    global _writing
    _writing += 1
    try: yield
    finally: _writing -= 1


def writing_material(): return bool(_writing)


def cached_status(scene, arm, bone):
    """Scalar cache-only panel query; no evaluation, geometry scan or writes."""
    if arm is None or bone is None: return False, '请先选择骨骼'
    if _identity_rebuilding or arm.mode == 'EDIT' or time.monotonic() < _settle_until:
        return False, '等待骨架编辑完成后刷新质量'
    s = bone.s1_bone_physics
    if not CACHE.clean(_key(scene, arm, bone)): return False, '等待作者体积刷新'
    return bool(s.mass_valid), s.mass_status


def cached_rest_mass(scene, arm, bone):
    """Read the validated mass and rest moments without evaluating geometry."""
    if not cached_status(scene, arm, bone)[0]:
        return None
    settings = bone.s1_bone_physics
    key = _key(scene, arm, bone)
    if _metadata_snapshot(settings) != _snapshots.get(key):
        return None
    return CACHE.entries[key]['value']


def _key(scene, arm, bone):
    if _identity_rebuilding or arm.mode == 'EDIT':
        raise RuntimeError('质量读取等待骨架数据重建完成')
    s = bone.s1_bone_physics; p = s.proxy
    def token(block): return int(block.as_pointer()) if block is not None else 0
    return (scene.name, arm.name, arm.data.name, bone.name, s.bone_uuid,
            s.body_uuid, s.group_uuid, p.name if p else '', p.data.name if p else '',
            token(scene), token(arm), token(arm.data), token(p), token(p.data if p else None))


def _metadata_snapshot(settings):
    p = settings.proxy
    return (settings.enabled, settings.mass_mode, float(settings.target_mass_kg),
            float(settings.density), settings.physical_model,
            tuple(float(v) for row in p.matrix_world for v in row))


def _resolve(key):
    scene = bpy.data.scenes.get(key[0]); arm = bpy.data.objects.get(key[1])
    if scene is None or arm is None or arm.type != 'ARMATURE' or arm.mode == 'EDIT' or scene.objects.get(arm.name) != arm: return None
    bone = arm.data.bones.get(key[3])
    return bone if bone is not None and _key(scene, arm, bone) == key else None


def _live():
    rows = {}
    for scene in bpy.data.scenes:
        for arm in scene.objects:
            if arm.type != 'ARMATURE' or arm.mode == 'EDIT': continue
            for bone in arm.data.bones:
                s = bone.s1_bone_physics
                if s.proxy is not None: rows[_key(scene, arm, bone)] = (scene, arm, bone)
    return rows


def invalidate_all():
    global _inventory_dirty
    _inventory_dirty = True
    now = time.monotonic()
    for key in CACHE.entries: CACHE.dirty(key, now)
    ensure_active_mass()


def mark_settings(settings, _context=None):
    global _inventory_dirty
    if _writing: return
    _inventory_dirty = True
    now = time.monotonic()
    arm_data = settings.id_data
    name = arm_data.name if arm_data is not None else ''
    keys = _indexes.get(('ARMATURE', name), ())
    bone_uuid = getattr(settings, 'bone_uuid', '')
    if bone_uuid:
        matched = tuple(k for k in keys if k[2] == name and k[4] == bone_uuid)
        if matched:
            keys = matched
    for key in keys: CACHE.dirty(key, now, geometry=False)
    ensure_active_mass()


def wake_mass_timer(delay=0.0):
    """Arm the one-shot mass timer; no timer exists while nothing is dirty."""
    from . import on_demand
    on_demand.arm(mass_timer, delay)


def mass_timer():
    """One-shot wrapper: timer callbacks lack window/object context."""
    from . import on_demand
    with on_demand.ui_context():
        return _mass_timer_body()


def ensure_active_mass(context=None):
    """Arm measurement only when the active bone has pending mass work."""
    if _identity_rebuilding:
        return False
    from . import on_demand
    if context is None:
        context = bpy.context
    try:
        if (getattr(context, 'window', None) is None
                or getattr(context, 'object', None) is None):
            with on_demand.ui_context() as resolved:
                return ensure_active_mass(resolved)
        keys, _arm, _bone = _active_mass_keys(context)
    except (ValueError, RuntimeError, AttributeError, ReferenceError):
        return False
    if not keys:
        return False
    pending = _inventory_dirty or bool(_armature_recheck_names)
    if not pending:
        for key in keys:
            entry = CACHE.entries.get(key)
            if entry is None or entry['generation'] != entry['handled']:
                pending = True
                break
    if pending:
        wake_mass_timer(0.0)
        return True
    return False


def _scene_mass_signature(scene):
    anim = getattr(scene, 'animation_data', None)
    action = getattr(anim, 'action', None) if anim is not None else None
    return (
        float(scene.unit_settings.scale_length),
        len(anim.drivers) if anim is not None else 0,
        action.as_pointer() if action is not None else 0,
    )


@persistent
def mass_depsgraph_updated(_scene, depsgraph):
    global _inventory_dirty
    from .capture_origin import is_timeline_batch_active
    if is_timeline_batch_active(): return
    if _writing or _any_window_playing() or _pose_mode_active() or not _stable_mass_context(): return
    if not depsgraph.updates: return
    now = time.monotonic()
    for update in depsgraph.updates:
        raw = update.id
        # Cheap pre-filter before touching the evaluated copy / original ID:
        # an untracked Mesh update cannot affect any cached bone mass row.
        if isinstance(raw, bpy.types.Mesh):
            if (not _indexes.get(('MESH', raw.name))
                    and ('MESH', raw.as_pointer()) not in _identity_names):
                continue
        item = raw.original
        kind = 'OBJECT' if isinstance(item, bpy.types.Object) else 'MESH' if isinstance(item, bpy.types.Mesh) else 'ARMATURE' if isinstance(item, bpy.types.Armature) else 'SCENE' if isinstance(item, bpy.types.Scene) else None
        if kind is None: continue
        old_name = _identity_names.get((kind, item.as_pointer()))
        if old_name is not None and old_name != item.name:
            _inventory_dirty = True
        keys = _indexes.get((kind, item.name), ())
        if kind == 'SCENE':
            if not keys and not _inventory_dirty:
                continue
            sp = item.as_pointer()
            sig = _scene_mass_signature(item)
            if _scene_signatures.get(sp) == sig:
                continue
            _scene_signatures[sp] = sig
        elif not keys and kind == 'MESH':
            # Meshes not participating in any cached bone row cannot affect mass.
            continue
        for key in keys:
            if kind == 'MESH':
                CACHE.dirty(key, now, geometry=True)
            elif kind == 'OBJECT' and item.type == 'MESH':
                if (item.data.name != key[8] or item.data.as_pointer() != key[13]):
                    _inventory_dirty = True
                if update.is_updated_geometry or update.is_updated_transform:
                    CACHE.dirty(key, now, geometry=bool(update.is_updated_geometry))
            elif kind == 'SCENE':
                CACHE.dirty(key, now, geometry=False)
            elif kind == 'OBJECT' and item.type == 'ARMATURE':
                # Pose-bone rotation/grab tags the Armature Object on every mouse
                # pixel without changing mass_mode/density/target_mass_kg or any
                # proxy's transform (proxies emit their own MESH Object updates,
                # and RNA edits fire mark_settings()).
                break
            elif kind == 'ARMATURE':
                if update.is_updated_geometry:
                    _armature_recheck_names.add(('ARMATURE', item.name))
                break
            else:
                bone = _resolve(key)
                if bone is None:
                    _inventory_dirty = True
                elif _metadata_snapshot(bone.s1_bone_physics) != _snapshots.get(key):
                    CACHE.dirty(key, now, geometry=False)
        if kind == 'OBJECT' and item.type == 'ARMATURE' and not keys:
            _inventory_dirty = True
    if _inventory_dirty or _armature_recheck_names or _indexes:
        try:
            ensure_active_mass(bpy.context)
        except (ValueError, RuntimeError, ReferenceError, AttributeError):
            pass


@persistent
def mass_context_reset(*_args):
    global _inventory_dirty, _identity_rebuilding, _modes, _settle_until, _inventory_shape, _identity_names
    global _timer_inventory, _timer_inventory_shape
    CACHE.entries.clear(); _indexes.clear(); _snapshots.clear(); _inventory_dirty = True
    _timer_inventory = None; _timer_inventory_shape = None
    _armature_recheck_names.clear()
    _identity_rebuilding = False
    _modes = None
    _inventory_shape = None
    _identity_names = {}
    _scene_signatures.clear()
    _settle_until = time.monotonic() + .2


@persistent
def mass_before_identity_rebuild(*_args):
    """Do not dereference Bone property pointers while Undo/load replaces RNA."""
    global _identity_rebuilding, _timer_inventory, _timer_inventory_shape
    _identity_rebuilding = True
    _timer_inventory = None; _timer_inventory_shape = None
    CACHE.entries.clear(); _indexes.clear(); _snapshots.clear()


def _mass_mode_key(arm):
    """Object<->Pose keeps the same bone RNA; only Edit mode rebuilds it."""
    return (arm.as_pointer(), arm.data.as_pointer(), 'EDIT' if arm.mode == 'EDIT' else 'OBJECT')


def _stable_mass_context():
    global _modes, _settle_until, _inventory_dirty
    if _identity_rebuilding: return False
    # Object/Pose modes share the same armature data and Bone RNA; only Edit
    # mode invalidates the cache. Normalizing Pose to Object prevents entering
    # Pose Mode from clearing and re-measuring every proxy's mass.
    modes = tuple(_mass_mode_key(arm) for arm in bpy.data.objects if arm.type == 'ARMATURE')
    now = time.monotonic()
    if modes != _modes:
        _modes = modes
        _settle_until = now + .2
        CACHE.entries.clear(); _indexes.clear(); _snapshots.clear()
        _inventory_dirty = True
        return False
    return now >= _settle_until and not any(row[2] == 'EDIT' for row in modes)


def build_mass_inventory(scene=None):
    """Build a one-shot read-only ownership, group and animation cache index."""
    from ..models.bone_bindings import armature_data_owner_counts
    from ..models.groups import has_addon_data, iterate_active_object_groups, iterate_object_groups

    data_owner_counts = armature_data_owner_counts()
    scene_user_counts = Counter()
    body_counts = {}
    all_scenes = tuple(bpy.data.scenes)
    for sc in all_scenes:
        sc_bodies = Counter()
        for obj in sc.objects:
            scene_user_counts[obj.as_pointer()] += 1
            uid = obj.get('_s1_solver_uuid')
            if uid is not None:
                sc_bodies[uid] += 1
        body_counts[sc.as_pointer()] = sc_bodies

    arms_by_uuid = defaultdict(list)
    arms_by_data = defaultdict(list)
    proxy_counts = {}
    for obj in bpy.data.objects:
        if obj.type == 'ARMATURE':
            arms_by_uuid[obj.s1_armature_uuid].append(obj)
            data_ptr = obj.data.as_pointer()
            arms_by_data[data_ptr].append(obj)
            if data_ptr not in proxy_counts:
                proxy_counts[data_ptr] = Counter(
                    proxy.as_pointer()
                    for b in obj.data.bones
                    if (proxy := b.s1_bone_physics.proxy) is not None
                )

    active_group_uuid_counts = {}
    groups_by_uuid = {}
    target_scenes = (scene,) if scene is not None else all_scenes
    for sc in target_scenes:
        sp = sc.as_pointer()
        if not has_addon_data(sc):
            active_group_uuid_counts[sp] = Counter()
            groups_by_uuid[sp] = {}
            continue
        g_map = {}
        for g in iterate_object_groups(sc):
            g_map.setdefault(g.uuid, g)
        groups_by_uuid[sp] = g_map
        active_group_uuid_counts[sp] = Counter(
            g.uuid for g in iterate_active_object_groups(sc)
        )

    return {
        'data_owner_counts': data_owner_counts,
        'scene_user_counts': scene_user_counts,
        'arms_by_uuid': arms_by_uuid,
        'arms_by_data': arms_by_data,
        'body_counts': body_counts,
        'proxy_counts': proxy_counts,
        'active_group_uuid_counts': active_group_uuid_counts,
        'groups_by_uuid': groups_by_uuid,
        'anim_paths': {},
        'anim_path_prefixes': {},
    }


def _owned(scene, arm, bone, *, _inventory=None):
    from ..models.bone_bindings import _owned_group, proxy_parent_armature, validate_proxy_owner
    from ..models.groups import has_addon_data, iterate_active_object_groups, iterate_object_groups
    from ..ops.bone_proxy import _owner_animation_paths
    s = bone.s1_bone_physics
    if _inventory is None:
        validate_proxy_owner(arm, bone)
        if s.proxy is None or scene.objects.get(s.proxy.name) != s.proxy:
            raise ValueError(f'{bone.name}：请先创建本场景的物理代理')
        kind = 'SOLID' if s.physical_model == 'SOFT' else 'PDRD'
        group = _owned_group(s, kind)
        if group is None or sum(g.uuid == s.group_uuid for g in iterate_active_object_groups(scene)) != 1:
            raise ValueError(f'{bone.name}：代理或材质被共享、失配；请使用独立副本')
        prefix = group.path_from_id()+'.'
        paths = [path for block, label in ((scene, '场景'), (arm.data, '骨架数据'), (arm, '骨架对象'))
                 for path in _owner_animation_paths(block, label)]
        bone_prefix = bone.path_from_id()+'.s1_bone_physics.'
        if any(path.startswith(prefix) or path.startswith(bone_prefix) for path in paths):
            raise ValueError(f'{bone.name}：带动画或驱动的材质不能自动同步质量')
        return group

    inv = _inventory
    arm_data_ptr = arm.data.as_pointer()
    arm_proxy_counts = inv['proxy_counts'].get(arm_data_ptr)
    if arm_proxy_counts is None:
        arm_proxy_counts = Counter(
            proxy.as_pointer()
            for b in arm.data.bones
            if (proxy := b.s1_bone_physics.proxy) is not None
        )
        inv['proxy_counts'][arm_data_ptr] = arm_proxy_counts
    validate_proxy_owner(
        arm, bone,
        data_owner_counts=inv['data_owner_counts'],
        scene_user_counts=inv['scene_user_counts'],
        proxy_counts=arm_proxy_counts,
        arms_by_uuid=inv['arms_by_uuid'],
    )
    proxy = s.proxy
    if proxy is None or scene.objects.get(proxy.name) != proxy:
        raise ValueError(f'{bone.name}：请先创建本场景的物理代理')
    kind = 'SOLID' if s.physical_model == 'SOFT' else 'PDRD'
    sp = scene.as_pointer()
    if sp not in inv['groups_by_uuid']:
        if has_addon_data(scene):
            g_map = {}
            for g in iterate_object_groups(scene):
                g_map.setdefault(g.uuid, g)
            inv['groups_by_uuid'][sp] = g_map
            inv['active_group_uuid_counts'][sp] = Counter(
                g.uuid for g in iterate_active_object_groups(scene)
            )
        else:
            inv['groups_by_uuid'][sp] = {}
            inv['active_group_uuid_counts'][sp] = Counter()

    group = None
    if s.body_uuid and s.group_uuid:
        owner = proxy_parent_armature(proxy)
        arms = inv['arms_by_data'].get(arm_data_ptr, ())
        if (proxy.get('s1_bone_proxy_owned')
                and inv['scene_user_counts'].get(proxy.as_pointer(), 0) == 1
                and not (owner is not None and owner.type == 'ARMATURE' and owner.data != arm.data)
                and proxy.get('s1_bone_uuid') == s.bone_uuid
                and proxy.get('_s1_solver_uuid') == s.body_uuid
                and arm_proxy_counts.get(proxy.as_pointer(), 0) == 1
                and len(arms) == 1
                and inv['scene_user_counts'].get(arms[0].as_pointer(), 0) == 1
                and scene.objects.get(arms[0].name) == arms[0]
                and proxy.get('s1_armature_uuid') == arms[0].s1_armature_uuid
                and inv['body_counts'].get(sp, {}).get(s.body_uuid, 0) == 1):
            if not ((owner is None or owner.type != 'ARMATURE') and any(
                o.type == 'ARMATURE' and o.data != arm.data
                and o.s1_armature_uuid == proxy.get('s1_armature_uuid')
                for o in inv['arms_by_uuid'].get(proxy.get('s1_armature_uuid'), ())
            )):
                candidate = inv['groups_by_uuid'][sp].get(s.group_uuid)
                if (candidate is not None and candidate.active
                        and candidate.object_type == kind
                        and len(candidate.assigned_objects) == 1
                        and candidate.assigned_objects[0].uuid == s.body_uuid):
                    group = candidate
    if group is None or inv['active_group_uuid_counts'][sp].get(s.group_uuid, 0) != 1:
        raise ValueError(f'{bone.name}：代理或材质被共享、失配；请使用独立副本')

    prefix = group.path_from_id() + '.'
    bone_prefix = bone.path_from_id() + '.s1_bone_physics.'
    anim_paths = inv['anim_paths']
    anim_prefixes = inv['anim_path_prefixes']
    for block, label in ((scene, '场景'), (arm.data, '骨架数据'), (arm, '骨架对象')):
        cache_key = (block.as_pointer(), label)
        prefixes = anim_prefixes.get(cache_key)
        if prefixes is None:
            paths = tuple(_owner_animation_paths(block, label))
            anim_paths[cache_key] = paths
            prefixes = set()
            for path in paths:
                idx = path.find('.')
                while idx != -1:
                    prefixes.add(path[:idx + 1])
                    idx = path.find('.', idx + 1)
            anim_prefixes[cache_key] = prefixes
        if prefix in prefixes or bone_prefix in prefixes:
            raise ValueError(f'{bone.name}：带动画或驱动的材质不能自动同步质量')
    return group


def _measure(scene, settings, mesh=None, matrix=None, *, moments=False):
    if float(scene.unit_settings.scale_length) != 1.:
        raise ValueError('骨骼质量使用 SI 单位；场景单位缩放必须为 1')
    proxy = settings.proxy
    if mesh is None and proxy is None: raise ValueError('请先创建物理代理，再计算质量')
    if mesh is not None: return measure_volume(mesh, matrix, edit_mesh=False, moments=moments)
    return measure_volume(proxy.data, proxy.matrix_world, edit_mesh=proxy.mode == 'EDIT', moments=moments)


def _reuse_geometry(scene, settings, geometry):
    """Positive affine transforms preserve shell intersections and orientation.

    Only a clean geometry generation can use this proof. Matrix validity is
    checked anew; zero/reflected/nonfinite transforms still refuse immediately.
    """
    from .bone_mass_math import positive_finite
    started = time.perf_counter()
    if float(scene.unit_settings.scale_length) != 1.:
        raise ValueError('骨骼质量使用 SI 单位；场景单位缩放必须为 1')
    determinant = matrix_determinant(settings.proxy.matrix_world)
    result = dict(geometry)
    result.update(volume_m3=positive_finite(geometry['local_volume_m3']*determinant, '缩放后体积（m³）'),
                  world_determinant=determinant, reused_validated_local_geometry=True,
                  elapsed_seconds=time.perf_counter()-started)
    return result


def _diagnostics(settings, result=None, error=None):
    with material_write_guard():
        if settings.mass_valid != (error is None): settings.mass_valid = error is None
        if error is None:
            for key, value in (('mass_volume_m3', result['volume_m3']), ('mass_measured_kg', result['mass_kg'])):
                if not math.isclose(float(getattr(settings, key)), value, rel_tol=2e-7, abs_tol=1e-30): setattr(settings, key, value)
            status = '质量已更新；作者基础网格体积，含对象缩放'
            if settings.mass_status != status: settings.mass_status = status
        else:
            # Last valid numbers are retained for diagnostics, but the panel
            # hides them whenever mass_valid is false. No invented mass.
            if settings.mass_status != str(error): settings.mass_status = str(error)


def _density_plan(settings, group, density, *, authored=False):
    """Preserve true E and the stored convention; never resolve stale authors."""
    from .bone_preset_apply import _validate_rna
    from ..models.bone_bindings import effective_solid_material
    density = valid_authored_density(density) if authored else valid_density(density)
    _validate_rna(settings, 'density', density)
    key = 'solid_density' if group.object_type == 'SOLID' else 'pdrd_density'
    _validate_rna(group, key, density)
    # Compute the stored E/rho from the density RNA will actually retain.
    density = struct.unpack('<f', struct.pack('<f', density))[0]
    writes = {key: density}; author = {}
    if group.object_type == 'SOLID':
        effective = effective_solid_material(settings, group)
        for field, actual in effective.items():
            if settings.is_property_set(field):
                value = getattr(settings, field)
                equal = math.isclose(value, actual, rel_tol=2e-6, abs_tol=1e-9) if isinstance(actual, float) else value == actual
                if not equal: raise ValueError('旧作者值与真实材质不一致；请明确处理后重试')
        young = effective['solid_young_modulus']
        _validate_rna(settings, 'solid_young_modulus', young)
        stored = young / density if group.young_mod_density_normalized else young
        _validate_rna(group, 'solid_young_modulus', stored)
        writes['solid_young_modulus'] = stored
        author = effective
    return writes, author


def _apply_density(settings, group, density, *, authored=False):
    writes, author = _density_plan(settings, group, density, authored=authored)
    settings_values = {'density': next(iter(writes.values())), **author}
    # A refresh can produce the same material. Assigning equal RNA values
    # still tags the scene and wakes every viewport and author observer.
    def matches(owner, values):
        for key, value in values.items():
            stored = struct.unpack('<f', struct.pack('<f', value))[0] if isinstance(value, float) else value
            if not owner.is_property_set(key) or getattr(owner, key) != stored:
                return False
        return True
    if matches(settings, settings_values) and matches(group, writes):
        return
    old_s = _property_snapshot(settings, settings_values)
    old_g = _property_snapshot(group, writes)
    with material_write_guard():
        try:
            settings.density = settings_values['density']
            for key, value in writes.items(): setattr(group, key, value)
            # RNA stores binary32. Synchronize authors from the committed values.
            from ..models.bone_bindings import effective_solid_material
            if author:
                for key, value in effective_solid_material(settings, group).items(): setattr(settings, key, value)
        except BaseException:
            _restore_properties(settings, old_s); _restore_properties(group, old_g)
            raise


_MASS_TIMER_BUDGET_S = 0.008


def _scene_inventory_shape():
    scene_shapes = tuple((scene.as_pointer(), scene.name, len(scene.objects),
                          float(scene.unit_settings.scale_length)) for scene in bpy.data.scenes)
    shape = (len(bpy.data.objects), len(bpy.data.armatures), len(bpy.data.meshes),
             scene_shapes,
             tuple((arm.as_pointer(), arm.name, arm.data.name, len(arm.data.bones))
                   for arm in bpy.data.objects if arm.type == 'ARMATURE'))
    return scene_shapes, shape


def _refresh_inventory(now, *, force=False):
    global _indexes, _inventory_dirty, _inventory_shape, _identity_names
    scene_shapes, shape = _scene_inventory_shape()
    if shape != _inventory_shape:
        _inventory_dirty = True
    if not (_inventory_dirty or force):
        return
    prior_units = {row[0]: row[3] for row in _inventory_shape[3]} if _inventory_shape else {}
    changed_units = {name for uid, name, _count, units in scene_shapes
                     if prior_units.get(uid, units) != units}
    rows = _live(); CACHE.retain(rows)
    for key in set(_snapshots)-set(rows): del _snapshots[key]
    indexes = {}
    names = {}
    for key, (scene, arm, bone) in rows.items():
        s = bone.s1_bone_physics; proxy = s.proxy
        for ident in (('SCENE', scene.name), ('OBJECT', arm.name), ('OBJECT', proxy.name), ('MESH', proxy.data.name), ('ARMATURE', arm.data.name)):
            indexes.setdefault(ident, set()).add(key)
        for kind, block in (('SCENE', scene), ('OBJECT', arm), ('OBJECT', proxy),
                            ('MESH', proxy.data), ('ARMATURE', arm.data)):
            names[(kind, block.as_pointer())] = block.name
        if key not in CACHE.entries: CACHE.dirty(key, now)
        elif scene.name in changed_units: CACHE.dirty(key, now, geometry=False)
    for sc in bpy.data.scenes:
        _scene_signatures[sc.as_pointer()] = _scene_mass_signature(sc)
    _indexes = indexes; _identity_names = names; _inventory_shape = shape; _inventory_dirty = False


def seed_mass_cache(scene, prepared, *, invalidate_others=False):
    """Seed CACHE and _snapshots from a just-applied batch so mass_timer avoids rescanning."""
    global _inventory_dirty, _modes, _settle_until
    if _identity_rebuilding or scene is None:
        return 0
    now = time.monotonic()
    modes = tuple(_mass_mode_key(arm)
                  for arm in bpy.data.objects if arm.type == 'ARMATURE')
    if any(row[2] == 'EDIT' for row in modes):
        return 0
    _modes = modes
    _settle_until = 0.0
    seeded = set()
    for arm, bone, _group, _rho, result in prepared:
        if arm is None or bone is None or arm.mode == 'EDIT':
            continue
        s = bone.s1_bone_physics
        proxy = s.proxy
        if proxy is None or scene.objects.get(proxy.name) != proxy:
            continue
        key = _key(scene, arm, bone)
        signature = author_geometry_bytes(proxy.data, edit_mesh=proxy.mode == 'EDIT')
        measured_geometry = dict(result)
        if key not in CACHE.entries:
            CACHE.dirty(key, now)
        CACHE.store(key, dict(result), geometry=measured_geometry, geometry_signature=signature)
        _snapshots[key] = _metadata_snapshot(s)
        seeded.add(key)
    if invalidate_others:
        for key in tuple(CACHE.entries):
            if key not in seeded:
                CACHE.dirty(key, now)
    scenes = getattr(bpy.data, 'scenes', ())
    if any(sc == scene for sc in scenes):
        _refresh_inventory(now, force=True)
    else:
        _inventory_dirty = True
    return len(seeded)


def _active_mass_keys(context):
    from ..models.bone_bindings import active_armature, active_bone
    arm = active_armature(context)
    bone = active_bone(context) if arm is not None else None
    if arm is None or bone is None:
        return None, arm, bone
    scene = context.scene
    try:
        keys = set()
        proxy = bone.s1_bone_physics.proxy
        if proxy is not None and scene.objects.get(proxy.name) == proxy:
            keys.add(_key(scene, arm, bone))
        parent = next((p for p in bone.parent_recursive
                       if p.s1_bone_physics.enabled and p.s1_bone_physics.proxy is not None), None)
        if parent is not None:
            parent_proxy = parent.s1_bone_physics.proxy
            if scene.objects.get(parent_proxy.name) == parent_proxy:
                keys.add(_key(scene, arm, parent))
    except (RuntimeError, ValueError, AttributeError, ReferenceError):
        return None, arm, bone
    if not keys:
        return None, arm, bone
    return keys, arm, bone


def _mass_timer_body():
    global _inventory_dirty, _last_inventory_check, _timer_inventory, _timer_inventory_shape
    try:
        from . import encode_progress, idle_guard
        if encode_progress.is_active(): return .1
        from .capture_origin import is_timeline_batch_active
        if is_timeline_batch_active(): return .1
        if _any_window_playing() or _any_transform_active(): return .25
        context = bpy.context
        now = time.monotonic()
        keys, _arm, _bone = _active_mass_keys(context)
        if not keys:
            # No active bone panel or restoring preview is asking for a mass.
            # Stop the one-shot timer: the next selection/depsgraph event
            # re-arms it via ensure_active_mass().
            return None
        # Only the active bone and its nearest enabled parent feed the panel and
        # automatic stiffness preview. All other rows stay lazy until selected
        # or consumed by an explicit producer/prepare_mass_batch path.
        if not _stable_mass_context(): return .1
        inventory_pending = (_inventory_dirty or bool(_armature_recheck_names)
                             or _inventory_shape is None or now < _settle_until)
        if inventory_pending:
            if _inventory_dirty:
                _timer_inventory = None; _timer_inventory_shape = None
            if (not _inventory_dirty and _inventory_shape is not None
                    and now - _last_inventory_check < 0.25):
                return .1
            _last_inventory_check = now
            _refresh_inventory(now)
            if _armature_recheck_names:
                pending_idents = tuple(_armature_recheck_names)
                _armature_recheck_names.clear()
                for ident in pending_idents:
                    for key in _indexes.get(ident, ()):
                        bone = _resolve(key)
                        if bone is None:
                            _inventory_dirty = True
                            break
                        if _metadata_snapshot(bone.s1_bone_physics) != _snapshots.get(key):
                            CACHE.dirty(key, now, geometry=False)
        pending_rows = []
        for key in keys:
            entry = CACHE.entries.get(key)
            if entry is not None and entry['generation'] != entry['handled']:
                pending_rows.append(key)
        if not pending_rows:
            return None
        ready = [key for key in pending_rows
                 if key in CACHE.entries
                 and CACHE.entries[key]['generation'] != CACHE.entries[key]['handled']
                 and now >= CACHE.entries[key]['due']]
        if not ready:
            return .1
        if _timer_inventory is None or _timer_inventory_shape != _inventory_shape:
            _timer_inventory = (build_mass_inventory(), _inventory_shape)
            _timer_inventory_shape = _inventory_shape
        inv = _timer_inventory[0]
        active_order = {}
        if _bone is not None and _arm is not None:
            try: active_order[_key(context.scene, _arm, _bone)] = 0
            except (RuntimeError, ValueError, AttributeError): pass
        ready.sort(key=lambda key: active_order.get(key, 1))
        deadline = time.perf_counter() + _MASS_TIMER_BUDGET_S
        for key in ready:
            bone = _resolve(key)
            if bone is None:
                _inventory_dirty = True
                continue
            scene = bpy.data.scenes[key[0]]; arm = bpy.data.objects[key[1]]
            s = bone.s1_bone_physics
            proxy = s.proxy
            if proxy is None or scene.objects.get(proxy.name) != proxy:
                _snapshots[key] = _metadata_snapshot(s)
                continue
            # Blender owns the active BMesh until Return. Keep this row dirty
            # for its final geometry and keep processing other bodies.
            if proxy.mode == 'EDIT' and proxy.get('s1_bone_proxy_visibility_editing'):
                continue
            entry = CACHE.entries[key]; measured_geometry = None
            signature = None
            try:
                group = _owned(scene, arm, bone, _inventory=inv)
                # Evaluated modifier/PC2 updates can mark an Object's geometry
                # dirty while its author base mesh remains byte-identical.
                # Check exact bounded base bytes in the timer, never the handler
                # or draw. True Mesh/Edit changes cannot reuse the prior proof.
                signature = author_geometry_bytes(proxy.data, edit_mesh=proxy.mode == 'EDIT')
                if entry['geometry'] is not None and signature == entry['geometry_signature']:
                    entry['geometry_dirty'] = False
                    result = _reuse_geometry(scene, s, entry['geometry'])
                else:
                    result = _measure(scene, s, moments=True)
                    if signature != author_geometry_bytes(proxy.data, edit_mesh=proxy.mode == 'EDIT'):
                        raise ValueError('作者网格在测量期间改变；请等待刷新')
                    measured_geometry = dict(result)
                density, mass = resolve_mass(s.mass_mode, s.density, s.target_mass_kg, result['volume_m3'])
                if s.mass_mode == 'MASS': _apply_density(s, group, density)
                result['mass_kg'] = mass; _diagnostics(s, result)
                CACHE.store(key, dict(result), geometry=measured_geometry, geometry_signature=signature)
            except (ValueError, RuntimeError, ReferenceError) as error:
                _diagnostics(s, error=error); CACHE.store(key, {'error': str(error)}, geometry=measured_geometry, geometry_signature=signature)
            _snapshots[key] = _metadata_snapshot(s)
            if time.perf_counter() >= deadline:
                break
        remaining = any((CACHE.entries.get(k) is None
                         or CACHE.entries[k]['generation'] != CACHE.entries[k]['handled'])
                        for k in keys)
        if remaining:
            return .1
        # Mass diagnostics changed: wake the one-shot UI preview refresh once.
        try:
            from ..ops import bone_physical_controls
            bone_physical_controls.wake_refresh(0.0)
        except Exception:
            pass
        return None
    except (ReferenceError, RuntimeError):
        mass_context_reset()
    return .1


def prepare_mass_batch(scene, overrides=()):
    """Read-only FULL MASS batch. Overrides describe disposable planned meshes.

    Rows are (arm, bone, mesh, matrix, planned_density), including newly created
    selected proxies. Ephemeral RNA exists only within this synchronous call.
    """
    overrides = {(arm.name, bone.name): (arm, bone, mesh, matrix, density)
                 for arm, bone, mesh, matrix, density in overrides}
    rows = {(arm.name, bone.name): (arm, bone, None, None, None)
            for arm in scene.objects if arm.type == 'ARMATURE'
            for bone in arm.data.bones if bone.s1_bone_physics.enabled}
    rows.update(overrides); prepared = []
    if rows and float(scene.unit_settings.scale_length) != 1.:
        raise ValueError('骨骼质量使用 SI 单位；场景单位缩放必须为 1')
    inv = build_mass_inventory(scene) if rows else None
    for arm, bone, mesh, matrix, planned_density in rows.values():
        s = bone.s1_bone_physics
        density = valid_authored_density(float(s.density)) if planned_density is None else valid_density(planned_density)
        if s.mass_mode == 'DENSITY': continue
        if s.mass_mode != 'MASS': raise ValueError(f'{bone.name}：未知的质量模式')
        # Existing bindings must own one material. New bodies are validated by
        # the proxy transaction and receive their group only after this batch.
        group = _owned(scene, arm, bone, _inventory=inv) if s.proxy else None
        result = _measure(scene, s, mesh, matrix, moments=True)
        try:
            density, mass = resolve_mass(s.mass_mode, density, s.target_mass_kg, result['volume_m3'])
        except DensityOutOfRange as error:
            error.armature_name = arm.name
            error.bone_name = bone.name
            raise
        if group is not None: _density_plan(s, group, density)
        prepared.append((arm, bone, group, density, dict(result, mass_kg=mass)))
    return prepared


def apply_mass_batch(prepared, scene):
    # Resolve ownership again before the first write, so stale/shared targets
    # can never cause a partially applied batch.
    inv = build_mass_inventory(scene) if prepared else None
    resolved = [(bone.s1_bone_physics, _owned(scene, arm, bone, _inventory=inv), rho, result)
                for arm, bone, _group, rho, result in prepared]
    for settings, group, rho, result in resolved: _density_plan(settings, group, rho)
    snapshots = [(settings, group, _property_snapshot(settings, _TRANSACTION_FIELDS),
                  _property_snapshot(group, ('solid_density', 'solid_young_modulus') if group.object_type == 'SOLID' else ('pdrd_density',)))
                 for settings, group, _rho, _result in resolved]
    try:
        for settings, group, rho, result in resolved:
            _apply_density(settings, group, rho); _diagnostics(settings, result)
    except BaseException:
        with material_write_guard():
            for settings, group, authors, material in snapshots:
                _restore_properties(settings, authors); _restore_properties(group, material)
        raise


def producer_preflight(context, *, commit=False):
    if _producer_depth: return
    prepared = prepare_mass_batch(context.scene)
    if commit: apply_mass_batch(prepared, context.scene)
    else:
        # Hash/read-only paths refuse a stale derived density. The timer or an
        # explicit producer commit will synchronize it; hash polling never writes.
        for _arm, bone, group, density, _result in prepared:
            s = bone.s1_bone_physics
            actual = group.solid_density if group.object_type == 'SOLID' else group.pdrd_density
            if not math.isclose(float(s.density), density, rel_tol=1e-5) or not math.isclose(float(actual), float(s.density), rel_tol=1e-5):
                raise ValueError(f'{bone.name}：质量密度尚未同步，请等待刷新或重新提交')


_TRANSACTION_FIELDS = ('solid_young_modulus', 'solid_model', 'solid_poisson_ratio', 'solid_deformation_damping', 'density', 'mass_volume_m3', 'mass_measured_kg', 'mass_valid', 'mass_status')


def _property_snapshot(owner, names):
    return [(name, getattr(owner, name), owner.is_property_set(name)) for name in names]


def _restore_properties(owner, values):
    for name, value, was_set in values:
        if was_set: setattr(owner, name, value)
        else: owner.property_unset(name)


def _mass_transaction_snapshot(scene, prepared):
    rows=[]
    for arm, bone, group, _rho, _result in prepared:
        settings=bone.s1_bone_physics
        density_field='solid_density' if group.object_type=='SOLID' else 'pdrd_density'
        rows.append((scene.name, arm.name, arm.s1_armature_uuid, bone.name,
                     settings.bone_uuid, settings.body_uuid, settings.group_uuid,
                     _property_snapshot(settings, _TRANSACTION_FIELDS),
                     _property_snapshot(group, (density_field, 'solid_young_modulus') if group.object_type=='SOLID' else (density_field,))))
    return rows


def _rollback_mass_transaction(rows):
    # Encoders may enter Edit mode. Store identifiers/values, then reacquire
    # live Bone/PG handles instead of retaining stale RNA across the yield.
    resolved=[]
    for scene_name, arm_name, arm_uuid, bone_name, bone_uuid, body_uuid, group_uuid, settings_values, group_values in rows:
        scene=bpy.data.scenes.get(scene_name)
        arm=scene.objects.get(arm_name) if scene else None
        bone=arm.data.bones.get(bone_name) if arm and arm.type=='ARMATURE' else None
        if bone is None or arm.s1_armature_uuid!=arm_uuid:
            raise RuntimeError('质量事务回滚无法确认原骨架')
        settings=bone.s1_bone_physics
        if (settings.bone_uuid, settings.body_uuid, settings.group_uuid)!=(bone_uuid, body_uuid, group_uuid):
            raise RuntimeError('质量事务回滚无法确认原绑定身份')
        group=_owned(scene, arm, bone)
        resolved.append((settings, group, settings_values, group_values))
    with material_write_guard():
        for settings, group, settings_values, group_values in resolved:
            _restore_properties(settings, settings_values)
            _restore_properties(group, group_values)


@contextmanager
def producer_mass_transaction(context):
    global _producer_depth
    if _producer_depth:
        yield
        return
    prepared=prepare_mass_batch(context.scene)
    snapshot=_mass_transaction_snapshot(context.scene, prepared)
    _producer_depth += 1
    try:
        apply_mass_batch(prepared, context.scene)
        del prepared
        yield
    except BaseException:
        _rollback_mass_transaction(snapshot)
        raise
    finally:
        _producer_depth -= 1


def register():
    from .handler_utils import register_handler
    mass_context_reset()
    old = bpy.app.driver_namespace.get(TIMER_KEY)
    if old is not None and bpy.app.timers.is_registered(old): bpy.app.timers.unregister(old)
    handlers = ((bpy.app.handlers.depsgraph_update_post, mass_depsgraph_updated),
                (bpy.app.handlers.load_pre, mass_before_identity_rebuild),
                (bpy.app.handlers.undo_pre, mass_before_identity_rebuild),
                (bpy.app.handlers.redo_pre, mass_before_identity_rebuild),
                (bpy.app.handlers.load_post, mass_context_reset),
                (bpy.app.handlers.undo_post, mass_context_reset),
                (bpy.app.handlers.redo_post, mass_context_reset))
    for collection, callback in handlers:
        register_handler(collection, callback)
    # No timer at registration: ensure_active_mass()/wake_mass_timer() arm a
    # one-shot only when the active bone actually has pending mass work.
    bpy.app.driver_namespace[TIMER_KEY] = mass_timer


def unregister():
    from .handler_utils import unregister_handler
    if bpy.app.timers.is_registered(mass_timer): bpy.app.timers.unregister(mass_timer)
    old = bpy.app.driver_namespace.pop(TIMER_KEY, None)
    if old is not None and old is not mass_timer and bpy.app.timers.is_registered(old): bpy.app.timers.unregister(old)
    for collection in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        for name in ('mass_depsgraph_updated', 'mass_context_reset', 'mass_before_identity_rebuild'):
            unregister_handler(collection, name)
    mass_context_reset()
