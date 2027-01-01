"""Object collision layers, shared by bone proxies and ordinary dynamic objects."""
from .. import i18n as _ppf_i18n
import bpy
import contextlib
import sys
from types import SimpleNamespace
from ..i18n.props import BoolProperty, BoolVectorProperty, PointerProperty
from bpy.types import PropertyGroup

_scene_contracts = {}
_batch_depth = 0
_invalidating = False


def _effective_contract(scene):
    """Only collision author values that can affect this scene's solver pairs."""
    # Testing hasattr/getattr on the registered PointerProperty initializes it.
    # Without persisted root data this scene cannot have active PPF groups.
    if not scene.is_property_set('shower1_contact_solver'):
        return None
    records, extra_pairs = resolve_collision_filters(SimpleNamespace(scene=scene))
    records = records['objects']
    state = None
    try:
        from .groups import get_addon_data, has_addon_data
        if has_addon_data(scene):
            state = get_addon_data(scene).state
    except Exception:
        state = None
    per_arm = bool(getattr(state, 'collision_groups_per_armature', False))
    filtered = tuple(sorted((uid, row['groups'], row['mask'])
                            for uid, row in records.items() if row['enabled']))
    adjacent = []
    for arm in scene.objects:
        if arm.type != 'ARMATURE' or not hasattr(bpy.types.Bone, 's1_bone_physics'):
            continue
        for bone in arm.data.bones:
            settings = bone.s1_bone_physics
            parent = bone.parent
            if (settings.enabled and settings.proxy and settings.body_uuid and parent
                    and parent.s1_bone_physics.enabled and parent.s1_bone_physics.proxy
                    and parent.s1_bone_physics.body_uuid and not settings.collide_connected):
                adjacent.append((parent.s1_bone_physics.body_uuid, settings.body_uuid))
    return filtered, tuple(sorted(adjacent)), per_arm, extra_pairs


def remember_collision_contracts(*_args):
    _scene_contracts.clear()
    _scene_contracts.update((int(scene.session_uid), _effective_contract(scene)) for scene in bpy.data.scenes)


def _initial_contract_timer():
    if not hasattr(bpy.data, 'scenes'):
        return .01
    remember_collision_contracts()
    return None


def schedule_collision_baseline():
    """register() runs under RestrictBlend; defer all scene reads."""
    if not bpy.app.timers.is_registered(_initial_contract_timer):
        bpy.app.timers.register(_initial_contract_timer, first_interval=0.)


def _suspend_failed_mesh_playback(scene):
    """Keep failed Clear references, but stop only verified PPF mesh output."""
    from .groups import iterate_active_object_groups
    from ..core import pc2
    from ..core.uuid_registry import resolve_assigned
    for group in iterate_active_object_groups(scene):
        for assigned in group.assigned_objects:
            obj = resolve_assigned(assigned)
            if obj is None or obj.type != 'MESH':
                continue
            mod = obj.modifiers.get(pc2.MODIFIER_NAME)
            if mod is None or pc2._owned_mesh_output_path(obj, pc2.object_pc2_key_readonly(obj), mod) is None:
                continue
            # Visibility F-curves would otherwise re-enable old output on the
            # next frame. Preserve filepath/UUID for the normal Clear retry.
            pc2.remove_cache_visibility_keys(obj)
            mod.show_viewport = False
            mod.show_render = False


def collision_settings_changed(_settings=None, _context=None):
    """Retire builds and PPF playback only after an effective author change."""
    global _invalidating
    if _batch_depth or _invalidating:
        return
    # A real edit has established the live baseline. A late register timer
    # must not overwrite a pending failed-Clear signature with current intent.
    if bpy.app.timers.is_registered(_initial_contract_timer):
        bpy.app.timers.unregister(_initial_contract_timer)
    changed = []
    for scene in bpy.data.scenes:
        key = int(scene.session_uid)
        current = _effective_contract(scene)
        previous = _scene_contracts.get(key)
        if previous != current:
            changed.append((scene, current))
    if not changed:
        return
    _invalidating = True
    try:
        # Existing singleton only: author property writes never start a runner.
        facade = sys.modules.get(__package__.rsplit('.', 1)[0] + '.core.facade')
        communicator = getattr(facade, 'communicator', None)
        if communicator is not None:
            runner = communicator._runner
            pointers = {scene.as_pointer() for scene, _current in changed}
            identity = runner._collision_identity
            if (identity and identity[0] in pointers) or (bpy.context.scene and bpy.context.scene.as_pointer() in pointers):
                communicator.bone_physical_body_changed()
        from ..core.animation import clear_animation_data
        for scene, current in changed:
            # Production Clear touches PPF-owned output, preserving author
            # Actions, pin caches and unrelated/user-named MESH_CACHE modifiers.
            try:
                clear_animation_data(SimpleNamespace(scene=scene), move_to_frame=False)
            except Exception as error:
                # Keep the previous signature so the same-value RNA path and
                # explicit recovery call can retry after the file is released.
                try:
                    _suspend_failed_mesh_playback(scene)
                except Exception as suspend_error:
                    print(f'PPF collision playback suspension failed ({scene.name}): {suspend_error}')
                print(f'PPF collision Clear pending retry ({scene.name}): {error}')
                continue
            _scene_contracts[int(scene.session_uid)] = current
    finally:
        _invalidating = False


@contextlib.contextmanager
def collision_edit_batch():
    """RNA writes and their rollback finish before any playback is retired."""
    global _batch_depth
    _batch_depth += 1
    try:
        yield
    finally:
        _batch_depth -= 1
        if not _batch_depth:
            collision_settings_changed()


def layers_to_bits(layers):
    return sum(1 << i for i, enabled in enumerate(layers) if enabled)


def settings_record(settings):
    return {"enabled": bool(settings.collision_filter_enabled),
            "groups": layers_to_bits(settings.collision_group_layers),
            "mask": layers_to_bits(settings.collision_mask_layers)}


RULE_V1 = "symmetric_membership_mask_and_v1"


def _collect_legacy_collision_filters(context):
    """Exact original global 16-layer collection (used while per-armature is off)."""
    from .groups import iterate_active_object_groups
    from ..core.uuid_registry import get_object_uuid
    records = {}
    for arm in context.scene.objects:
        if arm.type == "ARMATURE":
            for bone in arm.data.bones:
                settings = bone.s1_bone_physics
                if settings.enabled and settings.proxy and settings.body_uuid:
                    records[settings.body_uuid] = settings_record(settings)
    objects = {get_object_uuid(obj): obj for obj in context.scene.objects if obj.type == "MESH"}
    for group in iterate_active_object_groups(context.scene):
        for assigned in group.assigned_objects:
            if not assigned.included or assigned.uuid in records:
                continue
            obj = objects.get(assigned.uuid)
            if obj is not None and hasattr(obj, "s1_collision_filter"):
                record = settings_record(obj.s1_collision_filter)
                if record["enabled"]:
                    records[assigned.uuid] = record
    return {"rule": RULE_V1, "objects": records}


def _arm_sort_key(arm):
    return (str(getattr(arm, "s1_armature_uuid", "") or ""), str(getattr(arm, "name", "")))


def _physical_bone_entries(arm):
    """All enabled/proxy bone bodies in one armature, including disabled filters."""
    rows = []
    for bone in arm.data.bones:
        settings = getattr(bone, "s1_bone_physics", None)
        if settings is None:
            continue
        if not (settings.enabled and settings.proxy and settings.body_uuid):
            continue
        rows.append((settings.body_uuid, bone, settings, settings_record(settings), bone.parent))
    return rows


def _is_permanently_fixed(settings):
    try:
        events = len(settings.root_control_events)
    except Exception:
        events = 0
    return settings.root_mode in ("KINEMATIC", "STATIC") and events == 0


def _adjacent_excluded_pairs(rows):
    uids = {row[0] for row in rows}
    pairs = set()
    for uid, bone, settings, _record, parent in rows:
        if parent is None:
            continue
        parent_settings = getattr(parent, "s1_bone_physics", None)
        parent_uid = getattr(parent_settings, "body_uuid", "") if parent_settings is not None else ""
        if parent_uid in uids and parent_uid != uid and not settings.collide_connected:
            pairs.add((parent_uid, uid) if parent_uid < uid else (uid, parent_uid))
    return pairs


def _estimate_blocked_pairs(rows):
    """Deterministic estimate of same-skeleton dynamic pairs blocked by the 16-layer rule."""
    fixed = {uid for uid, _bone, settings, _record, _parent in rows
             if _is_permanently_fixed(settings)}
    adjacent = _adjacent_excluded_pairs(rows)
    estimate = 0
    for i in range(len(rows)):
        uid, _b, _s, rec_u, _p = rows[i]
        gu, mu = (rec_u["groups"], rec_u["mask"]) if rec_u["enabled"] else (0xFFFF, 0xFFFF)
        for j in range(i + 1, len(rows)):
            vid, _b2, _s2, rec_v, _p2 = rows[j]
            if uid in fixed and vid in fixed:
                continue
            pair = (uid, vid) if uid < vid else (vid, uid)
            if pair in adjacent:
                continue
            gv, mv = (rec_v["groups"], rec_v["mask"]) if rec_v["enabled"] else (0xFFFF, 0xFFFF)
            if not ((gu & mv) and (gv & mu)):
                estimate += 1
    return estimate


def _collect_per_armature_sources(scene):
    from .groups import iterate_active_object_groups
    from ..core.uuid_registry import get_object_uuid
    arms = []
    arm_objects = sorted((obj for obj in scene.objects if obj.type == "ARMATURE"),
                         key=_arm_sort_key)
    bone_uids = set()
    for arm in arm_objects:
        rows = _physical_bone_entries(arm)
        bone_uids.update(row[0] for row in rows)
        if any(row[3]["enabled"] for row in rows):
            arms.append((arm, rows))
    non_arm_records = {}
    objects = {get_object_uuid(obj): obj for obj in scene.objects if obj.type == "MESH"}
    for group in iterate_active_object_groups(scene):
        for assigned in group.assigned_objects:
            if not assigned.included or assigned.uuid in bone_uids:
                continue
            obj = objects.get(assigned.uuid)
            if obj is None or obj.get("s1_bone_proxy_owned") or obj.get("s1_armature_uuid"):
                continue
            if hasattr(obj, "s1_collision_filter"):
                record = settings_record(obj.s1_collision_filter)
                if record["enabled"]:
                    non_arm_records[assigned.uuid] = record
    return arms, non_arm_records


def resolve_collision_filters(context):
    """Return ``(collision_filter_v1, extra_excluded_pairs)`` for the scene.

    With the default ``collision_groups_per_armature == False`` the filter dict
    is byte-for-byte identical to the legacy global collector and no extra
    pairs are produced. With it enabled, each armature's actively used group
    bits are packed into disjoint hardware 16-bit slices when possible; any
    skeleton that cannot be packed is represented by exact same-skeleton
    exclusion pairs (a true subset of ``collision_filter_v1``).
    """
    scene = context.scene
    state = None
    try:
        from .groups import get_addon_data, has_addon_data
        if has_addon_data(scene):
            state = get_addon_data(scene).state
    except Exception:
        state = None
    if not bool(getattr(state, "collision_groups_per_armature", False)):
        return _collect_legacy_collision_filters(context), ()

    arms, non_arm_records = _collect_per_armature_sources(scene)
    records = dict(non_arm_records)
    if not arms:
        return {"rule": RULE_V1, "objects": records}, ()

    extra_pairs = set()
    overflow = []
    if non_arm_records:
        # Global bits already carry ordinary-object semantics; do not remap
        # them. Skeleton internals use exact exclusion pairs instead.
        overflow.extend(arms)
    else:
        ranked = sorted(
            arms,
            key=lambda item: (-_estimate_blocked_pairs(item[1]), _arm_sort_key(item[0])),
        )
        free_bits = list(range(16))
        for arm, rows in ranked:
            enabled_rows = [row for row in rows if row[3]["enabled"]]
            used_mask = 0
            for row in enabled_rows:
                used_mask |= row[3]["groups"]
            used_bits = [bit for bit in range(16) if used_mask & (1 << bit)]
            count = len(used_bits)
            packable = (
                count >= 1
                and all(row[3]["groups"] != 0 and row[3]["mask"] != 0
                        for row in enabled_rows)
            )
            isolates_within_self = any(
                (row[3]["mask"] & used_mask) == 0 for row in enabled_rows
            )
            fits = (
                packable
                and count <= len(free_bits)
                and not (isolates_within_self and count >= 16)
            )
            if not fits:
                overflow.append((arm, rows))
                continue
            slice_bits = free_bits[:count]
            del free_bits[:count]
            bit_map = dict(zip(used_bits, slice_bits))
            slice_mask = sum(1 << bit for bit in slice_bits)
            outside_mask = 0xFFFF ^ slice_mask
            for uid, _bone, _settings, record, _parent in rows:
                if record["enabled"]:
                    hw_groups = sum(1 << bit_map[bit] for bit in used_bits
                                    if (record["groups"] >> bit) & 1)
                    hw_mask = sum(1 << bit_map[bit] for bit in used_bits
                                  if (record["mask"] >> bit) & 1) | outside_mask
                    records[uid] = {"enabled": True, "groups": hw_groups, "mask": hw_mask}
                else:
                    records[uid] = {"enabled": False, "groups": record["groups"],
                                    "mask": record["mask"]}

    for _arm, rows in overflow:
        for uid, _bone, _settings, _record, _parent in rows:
            records[uid] = {"enabled": False, "groups": 0, "mask": 0}
        adjacent = _adjacent_excluded_pairs(rows)
        fixed = {uid for uid, _bone, settings, _record, _parent in rows
                 if _is_permanently_fixed(settings)}
        for i in range(len(rows)):
            uid, _b, _s, rec_u, _p = rows[i]
            gu, mu = (rec_u["groups"], rec_u["mask"]) if rec_u["enabled"] else (0xFFFF, 0xFFFF)
            for j in range(i + 1, len(rows)):
                vid, _b2, _s2, rec_v, _p2 = rows[j]
                pair = (uid, vid) if uid < vid else (vid, uid)
                if pair in adjacent:
                    continue
                if uid in fixed and vid in fixed:
                    continue
                gv, mv = (rec_v["groups"], rec_v["mask"]) if rec_v["enabled"] else (0xFFFF, 0xFFFF)
                if not ((gu & mv) and (gv & mu)):
                    extra_pairs.add(pair)
    return {"rule": RULE_V1, "objects": records}, tuple(sorted(extra_pairs))


def collect_collision_filters(context):
    return resolve_collision_filters(context)[0]


def collect_per_armature_excluded_pairs(context):
    return resolve_collision_filters(context)[1]


class PPF_ObjectCollisionFilter(PropertyGroup):
    collision_filter_enabled: BoolProperty(name="Enable Collision Group Filter", default=False, update=collision_settings_changed, options=set())
    collision_group_layers: BoolVectorProperty(name="Collision Membership", size=16, default=(True,) + (False,) * 15, update=collision_settings_changed, options=set())
    collision_mask_layers: BoolVectorProperty(name="Allowed Collision Groups", size=16, default=(True,) * 16, update=collision_settings_changed, options=set())


def register():
    _ppf_i18n.register_class(PPF_ObjectCollisionFilter)
    bpy.types.Object.s1_collision_filter = PointerProperty(type=PPF_ObjectCollisionFilter)
    bpy.app.handlers.load_post.append(bpy.app.handlers.persistent(remember_collision_contracts))
    bpy.app.handlers.undo_post.append(bpy.app.handlers.persistent(collision_settings_changed))
    bpy.app.handlers.redo_post.append(bpy.app.handlers.persistent(collision_settings_changed))


def unregister():
    if bpy.app.timers.is_registered(_initial_contract_timer):
        bpy.app.timers.unregister(_initial_contract_timer)
    for handlers, callback in ((bpy.app.handlers.load_post, remember_collision_contracts),
                               (bpy.app.handlers.undo_post, collision_settings_changed),
                               (bpy.app.handlers.redo_post, collision_settings_changed)):
        if callback in handlers:
            handlers.remove(callback)
    _scene_contracts.clear()
    del bpy.types.Object.s1_collision_filter
    try:
        bpy.utils.unregister_class(PPF_ObjectCollisionFilter)
    except RuntimeError:
        pass
