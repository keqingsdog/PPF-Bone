"""One collapsed bone section in the original PPF sidebar.

Candidate (jointed-material-addon-staging): the Rigid Body / Shape section now
starts with a Physical Body choice (Rigid Body / Soft Body). Rigid Body is the
default and shows exactly the original fields; Soft Body shows the official
SOLID material fields for the real proxy (TetGen + Stable NeoHookean) and hides
the PDRD-only ones. The joint, angular control/limits, drives, frames, root
control and batch sections are shared by both bodies, so nothing an author set
disappears when the material changes.
"""
import json
import math
import uuid

from .. import i18n as _ppf_i18n
import bpy
from bpy.app.handlers import persistent
from mathutils import Matrix
from ..i18n import pgettext_iface as iface
from ..i18n.props import EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from ..core.utils import get_category_name
from ..core.compat import pose_bone_selected
from ..core.encoder.pmx_joints import _body_pair, _mmd_endpoint, _read_rows, effective_parent_joint_pair, parent_joint_pairs
from ..models.bone_bindings import active_armature, active_bone, collect_body_controls_contract, has_physical_joint_parent, soft_material_refusal
from ..models.groups import get_addon_data, has_addon_data, get_group_by_uuid, iterate_active_object_groups


_PMX_FIELDS = (
    ('translation', '位移', 'm', 'linear_spring_N_per_m', 'N/m', 1.0, 'linear_damping_Ns_per_m', 'N·s/m', 1.0),
    ('rotation', '转动', 'rad', 'angular_spring_Nm_per_rad', 'N·mm/rad', 1.0e3, 'angular_damping_Nms_per_rad', 'μN·m·s/rad', 1.0e6),
)
_PMX_AXIS_MODES = (
    ('free', '自由', ''),
    ('locked', '锁定', ''),
    ('limited', '限位', ''),
)
_PMX_MODE_TO_INT = {'free': 0, 'locked': 1, 'limited': 2}
_PMX_INT_TO_MODE = {0: 'free', 1: 'locked', 2: 'limited'}
_PMX_INLINE_CACHE = {'key': None, 'record': None, 'base_key': None, 'neighbor_sig': None}
_PMX_MODAL_READ = {'key': None, 'record': None, 'raw': None, 'neighbor_sig': None}
_PMX_ROWS_CACHE = {'raw': None, 'rows': None, 'by_body': None}
_PMX_DRAW_CACHE = {'key': None, 'connections': None, 'label': None, 'record': None, 'items': ()}
_PMX_BOUND_TARGET = {'arm_ptr': 0, 'bone_name': '', 'body_uuid': '', 'joint_uuid': ''}
_ACTUAL_MODEL_CACHE = {'key': None, 'ts': 0.0, 'result': None}
# Light per-armature body_uuid -> bone_name index. Invalidated on depsgraph
# armature updates / undo / redo / load and self-heals on a stale lookup; the
# panel draw path only perfoms O(degree) lookups instead of scanning all bones.
_PMX_ARM_INDEX = {'key': None, 'by_uuid': None}


def _invalidate_pmx_arm_index(*_args):
    _clear_pmx_modal_read()
    _PMX_ARM_INDEX['key'] = None
    _PMX_ARM_INDEX['by_uuid'] = None


def _pmx_arm_index(arm):
    data = arm.data
    key = (arm.as_pointer(), data.as_pointer(), len(data.bones))
    if _PMX_ARM_INDEX['key'] == key and _PMX_ARM_INDEX['by_uuid'] is not None:
        return _PMX_ARM_INDEX['by_uuid']
    by_uuid = {}
    for b in data.bones:
        try:
            uid = b.s1_bone_physics.body_uuid
        except AttributeError:
            continue
        if uid:
            by_uuid[uid] = b.name
    _PMX_ARM_INDEX['key'] = key
    _PMX_ARM_INDEX['by_uuid'] = by_uuid
    return by_uuid


def _pmx_bone_by_body_uuid(arm, body_uuid):
    name = _pmx_arm_index(arm).get(body_uuid)
    bone = arm.data.bones.get(name) if name else None
    if bone is not None and bone.s1_bone_physics.body_uuid == body_uuid:
        return bone
    # Stale index (renamed/edited bone without an update handler): rebuild once.
    _invalidate_pmx_arm_index()
    name = _pmx_arm_index(arm).get(body_uuid)
    bone = arm.data.bones.get(name) if name else None
    return bone if bone is not None and bone.s1_bone_physics.body_uuid == body_uuid else None


@persistent
def _invalidate_pmx_index_persistent(*_args):
    _invalidate_pmx_arm_index()


@persistent
def _invalidate_pmx_index_depsgraph(_scene, depsgraph):
    # A pose update is an event boundary even if the UUID index is already
    # empty. Never retain a read made before the latest graph evaluation.
    _clear_pmx_modal_read()
    if _PMX_ARM_INDEX['by_uuid'] is None:
        return
    for update in depsgraph.updates:
        try:
            if not getattr(update, 'is_updated_geometry', True):
                continue
            if isinstance(update.id, bpy.types.Armature):
                _invalidate_pmx_arm_index()
                return
        except (AttributeError, ReferenceError):
            continue


def _cached_read_pmx_rows(raw):
    if _PMX_ROWS_CACHE['raw'] == raw and _PMX_ROWS_CACHE['rows'] is not None:
        return _PMX_ROWS_CACHE['rows']
    rows = _read_rows(raw)
    by_body = {}
    for row in rows:
        a_id = row.get('body_a_uuid')
        b_id = row.get('body_b_uuid')
        if a_id:
            by_body.setdefault(a_id, []).append(row)
        if b_id and b_id != a_id:
            by_body.setdefault(b_id, []).append(row)
    _PMX_ROWS_CACHE['raw'] = raw
    _PMX_ROWS_CACHE['rows'] = rows
    _PMX_ROWS_CACHE['by_body'] = by_body
    return rows


def _pmx_neighbor_state_signature(arm, bone, raw):
    """Cheap O(degree) live signature of all partner bones referenced by this bone's PMX rows."""
    s = bone.s1_bone_physics
    body = s.body_uuid
    if not body:
        return ()
    _cached_read_pmx_rows(raw)
    candidate_rows = (_PMX_ROWS_CACHE['by_body'] or {}).get(body, ())
    if not candidate_rows:
        return ()
    partner_uuids = set()
    for row in candidate_rows:
        a_id = row.get('body_a_uuid')
        b_id = row.get('body_b_uuid')
        if a_id == body and b_id and b_id != body:
            partner_uuids.add(b_id)
        elif b_id == body and a_id and a_id != body:
            partner_uuids.add(a_id)
    if not partner_uuids:
        return ()
    sig = []
    for uuid in partner_uuids:
        other = _pmx_bone_by_body_uuid(arm, uuid)
        if other is None or other.name == bone.name:
            continue
        oset = other.s1_bone_physics
        proxy = oset.proxy
        sig.append((
            other.name,
            oset.body_uuid,
            bool(oset.enabled),
            proxy.as_pointer() if proxy is not None else 0,
            getattr(oset, 'joint_control_mode', 'NATIVE'),
            oset.physical_model,
            bool(oset.pmx_parent_joint_enabled),
            other.parent.name if other.parent else '',
        ))
    sig.sort(key=lambda item: item[0])
    return tuple(sig)


def _invalidate_pmx_ui_caches():
    _clear_pmx_modal_read()
    _PMX_INLINE_CACHE['key'] = None
    _PMX_INLINE_CACHE['record'] = None
    _PMX_INLINE_CACHE['base_key'] = None
    _PMX_INLINE_CACHE['neighbor_sig'] = None
    _PMX_DRAW_CACHE['key'] = None
    _PMX_DRAW_CACHE['connections'] = None
    _PMX_DRAW_CACHE['label'] = None
    _PMX_DRAW_CACHE['record'] = None
    _PMX_DRAW_CACHE['items'] = ()
    _PMX_BOUND_TARGET.update(arm_ptr=0, bone_name='', body_uuid='', joint_uuid='')
    _invalidate_pmx_arm_index()


def _clean_zero(value):
    val = float(value)
    return 0.0 if val == 0.0 else val


def _pmx_connections(arm, bone, rows):
    if not _mmd_endpoint(bone) or bone.s1_bone_physics.physical_model != 'RIGID':
        return []
    body = bone.s1_bone_physics.body_uuid
    if not body:
        return []
    connections = []
    for record in rows:
        pair = _body_pair(record)
        if body not in pair or len(pair) != 2:
            continue
        other_uuid = next(iter(pair - {body}))
        other = _pmx_bone_by_body_uuid(arm, other_uuid)
        if (other is None or other == bone or other.s1_bone_physics.body_uuid != other_uuid
                or not _mmd_endpoint(other)
                or other.s1_bone_physics.physical_model != 'RIGID'
                or not other.s1_bone_physics.body_uuid):
            continue
        if other == bone.parent:
            child, order, relation = bone, 0, '父骨'
        elif other.parent == bone:
            child, order, relation = other, 1, '子骨'
        else:
            child, order, relation = None, 2, '跨链'
        if child is not None and not child.s1_bone_physics.pmx_parent_joint_enabled:
            continue
        connections.append((order, relation, other, record))
    return sorted(connections, key=lambda item: (item[0], item[2].name, item[3]['joint_uuid']))


def _pmx_connection_label(arm, connection, bone=None):
    order, relation, other, record = connection
    joint_id = record['joint_uuid']
    source = arm.get('s1_mmd_joint_sources_v1', {}).get(joint_id)
    name = source.name if source is not None else joint_id[:8]
    tag = '父子' if order in (0, 1) else '跨链'
    if bone is not None:
        if order == 0:
            pair = f'{other.name} → {bone.name}'
        elif order == 1:
            pair = f'{bone.name} → {other.name}'
        else:
            pair = f'{bone.name} ↔ {other.name}'
        return f'[{tag}] {pair} · {name}'
    return f'[{tag}] {other.name} · {name}'


def _pmx_parameters(record):
    for field, _label, _unit, spring_field, _spring_unit, _spring_scale, damping_field, _damping_unit, _damping_scale in _PMX_FIELDS:
        damping_values = record.get(damping_field)
        for index, axis in enumerate('xyz'):
            rule = record[field][axis]
            spring = _clean_zero(record[spring_field][index])
            damping = _clean_zero(float(damping_values[index]) if damping_values is not None else 0.0)
            mode = rule['mode']
            if mode == 'free':
                lower = upper = 0.0
            elif mode == 'locked':
                lower = upper = _clean_zero(rule['value'])
            elif mode == 'limited':
                lower, upper = _clean_zero(rule['lower']), _clean_zero(rule['upper'])
            else:
                raise ValueError('PMX 关节轴模式无效')
            if not all(math.isfinite(value) for value in (lower, upper, spring, damping)):
                raise ValueError('PMX 关节参数无效')
            yield field, spring_field, damping_field, index, axis, mode, lower, upper, spring, damping


def _resolve_active_pmx_record(context, *, strict_joint_uuid=None):
    arm, bone = active_armature(context), active_bone(context)
    if arm is None or bone is None:
        return None, None, None, None
    raw = arm.get('s1_mmd_joints_v1', '[]')
    rows = _read_rows(raw)
    connections = _pmx_connections(arm, bone, rows)
    if not connections:
        return arm, bone, rows, None
    if strict_joint_uuid is not None:
        connection = next((item for item in connections if item[3]['joint_uuid'] == strict_joint_uuid), None)
        return arm, bone, rows, (connection[3] if connection is not None else None)
    selected = getattr(context.window_manager, 's1_display_pmx_joint', '')
    connection = next((item for item in connections if item[3]['joint_uuid'] == selected), connections[0])
    return arm, bone, rows, connection[3]


def _clear_pmx_modal_read():
    _PMX_MODAL_READ['key'] = None
    _PMX_MODAL_READ['record'] = None
    _PMX_MODAL_READ['raw'] = None
    _PMX_MODAL_READ['neighbor_sig'] = None
    return None


def _pmx_window_playing(context):
    """The relevant window must be playing the scene being drawn."""
    window = context.window
    return bool(window is not None and window.scene == context.scene
                and window.screen is not None and window.screen.is_animation_playing)


def _pmx_modal_read_key(context):
    """Reuse the draw's checked row during a pose drag or playback event."""
    if context.mode not in {'POSE', 'OBJECT'} or context.window is None:
        return None
    from ..core.bone_author_follow import _transform_active
    playing = _pmx_window_playing(context)
    if not playing and (context.mode != 'POSE' or not _transform_active(context.scene)):
        return None
    arm, bone = active_armature(context), active_bone(context)
    if arm is None or bone is None or context.view_layer is None:
        return None
    settings = bone.s1_bone_physics
    proxy = settings.proxy
    screen = context.window.screen
    return (context.window.as_pointer(), screen.as_pointer() if screen is not None else 0,
            context.view_layer.as_pointer(), context.scene.as_pointer(), context.mode,
            context.scene.frame_current, context.scene.frame_subframe, playing,
            arm.as_pointer(), arm.data.as_pointer(), bone.name, settings.body_uuid,
            bool(settings.enabled), proxy.as_pointer() if proxy is not None else 0,
            settings.joint_control_mode, settings.physical_model,
            bool(settings.pmx_parent_joint_enabled),
            getattr(context.window_manager, 's1_display_pmx_joint', ''))


def _cached_pmx_record(context):
    # Share repeated RNA reads only while this synchronous panel draw lives.
    from ..core.bone_selection_parameters import _draw_cache
    reads = _draw_cache(context)
    if reads is None:
        key = _pmx_modal_read_key(context)
        if key is not None and _PMX_MODAL_READ['key'] == key:
            # Neighbour parameters may be edited by another script before
            # Blender emits a graph update. Recheck them without copying the
            # large IDProperty JSON string again.
            arm, bone = active_armature(context), active_bone(context)
            try:
                signature = _pmx_neighbor_state_signature(arm, bone, _PMX_MODAL_READ['raw'])
            except (AttributeError, KeyError, TypeError, ValueError):
                signature = None
            if signature is not None and signature == _PMX_MODAL_READ['neighbor_sig']:
                return _PMX_MODAL_READ['record']
            _clear_pmx_modal_read()
        elif _PMX_MODAL_READ['key'] is not None:
            # Pausing or moving to another view/selection permanently ends
            # this event's read, even if the previous key appears again.
            _clear_pmx_modal_read()
        return _cached_pmx_record_live(context)
    key = 'pmx_inline_record'
    if key not in reads:
        reads[key] = _cached_pmx_record_live(context)
        # Blender requests some RNA values after draw() returns. Reuse the
        # validated row only until the next timer or depsgraph event. A direct
        # external write in that same event can delay its displayed value by
        # one event; edits themselves always resolve the live document.
        modal_key = _pmx_modal_read_key(context)
        base = _PMX_INLINE_CACHE['base_key']
        if modal_key is not None and base is not None:
            raw = base[-1]
            rows_raw = _PMX_ROWS_CACHE['raw']
            if rows_raw is not None and raw == rows_raw:
                # Reuse the parsed-row cache's string object; otherwise every
                # subsequent neighbour check compares the whole JSON payload.
                raw = rows_raw
            _PMX_MODAL_READ.update(key=modal_key, record=reads[key], raw=raw,
                                   neighbor_sig=_PMX_INLINE_CACHE['neighbor_sig'])
            if not bpy.app.timers.is_registered(_clear_pmx_modal_read):
                bpy.app.timers.register(_clear_pmx_modal_read, first_interval=0.0)
    return reads[key]


def _cached_pmx_record_live(context):
    arm, bone = active_armature(context), active_bone(context)
    if arm is None or bone is None:
        from ..core.bone_selection_parameters import active_author
        source = active_author(context)
        if source is None:
            return None
        arm, bone = source
    raw = arm.get('s1_mmd_joints_v1', '[]')
    selected = getattr(context.window_manager, 's1_display_pmx_joint', '')
    s = bone.s1_bone_physics
    base_key = (
        arm.as_pointer(),
        bone.name,
        s.body_uuid,
        bool(s.enabled),
        s.proxy.as_pointer() if s.proxy is not None else 0,
        getattr(s, 'joint_control_mode', 'NATIVE'),
        s.physical_model,
        bool(s.pmx_parent_joint_enabled),
        selected,
        raw,
    )
    if _PMX_INLINE_CACHE['base_key'] == base_key:
        try:
            neighbor_sig = _pmx_neighbor_state_signature(arm, bone, raw)
        except (AttributeError, KeyError, TypeError, ValueError):
            neighbor_sig = ()
        if _PMX_INLINE_CACHE['neighbor_sig'] == neighbor_sig:
            return _PMX_INLINE_CACHE['record']
    try:
        rows = _cached_read_pmx_rows(raw)
        connections = _pmx_connections(arm, bone, rows)
        if not connections:
            record = None
        else:
            connection = next((item for item in connections if item[3]['joint_uuid'] == selected), connections[0])
            record = connection[3]
        neighbor_sig = _pmx_neighbor_state_signature(arm, bone, raw)
    except (AttributeError, KeyError, TypeError, ValueError):
        record = None
        neighbor_sig = ()
    _PMX_INLINE_CACHE['base_key'] = base_key
    _PMX_INLINE_CACHE['neighbor_sig'] = neighbor_sig
    _PMX_INLINE_CACHE['key'] = base_key + (neighbor_sig,)
    _PMX_INLINE_CACHE['record'] = record
    return record


def _commit_pmx_record_edit(context, mutator):
    from ..core.bone_geometry_edit import preflight
    from ..core.single_bake_restore import invalidate
    from ..core.bone_selection_parameters import _draw_cache

    # Writes always resolve the target again and discard any current draw read.
    reads = _draw_cache(context)
    _clear_pmx_modal_read()
    if reads is not None:
        reads.pop('pmx_inline_record', None)

    editor = getattr(context.window_manager, 's1_pmx_joint_editor', None)
    try:
        arm, bone = active_armature(context), active_bone(context)
        if arm is None or bone is None or context.mode not in {'OBJECT', 'POSE', 'EDIT_ARMATURE'} or not arm.is_editable:
            raise ValueError('当前骨骼无法编辑 PMX 关节')
        s = bone.s1_bone_physics
        # Require an exact match against the displayed/bound joint UUID;
        # never silently fall back to connections[0] if the target was disabled or changed.
        if (
            _PMX_BOUND_TARGET['arm_ptr'] == arm.as_pointer()
            and _PMX_BOUND_TARGET['bone_name'] == bone.name
            and _PMX_BOUND_TARGET['body_uuid'] == s.body_uuid
            and _PMX_BOUND_TARGET['joint_uuid']
        ):
            target_joint_uuid = _PMX_BOUND_TARGET['joint_uuid']
        else:
            selected = getattr(context.window_manager, 's1_display_pmx_joint', '')
            if selected:
                target_joint_uuid = selected
            else:
                # Allow direct non-GUI/script edit only when unambiguously single connection.
                raw_now = arm.get('s1_mmd_joints_v1', '[]')
                live_conns = _pmx_connections(arm, bone, _read_rows(raw_now))
                if len(live_conns) == 1:
                    target_joint_uuid = live_conns[0][3]['joint_uuid']
                else:
                    _invalidate_pmx_ui_caches()
                    raise ValueError('当前 PMX 关节目标未锁定或已变更，已刷新，请确认后重试')

        arm, bone, rows, record = _resolve_active_pmx_record(context, strict_joint_uuid=target_joint_uuid)
        if arm is None or bone is None or record is None:
            _invalidate_pmx_ui_caches()
            if getattr(context.window_manager, 's1_display_pmx_joint', '') == target_joint_uuid:
                context.window_manager.s1_display_pmx_joint = ''
            raise ValueError('当前显示的 PMX 关节已失效或被禁用，未写入；已刷新列表')
        changed = mutator(record)
        if not changed:
            if editor is not None and editor.error:
                editor.error = ''
            return
        communicator = preflight(context)
        old_json = arm.get('s1_mmd_joints_v1')
        arm['s1_mmd_joints_v1'] = json.dumps(rows, ensure_ascii=False)
        _PMX_ROWS_CACHE['raw'] = None
        _PMX_ROWS_CACHE['rows'] = None
        _PMX_ROWS_CACHE['by_body'] = None
        _PMX_INLINE_CACHE['key'] = None
        _PMX_DRAW_CACHE['key'] = None
        try:
            invalidate(context.scene)
            communicator.bone_physical_body_changed()
        except (RuntimeError, ValueError):
            if old_json is None:
                if 's1_mmd_joints_v1' in arm:
                    del arm['s1_mmd_joints_v1']
            else:
                arm['s1_mmd_joints_v1'] = old_json
            _PMX_ROWS_CACHE['raw'] = None
            _PMX_INLINE_CACHE['key'] = None
            _PMX_DRAW_CACHE['key'] = None
            raise
        if editor is not None and editor.error:
            editor.error = ''
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        if editor is not None:
            editor.error = iface(str(exc))


def _make_pmx_mode_accessors(field, axis):
    def _get(_self):
        record = _cached_pmx_record(bpy.context)
        if record is None:
            return 0
        try:
            return _PMX_MODE_TO_INT.get(record[field][axis]['mode'], 0)
        except (KeyError, TypeError):
            return 0

    def _set(_self, value):
        new_mode = _PMX_INT_TO_MODE.get(int(value), 'free')

        def _mutate(record):
            old_rule = record[field][axis]
            old_mode = old_rule.get('mode', 'free')
            if new_mode == old_mode:
                return False
            if new_mode == 'free':
                record[field][axis] = {'mode': 'free'}
            elif new_mode == 'locked':
                if old_mode == 'limited':
                    val = _clean_zero(0.5 * (float(old_rule['lower']) + float(old_rule['upper'])))
                elif old_mode == 'locked':
                    val = _clean_zero(old_rule['value'])
                else:
                    val = 0.0
                record[field][axis] = {'mode': 'locked', 'value': val}
            else:
                if old_mode == 'locked':
                    center = _clean_zero(old_rule['value'])
                    span = 0.1 if field == 'rotation' else 0.05
                    lo, hi = _clean_zero(center - span), _clean_zero(center + span)
                elif old_mode == 'limited':
                    lo, hi = _clean_zero(old_rule['lower']), _clean_zero(old_rule['upper'])
                    if lo >= hi:
                        hi = _clean_zero(lo + 0.1)
                else:
                    span = 0.25 if field == 'rotation' else 0.05
                    lo, hi = -span, span
                record[field][axis] = {'mode': 'limited', 'lower': lo, 'upper': hi}
            return True

        _commit_pmx_record_edit(bpy.context, _mutate)

    return _get, _set


def _make_pmx_bound_accessors(field, axis, which):
    def _get(_self):
        record = _cached_pmx_record(bpy.context)
        if record is None:
            return 0.0
        try:
            rule = record[field][axis]
            mode = rule['mode']
            if mode == 'locked':
                return _clean_zero(rule['value'])
            if mode == 'limited':
                return _clean_zero(rule['lower' if which == 'lower' else 'upper'])
        except (KeyError, TypeError, ValueError):
            pass
        return 0.0

    def _set(_self, value):
        val = _clean_zero(value)

        def _mutate(record):
            if not math.isfinite(val):
                raise ValueError('PMX 限制须为有限数值')
            rule = record[field][axis]
            mode = rule.get('mode', 'free')
            if mode == 'locked':
                if val == _clean_zero(rule.get('value', 0.0)):
                    return False
                record[field][axis] = {'mode': 'locked', 'value': val}
                return True
            if mode == 'limited':
                lo = val if which == 'lower' else _clean_zero(rule['lower'])
                hi = val if which == 'upper' else _clean_zero(rule['upper'])
                if lo >= hi:
                    raise ValueError('PMX 限位下限须小于上限')
                if lo == _clean_zero(rule['lower']) and hi == _clean_zero(rule['upper']):
                    return False
                record[field][axis] = {'mode': 'limited', 'lower': lo, 'upper': hi}
                return True
            return False

        _commit_pmx_record_edit(bpy.context, _mutate)

    return _get, _set


def _make_pmx_vec_accessors(vec_field, index, scale):
    def _get(_self):
        record = _cached_pmx_record(bpy.context)
        if record is None:
            return 0.0
        try:
            values = record.get(vec_field)
            if values is None:
                return 0.0
            return _clean_zero(float(values[index]) * scale)
        except (KeyError, IndexError, TypeError, ValueError):
            return 0.0

    def _set(_self, value):
        display_val = _clean_zero(value)

        def _mutate(record):
            if not math.isfinite(display_val) or display_val < 0.0:
                raise ValueError('PMX 弹簧与阻尼须为非负有限数值')
            si_val = _clean_zero(display_val / scale)
            values = record.setdefault(vec_field, [0.0, 0.0, 0.0])
            if math.isclose(float(values[index]), si_val, rel_tol=1.0e-9, abs_tol=1.0e-15):
                return False
            values[index] = si_val
            return True

        _commit_pmx_record_edit(bpy.context, _mutate)

    return _get, _set


class PPF_PG_PmxJointInlineEditor(bpy.types.PropertyGroup):
    error: StringProperty(default='', options={'SKIP_SAVE'})


for _field, _, _, _spring_field, _, _spring_scale, _damping_field, _, _damping_scale in _PMX_FIELDS:
    for _index, _axis in enumerate('xyz'):
        _prefix = f'{_field}_{_axis}'
        _m_get, _m_set = _make_pmx_mode_accessors(_field, _axis)
        PPF_PG_PmxJointInlineEditor.__annotations__[_prefix + '_mode'] = EnumProperty(
            items=_PMX_AXIS_MODES, get=_m_get, set=_m_set, options={'SKIP_SAVE'},
        )
        for _which in ('lower', 'upper'):
            _b_get, _b_set = _make_pmx_bound_accessors(_field, _axis, _which)
            PPF_PG_PmxJointInlineEditor.__annotations__[f'{_prefix}_{_which}'] = FloatProperty(
                precision=4, step=1, get=_b_get, set=_b_set, options={'SKIP_SAVE'},
            )
        _s_get, _s_set = _make_pmx_vec_accessors(_spring_field, _index, _spring_scale)
        PPF_PG_PmxJointInlineEditor.__annotations__[_prefix + '_spring'] = FloatProperty(
            min=0.0, precision=3, step=1, get=_s_get, set=_s_set, options={'SKIP_SAVE'},
        )
        _d_get, _d_set = _make_pmx_vec_accessors(_damping_field, _index, _damping_scale)
        PPF_PG_PmxJointInlineEditor.__annotations__[_prefix + '_damping'] = FloatProperty(
            min=0.0, precision=3, step=1, get=_d_get, set=_d_set, options={'SKIP_SAVE'},
        )


# Elements of arm['s1_mmd_joints_v1'] can be authored manually without a PMX
# import.  Keep the same encoded frame math as the PMX importer so solver
# export sees exactly one canonical coordinate convention.
def _mmd_frame(matrix):
    if abs(matrix.to_3x3().determinant()) < 1.0e-12:
        raise ValueError('MMD transform is singular')
    return Matrix.Translation(matrix.translation) @ matrix.to_quaternion().to_matrix().to_4x4()


def _mmd_local_joint_frame(proxy, world):
    if proxy is None:
        raise ValueError('缺少刚体代理')
    local = _mmd_frame(proxy.matrix_world).inverted() @ world
    translation = [float(value) for value in local.translation]
    quaternion = [float(value) for value in local.to_quaternion()]
    if not all(math.isfinite(value) for value in (*translation, *quaternion)):
        raise ValueError('MMD 关节坐标系包含非有限数值')
    return {'translation_m': translation, 'quaternion_wxyz': quaternion}


def _joint_entering_pose(context):
    """Allow MMD joint authoring from EDIT_ARMATURE; restore caller selection."""
    arm = active_armature(context)
    if arm is None:
        raise ValueError('请先选择一个骨架')
    original = context.mode
    edit_selection = None
    if original == 'EDIT_ARMATURE':
        eb = arm.data.edit_bones
        names = [b.name for b in eb if b.select]
        active = eb.active.name if eb.active else None
        edit_selection = (names, active)
        bpy.ops.object.mode_set(mode='POSE')
        for pb in arm.pose.bones:
            from ..core.compat import set_pose_bone_selected
            set_pose_bone_selected(pb, pb.name in names)
        arm.data.bones.active = arm.data.bones.get(active) if active else None
    return arm, original, edit_selection


def _joint_restore_authoring(context, arm, original, edit_selection):
    if original != 'EDIT_ARMATURE' or context.object is not arm:
        return
    try:
        if context.mode != 'EDIT_ARMATURE':
            bpy.ops.object.mode_set(mode='EDIT')
        if edit_selection is not None:
            names, active = edit_selection
            for eb in arm.data.edit_bones:
                eb.select = eb.name in names
            arm.data.edit_bones.active = arm.data.edit_bones.get(active) if active else None
    except (ReferenceError, RuntimeError):
        pass


def _invalidate_pmx_after_joint_edit():
    _PMX_ROWS_CACHE['raw'] = None
    _PMX_ROWS_CACHE['rows'] = None
    _PMX_ROWS_CACHE['by_body'] = None
    _invalidate_pmx_ui_caches()


_UNSET = object()


def _write_mmd_joint_rows(context, arm, rows, old_json, old_sources, new_sources=_UNSET, restore_settings=()):
    """Commit arm joint JSON with the same transfer/rollback contract as edits."""
    from ..core.single_bake_restore import invalidate
    communicator = None
    try:
        from ..core.bone_geometry_edit import preflight
        communicator = preflight(context)
        arm['s1_mmd_joints_v1'] = json.dumps(rows, ensure_ascii=False)
        if new_sources is not _UNSET:
            if new_sources is None:
                if 's1_mmd_joint_sources_v1' in arm:
                    del arm['s1_mmd_joint_sources_v1']
            else:
                arm['s1_mmd_joint_sources_v1'] = new_sources
        _invalidate_pmx_after_joint_edit()
        invalidate(context.scene)
        communicator.bone_physical_body_changed()
    except Exception:
        if old_json is None:
            if 's1_mmd_joints_v1' in arm:
                del arm['s1_mmd_joints_v1']
        else:
            arm['s1_mmd_joints_v1'] = old_json
        if old_sources is None:
            if 's1_mmd_joint_sources_v1' in arm:
                del arm['s1_mmd_joint_sources_v1']
        else:
            arm['s1_mmd_joint_sources_v1'] = old_sources
        for settings, old_mode, old_flag in restore_settings:
            try:
                settings.joint_control_mode = old_mode
                settings.pmx_parent_joint_enabled = old_flag
            except (ReferenceError, AttributeError, TypeError):
                pass
        _invalidate_pmx_after_joint_edit()
        raise


def _draw_mmd_joint_create_row(layout, context, arm, bone):
    row = layout.row(align=True)
    row.enabled = bool(arm is not None and arm.is_editable
                       and context.mode in {'OBJECT', 'POSE', 'EDIT_ARMATURE'})
    if bone is None:
        row.enabled = False
    parent_op = row.operator('s1_ppf.mmd_joint_create', text='+ 父子关节', icon='ADD')
    parent_op.mode = 'PARENT'
    cross_op = row.operator('s1_ppf.mmd_joint_create', text='+ 跨链/两骨关节', icon='LINKED')
    cross_op.mode = 'SELECTED_PAIR'
    return row


_PMX_LIST_PAGE_SIZE = 6


def _pmx_list_page_info(page, total):
    pages = max(1, (int(total) + _PMX_LIST_PAGE_SIZE - 1) // _PMX_LIST_PAGE_SIZE)
    try:
        page = int(page)
    except (TypeError, ValueError):
        page = 0
    return max(0, min(page, pages - 1)), pages


def _sync_pmx_list_page(wm, arm, bone, joint_uuid):
    if wm is None or arm is None or bone is None or joint_uuid is None:
        return
    try:
        rows = _read_rows(arm.get('s1_mmd_joints_v1', '[]'))
        connections = _pmx_connections(arm, bone, rows)
        index = next((i for i, item in enumerate(connections)
                      if item[3]['joint_uuid'] == joint_uuid), -1)
        if index >= 0 and hasattr(wm, 's1_pmx_list_page'):
            wm.s1_pmx_list_page = index // _PMX_LIST_PAGE_SIZE
    except (AttributeError, KeyError, TypeError, ValueError, ReferenceError):
        pass


def _clamp_pmx_list_page(wm, arm, bone):
    if wm is None or arm is None or bone is None:
        return
    try:
        rows = _read_rows(arm.get('s1_mmd_joints_v1', '[]'))
        count = len(_pmx_connections(arm, bone, rows))
        page, _pages = _pmx_list_page_info(getattr(wm, 's1_pmx_list_page', 0), count)
        if hasattr(wm, 's1_pmx_list_page') and wm.s1_pmx_list_page != page:
            wm.s1_pmx_list_page = page
    except (AttributeError, KeyError, TypeError, ValueError, ReferenceError):
        pass


def _draw_no_mmd_joint(layout, context, arm, bone):
    display = getattr(context.scene, 's1_bone_display', None)
    if display is not None and getattr(display, 'mmd_joint_list_view', False):
        list_box = layout.box()
        list_box.label(text='当前骨骼 MMD 约束（0 条）', icon='CONSTRAINT_BONE')
        list_box.label(text='当前骨骼尚无 MMD 关节记录', icon='INFO')
        return _draw_mmd_joint_create_row(layout, context, arm, bone)
    layout.label(text='当前骨骼尚无 MMD 关节记录', icon='INFO')
    layout.label(text='可创建父子或跨链/任意两骨的自定义 6-DOF 关节（父子默认位移锁定，跨链默认位移限位 ±0.01m、弹簧 100 N/m、转动自由）', icon='INFO')
    return _draw_mmd_joint_create_row(layout, context, arm, bone)


def _draw_pmx_connection(layout, context, arm, bone):
    raw = arm.get('s1_mmd_joints_v1', '[]')
    selected = context.window_manager.s1_display_pmx_joint
    s = bone.s1_bone_physics
    try:
        neighbor_sig = _pmx_neighbor_state_signature(arm, bone, raw)
    except (AttributeError, KeyError, TypeError, ValueError):
        neighbor_sig = ()
    draw_key = (
        arm.as_pointer(),
        bone.name,
        s.body_uuid,
        bool(s.enabled),
        s.proxy.as_pointer() if s.proxy is not None else 0,
        getattr(s, 'joint_control_mode', 'NATIVE'),
        s.physical_model,
        bool(s.pmx_parent_joint_enabled),
        selected,
        neighbor_sig,
        raw,
    )
    if _PMX_DRAW_CACHE['key'] == draw_key:
        conn_count = _PMX_DRAW_CACHE['connections']
        label = _PMX_DRAW_CACHE['label']
        record = _PMX_DRAW_CACHE['record']
        items = _PMX_DRAW_CACHE.get('items', ())
        has_parent = bool(_PMX_DRAW_CACHE.get('has_parent', False))
        if conn_count == -1:
            _PMX_BOUND_TARGET.update(arm_ptr=0, bone_name='', body_uuid='', joint_uuid='')
            layout.label(text='导入的 PMX 关节记录无效', icon='ERROR')
            return
        if conn_count == 0:
            _PMX_BOUND_TARGET.update(arm_ptr=0, bone_name='', body_uuid='', joint_uuid='')
            _draw_no_mmd_joint(layout, context, arm, bone)
            return
        _PMX_BOUND_TARGET.update(
            arm_ptr=arm.as_pointer(),
            bone_name=bone.name,
            body_uuid=s.body_uuid,
            joint_uuid=record['joint_uuid'],
        )
    else:
        try:
            connections = _pmx_connections(arm, bone, _cached_read_pmx_rows(raw))
            if not connections:
                _PMX_DRAW_CACHE.update(key=draw_key, connections=0, label=None, record=None, has_parent=False, items=())
                _PMX_BOUND_TARGET.update(arm_ptr=0, bone_name='', body_uuid='', joint_uuid='')
                _draw_no_mmd_joint(layout, context, arm, bone)
                return
            connection = next((item for item in connections if item[3]['joint_uuid'] == selected), connections[0])
            record = connection[3]
            list(_pmx_parameters(record))
            items = tuple((item[3]['joint_uuid'], item[0], _pmx_connection_label(arm, item, bone))
                          for item in connections)
            label = next((item_label for item_uuid, _order, item_label in items
                          if item_uuid == record['joint_uuid']), items[0][2])
            conn_count = len(connections)
            has_parent = any(item[0] == 0 for item in connections)
            _PMX_DRAW_CACHE.update(key=draw_key, connections=conn_count, label=label, record=record,
                                   has_parent=has_parent, items=items)
            _PMX_INLINE_CACHE['key'] = draw_key
            _PMX_INLINE_CACHE['record'] = record
            _PMX_BOUND_TARGET.update(
                arm_ptr=arm.as_pointer(),
                bone_name=bone.name,
                body_uuid=s.body_uuid,
                joint_uuid=record['joint_uuid'],
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            _PMX_DRAW_CACHE.update(key=draw_key, connections=-1, label=None, record=None, has_parent=False, items=())
            _PMX_BOUND_TARGET.update(arm_ptr=0, bone_name='', body_uuid='', joint_uuid='')
            layout.label(text='导入的 PMX 关节记录无效', icon='ERROR')
            return
    list_view = bool(getattr(context.scene.s1_bone_display, 'mmd_joint_list_view', False))
    if list_view:
        list_box = layout.box()
        title = list_box.row(align=True)
        title.label(text=f'当前骨骼 MMD 约束（{conn_count} 条）', icon='CONSTRAINT_BONE')
        page, pages = _pmx_list_page_info(getattr(context.window_manager, 's1_pmx_list_page', 0), conn_count)
        if conn_count > _PMX_LIST_PAGE_SIZE:
            prev = title.operator('s1_ppf.pmx_list_page', text='', icon='TRIA_LEFT')
            prev.action = 'PREV'
            prev.page = page
            title.label(text=f'{page + 1}/{pages}', translate=False)
            nxt = title.operator('s1_ppf.pmx_list_page', text='', icon='TRIA_RIGHT')
            nxt.action = 'NEXT'
            nxt.page = page
        active_jid = record['joint_uuid']
        start = page * _PMX_LIST_PAGE_SIZE
        for jid, order, item_label in items[start:start + _PMX_LIST_PAGE_SIZE]:
            row = list_box.row(align=True)
            select_op = row.operator(
                's1_ppf.pmx_connection_select',
                text=item_label,
                translate=False,
                icon='CONSTRAINT_BONE' if order in (0, 1) else 'LINKED',
                depress=(jid == active_jid),
            )
            select_op.joint_id = jid
            delete_op = row.operator('s1_ppf.mmd_joint_delete', text='', icon='TRASH', emboss=False)
            delete_op.joint_uuid = jid
    else:
        title = layout.row(align=True)
        if conn_count > 1:
            title.menu('S1_PPF_MT_pmx_connection', text=label, translate=False)
        else:
            title.label(text=label, translate=False)
        op = title.operator('s1_ppf.mmd_joint_delete', text='删除此 MMD 关节', icon='TRASH')
        op.joint_uuid = record['joint_uuid']
    _draw_mmd_joint_create_row(layout, context, arm, bone)
    if list_view:
        layout.label(text=f'正在编辑：{label}', translate=False)
    editor = getattr(context.window_manager, 's1_pmx_joint_editor', None)
    if editor is None:
        return
    if editor.error:
        layout.label(text=editor.error, icon='ERROR', translate=False)
    editable = layout.column(align=True)
    editable.enabled = context.mode in {'OBJECT', 'POSE', 'EDIT_ARMATURE'} and bool(arm.is_editable)
    for field, label_text, unit, _spring_field, spring_unit, _spring_scale, _damping_field, damping_unit, _damping_scale in _PMX_FIELDS:
        box = editable.box()
        box.label(
            text=f'{iface(label_text)} ({unit}) · {iface("弹簧")} ({spring_unit}) · {iface("阻尼")} ({damping_unit})',
            translate=False,
        )
        for axis in 'xyz':
            prefix = f'{field}_{axis}'
            mode = record[field][axis]['mode']
            row1 = box.row(align=True)
            row1.prop(editor, prefix + '_mode', text=axis.upper())
            if mode != 'free':
                row1.prop(editor, prefix + '_lower', text='锁定值' if mode == 'locked' else '下限')
            if mode == 'limited':
                row1.prop(editor, prefix + '_upper', text='上限')
            row2 = box.row(align=True)
            row2.prop(editor, prefix + '_spring', text='弹簧')
            row2.prop(editor, prefix + '_damping', text='阻尼')


class PPF_OT_MmdJointCreate(bpy.types.Operator):
    bl_idname = 's1_ppf.mmd_joint_create'
    bl_label = '创建自定义 MMD 关节'
    bl_description = '创建自定义 6-DOF MMD 关节'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def description(cls, context, properties):
        mode = getattr(properties, 'mode', None) if properties is not None else None
        if mode in {'SELECTED_PAIR', 'SELECTED_CHAIN_CROSS', 'CROSS'}:
            return iface('在选中骨骼之间创建跨链/两骨 6-DOF MMD 关节：选中 2 根直接连接；多选时将活动骨分别连接到其余选中骨（默认位移限位 ±0.01 m、线性弹簧 100 N/m、转动自由，可在下方逐轴调整）')
        return iface('为选中骨骼创建连接到各自父骨骼刚体代理的 6-DOF MMD 关节（默认位移锁定、转动自由，可在下方逐轴调整）')

    mode: EnumProperty(
        name='创建方式',
        items=(
            ('PARENT', '父子关节', '给选中骨骼创建连接各自父刚体代理的 MMD 关节'),
            ('SELECTED_PAIR', '跨链/两骨关节', '在两骨之间创建 MMD 关节；选中2根连 A-B，多选将活动骨连到其余各骨'),
        ),
        default='PARENT',
    )

    @classmethod
    def poll(cls, context):
        arm = active_armature(context)
        return bool(arm is not None and arm.is_editable and context.mode in {'OBJECT', 'POSE', 'EDIT_ARMATURE'})

    def execute(self, context):
        from ..core.encoder.pmx_joints import normalize_pmx_joint_record, _body_pair
        from ..ops.bone_proxy import selected_bones
        arm = original = edit_selection = None
        try:
            arm, original, edit_selection = _joint_entering_pose(context)
            if original == 'EDIT_ARMATURE' and edit_selection is not None:
                edit_names, edit_active = edit_selection
                bones = [arm.data.bones[name] for name in edit_names if name in arm.data.bones]
                if not bones and edit_active and edit_active in arm.data.bones:
                    bones = [arm.data.bones[edit_active]]
                if not bones:
                    raise ValueError('请先在编辑模式选中骨骼')
            else:
                try:
                    _arm, bones = selected_bones(context)
                except ValueError:
                    active = arm.data.bones.active
                    if active is None:
                        raise
                    bones = [active]
            raw = arm.get('s1_mmd_joints_v1', '[]')
            old_json = arm.get('s1_mmd_joints_v1')
            rows = _read_rows(raw)
            old_sources = arm.get('s1_mmd_joint_sources_v1')
            old_sources_copy = dict(old_sources.items()) if old_sources is not None else None
            existing_pairs = set()
            for row in rows:
                pair = _body_pair(row)
                if len(pair) == 2:
                    existing_pairs.add(pair)
            targets = []
            skipped = []
            seen_targets = set()
            active_name = arm.data.bones.active.name if arm.data.bones.active else ''
            if self.mode in {'SELECTED_PAIR', 'SELECTED_CHAIN_CROSS', 'CROSS'}:
                selected_unique = []
                for bone in bones:
                    if bone.name not in seen_targets:
                        seen_targets.add(bone.name)
                        selected_unique.append(bone)
                if len(selected_unique) < 2:
                    raise ValueError('请选中至少 2 根刚体骨骼以创建跨链/两骨关节；多选时把活动骨分别连接到其余选中骨')
                active_bone_now = arm.data.bones.active
                if len(selected_unique) == 2:
                    if active_bone_now is not None and active_bone_now in selected_unique:
                        center = active_bone_now
                        other = selected_unique[0] if selected_unique[1] == active_bone_now else selected_unique[1]
                    else:
                        center, other = selected_unique[0], selected_unique[1]
                    pairs = [(center, other)]
                else:
                    if active_bone_now is not None and active_bone_now in selected_unique:
                        center = active_bone_now
                        others = [bone for bone in selected_unique if bone != center]
                    else:
                        center = selected_unique[0]
                        others = selected_unique[1:]
                    pairs = [(center, other) for other in others]
                for bone_a, bone_b in pairs:
                    if bone_a == bone_b or bone_a.name == bone_b.name:
                        skipped.append(f'{bone_a.name} ↔ {bone_b.name}：同一骨骼')
                        continue
                    sa, sb = bone_a.s1_bone_physics, bone_b.s1_bone_physics
                    label = f'{bone_a.name} ↔ {bone_b.name}'
                    if sa.proxy is None:
                        skipped.append(f'{label}：{bone_a.name} 无刚体代理')
                        continue
                    if sb.proxy is None:
                        skipped.append(f'{label}：{bone_b.name} 无刚体代理')
                        continue
                    if not sa.enabled or not sb.enabled:
                        skipped.append(f'{label}：代理未启用')
                        continue
                    if sa.physical_model != 'RIGID' or sb.physical_model != 'RIGID':
                        skipped.append(f'{label}：仅支持 RIGID 代理')
                        continue
                    if not arm.s1_armature_uuid or not sa.body_uuid or not sb.body_uuid:
                        skipped.append(f'{label}：缺少绑定 UUID，请先更新代理')
                        continue
                    if sa.body_uuid == sb.body_uuid:
                        skipped.append(f'{label}：两骨共享刚体 UUID')
                        continue
                    pair = frozenset((sa.body_uuid, sb.body_uuid))
                    if pair in existing_pairs:
                        skipped.append(f'{label}：已有相同 MMD 关节')
                        continue
                    center_world = (sa.proxy.matrix_world.translation + sb.proxy.matrix_world.translation) * 0.5
                    frame_bone = bone_a if (active_bone_now is not None and bone_a.name == active_bone_now.name) else (
                        bone_b if (active_bone_now is not None and bone_b.name == active_bone_now.name) else bone_a)
                    frame_bone_world = arm.matrix_world @ frame_bone.matrix_local
                    world = Matrix.Translation(center_world) @ frame_bone_world.to_quaternion().to_matrix().to_4x4()
                    record = {
                        'joint_uuid': str(uuid.uuid4()),
                        'body_a_uuid': sa.body_uuid,
                        'body_b_uuid': sb.body_uuid,
                        'frame_a': _mmd_local_joint_frame(sa.proxy, world),
                        'frame_b': _mmd_local_joint_frame(sb.proxy, world),
                        'translation': {axis: {'mode': 'limited', 'lower': -0.01, 'upper': 0.01} for axis in 'xyz'},
                        'rotation': {axis: {'mode': 'free'} for axis in 'xyz'},
                        'linear_spring_N_per_m': [100.0, 100.0, 100.0],
                        'angular_spring_Nm_per_rad': [0.0, 0.0, 0.0],
                        'linear_damping_Ns_per_m': [0.0, 0.0, 0.0],
                        'angular_damping_Nms_per_rad': [0.0, 0.0, 0.0],
                    }
                    normalize_pmx_joint_record(record)
                    targets.append((bone_a, bone_b, sa, sb, record, 'CROSS'))
                    existing_pairs.add(pair)
            else:
                for bone in bones:
                    if bone.name in seen_targets:
                        continue
                    seen_targets.add(bone.name)
                    parent = bone.parent
                    if parent is None:
                        skipped.append(f'{bone.name}：无父骨骼')
                        continue
                    s, ps = bone.s1_bone_physics, parent.s1_bone_physics
                    if s.proxy is None:
                        skipped.append(f'{bone.name}：无刚体代理')
                        continue
                    if ps.proxy is None:
                        skipped.append(f'{bone.name}：父骨骼无刚体代理')
                        continue
                    if not s.enabled:
                        skipped.append(f'{bone.name}：代理未启用')
                        continue
                    if not ps.enabled:
                        skipped.append(f'{bone.name}：父代理未启用')
                        continue
                    if s.physical_model != 'RIGID' or ps.physical_model != 'RIGID':
                        skipped.append(f'{bone.name}：仅支持 RIGID 代理')
                        continue
                    if not arm.s1_armature_uuid or not s.body_uuid or not ps.body_uuid:
                        skipped.append(f'{bone.name}：缺少绑定 UUID，请先更新代理')
                        continue
                    if s.body_uuid == ps.body_uuid:
                        skipped.append(f'{bone.name}：与父骨骼共享刚体 UUID')
                        continue
                    pair = frozenset((ps.body_uuid, s.body_uuid))
                    if pair in existing_pairs:
                        skipped.append(f'{bone.name}：已有父骨 MMD 关节')
                        continue
                    world = arm.matrix_world @ bone.matrix_local
                    record = {
                        'joint_uuid': str(uuid.uuid4()),
                        'body_a_uuid': ps.body_uuid,
                        'body_b_uuid': s.body_uuid,
                        'frame_a': _mmd_local_joint_frame(ps.proxy, world),
                        'frame_b': _mmd_local_joint_frame(s.proxy, world),
                        'translation': {axis: {'mode': 'locked', 'value': 0.0} for axis in 'xyz'},
                        'rotation': {axis: {'mode': 'free'} for axis in 'xyz'},
                        'linear_spring_N_per_m': [0.0, 0.0, 0.0],
                        'angular_spring_Nm_per_rad': [0.0, 0.0, 0.0],
                        'linear_damping_Ns_per_m': [0.0, 0.0, 0.0],
                        'angular_damping_Nms_per_rad': [0.0, 0.0, 0.0],
                    }
                    normalize_pmx_joint_record(record)
                    targets.append((bone, parent, s, ps, record, 'PARENT'))
                    existing_pairs.add(pair)
            if not targets:
                detail = '；'.join(skipped[:5]) + ('…' if len(skipped) > 5 else '')
                self.report({'WARNING'}, iface('未创建 MMD 关节') + ('：' + detail if detail else ''))
                return {'CANCELLED'}
            restore_map = {}
            for _bone, _other, s, ps, _record, _kind in targets:
                for settings in (s, ps):
                    key = settings.as_pointer()
                    if key not in restore_map:
                        restore_map[key] = (settings, settings.joint_control_mode, bool(settings.pmx_parent_joint_enabled))
            rows = list(rows) + [entry[4] for entry in targets]
            for _bone, _other, s, ps, _record, kind in targets:
                if s.joint_control_mode != 'MMD':
                    s.joint_control_mode = 'MMD'
                if kind == 'PARENT' and not s.pmx_parent_joint_enabled:
                    s.pmx_parent_joint_enabled = True
                if ps.joint_control_mode != 'MMD':
                    ps.joint_control_mode = 'MMD'
            _write_mmd_joint_rows(context, arm, rows, old_json, old_sources_copy, restore_settings=tuple(restore_map.values()))
            chosen = next((entry[4]['joint_uuid'] for entry in targets if entry[0].name == active_name), None)
            if chosen is None:
                chosen = next((entry[4]['joint_uuid'] for entry in targets
                               if entry[5] == 'CROSS' and (entry[0].name == active_name or entry[1].name == active_name)),
                              targets[0][4]['joint_uuid'])
            context.window_manager.s1_display_pmx_joint = chosen
            _invalidate_pmx_ui_caches()
            page_bone = None
            try:
                page_bone = arm.data.bones.active or (arm.data.bones.get(active_name) if active_name else None)
            except (AttributeError, ReferenceError):
                page_bone = None
            _sync_pmx_list_page(context.window_manager, arm, page_bone, chosen)
            detail = f'已创建 {len(targets)} 个自定义 MMD 关节'
            if skipped:
                detail += f'；跳过 {len(skipped)} 根（' + '；'.join(skipped[:3]) + ('…' if len(skipped) > 3 else '') + '）'
            self.report({'WARNING'} if skipped else {'INFO'}, iface(detail))
            return {'FINISHED'}
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            self.report({'ERROR'}, iface(str(exc)))
            return {'CANCELLED'}
        finally:
            if arm is not None:
                _joint_restore_authoring(context, arm, original, edit_selection)


class PPF_OT_MmdJointDelete(bpy.types.Operator):
    bl_idname = 's1_ppf.mmd_joint_delete'
    bl_label = '删除此 MMD 关节'
    bl_description = '从骨架 MMD 关节记录中删除当前显示的关节；可撤销'
    bl_options = {'REGISTER', 'UNDO'}

    joint_uuid: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return PPF_OT_MmdJointCreate.poll(context)

    def execute(self, context):
        from ..core.encoder.pmx_joints import _body_pair
        arm = original = edit_selection = None
        try:
            arm, original, edit_selection = _joint_entering_pose(context)
            bone = active_bone(context)
            if bone is None:
                raise ValueError('请先选择骨骼')
            raw = arm.get('s1_mmd_joints_v1', '[]')
            old_json = arm.get('s1_mmd_joints_v1')
            rows = _read_rows(raw)
            target_uuid = self.joint_uuid
            if not target_uuid:
                s = bone.s1_bone_physics
                if (_PMX_BOUND_TARGET['arm_ptr'] == arm.as_pointer()
                        and _PMX_BOUND_TARGET['bone_name'] == bone.name
                        and _PMX_BOUND_TARGET['body_uuid'] == s.body_uuid
                        and _PMX_BOUND_TARGET['joint_uuid']):
                    target_uuid = _PMX_BOUND_TARGET['joint_uuid']
            if not target_uuid:
                connections = _pmx_connections(arm, bone, rows)
                if len(connections) == 1:
                    target_uuid = connections[0][3]['joint_uuid']
            if not target_uuid:
                raise ValueError('当前骨骼没有可删除的 MMD 关节')
            matches = [index for index, row in enumerate(rows) if row.get('joint_uuid') == target_uuid]
            if len(matches) != 1:
                raise ValueError('目标 MMD 关节不存在或 UUID 重复')
            rows = [row for index, row in enumerate(rows) if index != matches[0]]
            old_sources = arm.get('s1_mmd_joint_sources_v1')
            if old_sources is not None:
                old_sources_copy = dict(old_sources.items())
                remaining = {key: value for key, value in old_sources_copy.items() if key != target_uuid}
                new_sources = remaining if remaining else None
            else:
                old_sources_copy = None
                new_sources = _UNSET
            _write_mmd_joint_rows(context, arm, rows, old_json, old_sources_copy, new_sources=new_sources)
            if getattr(context.window_manager, 's1_display_pmx_joint', '') == target_uuid:
                context.window_manager.s1_display_pmx_joint = ''
            _invalidate_pmx_ui_caches()
            _clamp_pmx_list_page(context.window_manager, arm, arm.data.bones.get(bone.name))
            self.report({'INFO'}, iface('已删除 MMD 关节'))
            return {'FINISHED'}
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            self.report({'ERROR'}, iface(str(exc)))
            return {'CANCELLED'}
        finally:
            if arm is not None:
                _joint_restore_authoring(context, arm, original, edit_selection)


class PPF_OT_PmxConnectionSelect(bpy.types.Operator):
    bl_idname = 's1_ppf.pmx_connection_select'
    bl_label = '选择 PMX 连接'
    bl_description = '切换当前骨骼正在编辑的 MMD 关节；下方 6-DOF 参数面板立即改为显示所选关节'

    joint_id: StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        context.window_manager.s1_display_pmx_joint = self.joint_id
        _invalidate_pmx_ui_caches()
        arm, bone = active_armature(context), active_bone(context)
        if arm is not None and bone is not None:
            _PMX_BOUND_TARGET.update(
                arm_ptr=arm.as_pointer(),
                bone_name=bone.name,
                body_uuid=bone.s1_bone_physics.body_uuid,
                joint_uuid=self.joint_id,
            )
            _sync_pmx_list_page(context.window_manager, arm, bone, self.joint_id)
        editor = getattr(context.window_manager, 's1_pmx_joint_editor', None)
        if editor is not None and editor.error:
            editor.error = ''
        return {'FINISHED'}


class PPF_OT_PmxListPage(bpy.types.Operator):
    bl_idname = 's1_ppf.pmx_list_page'
    bl_label = '翻页 MMD 约束列表'
    bl_description = '切换当前骨骼 MMD 约束列表的显示页'

    action: EnumProperty(
        name='翻页方式',
        items=(
            ('PREV', '上一页', '显示上一页 MMD 约束'),
            ('NEXT', '下一页', '显示下一页 MMD 约束'),
            ('FIRST', '首页', '显示第一页 MMD 约束'),
            ('LAST', '末页', '显示最后一页 MMD 约束'),
        ),
        default='NEXT',
    )
    page: IntProperty(name='目标页', default=-1, min=-1, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return PPF_OT_MmdJointCreate.poll(context)

    def execute(self, context):
        arm, bone = active_armature(context), active_bone(context)
        if arm is None or bone is None:
            return {'CANCELLED'}
        wm = context.window_manager
        try:
            rows = _read_rows(arm.get('s1_mmd_joints_v1', '[]'))
            total = len(_pmx_connections(arm, bone, rows))
            current, pages = _pmx_list_page_info(getattr(wm, 's1_pmx_list_page', 0), total)
            if self.page >= 0:
                target = self.page
            elif self.action == 'PREV':
                target = current - 1
            elif self.action == 'NEXT':
                target = current + 1
            elif self.action == 'FIRST':
                target = 0
            else:
                target = pages - 1
            target, _pages = _pmx_list_page_info(target, total)
            wm.s1_pmx_list_page = target
            return {'FINISHED'}
        except (AttributeError, KeyError, TypeError, ValueError, ReferenceError):
            return {'CANCELLED'}


class PPF_MT_PmxConnection(bpy.types.Menu):
    bl_idname = 'S1_PPF_MT_pmx_connection'
    bl_label = '选择 PMX 连接'

    def draw(self, context):
        arm, bone = active_armature(context), active_bone(context)
        if arm is None or bone is None:
            return
        try:
            connections = _pmx_connections(arm, bone, _read_rows(arm.get('s1_mmd_joints_v1', '[]')))
            for connection in connections:
                op = self.layout.operator('s1_ppf.pmx_connection_select',
                                          text=_pmx_connection_label(arm, connection, bone), translate=False)
                op.joint_id = connection[3]['joint_uuid']
        except (AttributeError, KeyError, TypeError, ValueError):
            self.layout.label(text='导入的 PMX 关节记录无效', icon='ERROR')


class PPF_OT_PmxJointParameters(bpy.types.Operator):
    bl_idname = 's1_ppf.pmx_joint_parameters'
    bl_label = '编辑当前 PMX 关节'
    bl_options = {'UNDO'}

    joint_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def _target(self, context):
        arm, bone = active_armature(context), active_bone(context)
        if arm is None or bone is None or context.mode not in {'OBJECT', 'POSE', 'EDIT_ARMATURE'} or not arm.is_editable:
            raise ValueError('当前骨骼无法编辑 PMX 关节')
        rows = _read_rows(arm.get('s1_mmd_joints_v1', '[]'))
        joints = [item[3] for item in _pmx_connections(arm, bone, rows) if item[3]['joint_uuid'] == self.joint_id]
        if len(joints) != 1:
            raise ValueError('当前 PMX 关节已变更')
        return arm, bone, rows, joints[0]

    def invoke(self, context, event):
        try:
            arm, bone, _, record = self._target(context)
            self._owner = (arm.as_pointer(), bone.s1_bone_physics.body_uuid, record)
            self._initial = {}
            for field, _, _, _, axis, mode, lower, upper, spring, damping in _pmx_parameters(record):
                prefix = f'{field}_{axis}'
                for attr, value in (('mode', mode), ('lower', lower), ('upper', upper), ('spring', spring), ('damping', damping)):
                    name = f'{prefix}_{attr}'
                    setattr(self, name, value)
                    self._initial[name] = getattr(self, name)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            self.report({'ERROR'}, iface(str(error)))
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=640)

    def draw(self, context):
        for field, label, unit, _, spring_unit, _spring_scale, _, damping_unit, _damping_scale in _PMX_FIELDS:
            self.layout.label(text=f'{iface(label)} ({unit}) · {iface("弹簧")} ({spring_unit}) · {iface("阻尼")} ({damping_unit})', translate=False)
            for axis in 'xyz':
                prefix = f'{field}_{axis}'
                mode = getattr(self, prefix + '_mode')
                row = self.layout.row(align=True)
                row.prop(self, prefix + '_mode', text=axis.upper())
                if mode != 'free':
                    row.prop(self, prefix + '_lower', text='锁定值' if mode == 'locked' else '下限')
                if mode == 'limited':
                    row.prop(self, prefix + '_upper', text='上限')
                row.prop(self, prefix + '_spring', text='弹簧')
                row.prop(self, prefix + '_damping', text='阻尼')

    def execute(self, context):
        from ..core.bone_geometry_edit import preflight
        from ..core.single_bake_restore import invalidate

        try:
            arm, bone, rows, record = self._target(context)
            if getattr(self, '_owner', None) != (arm.as_pointer(), bone.s1_bone_physics.body_uuid, record):
                raise ValueError('当前 PMX 关节已变更，请重新打开编辑')
            changed = False
            for field, spring_field, damping_field, index, axis, old_mode, old_lower, old_upper, old_spring, old_damping in _pmx_parameters(record):
                prefix = f'{field}_{axis}'
                mode = getattr(self, prefix + '_mode')
                lower, upper, spring, damping = (
                    getattr(self, prefix + '_' + attr)
                    if getattr(self, prefix + '_' + attr) != self._initial[prefix + '_' + attr] else original
                    for attr, original in (('lower', old_lower), ('upper', old_upper), ('spring', old_spring), ('damping', old_damping))
                )
                if not all(math.isfinite(value) for value in (lower, upper, spring, damping)) or spring < 0 or damping < 0:
                    raise ValueError('PMX 限制须为有限数值，弹簧与阻尼须为非负数值')
                if mode == 'limited' and lower >= upper:
                    raise ValueError('PMX 限位下限须小于上限')
                if mode != old_mode or (mode != 'free' and lower != old_lower) or (mode == 'limited' and upper != old_upper):
                    rule = {'mode': mode}
                    if mode == 'locked':
                        rule['value'] = lower
                    elif mode == 'limited':
                        rule.update(lower=lower, upper=upper)
                    record[field][axis] = rule
                    changed = True
                if spring != old_spring:
                    record[spring_field][index] = spring
                    changed = True
                if damping != old_damping:
                    damping_values = record.setdefault(damping_field, [0.0, 0.0, 0.0])
                    damping_values[index] = damping
                    changed = True
            if changed:
                communicator = preflight(context)
                old_json = arm['s1_mmd_joints_v1']
                arm['s1_mmd_joints_v1'] = json.dumps(rows, ensure_ascii=False)
                try:
                    invalidate(context.scene)
                    communicator.bone_physical_body_changed()
                except (RuntimeError, ValueError):
                    arm['s1_mmd_joints_v1'] = old_json
                    raise
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
            self.report({'ERROR'}, iface(str(error)))
            return {'CANCELLED'}
        return {'FINISHED'}


for _field, _, _, _, _, _, _, _, _ in _PMX_FIELDS:
    for _axis in 'xyz':
        _prefix = f'{_field}_{_axis}'
        PPF_OT_PmxJointParameters.__annotations__[_prefix + '_mode'] = EnumProperty(items=_PMX_AXIS_MODES, options={'SKIP_SAVE'})
        for _attr in ('lower', 'upper', 'spring', 'damping'):
            PPF_OT_PmxJointParameters.__annotations__[f'{_prefix}_{_attr}'] = FloatProperty(precision=5, options={'SKIP_SAVE'})


def _draw_collision_filter(layout, settings, context):
    if has_addon_data(context.scene):
        layout.prop(get_addon_data(context.scene).state,
                    'collision_groups_per_armature',
                    text='碰撞组仅在各自骨架内生效')
    from .bone_collision_ui import draw_filter
    draw_filter(layout,context,settings)

def actual_physical_model(context,arm,bone):
    """Only a validated owned group may identify an existing physical body."""
    import time as _time
    from ..ops.bone_proxy import owned_bone_material
    from ..core.bone_proxy_visibility import owned_proxy
    s=bone.s1_bone_physics
    if s.proxy is None:return None,None,'尚未创建'
    scene = context.scene
    key = (
        scene.as_pointer(),
        arm.as_pointer(),
        bone.name,
        s.body_uuid,
        s.group_uuid,
        s.physical_model,
        s.proxy.as_pointer(),
        len(scene.objects),
    )
    now = _time.monotonic()
    playing = bool(getattr(getattr(context, 'screen', None), 'is_animation_playing', False))
    from ..core.bone_selection_parameters import _draw_cache, _group
    draw_cache = _draw_cache(context)
    if _ACTUAL_MODEL_CACHE['key'] == key and (playing or (now - _ACTUAL_MODEL_CACHE['ts']) < 0.25):
        cached_model, cached_group_uuid, cached_label = _ACTUAL_MODEL_CACHE['result']
        if cached_group_uuid and draw_cache is not None:
            cached_group = _group(context, arm, bone)
            if cached_group is None or cached_group.uuid != cached_group_uuid:
                return None, None, '绑定待修复'
        else:
            cached_group = get_group_by_uuid(scene, cached_group_uuid) if cached_group_uuid else None
        return cached_model, cached_group, cached_label
    try:
        if not owned_proxy(scene,arm,bone,s.proxy):
            res = (None,None,'绑定待修复')
            _ACTUAL_MODEL_CACHE.update(key=key, ts=now, result=(None, '', '绑定待修复'))
            return res
        group=_group(context,arm,bone) if draw_cache is not None else owned_bone_material(scene,arm,bone)
    except (ValueError,RuntimeError,ReferenceError):
        _ACTUAL_MODEL_CACHE.update(key=key, ts=now, result=(None, '', '绑定待修复'))
        return None,None,'绑定待修复'
    if group is None:
        _ACTUAL_MODEL_CACHE.update(key=key, ts=now, result=(None, '', '绑定待修复'))
        return None,None,'绑定待修复'
    actual={'PDRD':'RIGID','SOLID':'SOFT'}.get(group.object_type)
    if actual is None or actual!=s.physical_model:
        _ACTUAL_MODEL_CACHE.update(key=key, ts=now, result=(None, '', '绑定类型不一致'))
        return None,None,'绑定类型不一致'
    label = '刚体' if actual=='RIGID' else '软体'
    _ACTUAL_MODEL_CACHE.update(key=key, ts=now, result=(actual, group.uuid, label))
    return actual,group,label


def _selected_physical_model_counts(context, rows):
    """One read-only draw-local inventory for the multi-selection summary.

    Match the strict single-bone presentation gates without resolving the
    same scene, sibling bones and group collection once per selected bone.
    No RNA or result survives this draw; author/write gates are unchanged.
    """
    from collections import Counter
    from ..models.bone_bindings import proxy_parent_armature, armature_data_owner_counts
    from ..models.groups import iterate_object_groups
    scene = context.scene
    scene_objects = tuple(scene.objects)
    scene_objects_by_name = {}
    for obj in scene_objects:
        # Linked objects can share names. Keep Scene.objects.get's first hit.
        scene_objects_by_name.setdefault(obj.name, obj)
    body_counts = Counter(obj.get('_s1_solver_uuid') for obj in scene_objects)
    scene_users = Counter(obj.as_pointer() for candidate in bpy.data.scenes for obj in candidate.objects)
    data_owners = armature_data_owner_counts()
    arm_counts = Counter(getattr(obj, 's1_armature_uuid', '')
                         for obj in scene_objects if obj.type == 'ARMATURE')
    global_arm_counts = Counter(getattr(obj, 's1_armature_uuid', '')
                                for obj in bpy.data.objects if obj.type == 'ARMATURE')
    proxy_counts = Counter(b.s1_bone_physics.proxy.as_pointer()
                           for obj in scene_objects if obj.type == 'ARMATURE'
                           for b in obj.data.bones if b.s1_bone_physics.proxy is not None)
    groups = {}
    for group in iterate_object_groups(scene):
        groups.setdefault(group.uuid, group)  # Same first match as get_group_by_uuid.
    counts = {'RIGID': 0, 'SOFT': 0, None: 0}
    for arm, bone in rows:
        s = bone.s1_bone_physics
        proxy = s.proxy
        actual = None
        try:
            group = groups.get(s.group_uuid) if s.group_uuid else None
            parent_armature = proxy_parent_armature(proxy) if proxy is not None else None
            valid = (proxy is not None and proxy.type == 'MESH'
                     and scene_objects_by_name.get(proxy.name) == proxy
                     and scene_objects_by_name.get(arm.name) == arm
                     and scene_users[proxy.as_pointer()] == 1 and scene_users[arm.as_pointer()] == 1
                     and not arm.library and not arm.data.library and data_owners[arm.data.as_pointer()] == 1
                     and bool(s.body_uuid) and bool(s.bone_uuid) and bool(arm.s1_armature_uuid)
                     and proxy.get('s1_bone_proxy_owned')
                     and proxy.get('_s1_solver_uuid') == s.body_uuid
                     and proxy.get('s1_bone_uuid') == s.bone_uuid
                     and proxy.get('s1_armature_uuid') == arm.s1_armature_uuid
                     and body_counts[s.body_uuid] == 1 and proxy_counts[proxy.as_pointer()] == 1
                     and arm_counts[arm.s1_armature_uuid] == 1
                     and parent_armature in (None, arm)
                     and (parent_armature is not None or global_arm_counts[arm.s1_armature_uuid] == 1)
                     and group is not None and group.active
                     and len(group.assigned_objects) == 1
                     and group.assigned_objects[0].uuid == s.body_uuid)
            if valid:
                model = {'PDRD': 'RIGID', 'SOLID': 'SOFT'}.get(group.object_type)
                if model == s.physical_model:
                    actual = model
        except (AttributeError, ValueError, RuntimeError, ReferenceError):
            pass
        counts[actual] += 1
    return counts


def _draw_actual_physics(layout,context,arm,bone):
    from ..core.bone_selection_parameters import resolve_selected_authors
    model,group,label=actual_physical_model(context,arm,bone)
    layout.label(text='实际物理：'+label,icon='ERROR' if model is None and label!='尚未创建' else 'MOD_PHYSICS')
    rows=resolve_selected_authors(context)
    if len(rows)>1:
        counts=_selected_physical_model_counts(context,rows)
        text=f'选中：刚体 {counts["RIGID"]} · 软体 {counts["SOFT"]}'
        if counts[None]:text+=f' · 未确认 {counts[None]}'
        layout.label(text=text,translate=False)
    return model,group


def _draw_soft_material_choice(layout,context,settings,group):
    from ..models.bone_material_presets import material_preset_matches
    layout.label(text='材质设置 · 柔体代理', icon='MATERIAL')
    from ..core.bone_selection_parameters import resolve_selected_authors
    from ..models.bone_bindings import effective_solid_material
    rows = resolve_selected_authors(context)
    if len(rows) > 1:
        values = [effective_solid_material(bone.s1_bone_physics) for _arm, bone in rows
                  if bone.s1_bone_physics.physical_model == 'SOFT']
        if values and any(value != values[0] for value in values[1:]):
            layout.label(text='所选材质值不同；修改的字段将统一', icon='INFO')
    layout.prop(settings, 'solid_model', text='材料模型')
    layout.prop(settings, 'solid_young_mpa', text='硬度（MPa）')
    layout.prop(settings, 'solid_poisson_ratio', text='泊松比')
    layout.prop(settings, 'solid_deformation_damping', text='变形阻尼（秒）')
    layout.prop(settings,'material_preset',text='待应用软体材质预设')
    matched=material_preset_matches(settings,group)
    text=('本构参数匹配，质量独立设置' if settings.mass_mode=='MASS' else '材质参数匹配所选方案') if matched else '当前参数自定义'
    layout.label(text=text,icon='INFO')
    if active_armature(context) is not None:
        from ..ops.bone_proxy_editor import editor_scope,editor_active
        op=layout.operator('s1_ppf.bone_material_preset_apply',text='应用所选软体材质')
        op.scope=editor_scope(context) if editor_active(context) else 'SELECTED'


def _selected_anchor_curve_active(context, fallback_bone):
    from ..core.bone_selection_parameters import resolve_selected_authors
    from ..models.restoring_curves import canonical_uuid
    from ..ops.restoring_curve_operators import anchor_curve_index
    curves = anchor_curve_index(context.scene)
    if curves is None:
        return False
    enabled, ambiguous = curves
    bones = [bone for _arm, bone in resolve_selected_authors(context)] or [fallback_bone]
    for bone in bones:
        joint_uuid = canonical_uuid(bone.s1_bone_physics.joint_uuid, 'target.joint_uuid')
        if joint_uuid in ambiguous:
            raise ValueError('当前恢复通道重复，不能载入物理刚度')
        if joint_uuid in enabled:
            return True
    return False


def _draw_mmd_one_click(layout, context):
    if has_addon_data(context.scene) and not getattr(get_addon_data(context.scene).state, 'mmd_mode_enabled', False):
        return
    from ..ops.mmd_physics_import import find_mmd_model_in_context
    mmd_root, mmd_arm = find_mmd_model_in_context(context)
    if mmd_root is None or mmd_arm is None:
        return
    one_click = layout.column(align=True)
    one_click.enabled = context.mode in {'POSE', 'OBJECT'}
    one_click.operator_context = 'INVOKE_DEFAULT'
    row = one_click.row(align=True)
    op_mmd_all = row.operator('s1_ppf.import_mmd_physics', text='一键套用整套 MMD 物理', icon='MOD_PHYSICS')
    op_mmd_all.import_mode = 'MMD'
    op_mmd_all.all_mmd_bodies = True
    op_mmd_all.auto_clean_built = True
    op_mmd_all.auto_clamp_mass = True
    op_mmd_all.hide_mmd_sources = True
    op_mmd_all.exempt_initial_overlap = False
    op_native_all = row.operator('s1_ppf.import_mmd_physics', text='一键套用 (PPF约束模式)')
    op_native_all.import_mode = 'NATIVE'
    op_native_all.all_mmd_bodies = True
    op_native_all.auto_clean_built = True
    op_native_all.auto_clamp_mass = True
    op_native_all.hide_mmd_sources = True
    op_native_all.exempt_initial_overlap = False
    if has_addon_data(context.scene):
        one_click.prop(get_addon_data(context.scene).state, 'mmd_exempt_initial_overlap', text='传输时自动豁免 MMD 初始重叠对')
        one_click.prop(get_addon_data(context.scene).state, 'collision_groups_per_armature', text='碰撞组仅在各自骨架内生效')


def _draw_edit_display(layout,context):
    """Keep the GPU surface controls beside E; drawing never changes display RNA."""
    settings=context.scene.s1_bone_display
    row=layout.row(align=True);row.prop(settings,'enabled',text='GPU 总闸');row.prop(settings,'show_joint_axes',text='显示关节轴向')
    row=layout.row(align=True);row.prop(settings,'proxy_enabled',text='显示代理');row.prop(settings,'live_refresh',text='实时刷新')
    controls=layout.column(align=True);controls.enabled=settings.enabled and settings.proxy_enabled
    row=controls.row(align=True);row.prop(settings,'faces',text='表面');row.prop(settings,'edges',text='线框')
    controls.prop(settings,'opacity',text='透明度')
    row=controls.row(align=True);row.prop(settings,'in_front',text='透视');row.prop(settings,'selected_only',text='仅选中')


def _draw_generation(layout,context,settings):
    """Read-only UI: effective defaults come from the mesh producer's resolver."""
    from ..models.proxy_generation import effective_proxy_quality,PROXY_QUALITY_ITEMS
    from ..ops.bone_proxy_editor import editor_scope
    from ..ops.bone_weight_fit import draw_inline_fit
    layout.prop(settings,'shape',text='形状')
    if settings.shape=='CUSTOM':layout.prop(settings,'custom_object',text='源网格')
    else:
        row=layout.row(align=True);row.prop(settings,'proxy_face_mode',text='面');row.prop(settings,'proxy_quality',text='面数')
        quality=effective_proxy_quality(settings)
        labels={item[0]:item[1] for item in PROXY_QUALITY_ITEMS}
        layout.label(text=iface('实际面数：{quality}').format(quality=iface(labels.get(quality,quality))),translate=False)
        if settings.shape in {'CAPSULE','SPHERE'}:layout.prop(settings,'radius',text='半径')
        if settings.shape!='SPHERE':layout.prop(settings,'length_ratio',text='骨长比例')
        draw_inline_fit(layout, context)
        if settings.shape=='BOX':
            row=layout.row(align=True);row.prop(settings,'box_width',text='宽');row.prop(settings,'box_depth',text='深')
    op=layout.operator('s1_ppf.bone_proxy_generate',text='按当前参数更新范围',icon='FILE_REFRESH')
    op.scope=editor_scope(context)
    layout.label(text='替换范围内已有网格；可撤销',icon='INFO')
    if settings.shape=='CUSTOM':
        layout.label(text='自定义网格不适用重算默认尺寸',icon='INFO')
    else:
        op=layout.operator('s1_ppf.bone_proxy_generate',text='重算默认尺寸',icon='LOOP_BACK')
        op.scope=editor_scope(context);op.reset_default_size=True;op.copy_settings=False


def _draw_empty_bone_sections(layout):
    """Keep fold identities available without binding an absent author."""
    empty = layout.column(); empty.enabled = False
    empty.label(text='实际物理：尚未创建')
    empty.label(text='参与骨骼物理  —')
    empty.label(text='自定颜色  —')
    for key, title, closed in (
        ('ppf_bone_essentials', '常用物理参数', False),
        ('ppf_bone_collision', '碰撞组', True),
        ('ppf_bone_simple_limits', '软角度范围', True),
        ('ppf_bone_all_presets', '骨骼预设', True),
    ):
        header, body = layout.panel(key, default_closed=closed)
        header.label(text=title)
        if body:
            if key == 'ppf_bone_essentials':
                empty = body.column(); empty.enabled = False
                empty.label(text='回正力矩（每度）', icon='CONSTRAINT_BONE')
                empty.label(text='无父关节；使用下方根控制', icon='INFO')
                empty.label(text='物理体  —')
                section, generation = body.panel('ppf_bone_simple_generation', default_closed=False)
                section.label(text='代理形状与面数')
                if generation:
                    empty = generation.column(); empty.enabled = False
                    for label in ('范围  —', '形状  —', '面 / 面数  —', '半径  —', '骨长比例  —'):
                        empty.label(text=label)
                    empty.operator('s1_ppf.bone_proxy_generate', text='按当前参数更新范围', icon='FILE_REFRESH')
                    empty.label(text='替换范围内已有网格；可撤销', icon='INFO')
                    empty.operator('s1_ppf.bone_proxy_generate', text='重算默认尺寸', icon='LOOP_BACK')
                empty = body.column(); empty.enabled = False
                empty.label(text='质量  —')
                empty.label(text='初始运动方式  —')
            elif key == 'ppf_bone_all_presets':
                empty = body.column(); empty.enabled = False
                for label in ('来源  —', '骨链  —', '恢复力按质量和惯量自动适配', '应用内容', '关节/恢复 · 材质 · 质量 / 密度'):
                    empty.label(text=label)
                empty.operator('s1_ppf.bone_chain_preset_apply', text='应用预设')
            elif key == 'ppf_bone_collision':
                empty = body.column(); empty.enabled = False
                empty.label(text='启用碰撞组过滤  —')
                empty.label(text='所属组 / 允许组  —')
            else:
                empty = body.column(); empty.enabled = False
                empty.label(text='当前骨骼无适用软关节  —')


class _ForceDisabledLayout:
    """Read-only display wrapper: nested helpers cannot re-enable controls."""
    def __init__(self, layout):
        object.__setattr__(self, '_layout', layout)
    def __setattr__(self, name, value):
        if name == 'enabled':
            value = False
        setattr(self._layout, name, value)
    def __getattr__(self, name):
        member = getattr(self._layout, name)
        if name in {'row', 'column', 'box', 'split', 'grid_flow'}:
            return lambda *args, **kwargs: _ForceDisabledLayout(member(*args, **kwargs))
        if name == 'panel':
            return lambda *args, **kwargs: tuple(
                _ForceDisabledLayout(item) if item is not None else None
                for item in member(*args, **kwargs))
        return member


class _FrozenPropertyLayout:
    """Use live read-only owners while preserving SelectionLayout's presentation."""
    def __init__(self, layout, context):
        object.__setattr__(self, '_layout', layout)
        object.__setattr__(self, '_context', context)

    def __setattr__(self, name, value):
        setattr(self._layout, name, value)

    def __getattr__(self, name):
        member = getattr(self._layout, name)
        if name in {'row', 'column', 'box', 'split', 'grid_flow'}:
            return lambda *args, **kwargs: _FrozenPropertyLayout(member(*args, **kwargs), self._context)
        if name == 'panel':
            return lambda *args, **kwargs: tuple(
                _FrozenPropertyLayout(item, self._context) if item is not None else None
                for item in member(*args, **kwargs))
        if name in {'prop', 'prop_enum'}:
            def prop(owner, field, *args, **kwargs):
                if owner == self._context.window_manager.s1_selection_parameters:
                    from ..core.bone_selection_parameters import _value_owner
                    owner = _value_owner(self._context, field)
                    if owner is None:
                        return None
                return member(owner, field, *args, **kwargs)
            return prop
        return member


class PPF_PT_BonePhysics(bpy.types.Panel):
    @classmethod
    def poll(cls, context):
        from .layout import classic_visible
        return classic_visible(context) and cls.content_poll(context)

    bl_idname = "S1_PPF_PT_BonePhysics"
    bl_label = "骨骼物理"
    bl_order = 11
    bl_ui_units_x = 28
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def content_poll(cls, context):
        return hasattr(context.scene, 's1_bone_display')

    def draw(self, context):
        from ..core.bone_selection_parameters import draw_read_scope
        from . import bone_display_context
        bone_display_context.remember(context)
        frozen = active_armature(context) is None and not (context.object and context.object.get('s1_bone_proxy_owned'))
        display = bone_display_context.resolve(context) if frozen else None
        with draw_read_scope(display or context):
            self._draw_read_contents(display or context, frozen=display is not None, live_context=context)

    def _draw_read_contents(self, context, frozen=False, live_context=None):
        from ..core.bone_selection_parameters import SelectionLayout,active_author,resolve_selected_authors
        from .dynamics.bone_capture import draw_capture_controls
        action_context = live_context if live_context is not None else context
        top = self.layout.column(align=True)
        mmd_mode = False
        if has_addon_data(action_context.scene):
            state = get_addon_data(action_context.scene).state
            mmd_mode = bool(getattr(state, 'mmd_mode_enabled', False))
            row = top.row(align=True)
            row.prop(state, 'mmd_mode_enabled', text='MMD 模式')
        from ..core import encode_progress
        encode_progress.draw_progress_bar(top, scope="bone")
        base = _FrozenPropertyLayout(self.layout, context) if frozen else self.layout
        layout = SelectionLayout(base, context)
        draw_capture_controls(layout, context)
        bone = active_bone(context)
        mesh_edit_proxy = (context.object if context.mode == 'EDIT_MESH'
                           and context.object is not None
                           and context.object.get('s1_bone_proxy_owned') else None)
        mesh_source = active_author(context) if mesh_edit_proxy is not None else None
        mesh_arm = mesh_source[0] if mesh_source is not None else None
        mesh_bone = mesh_source[1] if mesh_source is not None else None
        if active_armature(context) is None and mesh_edit_proxy is None:
            header, editor = layout.panel('ppf_bone_editor_workspace', default_closed=False)
            header.label(text='代理编辑模式', icon='EDITMODE_HLT')
            if editor:
                _draw_edit_display(editor, context)
                if mmd_mode:
                    _draw_mmd_one_click(editor, action_context)
                disabled = editor.column(); disabled.enabled = False
                disabled.label(text='未选骨骼 · 选中 0 · 范围 0', icon='BONE_DATA')
                pair = disabled.row(align=True)
                left = pair.operator('s1_ppf.bone_proxy_editor', text='姿态模式', icon='POSE_HLT')
                left.entry_mode = 'POSE'
                right = pair.operator('s1_ppf.bone_proxy_editor', text='编辑模式', icon='EDITMODE_HLT')
                right.entry_mode = 'EDIT'
                row = disabled.row(align=True)
                op = row.operator('s1_ppf.bone_editor_action', text='添加 / 更新整个骨架', icon='FILE_REFRESH')
                op.action = 'UPDATE'; op.scope = 'ALL'
                row.operator('s1_ppf.bone_rig_duplicate', text='复制骨架与代理', icon='DUPLICATE')
            _draw_empty_bone_sections(layout)
            return
        try:
            selected = resolve_selected_authors(context)
        except ValueError as exc:
            # Reject ambiguous/missing proxy ownership before exposing writers.
            # Drawing must never repair a binding or pick an arbitrary owner.
            warning = layout.box(); warning.alert = True
            warning.label(text='骨骼绑定异常，已暂停参数编辑', icon='ERROR')
            warning.label(text=str(exc), translate=False)
            warning.label(text='请取消问题代理的选择，并核对其骨骼绑定', icon='INFO')
            _draw_empty_bone_sections(layout)
            return
        if mesh_edit_proxy is not None and mesh_bone is not None:
            bone = mesh_bone
            selected = [mesh_source]
        elif context.mode not in {'POSE','OBJECT','EDIT_ARMATURE'} or not selected:
            bone = None
        if active_armature(context) is None:
            if mesh_edit_proxy is not None:
                try:
                    from ..core.bone_geometry_edit import leased_proxies
                    mesh_count = len(leased_proxies(kind='MESH'))
                except (ImportError, ReferenceError, AttributeError):
                    mesh_count = 0
                if not mesh_count:
                    mesh_count = sum(1 for obj in context.selected_objects
                                     if obj.get('s1_bone_proxy_owned'))
                status = layout.box()
                status.label(text=f'正在编辑真实代理网格（{max(1, mesh_count)} 个）· Tab/Esc 返回代理编辑', icon='EDITMODE_HLT')
                status.operator('s1_ppf.bone_proxy_return', text='返回绑定骨骼', icon='BONE_DATA')
                self._draw_editor(layout, context, bone, frozen=frozen, live_context=action_context,
                                  mesh_edit=True, arm=mesh_arm)
                disabled = layout.column(); disabled.enabled = False
                layout = _ForceDisabledLayout(disabled)
                if mesh_bone is not None and mesh_arm is not None:
                    layout.label(text=mesh_bone.name, icon='BONE_DATA', translate=False)
                    actual_model, owned_group = _draw_actual_physics(layout, context, mesh_arm, mesh_bone)
                    s = mesh_bone.s1_bone_physics
                    has_mmd_joints = bool(len(mesh_arm.get('s1_mmd_joints_v1', '') or '') > 2)
                    if mmd_mode or s.joint_control_mode != 'NATIVE' or has_mmd_joints:
                        mode = layout.row(align=True)
                        mode.prop_enum(s, 'joint_control_mode', 'NATIVE', text='原生')
                        mode.prop_enum(s, 'joint_control_mode', 'MMD', text='MMD')
                    layout.prop(s, 'enabled', text='参与骨骼物理')
                    color = layout.row(align=True)
                    color.prop(s, 'preview_color_custom', text='自定颜色')
                    if s.preview_color_custom:
                        color.prop(s, 'preview_color', text='')
                    else:
                        color.label(text='自动')
                    self._draw_simple(layout, context, s, mesh_bone, actual_model, owned_group)
                return
            layout.label(text=context.object.name, icon='MESH_DATA', translate=False)
            source=active_author(context)
            actual,owned_group=_draw_actual_physics(layout,context,*source) if source is not None else (None,None)
            if context.mode=='OBJECT':
                count=len(resolve_selected_authors(context))
                if source is not None and count:
                    s=source[1].s1_bone_physics
                    if actual=='SOFT':_draw_soft_material_choice(layout,context,s,owned_group)
                    layout.label(text=f'多选 {count} 项 · 显示活动项；修改即统一',icon='BONE_DATA')
                    layout.prop(s,'collide_connected',text='允许相邻骨骼碰撞')
                    layout.prop(s,'mass_mode',text='质量输入')
                    layout.prop(s,'target_mass_kg' if s.mass_mode=='MASS' else 'density')
                    group=get_group_by_uuid(context.scene,s.group_uuid) if s.group_uuid else None
                    if group is not None:layout.prop(group,'friction',text='摩擦系数')
                    layout.prop(s,'preview_color_custom',text='自定义预览色')
                    if s.preview_color_custom:layout.prop(s,'preview_color',text='颜色')
                    layout.prop(s,'collision_filter_enabled',text='启用碰撞组过滤')
                    header,masks=layout.panel('s1_proxy_selection_masks',default_closed=True)
                    header.label(text='碰撞层')
                    if masks:
                        for key,label in (('collision_group_layers','所属组'),('collision_mask_layers','允许组')):
                            masks.label(text=label)
                            for first in (0,8):
                                row=masks.row(align=True)
                                for index in range(first,first+8):row.prop(s,key,index=index,text=f'{index+1:02d}',toggle=True)
                    error=context.window_manager.s1_selection_parameters.error
                    if error:layout.label(text=error,icon='ERROR')
            else:layout.label(text='正在编辑真实代理网格 · Tab/Esc 返回代理编辑',icon='EDITMODE_HLT')
            _draw_edit_display(layout,context)
            layout.operator('s1_ppf.bone_proxy_return', text='返回绑定骨骼', icon='BONE_DATA')
            return
        self._draw_editor(layout,context,bone,frozen=frozen,live_context=action_context)
        content = layout.column(); content.enabled = not frozen
        layout = content
        if not bone:
            layout.label(text="选中骨骼，或点击进入代理编辑", icon='BONE_DATA')
            _draw_empty_bone_sections(layout)
            return
        s = bone.s1_bone_physics
        count=len(resolve_selected_authors(context))
        if count>1:layout.label(text=f'多选 {count} 项 · 显示活动项；修改即统一',icon='INFO')
        error=context.window_manager.s1_selection_parameters.error
        if error:layout.label(text=error,icon='ERROR')
        layout.label(text=bone.name, icon='BONE_DATA', translate=False)
        arm_active = active_armature(context)
        actual_model, owned_group = _draw_actual_physics(layout, context, arm_active, bone)
        has_mmd_joints = bool(arm_active is not None and len(arm_active.get('s1_mmd_joints_v1', '') or '') > 2)
        if mmd_mode or s.joint_control_mode != 'NATIVE' or has_mmd_joints:
            mode = layout.row(align=True)
            mode.prop_enum(s, 'joint_control_mode', 'NATIVE', text='原生')
            mode.prop_enum(s, 'joint_control_mode', 'MMD', text='MMD')
        layout.prop(s, "enabled", text='参与骨骼物理')
        color = layout.row(align=True)
        color.prop(s, 'preview_color_custom', text='自定颜色')
        if s.preview_color_custom:
            color.prop(s, 'preview_color', text='')
        else:
            color.label(text='自动')
        self._draw_simple(layout, context, s, bone, actual_model, owned_group)

    def _draw_editor(self,layout,context,bone,frozen=False,live_context=None,mesh_edit=False,arm=None):
        from ..ops.bone_proxy_editor import editor_active,editor_scope
        from ..ops.bone_proxy import selected_bones
        action_context = live_context if live_context is not None else context
        header,editor=layout.panel('ppf_bone_editor_workspace',default_closed=False)
        header.label(text='代理编辑模式',icon='EDITMODE_HLT')
        if not editor:return
        # Keep the GPU display controls interactive even when editing a real
        # proxy mesh, so visibility/wireframe can be toggled at any time.
        _draw_edit_display(editor,context)
        mmd_mode = bool(
            has_addon_data(action_context.scene)
            and getattr(get_addon_data(action_context.scene).state, 'mmd_mode_enabled', False)
        )
        content = editor.column(); content.enabled = not frozen and not mesh_edit
        editor = _ForceDisabledLayout(content) if mesh_edit else content
        # Keep the one-click MMD action live for the currently selected MMD
        # model even when the rest of the editor displays a frozen armature.
        if mmd_mode:
            _draw_mmd_one_click(editor, action_context)
        wm=context.window_manager;scope=editor_scope(context)
        arm=arm or active_armature(context)
        if mesh_edit:
            selected=0
            try:
                stored=context.object.get('s1_proxy_edit_selected_bones',()) if context.object is not None else ()
                selected=len(stored) if stored else 0
            except (AttributeError, ReferenceError, TypeError):
                selected=0
        elif arm and context.mode=='EDIT_ARMATURE' and arm.mode=='EDIT':
            selected=sum(1 for b in arm.data.edit_bones if b.select)
        elif arm:
            selected=sum(pose_bone_selected(p) for p in arm.pose.bones)
        else:
            selected=0
        if mesh_edit:
            count=selected
        else:
            try:_arm,bones=selected_bones(context,scope=scope);count=len(bones)
            except ValueError:count=0
        editor.label(text=f'{bone.name if bone else "未选骨骼"} · 选中 {selected} · 范围 {count}',icon='BONE_DATA',translate=False)
        active_editor = editor_active(context) or mesh_edit
        active_mode = context.mode
        pair = editor.row(align=True)
        pose_op = pair.operator('s1_ppf.bone_proxy_editor', text='姿态模式', icon='POSE_HLT', depress=bool(active_editor and active_mode == 'POSE'))
        pose_op.entry_mode = 'POSE'
        edit_op = pair.operator('s1_ppf.bone_proxy_editor', text='编辑模式', icon='EDITMODE_HLT', depress=bool(active_editor and active_mode == 'EDIT_ARMATURE'))
        edit_op.entry_mode = 'EDIT'
        if active_editor:
            exit_op = editor.operator('s1_ppf.bone_proxy_editor', text='退出代理编辑', icon='CANCEL')
            exit_op.entry_mode = 'EXIT'
        selection = editor.row(align=True)
        selection.operator('s1_ppf.select_physics_bones', text='选物理骨骼', icon='BONE_DATA')
        selection.operator('s1_ppf.select_collision_group_bones', text='按碰撞组选骨', icon='RESTRICT_SELECT_OFF')
        if mmd_mode:
            authoring = editor.column(align=True)
            authoring.enabled = context.mode in {'POSE', 'OBJECT'} and bool(selected)
            authoring.operator_context = 'INVOKE_DEFAULT'
            row = authoring.row(align=True)
            row.operator('s1_ppf.import_mmd_physics', text='导入骨骼代理(MMD物理)').import_mode = 'MMD'
            row.operator('s1_ppf.import_mmd_physics', text='导入骨骼代理(PPF物理)').import_mode = 'NATIVE'
        if not editor_active(context):
            row=editor.row(align=True)
            op=row.operator('s1_ppf.bone_editor_action',text='添加 / 更新代理' if count else '添加 / 更新整个骨架',icon='FILE_REFRESH')
            op.action='UPDATE';op.scope=scope if count else 'ALL'
            row.operator('s1_ppf.bone_rig_duplicate',text='复制骨架与代理',icon='DUPLICATE')
            return
        editor.operator('s1_ppf.bone_rig_duplicate',text='复制骨架与代理',icon='DUPLICATE')
        editor.operator_context='INVOKE_DEFAULT'
        editor.prop(wm,'s1_bone_editor_scope',text='范围')
        row=editor.row(align=True)
        for action,label,icon in (('UPDATE','添加 / 更新','ADD'),('DELETE','删除','TRASH')):
            op=row.operator('s1_ppf.bone_editor_action',text=label,icon=icon);op.action=action;op.scope=scope
        row=editor.row(align=True)
        for action,label in (('ENABLE','启用物理'),('DISABLE','停用物理')):
            op=row.operator('s1_ppf.bone_editor_action',text=label);op.action=action;op.scope=scope
        if not bone:return
        s=bone.s1_bone_physics
        header,shape=editor.panel('ppf_bone_editor_shape',default_closed=False)
        header.label(text='形状与面数',icon='MESH_DATA')
        if shape:_draw_generation(shape,context,s)
        editor.label(text='T 循环形状 · 自定义源齐全时加入',translate=False)
        editor.prop(wm,'s1_bone_editor_category',text='复制活动骨骼参数')
        op=editor.operator('s1_ppf.bone_settings_copy',text=f'复制到范围（{count} 根）',icon='CHECKMARK')
        op.scope=scope;op.category=wm.s1_bone_editor_category

    def _draw_simple(self, layout, context, s, bone, actual_model, owned_group):
        """Only the common bone authoring controls; saved detailed data is untouched."""
        from ..models.new_binding_defaults import uses_new_binding_preset,new_binding_plan
        first=uses_new_binding_preset(s);plan=new_binding_plan(s)
        model=plan.get('physical_model',s.physical_model)
        arm=active_armature(context)
        if arm is None:
            from ..core.bone_selection_parameters import active_author
            source=active_author(context)
            arm=source[0] if source is not None else None
        mmd = s.joint_control_mode == 'MMD'
        pmx_parent = effective_parent_joint_pair(bone, parent_joint_pairs(arm)) if mmd and arm is not None else None
        # In MMD mode the panel draws imported PMX connections instead and
        # never uses has_joint_parent below. Calling the full PMX connectivity
        # scan here re-parsed the entire stored joint table on every viewport
        # redraw (30 Hz), even when the GPU overlay was switched off.
        has_joint_parent = bool(not mmd and has_physical_joint_parent(bone, arm=arm))
        header,body=layout.panel('ppf_bone_essentials',default_closed=False)
        header.label(text='常用物理参数')
        if body and mmd:
            body.prop(context.scene.s1_bone_display, 'mmd_joint_list_view', text='列表显示约束关系')
            _draw_pmx_connection(body.column(align=True), context, arm, bone)
        elif body:
            # Event-driven: a panel redraw after selecting another bone is the
            # selection signal; arm one deferred refresh/mass compute only when
            # the active bone changed (no idle timer exists).
            from ..ops.bone_physical_controls import draw_inline, note_active_bone
            if context.mode != 'EDIT_MESH':
                note_active_bone(context, bone)
                try:
                    from ..core.bone_mass import ensure_active_mass
                    ensure_active_mass(context)
                except (ValueError, RuntimeError, ReferenceError, AttributeError):
                    pass
            restoring=bone.s1_bone_restoring_controls
            body.prop(s, 'angular_restoring_multiplier', text='恢复刚度倍率')
            direct=body.column(align=True)
            from ..ops.bone_chain_presets import _joint_parent_status
            valid_parent,_parent_reason=_joint_parent_status(bone, arm)
            direct.enabled=bool(context.mode in {'OBJECT','POSE'} and s.enabled and s.proxy and valid_parent and s.joint_mode == 'SOFT')
            target_loaded=bool(getattr(restoring,'draft_loaded',False) and getattr(restoring,'loaded_bone_uuid','')==getattr(s,'bone_uuid','') and getattr(restoring,'loaded_joint_uuid','')==getattr(s,'joint_uuid',''))
            direct.label(text='回正力矩（每度）',icon='CONSTRAINT_BONE')
            if not valid_parent:direct.label(text='无父关节；使用下方根控制',icon='INFO')
            physical_loaded=bool(restoring.physical_draft_loaded and target_loaded)
            if physical_loaded and restoring.physical_status:
                direct.label(text=restoring.physical_status,icon='INFO')
            from ..ops.bone_physical_controls import draw_inline
            draw_inline(direct,context,bone,restoring,physical_loaded)
        if body:
            from ..ops.bone_proxy_editor import editor_active,editor_scope
            unified=editor_active(context)

            self._draw_physical_model_choice(body, s, first, context)
            self._draw_body_switch(body,context,s,owned_group)
            if actual_model == 'SOFT':
                _draw_soft_material_choice(body, context, s, owned_group)
            if not unified:
                header,generation=body.panel('ppf_bone_simple_generation',default_closed=False)
                header.label(text='代理形状与面数')
                if generation:
                    generation.prop(context.window_manager,'s1_bone_editor_scope',text='范围')
                    _draw_generation(generation,context,s)
            body.prop(s,'mass_mode',text='质量')
            body.prop(s,'target_mass_kg' if s.mass_mode=='MASS' else 'density',text='质量 kg' if s.mass_mode=='MASS' else '密度 kg/m³')
            group = owned_group if owned_group is not None else (get_group_by_uuid(context.scene,s.group_uuid) if s.group_uuid else None)
            if not mmd and bone.parent and s.joint_mode == 'SOFT':
                try:
                    controlled = _selected_anchor_curve_active(context, bone)
                except (ValueError, KeyError, TypeError):
                    controlled = True
                    body.label(text='恢复曲线状态无效，请检查曲线', icon='ERROR')
                anchor = body.row()
                anchor.enabled = not controlled
                anchor.prop(s, 'anchor_stiffness', text='连接刚度（N/m）')
                if controlled: body.label(text='连接由恢复曲线控制，请使用曲线编辑入口', icon='INFO')
            if group and group.active:body.prop(group,'friction',text='摩擦系数')
            self._draw_basic_control(body,s,bone,model,pmx_parent is not None,mmd=mmd)
            if not mmd and has_joint_parent:
                self._draw_joint_choice(body,s,model)
        follows_parent=bool(bone.parent and not bone.parent.s1_bone_physics.enabled and getattr(s,'auto_follow_parent',False))
        has_joint_parent=bool(not mmd and ((bone.parent and bone.parent.s1_bone_physics.enabled) or follows_parent))
        header,collision=layout.panel('ppf_bone_collision',default_closed=True)
        header.label(text='碰撞组')
        if collision:
            _draw_collision_filter(collision,s,context)
            if has_joint_parent and s.joint_mode == 'SOFT':
                if follows_parent:collision.label(text='内部锚点不参与碰撞',icon='INFO')
                else:collision.prop(s,'collide_connected',text='允许相邻骨骼碰撞')
        if has_joint_parent and s.joint_mode == 'SOFT':
            header,limits=layout.panel('ppf_bone_simple_limits',default_closed=True)
            header.label(text='软角度范围')
            if limits:
                limits.prop(s,'soft_limit_mode',text='摆动范围')
                limits.prop(s,'soft_limit_policy',text='力度')
                if s.soft_limit_mode=='CONE':
                    limits.prop(s,'swing_cone_half_angle',text='圆锥半角')
                    if s.soft_limit_policy=='ABSOLUTE_SI':limits.prop(s,'swing_cone_stiffness_degree',text='圆锥 N·mm/°')
                if s.soft_limit_policy=='AUTO_INERTIA':
                    limits.prop(s,'soft_limit_strength',text='强度倍率')
                    from ..core.soft_limit_display import display_values
                    axes = [('twist_x', 'X'), ('swing_y', 'Y'), ('swing_z', 'Z')]
                    if s.soft_limit_mode == 'CONE':
                        active_axes = [axes[0]] if s.soft_limits_enabled[0] else []
                        active_axes.append(('swing_cone', '圆锥'))
                    else:
                        active_axes = [axis for axis, enabled in zip(axes, s.soft_limits_enabled) if enabled]
                    if active_axes:
                        values = display_values(context, s.joint_uuid, s.soft_limit_frequency_hz,
                                                [channel for channel, _ in active_axes])
                        if values is None:
                            limits.label(text='完成构建后显示 1.0 对应的刚度')
                        else:
                            summary = ' · '.join(f'{label} {values[channel]:.4g}' for channel, label in active_axes)
                            limits.label(text=f'1.0 = {summary} N·mm/°', translate=False)
                for index,label in enumerate(('X 扭转','Y 弯曲','Z 弯曲')):
                    if s.soft_limit_mode=='CONE' and index>0:continue
                    row=limits.row(align=True);row.prop(s,'soft_limits_enabled',index=index,text=label)
                    row=limits.row(align=True);row.enabled=s.soft_limits_enabled[index]
                    row.prop(s,'soft_lower',index=index,text='下限');row.prop(s,'soft_upper',index=index,text='上限')
                    if s.soft_limit_policy=='ABSOLUTE_SI':limits.prop(s,'soft_stiffness_degree',index=index,text=label+' N·mm/°')
        elif not mmd:
            header,limits=layout.panel('ppf_bone_simple_limits',default_closed=True)
            header.label(text='软角度范围')
            if limits:
                empty=limits.column();empty.enabled=False
                empty.label(text='当前骨骼无适用软关节  —')

        header,presets=layout.panel('ppf_bone_all_presets',default_closed=True)
        header.label(text='骨骼预设',icon='PRESET')
        if presets:
            state=context.window_manager.s1_bone_preset_library
            presets.prop(state,'source',text='来源',expand=True)
            builtin=state.source=='BUILTIN'
            restoring_owner=context.scene.s1_restoring_curves
            if builtin:
                presets.prop(restoring_owner,'bone_chain_preset',text='骨链')
                presets.label(text='恢复力按质量和惯量自动适配',icon='INFO')
                from ..models.bone_chain_presets import PRESETS as chain_presets
                from ..models.bone_material_presets import PRESETS as material_presets
                material=material_presets[chain_presets[restoring_owner.bone_chain_preset].material_id]
                presets.label(text=iface('预设密度：{density} kg/m³').format(density=f'{material.density_kg_m3:g}'),translate=False)
                if actual_model=='SOFT':presets.label(text=iface('预设软体硬度：{young} MPa').format(young=f'{material.young_pa/1e6:g}'),translate=False)
            else:
                from ..ops.bone_presets import draw_user_presets
                draw_user_presets(presets,context,embedded=True,controls=False)
            presets.label(text='应用内容')
            row=presets.row(align=True)
            row.prop(state,'apply_restoring',text='关节/恢复')
            row.prop(state,'apply_material',text='材质')
            row.prop(state,'apply_mass',text='质量 / 密度')
            if not builtin:
                row=presets.row(align=True)
                row.prop(state,'apply_shape',text='形状')
                row.prop(state,'apply_collision',text='碰撞')
                row.prop(state,'apply_display',text='显示')
            from ..ops.bone_proxy_editor import editor_active,editor_scope
            unified=editor_active(context)
            row=presets.row(align=True)
            if not unified:row.prop(state,'scope',text='范围')
            if not builtin:row.prop(state,'size_mode',text='')
            apply_row=presets.row();apply_row.enabled=builtin or bool(state.entries)
            if builtin:
                op=apply_row.operator('s1_ppf.bone_chain_preset_apply',text='应用预设',icon='CHECKMARK')
                op.preset=restoring_owner.bone_chain_preset
                op.scope=editor_scope(context) if unified else state.scope
            else:
                op=apply_row.operator('s1_ppf.bone_user_preset_apply',text='应用预设',icon='CHECKMARK')
                op.scope_override=editor_scope(context) if unified else 'STATE'

    def _draw_body_switch(self, layout, context, s, owned_group=None):
        """Explicit RIGID <-> SOFT switch for the bone's EXISTING proxy.

        The enum above stays the author's declared body; this row is the ONE action
        that moves an existing owned proxy to the other body without deleting it, so
        edited geometry, transforms, local frames and identities survive.
        """
        from ..ops.bone_proxy import owned_bone_material
        from ..ops.bone_proxy_editor import editor_active,editor_scope
        arm = active_armature(context)
        bone = active_bone(context)
        group = owned_group if owned_group is not None else (owned_bone_material(context.scene, arm, bone) if (arm and bone and s.proxy is not None) else None)
        declared = 'SOFT' if s.physical_model == 'SOFT' else 'RIGID'
        if group is not None:
            actual = 'SOFT' if group.object_type == 'SOLID' else 'RIGID'
            if actual != declared:
                layout.label(text="物理类型声明与专属材质不一致", icon='ERROR')
        else:
            return
        if declared != actual:
            op = layout.operator('s1_ppf.bone_physical_body_change', text='按专属材质修复声明', icon='FILE_REFRESH')
            op.scope = editor_scope(context) if editor_active(context) else 'ALL'
            op.repair_from_material = True
        target = 'RIGID' if actual == 'SOFT' else 'SOFT'
        label = '切换为刚体' if target=='RIGID' else '切换为软体'
        scopes=[(editor_scope(context),'')] if editor_active(context) else [('SELECTED','选中骨骼'),('CHAIN','当前骨链')]
        for scope, scope_label in scopes:
            row = layout.row(align=True)
            if scope_label:row.label(text=scope_label)
            op = row.operator("s1_ppf.bone_physical_body_change", text=label)
            op.scope = scope
            op.physical_body = target

    def _draw_physical_model_choice(self, layout, s, first, context=None):
        if first:
            layout.prop(s, 'new_binding_physical_model')
        else:
            from ..ops.bone_proxy_editor import editor_active
            label='物理体：' + ('软体' if s.physical_model == 'SOFT' else '刚体')
            if context is not None and editor_active(context):layout.label(text=label)
            else:layout.operator_menu_enum('s1_ppf.bone_physical_body_change', 'physical_body', text=label)

    def _draw_shape(self, layout, context, s):
        # The physical body comes first: it is what decides whether the proxy is
        # a rigid PDRD body or a real SOLID tet body, and therefore which
        # material fields below are meaningful.
        from ..models.new_binding_defaults import uses_new_binding_preset,new_binding_plan
        first_creation=uses_new_binding_preset(s)
        plan=new_binding_plan(s)
        effective_model=plan.get('physical_model',s.physical_model)
        self._draw_physical_model_choice(layout, s, first_creation, context)
        self._draw_body_switch(layout, context, s)
        layout.prop(s, "shape")
        if s.shape == 'CUSTOM':
            layout.prop(s, "custom_object")
        else:
            layout.prop(s, "length_ratio")
            layout.label(text='新建连接代理按接触余量自动缩短；已有网格不自动改变',icon='INFO')
            if s.shape == 'CAPSULE':
                layout.prop(s, "radius")
                layout.prop(s,'new_proxy_quality' if first_creation and not s.is_property_set('proxy_quality') else 'proxy_quality')
                layout.label(text='物理网格精度会影响碰撞与质量惯量，并非仅显示',icon='INFO')
                if not first_creation:layout.label(text='修改精度后须显式重建；更新保留已编辑网格')
            else:
                row = layout.row(align=True);row.prop(s, "box_width");row.prop(s, "box_depth")
        self._draw_mass(layout, context, s)
        group = get_group_by_uuid(context.scene, s.group_uuid) if s.group_uuid else None
        if effective_model == 'SOFT':
            if first_creation:
                from ..models.new_binding_defaults import NEW_SOFT_DAMPING_SECONDS
                layout.label(text=f"新建软体：杨氏模量 {plan.get('solid_young_modulus',s.solid_young_modulus)/1e6:g} MPa")
                layout.label(text=f"材料阻尼 {NEW_SOFT_DAMPING_SECONDS:g} 秒；关节锚点 {plan.get('anchor_stiffness',s.anchor_stiffness):g} 牛/米")
                layout.label(text='仅新建初始化；材料刚度与关节恢复力分别调节',icon='INFO')
            layout.label(text="软体代理使用实体四面体与稳定弹性材料", icon='MOD_PHYSICS')
            # The BONE's own fields are the editable surface. Each one carries an
            # ownership-guarded callback that mirrors it onto the group this bone
            # owns, and `_group` reads these same fields on every geometry
            # update, so the two directions cannot drift: an update cannot
            # overwrite the group with a stale value, and a copy carries the
            # material between two owned soft bodies.
            if not first_creation:
                layout.prop(s, "solid_model")
                layout.prop(s, "solid_young_modulus", text="材料硬度（帕）")
                layout.prop(s, "solid_poisson_ratio")
            if group and group.active and group.object_type == 'SOLID':
                layout.prop(group, "friction")
                if s.is_property_set('solid_deformation_damping'):
                    layout.prop(s, 'solid_deformation_damping', text='材料变形阻尼（秒）')
                else:
                    layout.prop(group, 'deformation_damping', text='材料变形阻尼（秒）')
            layout.prop(s, 'material_preset')
            layout.operator('s1_ppf.bone_material_preset_apply', text='应用所选材质预设')
            from ..models.bone_material_presets import PRESETS
            layout.label(text=PRESETS[s.material_preset].evidence, icon='INFO')
            layout.label(text='低密度为厚代理的等效质量；并非材料体密度标定', icon='INFO')
            layout.label(text='材质刚度和阻尼与关节恢复力独立设置', icon='INFO')
            layout.prop(s, 'fem_scale_enabled')
            measured = layout.column(align=True)
            measured.enabled = False
            measured.label(text='初始骨骼局部轴缩放')
            axes = measured.row(align=True)
            for index, axis in enumerate(('X', 'Y', 'Z')):
                axes.prop(s, 'fem_scale_last', index=index, text=axis)
            layout.label(text=s.fem_scale_status, icon='INFO')
            layout.label(text='局部 Y 为骨长方向；形变缩放每帧从初始形状测量')
            layout.label(text='单根骨骼只能近似表示剪切和弯曲', icon='INFO')
            if s.fem_scale_shear > 1e-6 or s.fem_scale_variation > 1e-6 or s.fem_scale_orientation_error > 1e-6:
                diagnostics = layout.column(align=True)
                diagnostics.enabled = False
                diagnostics.prop(s, 'fem_scale_shear')
                diagnostics.prop(s, 'fem_scale_variation')
                diagnostics.prop(s, 'fem_scale_orientation_error')
            layout.label(text="软体连接支持柔性关节；根可固定、跟随或释放", icon='INFO')
        else:
            if group and group.active:
                layout.prop(group, "friction")
            layout.label(text="刚体保留原代理、关节与角向控制", icon='INFO')
        op = layout.operator("s1_ppf.bone_editor_action", text="按参数重建形状", icon='FILE_REFRESH');op.action='REBUILD'
        from ..ops.bone_proxy_editor import editor_scope
        op.scope=editor_scope(context)
        layout.label(text="重建会替换手工网格和变换", icon='INFO')
        # A refusal is surfaced where the offending setting is authored, with the
        # same field name the transfer-time gate uses, so the panel never claims
        # a support this engine does not have.
        bone = active_bone(context)
        refusal = soft_material_refusal(s, bone.name if bone else '', has_physical_joint_parent(bone),assumed_model=effective_model)
        if refusal is not None:
            layout.label(text=iface("Unsupported: {field}: {detail}").format(field=refusal[0], detail=iface(refusal[1])), icon='ERROR')

    def _draw_mass(self, layout, context, s):
        layout.prop(s, 'mass_mode')
        if s.mass_mode == 'MASS': layout.prop(s, 'target_mass_kg')
        rho = layout.row(); rho.enabled = s.mass_mode == 'DENSITY'
        rho.prop(s, 'density', text='密度（kg/m³）')
        from ..core.bone_mass import cached_status
        valid, status = cached_status(context.scene, active_armature(context), active_bone(context))
        if valid:
            display = layout.column(); display.enabled = False
            display.prop(s, 'mass_volume_m3'); display.prop(s, 'mass_measured_kg')
        layout.label(text=status, icon='INFO' if valid else 'ERROR')
        layout.label(text='体积来自作者基础网格；含对象缩放；提交前须应用缩放', icon='INFO')
        layout.label(text='单一外向闭合连通壳；自交、镜像、开口会拒绝换算')

    @staticmethod
    def _effective_model(s):
        from ..models.new_binding_defaults import new_binding_plan
        return new_binding_plan(s).get('physical_model', s.physical_model)

    def _draw_basic_control(self,control,s,bone,model,pmx_parent=False,*,mmd=False):
        """Basic movement controls plus explicit removal of saved invalid events."""
        generic_parent=bool(not pmx_parent and s.use_hierarchy_joint and bone.parent)
        physical_parent=bool(generic_parent and bone.parent.s1_bone_physics.enabled)
        follows_parent=bool(generic_parent and not physical_parent and s.auto_follow_parent)
        from ..core.bone_selection_parameters import resolve_selected_authors
        if pmx_parent or (not mmd and (bone.parent or any(selected.parent for _arm,selected in resolve_selected_authors(bpy.context)))):
            control.prop(s, 'use_hierarchy_joint', text='连接父骨物理')
        if not mmd and generic_parent and not physical_parent:
            control.prop(s,'auto_follow_parent',text='跟随父骨骼')
        restricted=follows_parent or (model=='SOFT' and physical_parent)
        if restricted:
            if s.root_mode!='FREE':
                saved=control.row();saved.enabled=False
                saved.prop(s,'root_mode',text='已保存的运动方式（不支持）')
            control.prop_enum(s,'root_mode','FREE',text='改为自由动态' if s.root_mode!='FREE' else '自由动态')
        else:
            control.prop(s,'root_mode',text='初始运动方式')
        if restricted and s.root_control_events:
            control.label(text='移除不支持的旧事件',icon='ERROR')
            for index,event in enumerate(s.root_control_events):
                row=control.row(align=True)
                saved=row.row();saved.enabled=False
                saved.label(text=f'帧 {event.frame} · {event.mode}',translate=False)
                op=row.operator('s1_ppf.bone_control_event_edit',text='移除',icon='REMOVE')
                op.action='REMOVE';op.index=index

    def _draw_control(self, control, s, bone, model=None):
        """Read-only capability surface; saved invalid values require explicit edits."""
        model = self._effective_model(s) if model is None else model
        physical_parent = bool(s.use_hierarchy_joint and bone.parent and bone.parent.s1_bone_physics.enabled)
        follows_parent = bool(s.use_hierarchy_joint and bone.parent and not physical_parent and s.auto_follow_parent)
        connected_soft = model == 'SOFT' and (physical_parent or follows_parent)
        if s.use_hierarchy_joint and bone.parent and not physical_parent:
            control.prop(s, 'auto_follow_parent', text='跟随非物理父骨骼')
        restricted = connected_soft or follows_parent
        if restricted:
            if s.root_mode != 'FREE':
                saved = control.row(); saved.enabled = False
                saved.prop(s, 'root_mode', text='已保存的初始运动方式（不支持）')
            control.prop_enum(s, 'root_mode', 'FREE', text='自由动态（显式修正）' if s.root_mode != 'FREE' else '初始运动方式：自由动态')
            if connected_soft:
                control.label(text='软体连接子骨仅支持自由动态', icon='INFO')
            else:
                control.label(text='内部运动学锚点跟随父骨骼', icon='INFO')
        else:
            control.prop(s, 'root_mode', text='初始运动方式')
        if s.root_mode == 'KINEMATIC' or s.root_control_events:
            source = control.row(); source.enabled = not restricted
            source.prop(s, 'root_motion_source')
        # Keep every saved event visible, including unsupported legacy events.
        for index, event in enumerate(s.root_control_events):
            row = control.row(align=True)
            fields = row.row(align=True); fields.enabled = not restricted
            fields.prop(event, 'frame'); fields.prop(event, 'mode', text='')
            op = row.operator('s1_ppf.bone_control_event_edit', text='', icon='REMOVE')
            op.action = 'REMOVE'; op.index = index
            if event.mode != 'FREE':
                binding = control.row(); binding.enabled = not restricted
                binding.prop(event, 'pose_binding')
        add = control.row(); add.enabled = not restricted
        add.operator('s1_ppf.bone_control_event_edit', text='添加释放 / 接管事件', icon='ADD').action = 'ADD'
        if restricted and s.root_control_events:
            control.label(text='已保存事件不受支持；请逐条移除以修正', icon='ERROR')
    def _draw_joint_choice(self, joint, s, model):
        if s.joint_mode == 'SOFT':
            return
        joint.label(text='已保存的硬关节不再支持；请显式选择柔性关节', icon='ERROR')
        joint.prop_enum(s, 'joint_mode', 'SOFT', text='柔性关节（显式修正）')

    def _draw_joint(self, joint, s, model=None):
        model = s.physical_model if model is None else model
        self._draw_joint_choice(joint, s, model)
        if s.joint_mode != 'SOFT':
            return
        joint.prop(s, "collide_connected")
        joint.prop(s, 'anchor_stiffness')
        box = joint.box();box.label(text="角向恢复与柔性限位")
        box.label(text="下方角刚度与阻尼仅为无启用恢复曲线时的常数", icon="INFO")
        header = box.row(align=True);header.label(text="轴向");header.label(text="刚度");header.label(text="阻尼")
        for i, axis in enumerate(("X 扭转", "Y 弯曲", "Z 弯曲")):
            row = box.row(align=True);row.label(text=axis);row.prop(s, "angular_stiffness", index=i, text="");row.prop(s, "angular_damping", index=i, text="")
            row = box.row(align=True);row.prop(s, "soft_limits_enabled", index=i, text="启用柔性限位")
            row.prop(s, "soft_lower", index=i, text="下限（弧度）");row.prop(s, "soft_upper", index=i, text="上限（弧度）")
            box.prop(s, "soft_stiffness", index=i, text="限位刚度（牛·米/弧度）")
        box.label(text="柔性限位允许少量越界，不会瞬间截断运动", icon='INFO')


    def _draw_drives(self, layout, s):
        for axis,label in (('twist_x','X 扭转'),('swing_y','Y 弯曲'),('swing_z','Z 弯曲')):
            layout.label(text=label)
            settings_axis=getattr(s,'drive_'+axis)
            for mode,label,gain,unit in (('position','目标角度驱动','增益（牛·米/弧度）','rad'),('velocity','角速度驱动','增益（牛·米·秒/弧度）','rad/s'),('torque','力矩驱动','增益','Nm')):
                channel=getattr(settings_axis,mode)
                layout.prop(channel,'enabled',text=label)
                if not channel.enabled:continue
                row=layout.row(align=True);row.prop(channel,'gain',text=gain);row.prop(channel,'max_effort')
                for index,key in enumerate(channel.targets):
                    row=layout.row(align=True);row.prop(key,'frame');row.prop(key,'value',text=unit)
                    op=row.operator('s1_ppf.bone_drive_target_edit',text='',icon='REMOVE');op.action='REMOVE';op.axis=axis;op.channel=mode;op.index=index
                op=layout.operator('s1_ppf.bone_drive_target_edit',text='添加目标关键帧',icon='ADD');op.action='ADD';op.axis=axis;op.channel=mode


class PPF_PT_ObjectCollisionGroups(bpy.types.Panel):
    @classmethod
    def poll(cls, context):
        # Object collision data remains available through per-dynamics-group tables.
        return False

    bl_idname = 'S1_PPF_PT_ObjectCollisionGroups'
    bl_label = '物体碰撞组'
    bl_order = 12
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = get_category_name()
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def content_poll(cls, context):
        return bool(context.mode == 'OBJECT' and context.object and context.object.type == 'MESH' and has_addon_data(context.scene))

    def draw(self, context):
        layout = self.layout
        obj = context.object
        if obj.get('s1_bone_proxy_owned'):
            layout.label(text='骨骼代理使用其绑定骨骼的碰撞设置', icon='BONE_DATA')
            layout.operator('s1_ppf.bone_proxy_return', text='返回绑定骨骼', icon='BONE_DATA')
            return
        uuid = obj.get('_s1_solver_uuid', '')
        groups = [group for group in iterate_active_object_groups(context.scene)
                  if any(a.uuid == uuid and a.included for a in group.assigned_objects)] if uuid else []
        if not groups:
            layout.label(text='请先将此网格加入已启用的 PPF 物理组', icon='INFO')
            return
        _draw_collision_filter(layout, obj.s1_collision_filter,context)
        layout.label(text='双方所属组必须被对方允许，才参与碰撞', icon='INFO')
        layout.label(text='此处用于网格；解析墙和球使用原生设置', icon='INFO')


classes = (PPF_PG_PmxJointInlineEditor, PPF_OT_PmxConnectionSelect, PPF_OT_PmxListPage, PPF_MT_PmxConnection, PPF_OT_PmxJointParameters,
           PPF_OT_MmdJointCreate, PPF_OT_MmdJointDelete,
           PPF_PT_BonePhysics, PPF_PT_ObjectCollisionGroups)


def register():
    from . import bone_overlay
    from . import bone_display_context
    bone_display_context.register()
    bone_overlay.register()
    for cls in classes:_ppf_i18n.register_class(cls)
    bpy.types.WindowManager.s1_display_pmx_joint = StringProperty(options={'SKIP_SAVE'})
    bpy.types.WindowManager.s1_pmx_joint_editor = PointerProperty(type=PPF_PG_PmxJointInlineEditor, options={'SKIP_SAVE'})
    bpy.types.WindowManager.s1_pmx_list_page = IntProperty(default=0, min=0, options={'SKIP_SAVE'})
    if _invalidate_pmx_index_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_invalidate_pmx_index_depsgraph)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _invalidate_pmx_index_persistent not in handlers:
            handlers.append(_invalidate_pmx_index_persistent)


def unregister():
    if bpy.app.timers.is_registered(_clear_pmx_modal_read):
        bpy.app.timers.unregister(_clear_pmx_modal_read)
    if _invalidate_pmx_index_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_invalidate_pmx_index_depsgraph)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _invalidate_pmx_index_persistent in handlers:
            handlers.remove(_invalidate_pmx_index_persistent)
    _invalidate_pmx_arm_index()
    if hasattr(bpy.types.WindowManager, 's1_pmx_list_page'):
        del bpy.types.WindowManager.s1_pmx_list_page
    if hasattr(bpy.types.WindowManager, 's1_pmx_joint_editor'):
        del bpy.types.WindowManager.s1_pmx_joint_editor
    if hasattr(bpy.types.WindowManager, 's1_display_pmx_joint'):
        del bpy.types.WindowManager.s1_display_pmx_joint
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    from . import bone_overlay
    bone_overlay.unregister()
    from . import bone_display_context
    bone_display_context.unregister()
