"""Scene-local placement of user dynamics cards in the two-column workbench.

Only an ordered list of group UUIDs is saved. Never move or mutate a group to
move its card, and never repair a missing/ambiguous UUID during a UI draw.
"""
from collections import Counter
import json

import bpy

from ..i18n.props import BoolProperty, StringProperty
from ..models.groups import get_addon_data, iterate_active_object_groups, iterate_object_groups_unordered


def _saved(scene):
    raw = get_addon_data(scene).workbench_right_groups
    if not raw:
        return []
    try:
        keys = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return []
    if not isinstance(keys, list):
        return []
    return list(dict.fromkeys(key for key in keys if isinstance(key, str) and key))


def _store(scene, keys):
    root = get_addon_data(scene)
    if keys:
        root.workbench_right_groups = json.dumps(keys, separators=(',', ':'))
    else:
        root.property_unset('workbench_right_groups')


def forget_card(scene, uid):
    """A reset retires the card, even if this slot/UUID is later reused."""
    keys = _saved(scene)
    if uid in keys and not any(g.uuid == uid for g in iterate_active_object_groups(scene)):
        _store(scene, [key for key in keys if key != uid])


def placement(scene, cards):
    # Include hidden materials in uniqueness checks, but never draw or move
    # them here. The canonical number and source slot stay in each tuple.
    if not cards:
        return {}, set()
    counts = Counter(group.uuid for group in iterate_object_groups_unordered(scene) if group.active)
    movable = {group.uuid for _, _, group in cards if group.uuid and counts[group.uuid] == 1}
    right = {uid: i for i, uid in enumerate(_saved(scene)) if uid in movable}
    return right, movable


def _lifetime(group):
    # Resetting a recycled slot can explicitly restore its old author UUID.
    return f"{group.as_pointer()}:{int(group.get('_lifecycle_generation', 0))}"


def draw_move(row, scene, group, on_right, available):
    if not available:
        row = row.row(align=True)
        row.enabled = False
    op = row.operator("s1_ppf.move_group_card", text="", icon="ARROW_LEFTRIGHT")
    op.group_uuid = group.uuid
    op.to_right = not on_right
    # Click-time stale UI guard, never part of the saved layout.
    op.scene_token = str(scene.as_pointer())
    op.group_token = _lifetime(group)


class PPF_OT_MoveGroupCard(bpy.types.Operator):
    bl_idname = "s1_ppf.move_group_card"
    bl_label = "移动动力学组卡片"
    bl_options = {'INTERNAL', 'UNDO'}

    group_uuid: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    to_right: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    scene_token: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    group_token: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return "移到右栏底部" if properties.to_right else "按原组顺序移回左栏"

    @classmethod
    def poll(cls, context):
        from .layout import classic_visible
        return bool(context.scene and context.scene.is_editable and not classic_visible(context))

    def execute(self, context):
        from .layout import _redraw
        from .dynamics.panels import _bone_internal_group_uuids, get_active_groups_with_indices
        scene = context.scene
        if self.scene_token and self.scene_token != str(scene.as_pointer()):
            return {'CANCELLED'}
        hidden = _bone_internal_group_uuids(scene)
        cards = [(number, slot, group)
                 for number, (slot, group) in enumerate(get_active_groups_with_indices(scene))
                 if group.uuid not in hidden]
        right, movable = placement(scene, cards)
        uid = self.group_uuid
        if uid not in movable or self.to_right == (uid in right):
            # No accidental opposite action on a stale/double click.
            return {'CANCELLED'}
        group = next(group for _, _, group in cards if group.uuid == uid)
        if self.group_token and self.group_token != _lifetime(group):
            return {'CANCELLED'}
        # Keep placement of temporarily hidden / ambiguous cards. Prune stale
        # entries from old files only on an explicit layout edit, not on draw.
        alive = {g.uuid for g in iterate_active_object_groups(scene)}
        order = [key for key in _saved(scene) if key in alive and key != uid]
        if self.to_right:
            order.append(uid)
        _store(scene, order)
        _redraw(self, context)
        return {'FINISHED'}
