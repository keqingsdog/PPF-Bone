# Fork modification: changed from the upstream baseline.
# File: velocity_keyframe_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

from ...i18n import props as _ppf_props
from ... import i18n as _ppf_i18n
import bpy  # pyright: ignore
from ...i18n.props import BoolProperty, PointerProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from ...i18n import pgettext_iface as iface_, pgettext_tip as tip_

from ...core.param_introspect import copy_scalar_props
from ...core.utils import redraw_all_areas
from ...models.collection_utils import safe_update_index, sort_keyframes_by_frame
from ...models.groups import invalidate_overlays
from .utils import get_assigned_by_selection_uuid, get_group_from_index

# VelocityKeyframe.preview is a per-keyframe viewport toggle, not
# simulation state — don't shuttle it across objects.
_VELOCITY_KF_CLIPBOARD_EXCLUDE = frozenset({"preview"})


def _copy_velocity_keyframes_collection(src_kfs, dst_kfs):
    """Replace *dst_kfs* with a scalar-wise copy of *src_kfs*."""
    dst_kfs.clear()
    for src_kf in src_kfs:
        new_kf = dst_kfs.add()
        copy_scalar_props(src_kf, new_kf, exclude=_VELOCITY_KF_CLIPBOARD_EXCLUDE)


def _get_selected_assigned(group):
    return get_assigned_by_selection_uuid(group, "velocity_object_selection")


class OBJECT_OT_AddVelocityKeyframe(Operator):
    """Add a velocity keyframe at the current frame"""

    bl_idname = "s1_object.add_velocity_keyframe"
    bl_label = "Add"
    bl_options = {"REGISTER", "UNDO"}

    group_index: _ppf_props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            self.report({"ERROR"}, iface_("No object selected"))
            return {"CANCELLED"}

        frame = max(1, context.scene.frame_current)

        for kf in assigned.velocity_keyframes:
            if kf.frame == frame:
                self.report({"WARNING"}, iface_("Frame {frame} already has a keyframe").format(frame=frame))
                return {"CANCELLED"}

        item = assigned.velocity_keyframes.add()
        item.frame = frame
        assigned.velocity_keyframes_index = sort_keyframes_by_frame(
            assigned.velocity_keyframes
        )

        redraw_all_areas(context)
        return {"FINISHED"}


class OBJECT_OT_RemoveVelocityKeyframe(Operator):
    """Remove the selected velocity keyframe"""

    bl_idname = "s1_object.remove_velocity_keyframe"
    bl_label = "Remove"
    bl_options = {"REGISTER", "UNDO"}

    group_index: _ppf_props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            self.report({"ERROR"}, iface_("No object selected"))
            return {"CANCELLED"}

        idx = assigned.velocity_keyframes_index
        if 0 <= idx < len(assigned.velocity_keyframes):
            assigned.velocity_keyframes.remove(idx)
            assigned.velocity_keyframes_index = safe_update_index(
                idx, len(assigned.velocity_keyframes)
            )

        invalidate_overlays()
        redraw_all_areas(context)
        return {"FINISHED"}


class OBJECT_OT_CopyVelocityKeyframes(Operator):
    """Copy velocity keyframes of the selected object to clipboard"""

    bl_idname = "s1_object.copy_velocity_keyframes"
    bl_label = "Copy Velocity Keyframes"

    group_index: _ppf_props.IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            self.report({"WARNING"}, iface_("No object selected"))
            return {"CANCELLED"}

        wm = context.window_manager
        _copy_velocity_keyframes_collection(
            assigned.velocity_keyframes,
            wm.s1_velocity_keyframes_clipboard.velocity_keyframes,
        )
        wm.s1_velocity_keyframes_clipboard_valid = True
        self.report(
            {"INFO"}, iface_("Copied {count} velocity keyframe(s)").format(count=len(assigned.velocity_keyframes))
        )
        return {"FINISHED"}


class OBJECT_OT_PasteVelocityKeyframes(Operator):
    """Paste velocity keyframes from clipboard, replacing existing ones"""

    bl_idname = "s1_object.paste_velocity_keyframes"
    bl_label = "Paste Velocity Keyframes"
    bl_options = {"REGISTER", "UNDO"}

    group_index: _ppf_props.IntProperty(options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return getattr(context.window_manager, "s1_velocity_keyframes_clipboard_valid", False)

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            self.report({"WARNING"}, iface_("No object selected"))
            return {"CANCELLED"}

        wm = context.window_manager
        _copy_velocity_keyframes_collection(
            wm.s1_velocity_keyframes_clipboard.velocity_keyframes,
            assigned.velocity_keyframes,
        )
        assigned.velocity_keyframes_index = sort_keyframes_by_frame(
            assigned.velocity_keyframes
        )
        invalidate_overlays()
        redraw_all_areas(context)
        self.report(
            {"INFO"}, iface_("Pasted {count} velocity keyframe(s)").format(count=len(assigned.velocity_keyframes))
        )
        return {"FINISHED"}


classes = (
    OBJECT_OT_AddVelocityKeyframe,
    OBJECT_OT_RemoveVelocityKeyframe,
    OBJECT_OT_CopyVelocityKeyframes,
    OBJECT_OT_PasteVelocityKeyframes,
)


def register():
    for cls in classes:
        _ppf_i18n.register_class(cls)
    # Clipboard is a PointerProperty to AssignedObject so we reuse the
    # existing VelocityKeyframe schema — any future VelocityKeyframe
    # field flows through copy/paste via bl_rna introspection.
    from ..state_types import AssignedObject
    bpy.types.WindowManager.s1_velocity_keyframes_clipboard = PointerProperty(type=AssignedObject)
    bpy.types.WindowManager.s1_velocity_keyframes_clipboard_valid = BoolProperty(default=False)


def unregister():
    for attr in (
        "s1_velocity_keyframes_clipboard",
        "s1_velocity_keyframes_clipboard_valid",
    ):
        if hasattr(bpy.types.WindowManager, attr):
            delattr(bpy.types.WindowManager, attr)
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
