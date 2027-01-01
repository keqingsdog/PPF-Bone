"""One scene switch. Old files can retain previously protected pairs."""

import bpy

from ..i18n.props import StringProperty


class EscapePair(bpy.types.PropertyGroup):
    body_a_uuid: StringProperty()
    body_b_uuid: StringProperty()
    display_name: StringProperty()


def draw_scene_penetration(layout, state):
    from .solver import com, _staged_encode_active

    row = layout.row()
    row.enabled = not _staged_encode_active() and not com.busy()
    row.prop(state, "allow_local_penetration", toggle=False)
