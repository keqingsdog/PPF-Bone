"""Selection-driven controls inside the existing mixed dynamics-group card."""
import bpy
from . import integration as mode


class PPFMIX_OT_edit_partition(bpy.types.Operator):
    bl_idname = "ppf_mix.edit_partition"
    bl_label = "编辑分区"
    bl_description = "进入原网格的编辑模式；选面指定材质，选独立边指定 Rod，选点创建 Pin"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, ctx):
        obj = ctx.active_object
        return bool(obj and obj.type == "MESH" and ctx.mode == "OBJECT")

    def execute(self, ctx):
        obj = mode.source_of(ctx.active_object)
        if not obj.visible_get(view_layer=ctx.view_layer) or obj.hide_select or obj.data.library:
            self.report({"ERROR"}, "请先让原网格可见、可选且可编辑")
            return {"CANCELLED"}
        if mode.integrated():
            from ..models.groups import iterate_user_object_groups
            if not any(g.active and mode.owns(g, obj) for g in iterate_user_object_groups(ctx.scene)):
                return {"CANCELLED"}
        from . import slot_data
        try:
            slot_data.hydrate(obj)
        except (ValueError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        # Enter single-mesh Edit Mode, not multi-edit on unrelated selected objects.
        for other in ctx.selected_objects:
            if other != obj:
                other.select_set(False)
        obj.select_set(True)
        ctx.view_layer.objects.active = obj
        if bpy.ops.object.mode_set(mode='EDIT') != {'FINISHED'}:
            return {'CANCELLED'}
        bpy.ops.mesh.select_mode(type='FACE')
        return {'FINISHED'}


def draw(layout, context, cfg, group):
    from . import material_slots
    row = layout.row(align=True)
    edit = row.row(align=True)
    edit.enabled = cfg is not None and context.mode == "OBJECT"
    edit.operator("ppf_mix.edit_partition", icon="EDITMODE_HLT")
    row.prop(group, "show_overlay_color", text="颜色预览")
    material_slots.draw(layout, context, cfg, group)
    # The standard server owns solver selection and tetrahedralisation.
    # Keep old RNA for migration, never offer the old standalone file paths.
    if cfg is not None and any(mode.legacy_values(context.scene)):
        layout.operator("ppf_mix.import_settings", icon="IMPORT")
