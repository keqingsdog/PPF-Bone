"""One object type, one authoring source and one solver route.

Keep per-object values on the original mesh object. The generated surface
points back to that owner; switching the group type never clears its regions.
This module is deliberately importable by the standalone regression harness.
"""
import bpy

KIND = "MIXED"
TYPE_NAME = "随心配"


def integrated():
    return hasattr(bpy.types.Object, "ppfmix_settings")


def source_of(obj):
    return getattr(obj, "ppfmix_source", None) or obj


def settings(context):
    if not integrated():
        return context.scene
    return source_of(context.active_object).ppfmix_settings


def active(scene):
    if not integrated():
        return False
    from ..models.groups import has_addon_data, iterate_user_object_groups
    return has_addon_data(scene) and any(
        g.active and g.object_type == KIND and any(a.included for a in g.assigned_objects)
        for g in iterate_user_object_groups(scene))


def refuse_standard(scene):
    if active(scene):
        raise ValueError("随心配组使用原生分区解算，不能将同一物体再作为整物体材质发送。请使用当前组的传输、运行和取回。")


def owns(group, obj):
    if group.object_type != KIND or obj is None or obj.type != 'MESH':
        return False
    from ..core.uuid_registry import get_object_uuid
    uid = get_object_uuid(source_of(obj))
    return bool(uid and any(a.included and a.uuid == uid for a in group.assigned_objects))


def editable(context):
    if not integrated():
        return True
    obj = context.active_object
    if not obj or obj.type != "MESH" or source_of(obj) != obj:
        return False
    from ..models.groups import iterate_user_object_groups
    return any(g.active and owns(g, obj) for g in iterate_user_object_groups(context.scene))


def issue(context, *, generated=False):
    if not integrated():
        return ""
    obj = context.active_object
    if not obj or obj.type!="MESH" or obj.mode!="OBJECT":
        return "在物体模式选中随心配网格"
    from ..models.groups import iterate_active_object_groups
    from ..core.uuid_registry import get_object_by_uuid
    refs=[(g,a) for g in iterate_active_object_groups(context.scene)
          for a in g.assigned_objects if a.included]
    if len(refs)!=1 or refs[0][0].object_type!=KIND:
        return "本版随心配一次解算一个混合网格。请只勾选该物体；不会忽略其他已启用的组员。"
    try:
        if get_object_by_uuid(refs[0][1].uuid) != source_of(obj):
            return "当前物体不是这个随心配组的网格或由它生成的解算表面"
    except (ValueError,RuntimeError):
        return "随心配组的物体标识冲突，请先解决重复编号"
    if generated and source_of(obj)==obj and settings(context).ppfmix_cell_mesher!="EXTERNAL":
        return "请先传输分区网格，再选中生成的 Mixed Surface"
    return ""


def can_dispatch(context, op):
    if not integrated():
        return True
    if issue(context,generated=op!='transfer'):
        return False
    from . import _session_status
    from .jobs import session
    key=session(context)
    # Never touch the filesystem from a redraw.
    return _session_status.get(key)!='RUNNING'


def _transfer_source(context, cfg):
    """Prepare a new surface + NPZ + session, and publish only on success.

    In particular, a contradictory animated Static target must not leave a
    runnable session, an orphan display object, or a stale NPZ that blocks
    the user's next attempt. Explicitly built surfaces are unaffected.
    """
    import os
    from pathlib import Path
    import tempfile
    import shutil

    source = context.active_object
    cell_name, session_name = cfg.ppfmix_cells, cfg.ppfmix_destination
    cells = Path(bpy.path.abspath(cell_name))
    destination = Path(bpy.path.abspath(session_name))
    if (cells.suffix.lower() != ".npz" or not cells.parent.is_dir() or
            cells.is_symlink() or cells.exists()):
        raise ValueError("请选择已有目录中的新 .npz 文件")
    if (destination.exists() or destination.is_symlink() or cells == destination or
            cells in destination.parents):
        raise ValueError("请选择尚不存在的新解算目录，不能与 .npz 路径重合")
    destination.parent.mkdir(parents=True, exist_ok=True)
    surface = None
    published = False
    cell_identity = None
    try:
        with tempfile.TemporaryDirectory(dir=cells.parent, prefix=".ppfmix-") as a, \
             tempfile.TemporaryDirectory(dir=destination.parent, prefix=".ppfmix-") as b:
            stage = Path(a)/"cells.npz"
            session = Path(b)/"session"
            cfg.ppfmix_cells = str(stage)
            cfg.ppfmix_destination = str(session)
            if bpy.ops.ppf_mix.build_cells() != {'FINISHED'}:
                return {'CANCELLED'}
            surface = context.active_object
            if surface == source or source_of(surface) != source:
                raise ValueError("未生成与原网格绑定的解算表面")
            if bpy.ops.ppf_mix.export_native() != {'FINISHED'}:
                return {'CANCELLED'}
            # No clobber, even if another application created the file
            # while Blender was sampling animation or meshing a volume.
            with stage.open("rb") as saved, cells.open("xb") as out:
                cell_identity = os.fstat(out.fileno())
                shutil.copyfileobj(saved, out)
            if destination.exists() or destination.is_symlink():
                raise ValueError("解算目录已被占用，请换用新目录")
            surface.ppfmix_session = str(destination)
            session.rename(destination)
            published = True
            return {'FINISHED'}
    finally:
        cfg.ppfmix_cells, cfg.ppfmix_destination = cell_name, session_name
        if not published:
            if surface is not None and surface != source and source_of(surface) == source:
                data = surface.data
                bpy.data.objects.remove(surface, do_unlink=True)
                if not data.users:
                    bpy.data.meshes.remove(data)
                source.select_set(True)
                context.view_layer.objects.active = source
            if cell_identity is not None:
                try:
                    if os.path.samestat(cells.lstat(), cell_identity):
                        cells.unlink()
                except FileNotFoundError:
                    pass


def dispatch(operator,context,op):
    """Route the original transfer / run / fetch commands, never both paths."""
    try:
        error=issue(context,generated=op!='transfer')
        if error:
            raise ValueError(error)
        if op=="transfer":
            from .drivers import at_start
            from .jobs import allocate
            cfg=settings(context)
            previous=context.active_object
            source=source_of(previous)
            if not source.visible_get(view_layer=context.view_layer):
                raise ValueError("原网格不可见，请先恢复显示再传输")
            success=False
            try:
                if previous != source:
                    previous.select_set(False)
                    context.view_layer.objects.active=source
                    source.select_set(True)
                with at_start(context), allocate(cfg):
                    if cfg.ppfmix_cell_mesher=="EXTERNAL":
                        result=bpy.ops.ppf_mix.export_native()
                    else:
                        result=_transfer_source(context,cfg)
                    success=result=={"FINISHED"}
                    return result
            finally:
                if not success and previous != source:
                    source.select_set(False)
                    previous.select_set(True)
                    context.view_layer.objects.active=previous
        if op=="run":
            return bpy.ops.ppf_mix.solve_native()
        if op=="fetch":
            return bpy.ops.ppf_mix.import_native()
        raise ValueError("随心配不支持该整物体命令")
    except (RuntimeError,ValueError,OSError,KeyError) as exc:
        operator.report({'ERROR'},str(exc).strip().removeprefix("Error: "))
        return {'CANCELLED'}


def draw_actions(layout,context):
    error=issue(context)
    if error:
        layout.label(text=error,icon='INFO')
    row=layout.row(align=True)
    row.operator("solver.transfer", text="传输", icon="EXPORT")
    row.operator("solver.run", text="运行", icon="PLAY")
    row.operator("solver.fetch_remote_data", text="取回", icon="IMPORT")
    if not error:
        from . import _session_status
        from .jobs import session
        root = session(context)
        if root:
            status=_session_status.get(root)
            text={"RUNNING":"正在解算…","COMPLETE":"解算完成，可取回形态键",
                  "FAILED":"解算失败，请查看 solve.log"}.get(status)
            if text:
                layout.label(text=text,icon='ERROR' if status=='FAILED' else 'INFO')


def draw_group(box, context, group):
    # This drawer is embedded in the original group box in both classic
    # and two-column layouts. No second PPF Mixed panel is registered.
    obj=context.active_object
    from .workflow_ui import draw
    draw(box, context, settings(context) if owns(group, obj) else None, group)


# The former standalone add-on stored parameters on the Scene. Never
# automatically inherit an executable, native library or export location
# from a .blend. Import physics values only, on explicit user request.
_LEGACY = ("young", "solid_density", "shell_young", "shell_density", "shell_bend",
           "rod_young", "rod_density", "rigid_density", "soft_plates",
           "plate_stiffness", "region_a", "region_b", "cell_mesher",
           "drive_base", "drive_left", "drive_right")


def legacy_values(scene):
    for name in _LEGACY:
        key = "ppfmix_" + name
        if key not in scene:
            continue
        value = scene[key]
        if name == "cell_mesher":
            value = {0: "CONVEX", 1: "CONSTRAINED"}.get(value)
            if value is None:
                continue
        elif name.startswith("drive_"):
            if not isinstance(value, bpy.types.Object) or value.type != "EMPTY":
                continue
        elif not isinstance(value, (float, int, bool)):
            continue
        yield key, value


class PPFMIX_OT_legacy(bpy.types.Operator):
    bl_idname = "ppf_mix.import_settings"
    bl_label = "从旧版混合网格导入物理参数"
    bl_description = "只导入此前场景的分区参数和 Empty，不读取旧路径或解算器"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return integrated() and editable(context) and any(legacy_values(context.scene))

    def execute(self, context):
        cfg = settings(context)
        values = list(legacy_values(context.scene))
        old = dict(values)
        # Manual import is the user's explicit choice to transfer old settings;
        # resolve the historic zero once using that old scene, not a live link.
        if old.get("ppfmix_shell_young") == 0:
            values = [(k, old.get("ppfmix_young", 3200.) if k == "ppfmix_shell_young" else v)
                      for k, v in values]
        for key, value in values:
            setattr(cfg, key, value)
        self.report({"INFO"}, f"已恢复 {len(values)} 个旧版分区设置，解算路径请单独选择")
        return {"FINISHED"}
