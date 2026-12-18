"""Index-stable mixed deformation. Positions may change, vertex identity may not."""
import hashlib
import numpy as np


# Deform-only modifier types. A matching vertex count alone is not a proof:
# remesh, weld, geometry nodes, external caches etc. can also permute vertices.
_DEFORM = frozenset({
    "ARMATURE", "LATTICE", "MESH_DEFORM", "SURFACE_DEFORM", "CAST",
    "CORRECTIVE_SMOOTH", "CURVE", "DISPLACE", "HOOK", "LAPLACIANDEFORM",
    "LAPLACIANSMOOTH", "SHRINKWRAP", "SIMPLE_DEFORM", "SMOOTH", "WARP",
    "WAVE", "WEIGHTED_NORMAL", "NORMAL_EDIT", "UV_WARP", "UV_PROJECT",
})


def require_stable(obj):
    """Accept only deformers and the owned PPF playback modifier at the end."""
    from ..core import pc2
    for i, m in enumerate(obj.modifiers):
        if m.type in _DEFORM and m.name != pc2.MODIFIER_NAME:
            continue
        if (i == len(obj.modifiers)-1 and m.name == pc2.MODIFIER_NAME
                and m.type == "MESH_CACHE" and m.cache_format == "PC2" and m.filepath
                and pc2._owned_mesh_output_path(obj, pc2.object_pc2_key_readonly(obj), m) is not None):
            continue
        raise ValueError(f"{obj.name}: 随心配无法确认修改器「{m.name}」前后顶点编号一致；"
                         "请在副本上移除改变拓扑的修改器，保留骨架和形态键。")


def topology(mesh):
    h = hashlib.sha256()
    h.update(np.asarray([len(mesh.vertices), len(mesh.edges), len(mesh.polygons),
                         len(mesh.loops)], dtype="<i8").tobytes())
    for seq, name, width in ((mesh.edges, "vertices", 2), (mesh.polygons, "loop_start", 1),
                             (mesh.loops, "vertex_index", 1)):
        values = np.empty(len(seq) * width, dtype=np.int32)
        if values.size:
            seq.foreach_get(name, values)
            h.update(values.tobytes())
    return h.hexdigest()


def has_static_faces(obj):
    from .slot_data import live_mesh, tags
    if not obj or obj.type != "MESH" or not obj.data.attributes.get("ppf_fixed_surface"):
        return False
    with live_mesh(obj) as mesh:
        return bool(tags(obj, mesh, "FIXED_FACE").any())


def capture_index(context, group):
    # The material drawer follows the active source. The list index starts
    # at -1 until its first click; never require that extra click or capture
    # a different object from the slot editor by mistake.
    if group.object_type == "MIXED":
        from ..core.uuid_registry import get_object_uuid
        from .integration import source_of
        active = context.active_object
        if active and active.type == "MESH":
            uid = get_object_uuid(source_of(active))
            if uid:
                for i, a in enumerate(group.assigned_objects):
                    if a.included and a.uuid == uid:
                        return i
    return group.assigned_objects_index


def is_mixed_member(scene, uid):
    from ..models.groups import iterate_active_object_groups
    return any(a.uuid == uid and a.included for g in iterate_active_object_groups(scene)
               if g.object_type == "MIXED" for a in g.assigned_objects)


def capture_guard(obj):
    require_stable(obj)
    if obj.mode == "EDIT" and (obj.data.shape_keys or any(
            m.show_viewport and not m.show_in_editmode and m.type in _DEFORM
            for m in obj.modifiers)):
        raise ValueError(f"{obj.name}: 编辑笼与实际形变可能不同。请在物体模式捕获，捕获后可在编辑模式传输。")
    if obj.mode == "EDIT" and not obj.update_from_editmode():
        raise ValueError(f"{obj.name}: 编辑网格未能同步。")
    return topology(obj.data)
