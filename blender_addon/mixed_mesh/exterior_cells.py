"""Read the original mixed surface for the ordinary PPF scene transport.

No tetrahedralizer, subprocess, generated mesh, solver or cache on the Blender
side. Coordinates and indices are in the original local Blender XYZ domain.
"""
import numpy as np


def _options(group, obj):
    from ..core.encoder.params import _encode_obj_tet_kwargs
    from ..core.uuid_registry import get_object_uuid

    uid = get_object_uuid(obj)
    assigned = [item for item in getattr(group, "assigned_objects", ())
                if uid and item.uuid == uid]
    if len(assigned) > 1:
        raise ValueError("同一随心配对象在动力学组中有多条记录")
    opts = _encode_obj_tet_kwargs(assigned[0]) if assigned else {}
    # Only TetGen can keep the exact original boundary used by the weld.
    # fTetWild tuning is not interchangeable with TetGen tuning.
    return {k: opts[k] for k in ("min_ratio", "max_volume") if k in opts}


def scene_description(context, obj, group, features=None, *, mesh=None):
    """CBOR-friendly worker input. No active-object/selection dependencies."""
    from . import slot_data

    if getattr(obj, "ppfmix_source", None):
        raise ValueError("传输时请选择随心配原网格，不是派生解算表面")
    if mesh is None:
        with slot_data.transfer_mesh(obj) as snapshot:
            return scene_description(context, obj, group, features, mesh=snapshot)
    from .deformation import require_stable
    require_stable(obj)
    if features is None:
        features = slot_data.features_for_scene(obj, group, mesh=mesh)

    def checked_ids(kind, rows, supplied):
        ids = slot_data.indices(mesh, kind)[rows]
        fallback = next((s.uid for s in obj.ppfmix_settings.material_slots
                         if s.kind == kind), -slot_data.CODE[kind])
        ids[ids == 0] = fallback
        if not np.array_equal(ids, supplied):
            raise ValueError("物理材质槽已变化；请重新传输原始网格")
        return ids

    mesh.calc_loop_triangles()
    raw = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", raw)
    triangles = np.asarray([t.vertices[:] for t in mesh.loop_triangles],
                           dtype=np.int64).reshape(-1, 3)
    polys = np.asarray([t.polygon_index for t in mesh.loop_triangles], dtype=np.int64)
    sides = slot_data.sides(mesh)
    if not (np.array_equal(features["triangles"], triangles)
            and np.array_equal(features["region_sides"], sides[polys])):
        raise ValueError("分区拓扑已变化；请重新传输原始网格")
    desc = dict(vertices=raw.reshape(-1, 3).astype(np.float64), faces=triangles,
                poly_ids=polys, owners=sides[polys], options=_options(group, obj))
    for kind, stem, field in (("SHELL", "shell", "shell"), ("SOLID", "solid", "solid"),
                              ("RIGID", "rigid", "rigid"), ("FIXED_FACE", "fixed", "static")):
        selected = slot_data.tags(obj, mesh, kind, sides)[polys]
        if not np.array_equal(features[field + "_faces"], triangles[selected]):
            raise ValueError("分区标记已变化；请重新传输原始网格")
        if stem != "solid":
            desc[stem + "_mask"] = selected
        if stem in ("solid", "shell"):
            ids = np.zeros(len(triangles), dtype=np.int32)
            ids[selected] = checked_ids(kind, polys[selected], features[field + "_ids"])
            desc[stem + "_ids"] = ids
        if stem == "shell":
            from .slot_material import shell_uv
            uv = shell_uv(mesh, features, selected)
            if uv is not None:
                desc["shell_uv_v2"] = uv
    edges = np.flatnonzero(slot_data.tags(obj, mesh, "ROD")).astype(np.int64)
    rods = np.asarray([mesh.edges[int(i)].vertices[:] for i in edges],
                      dtype=np.int64).reshape(-1, 2)
    if not np.array_equal(features["rod_edges"], rods):
        raise ValueError("Rod 标记已变化；请重新传输原始网格")
    rod_ids = checked_ids("ROD", edges, features["rod_ids"])
    desc.update(rods=rods, rod_ids=rod_ids, rod_edge_ids=edges)
    return desc
