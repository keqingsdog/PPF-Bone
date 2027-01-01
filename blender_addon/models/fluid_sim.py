# File: models/fluid_sim.py
# License: Apache v2.0

"""Data model, PropertyGroups, validation, and grid sizing for the Fluid Simulator
and Flow View (clean-room Apache-2.0 implementation)."""

import math
import numpy as np
import bpy  # pyright: ignore
from bpy.types import PropertyGroup  # pyright: ignore

from ..i18n import pgettext_iface as iface_, pgettext_tip as tip_
from ..i18n.props import (
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from .enum_props import EnumProperty

NOT_ANIMATABLE = set()
FIBER_DENSITY = 1300.0
DEFAULT_STRAND_DIAMETER = 8.0e-5
BLOCK_EDGE = 8
BLOCK_CELLS = BLOCK_EDGE ** 3
# Approximate solver GPU memory per block (~64 bytes/cell across velocity/pressure/aux/MG)
BYTES_PER_CELL_ESTIMATE = 96.0


def _invalidate_fluid_overlay(self=None, context=None):
    try:
        from ..core.fluid_cache import mark_preview_dirty
        mark_preview_dirty()
    except Exception:
        pass
    try:
        from ..core.utils import redraw_all_areas
        redraw_all_areas(context or bpy.context)
    except Exception:
        pass


_RENAMING_FLUID_SIM = False


def _unique_sim_name(sims, base: str, exclude=None) -> str:
    clean = (base or "Air").strip() or "Air"
    excl_ptr = exclude.as_pointer() if exclude is not None and hasattr(exclude, "as_pointer") else None
    used = {
        s.name
        for s in sims
        if (excl_ptr is None or s.as_pointer() != excl_ptr)
    }
    if clean not in used:
        return clean
    idx = 1
    while f"{clean}.{idx:03d}" in used:
        idx += 1
    return f"{clean}.{idx:03d}"


def _on_fluid_sim_name_update(self, context):
    global _RENAMING_FLUID_SIM
    if _RENAMING_FLUID_SIM:
        return
    scene = getattr(self, "id_data", None) or getattr(context, "scene", None)
    if scene is None:
        return
    from .groups import get_addon_data, has_addon_data, iterate_active_object_groups
    if not has_addon_data(scene):
        return
    state = get_addon_data(scene).state
    old_name = self.get("_prev_name", "")
    desired = self.name.strip() or "Air"
    unique = _unique_sim_name(state.fluid_sims, desired, exclude=self)
    if unique != self.name:
        _RENAMING_FLUID_SIM = True
        try:
            self["_prev_name"] = unique
            self.name = unique
        finally:
            _RENAMING_FLUID_SIM = False
        if old_name and old_name != unique:
            for grp in iterate_active_object_groups(scene):
                if getattr(grp, "fluid_sim", "") == old_name:
                    grp.fluid_sim = unique
        _invalidate_fluid_overlay(self, context)
        return
    if old_name and old_name != unique:
        for grp in iterate_active_object_groups(scene):
            if getattr(grp, "fluid_sim", "") == old_name:
                grp.fluid_sim = unique
    self["_prev_name"] = unique
    _invalidate_fluid_overlay(self, context)


def _on_flow_tracer_param_update(self, context):
    try:
        from ..core.fluid_cache import invalidate_tracers
        invalidate_tracers()
    except Exception:
        pass
    _invalidate_fluid_overlay(self, context)


class FluidEmitterItem(PropertyGroup):
    """One closed mesh emitter (or nozzle) attached to a FluidSimItem."""

    obj_uuid: StringProperty(
        name="Object UUID",
        default="",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    name: StringProperty(
        name="名称",
        default="",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    aim: EnumProperty(
        name="吹风方式",
        items=[
            ("WORLD", "世界风速", "按世界坐标系风速矢量吹风（叠加物体自身运动）"),
            ("OBJECT_AXIS", "物体 Z 轴", "沿物体自身 +Z 轴以指定风速吹风（随物体旋转）"),
        ],
        default="WORLD",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    velocity: FloatVectorProperty(
        name="风速 (m/s)",
        size=3,
        default=(0.0, 0.0, 0.0),
        subtype="VELOCITY",
        description="世界坐标系下发射器内部吹出的风速（m/s）",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    speed: FloatProperty(
        name="风速 (m/s)",
        default=5.0,
        soft_min=-50.0,
        soft_max=50.0,
        description="沿物体自身 +Z 轴方向吹出的风速（m/s）",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    use_frame_range: BoolProperty(
        name="限制帧范围",
        default=False,
        description="开启后仅在起始帧至结束帧区间内吹风",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    frame_start: IntProperty(
        name="起始帧",
        default=1,
        min=0,
        description="发射器开始吹风的 Blender 帧号",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    frame_end: IntProperty(
        name="结束帧",
        default=120,
        min=1,
        description="发射器停止吹风的 Blender 帧号",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Nozzle metadata (for interactive viewport handles & resize API)
    nozzle_shape: EnumProperty(
        name="风嘴形状",
        items=[
            ("NONE", "普通网格", "普通封闭网格发射器"),
            ("ROUND", "圆形风嘴", "圆形截面喷嘴"),
            ("SLOT", "条形风嘴", "矩形条缝截面喷嘴"),
        ],
        default="NONE",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    nozzle_radius: FloatProperty(
        name="风嘴半径",
        default=0.15,
        min=0.005,
        soft_max=5.0,
        unit="LENGTH",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    nozzle_width: FloatProperty(
        name="条缝宽度",
        default=0.30,
        min=0.005,
        soft_max=10.0,
        unit="LENGTH",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    nozzle_height: FloatProperty(
        name="条缝高度",
        default=0.08,
        min=0.005,
        soft_max=5.0,
        unit="LENGTH",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore


class FluidSimItem(PropertyGroup):
    """One two-way coupled air Fluid Simulator on the scene."""

    name: StringProperty(
        name="名称",
        default="Air",
        update=_on_fluid_sim_name_update,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    cell_from: EnumProperty(
        name="单元尺寸来源",
        items=[
            ("VALUE", "手动数值", "直接使用指定的最小单元尺寸"),
            ("SMALLEST_TRIANGLE", "按最小三角形", "根据受影响网格的最小三角形边长自动推导单元尺寸"),
        ],
        default="VALUE",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    cell_size: FloatProperty(
        name="单元尺寸 (m)",
        default=0.02,
        min=1e-4,
        soft_min=0.005,
        soft_max=0.5,
        precision=4,
        unit="LENGTH",
        description="最精细八叉树网格单元的边长（场景单位）；越小旋涡越精细但越耗时",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    cells_per_edge: FloatProperty(
        name="每边单元数",
        default=1.0,
        min=0.1,
        max=8.0,
        soft_min=0.5,
        soft_max=4.0,
        description="在基准三角形边长上布置多少个最细单元",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    smallest_cell: FloatProperty(
        name="最小单元下限",
        default=0.005,
        min=1e-4,
        soft_max=0.2,
        precision=4,
        unit="LENGTH",
        description="自动推导时单元边长不会小于此值",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    object_share: FloatProperty(
        name="初始物体网格占比",
        default=0.33,
        min=0.05,
        max=0.95,
        description="初始贴合表面的网格最多占用 Max Cells 的比例，余下留给流动中的空气",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    max_cells: IntProperty(
        name="最大单元数",
        default=4_000_000,
        min=BLOCK_CELLS,
        max=2_000_000_000,
        soft_min=50_000,
        soft_max=20_000_000,
        description="八叉树网格单元总数上限；超出后静止区域会自动粗化",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    air_density: FloatProperty(
        name="空气密度 (kg/m³)",
        default=1.2,
        min=1e-4,
        soft_min=0.1,
        soft_max=10.0,
        description="流体的物理密度，默认 1.2 kg/m³（常温空气）",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    wind: FloatVectorProperty(
        name="背景风速 (m/s)",
        size=3,
        default=(0.0, 0.0, 0.0),
        subtype="VELOCITY",
        description="初始及远场空气流速（Blender 世界坐标，m/s）",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    vorticity: FloatProperty(
        name="涡量增强",
        default=0.0,
        min=0.0,
        max=1.0,
        description="涡量约束强度（0~1），用于补回粗网格耗散掉的小尺度旋涡",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    two_way: BoolProperty(
        name="空气推动物体（双向耦合）",
        default=True,
        description="关闭后物体仍搅动空气，但空气不再反推物体",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Advanced Grid Settings
    detail: FloatProperty(
        name="流动细化灵敏度",
        default=1.0,
        min=0.1,
        max=10.0,
        description="流动区域自动细化的灵敏度（默认 1.0；调大到 4 约细化一级）",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    surface_cells: IntProperty(
        name="物体表面精细层厚度",
        default=4,
        min=3,
        max=64,
        description="物体表面两侧保持最细单元的层数",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    levels: IntProperty(
        name="八叉树层数",
        default=11,
        min=1,
        max=11,
        description="八叉树允许的最大层级数（每升高一层单元边长翻倍）",
        update=_invalidate_fluid_overlay,
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    rebuild_every: IntProperty(
        name="网格重建间隔（步）",
        default=4,
        min=1,
        max=100,
        description="每隔多少求解步重建一次自适应八叉树网格",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    # Pressure Solver Settings
    max_iterations: IntProperty(
        name="最大迭代次数",
        default=200,
        min=1,
        max=10000,
        description="每步压力求解器的最大共轭梯度迭代次数",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    residual: FloatProperty(
        name="相对残差",
        default=1e-4,
        min=1e-6,
        max=0.1,
        precision=6,
        description="压力求解停止的相对残差阈值",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    residual_speed: FloatProperty(
        name="绝对残差 (m/s)",
        default=0.0,
        min=0.0,
        soft_max=0.1,
        precision=6,
        description="平均散度流速低于此值时提前结束压力求解（0 表示禁用）",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    sweeps: IntProperty(
        name="平滑迭代步数",
        default=2,
        min=1,
        max=16,
        description="多重网格每一层的平滑步数",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    stop_unsolved: BoolProperty(
        name="超限中止",
        default=False,
        description="压力求解达到最大迭代仍未收敛时立即中止仿真",
        options=NOT_ANIMATABLE,
    )  # pyright: ignore
    emitters: CollectionProperty(type=FluidEmitterItem, options=NOT_ANIMATABLE)  # pyright: ignore
    emitters_index: IntProperty(default=-1, options=NOT_ANIMATABLE)  # pyright: ignore


def compute_strand_summary(density: float, diameter: float) -> tuple[float, float]:
    """Return (strand_count, packed_bundle_diameter_mm) for a ROD group."""
    d = max(float(diameter), 1e-7)
    single_mass_per_m = FIBER_DENSITY * 0.25 * math.pi * (d ** 2)
    count = max(1.0, float(density) / single_mass_per_m)
    packed_mm = d * math.sqrt(count) * 1000.0
    return count, packed_mm


def get_groups_for_fluid_sim(scene, sim_name: str) -> list:
    from .groups import iterate_active_object_groups
    out = []
    if not sim_name:
        return out
    for grp in iterate_active_object_groups(scene):
        if grp.object_type == "SAND":
            continue
        if getattr(grp, "fluid_sim", "") == sim_name:
            out.append(grp)
    return out


def resolve_emitter_object(emitter_item):
    from ..core.uuid_registry import get_object_by_uuid
    obj = get_object_by_uuid(emitter_item.obj_uuid) if emitter_item.obj_uuid else None
    if obj is None and emitter_item.name:
        obj = bpy.data.objects.get(emitter_item.name)
    return obj


def check_mesh_closed_and_oriented(verts: np.ndarray, faces: np.ndarray) -> tuple[bool, str]:
    """Check if triangulated mesh (verts, faces) is a closed, consistently oriented surface."""
    n_vert = len(verts)
    if n_vert == 0 or len(faces) == 0:
        return False, "网格没有三角面"
    tri = np.asarray(faces, dtype=np.int64)
    if np.any((tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 2] == tri[:, 0])):
        return False, "存在退化三角形"
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=0)
    forward = edges[:, 0] < edges[:, 1]
    key = np.minimum(edges[:, 0], edges[:, 1]) * n_vert + np.maximum(edges[:, 0], edges[:, 1])
    unique, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(-1)
    uses = np.bincount(inv, minlength=len(unique))
    open_edges = int(np.count_nonzero(uses % 2))
    if open_edges:
        return False, f"网格未封闭（有 {open_edges} 条开放边），请封口或按距离合并顶点"
    balance = np.bincount(inv, weights=np.where(forward, 1.0, -1.0), minlength=len(unique))
    flipped = int(np.count_nonzero(balance))
    if flipped:
        return False, f"法线朝向不一致（{flipped} 条边反向），请重新计算外侧法线"
    return True, ""


def extract_local_tri_mesh(obj, depsgraph=None) -> tuple[np.ndarray, np.ndarray]:
    """Extract triangulated local-space (V, F) of a mesh object."""
    eval_obj = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    mesh = eval_obj.to_mesh()
    try:
        mesh.calc_loop_triangles()
        n_v = len(mesh.vertices)
        V = np.empty(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", V)
        V = V.reshape(n_v, 3)
        n_t = len(mesh.loop_triangles)
        F = np.empty(n_t * 3, dtype=np.uint32)
        mesh.loop_triangles.foreach_get("vertices", F)
        F = F.reshape(n_t, 3)
        return V.copy(), F.copy()
    finally:
        eval_obj.to_mesh_clear()


def validate_emitter_item(context, emitter_item, sim, active_group_uuids: set | None = None) -> tuple[bool, str]:
    """Validate one FluidEmitterItem before Transfer or for UI warning icons."""
    obj = resolve_emitter_object(emitter_item)
    if obj is None:
        return False, "找不到发射器物体（可能已被删除）"
    if obj.name not in context.scene.objects:
        return False, "物体不在当前场景中"
    if obj.type != "MESH":
        return False, "发射器必须是网格（Mesh）物体"
    if obj.hide_viewport:
        return False, "发射器在视口中被禁用（hide_viewport）"
    if active_group_uuids is None:
        from .groups import iterate_active_object_groups
        active_group_uuids = {
            a.uuid
            for g in iterate_active_object_groups(context.scene)
            for a in g.assigned_objects
            if a.included and a.uuid
        }
    if emitter_item.obj_uuid and emitter_item.obj_uuid in active_group_uuids:
        return False, "发射器不能同时加入任何物理组（发射器不是碰撞体）"
    # Check scale determinant (zero or mirrored)
    det = float(obj.matrix_world.to_3x3().determinant())
    if not math.isfinite(det) or abs(det) < 1e-12:
        return False, "发射器缩放为零"
    if det < 0.0:
        return False, "发射器存在负缩放/镜像翻转，请应用缩放或取消镜像"
    # Check deforming modifiers / shape keys
    if obj.data and obj.data.shape_keys and len(obj.data.shape_keys.key_blocks) > 1:
        return False, "发射器包含形态键形变（仅支持刚体变换）"
    for mod in obj.modifiers:
        if mod.show_viewport and mod.type in {
            "ARMATURE", "CLOTH", "SOFT_BODY", "LATTICE", "MESH_DEFORM",
            "SURFACE_DEFORM", "SIMPLE_DEFORM", "CAST", "WAVE", "DISPLACE",
        }:
            return False, f"发射器含形变修改器 {mod.name}（仅支持刚体变换）"
    try:
        V, F = extract_local_tri_mesh(obj)
        ok, err = check_mesh_closed_and_oriented(V, F)
        if not ok:
            return False, err
    except Exception as exc:
        return False, f"读取网格失败: {exc}"
    if emitter_item.use_frame_range and emitter_item.frame_end <= emitter_item.frame_start:
        return False, "结束帧必须大于起始帧"
    return True, ""


def emitter_is_idle(emitter_item, obj) -> bool:
    """True when an emitter has zero velocity and no apparent animation."""
    if emitter_item.aim == "OBJECT_AXIS":
        has_vel = abs(float(emitter_item.speed)) > 1e-9
    else:
        has_vel = any(abs(float(v)) > 1e-9 for v in emitter_item.velocity)
    if has_vel:
        return False
    if obj is not None:
        if obj.animation_data and obj.animation_data.action:
            return False
        if obj.parent is not None or len(obj.constraints) > 0:
            return False
    return True


def collect_sim_geometry_stats(context, sim) -> tuple[np.ndarray, float, float]:
    """Return (world_points_Nx3, area_weighted_1pct_edge, surface_area) for objects in `sim`."""
    scene = context.scene
    depsgraph = context.evaluated_depsgraph_get()
    groups = get_groups_for_fluid_sim(scene, sim.name)
    from ..core.uuid_registry import resolve_assigned

    pts_list = []
    edge_lengths = []
    edge_areas = []
    total_area = 0.0

    for grp in groups:
        for assigned in grp.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is None or obj.name not in scene.objects:
                continue
            if obj.type == "MESH":
                eval_obj = obj.evaluated_get(depsgraph)
                mesh = eval_obj.to_mesh()
                try:
                    n_v = len(mesh.vertices)
                    if n_v == 0:
                        continue
                    v_local = np.empty(n_v * 3, dtype=np.float64)
                    mesh.vertices.foreach_get("co", v_local)
                    v_local = v_local.reshape(n_v, 3)
                    M = np.asarray(obj.matrix_world, dtype=np.float64)
                    v_world = v_local @ M[:3, :3].T + M[:3, 3]
                    pts_list.append(v_world)
                    mesh.calc_loop_triangles()
                    n_t = len(mesh.loop_triangles)
                    if n_t > 0:
                        tris = np.empty(n_t * 3, dtype=np.int64)
                        mesh.loop_triangles.foreach_get("vertices", tris)
                        tris = tris.reshape(n_t, 3)
                        p0, p1, p2 = v_world[tris[:, 0]], v_world[tris[:, 1]], v_world[tris[:, 2]]
                        areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
                        total_area += float(np.sum(areas))
                        e01 = np.linalg.norm(p1 - p0, axis=1)
                        e12 = np.linalg.norm(p2 - p1, axis=1)
                        e20 = np.linalg.norm(p0 - p2, axis=1)
                        tri_edge = np.minimum(np.minimum(e01, e12), e20)
                        valid = areas > 1e-12
                        if np.any(valid):
                            edge_lengths.append(tri_edge[valid])
                            edge_areas.append(areas[valid])
                finally:
                    eval_obj.to_mesh_clear()
            elif obj.type == "CURVE":
                # Sample bounding box corners for curve/hair guides
                M = np.asarray(obj.matrix_world, dtype=np.float64)
                bb = np.asarray([list(c) for c in obj.bound_box], dtype=np.float64)
                pts_list.append(bb @ M[:3, :3].T + M[:3, 3])

    for em in sim.emitters:
        obj = resolve_emitter_object(em)
        if obj is None or obj.type != "MESH":
            continue
        M = np.asarray(obj.matrix_world, dtype=np.float64)
        bb = np.asarray([list(c) for c in obj.bound_box], dtype=np.float64)
        pts_list.append(bb @ M[:3, :3].T + M[:3, 3])

    all_pts = np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float64)
    p01_edge = 0.02
    if edge_lengths:
        el = np.concatenate(edge_lengths)
        ea = np.concatenate(edge_areas)
        order = np.argsort(el)
        el = el[order]
        cum = np.cumsum(ea[order])
        cutoff = 0.01 * cum[-1]
        idx = int(np.searchsorted(cum, cutoff))
        p01_edge = float(el[min(idx, len(el) - 1)])
    return all_pts, p01_edge, total_area


def resolve_effective_cell_size(context, sim, *, geometry_stats=None) -> tuple[float, str, int, float]:
    """Compute effective cell_size (in scene units), reason note, est starting cells, and max GPU MB.

    For SMALLEST_TRIANGLE, uses the 1% area-weighted smallest triangle edge divided by
    cells_per_edge, clamped by smallest_cell and by object_share * max_cells.
    """
    max_mb = (float(sim.max_cells) * BYTES_PER_CELL_ESTIMATE) / (1024.0 * 1024.0)
    if geometry_stats is None:
        geometry_stats = collect_sim_geometry_stats(context, sim)
    if sim.cell_from == "VALUE":
        h = max(float(sim.cell_size), 1e-4)
        _, _, area = geometry_stats
        est_finest = int(max(BLOCK_CELLS, (area / max(h * h, 1e-12)) * (2.0 * sim.surface_cells))) if area > 0 else BLOCK_CELLS
        est_total = int(est_finest * 1.35)
        return h, "", est_total, max_mb

    all_pts, p01_edge, area = geometry_stats
    if len(all_pts) == 0 or area <= 0.0:
        h = max(float(sim.smallest_cell), float(sim.cell_size))
        return h, "无关联表面网格，使用默认尺寸", BLOCK_CELLS, max_mb

    raw_h = p01_edge / max(float(sim.cells_per_edge), 0.1)
    h = raw_h
    reason = "按最小三角形"
    if h < float(sim.smallest_cell):
        h = float(sim.smallest_cell)
        reason = "受最小单元下限限制"

    budget = max(float(BLOCK_CELLS), float(sim.max_cells) * float(sim.object_share))
    # Approximate starting cells: surface band (~2*surface_cells * area / h^2) * 1.35 for coarser levels
    est_at_h = (area / max(h * h, 1e-12)) * (2.0 * float(sim.surface_cells)) * 1.35
    if est_at_h > budget:
        h_budget = math.sqrt((area * 2.0 * float(sim.surface_cells) * 1.35) / budget)
        if h_budget > h:
            h = h_budget
            reason = "受最大单元数占比限制"
    est_total = int(max(BLOCK_CELLS, (area / max(h * h, 1e-12)) * (2.0 * float(sim.surface_cells)) * 1.35))
    return float(h), reason, est_total, max_mb


def emitter_cells_across(obj, cell_size: float) -> float | None:
    """Estimate opening width of an OBJECT_AXIS nozzle in finest cells."""
    if obj is None or cell_size <= 0.0:
        return None
    dims = obj.dimensions
    # Opening lies in local XY plane (blowing along local +Z)
    opening = min(float(dims.x), float(dims.y))
    if opening <= 0.0:
        return 0.0
    return opening / float(cell_size)


classes = (
    FluidEmitterItem,
    FluidSimItem,
)


def register():
    from .. import i18n as _ppf_i18n
    for cls in classes:
        _ppf_i18n.register_class(cls)


def unregister():
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
