# File: core/encoder/fluid_sim.py
# License: Apache v2.0

"""Clean-room CBOR encoder for Two-Way Fluid Simulator (`param["fluid_sim"]`).

Converts Blender Z-up coordinates to Solver Y-up coordinates `(x, z, -y)`
for wind, emitter mesh vertices, emitter object-to-world transforms, and
emitter velocities. Keeps lengths in user scene units (solver applies
`world_scaling`), and `strand_diameter` in physical meters.
"""

import math
import numpy as np

from ...models.fluid_sim import (
    DEFAULT_STRAND_DIAMETER,
    check_mesh_closed_and_oriented,
    extract_local_tri_mesh,
    resolve_effective_cell_size,
    resolve_emitter_object,
    validate_emitter_item,
)
from ...models.groups import get_addon_data
from . import _swap_axes, frame_to_time

_CHUNK_BYTES = 65536


def _chunk_bytes(data: bytes) -> list[bytes]:
    if not data:
        return [b""]
    return [data[i : i + _CHUNK_BYTES] for i in range(0, len(data), _CHUNK_BYTES)]

# Orthogonal basis change: Blender Z-up -> Solver Y-up: (x, y, z) -> (x, z, -y)
_R_Z2Y = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
_R_Y2Z = _R_Z2Y.T


def _blender_mat4_to_solver_3x4(mat4_blender: np.ndarray) -> np.ndarray:
    """Convert a 4x4 Blender object-to-world matrix to a 3x4 row-major Solver Y-up matrix.

    For any local point p_b, p_s = R_z2y @ p_b, and world point:
      M_s @ [p_s; 1] = R_z2y @ (M_b[:3,:3] @ p_b + M_b[:3,3])
                     = (R_z2y @ M_b[:3,:3] @ R_z2y.T) @ p_s + (R_z2y @ M_b[:3,3]).
    """
    A = _R_Z2Y @ mat4_blender[:3, :3] @ _R_Y2Z
    t = _R_Z2Y @ mat4_blender[:3, 3]
    out = np.empty((3, 4), dtype=np.float32)
    out[:, :3] = A
    out[:, 3] = t
    return out


def _sample_emitter_transforms(context, obj, start_frame: int, frame_count: int) -> np.ndarray:
    """Sample `(K, 3, 4)` float32 Solver Y-up transforms for `obj` across the solve range.

    If the object has no animation, parent, or constraints, returns a single-sample
    `(1, 3, 4)` transform without scrubbing the timeline.
    """
    has_motion = bool(
        (obj.animation_data and (obj.animation_data.action or obj.animation_data.drivers))
        or obj.parent is not None
        or len(obj.constraints) > 0
    )
    if not has_motion or frame_count <= 1:
        M = np.asarray(obj.matrix_world, dtype=np.float64)
        det = float(np.linalg.det(M[:3, :3]))
        if not math.isfinite(det) or det <= 1e-12:
            raise ValueError(
                f"流体发射器 '{obj.name}' 存在零缩放或镜像负缩放，无法传输"
            )
        return _blender_mat4_to_solver_3x4(M)[None, :, :]

    scene = context.scene
    saved_frame = scene.frame_current
    saved_subframe = scene.frame_subframe
    mats = np.empty((frame_count, 3, 4), dtype=np.float32)
    try:
        for k in range(frame_count):
            scene.frame_set(start_frame + k)
            M = np.asarray(obj.matrix_world, dtype=np.float64)
            det = float(np.linalg.det(M[:3, :3]))
            if not math.isfinite(det) or abs(det) < 1e-12:
                raise ValueError(
                    f"流体发射器 '{obj.name}' 在第 {start_frame + k} 帧缩放为零"
                )
            if det < 0.0:
                raise ValueError(
                    f"流体发射器 '{obj.name}' 在第 {start_frame + k} 帧出现负缩放/镜像翻转"
                )
            mats[k] = _blender_mat4_to_solver_3x4(M)
    finally:
        scene.frame_set(saved_frame, subframe=saved_subframe)

    # Collapse constant tracks to a single sample to keep payload tiny.
    if np.allclose(mats, mats[0:1], rtol=0.0, atol=1e-7):
        return mats[0:1].copy()
    return mats


def encode_fluid_sim(context, groups, state, start_frame: int, frame_count: int, fps: float):
    """Build `param["fluid_sim"]` dict or return `None` when no fluid sim exists.

    Also verifies that no active group references a deleted fluid simulator.
    """
    sims = list(state.fluid_sims)
    sim_by_name = {s.name: s for s in sims}

    # Check groups referencing missing sims
    for grp in groups:
        if grp.object_type == "SAND":
            continue
        chosen = getattr(grp, "fluid_sim", "").strip()
        if chosen and chosen not in sim_by_name:
            raise ValueError(
                f"物理组 '{grp.name}' 关联的流体模拟器 '{chosen}' 已不存在，"
                "请在材质参数中重新选择或清空"
            )

    if not sims:
        return None

    active_group_uuids = {
        a.uuid
        for g in groups
        for a in g.assigned_objects
        if a.included and a.uuid
    }

    # Collect per-sim coupled objects and rod strand diameters
    objects_by_sim: dict[str, list[str]] = {s.name: [] for s in sims}
    strands_by_sim: dict[str, dict[str, float]] = {s.name: {} for s in sims}
    seen_obj_sim: dict[str, str] = {}

    for grp in groups:
        if grp.object_type == "SAND":
            continue
        chosen = getattr(grp, "fluid_sim", "").strip()
        if not chosen:
            continue
        is_rod = grp.object_type == "ROD"
        strand_d = float(getattr(grp, "fluid_strand_diameter", DEFAULT_STRAND_DIAMETER))
        if is_rod and (not math.isfinite(strand_d) or strand_d <= 0.0):
            raise ValueError(
                f"ROD 物理组 '{grp.name}' 的单根发丝直径（{strand_d}）必须大于 0"
            )
        for assigned in grp.assigned_objects:
            if not assigned.included or not assigned.uuid:
                continue
            uid = assigned.uuid
            prev = seen_obj_sim.get(uid)
            if prev is not None and prev != chosen:
                raise ValueError(
                    f"物体 '{assigned.name}' 同时归属于两个流体模拟器（'{prev}' 与 '{chosen}'），"
                    "每个物体只能受一个流体模拟器影响"
                )
            seen_obj_sim[uid] = chosen
            if uid not in objects_by_sim[chosen]:
                objects_by_sim[chosen].append(uid)
            if is_rod:
                strands_by_sim[chosen][uid] = strand_d

    depsgraph = context.evaluated_depsgraph_get()
    encoded_sims = []

    for sim in sims:
        eff_cell, reason, _, _ = resolve_effective_cell_size(context, sim)
        if sim.cell_from == "SMALLEST_TRIANGLE":
            print(
                f"[Fluid Simulator '{sim.name}'] cell_size = {eff_cell:.5f} m ({reason})"
            )

        emitters_out = []
        used_emitter_names: set[str] = set()
        for em_idx, em in enumerate(sim.emitters):
            ok, err = validate_emitter_item(context, em, sim, active_group_uuids)
            if not ok:
                raise ValueError(
                    f"流体模拟器 '{sim.name}' 的发射器 '{em.name or em_idx}': {err}"
                )
            obj = resolve_emitter_object(em)
            V_bl, F_u4 = extract_local_tri_mesh(obj, depsgraph)
            ok_mesh, err_mesh = check_mesh_closed_and_oriented(V_bl, F_u4)
            if not ok_mesh:
                raise ValueError(
                    f"流体模拟器 '{sim.name}' 的发射器 '{obj.name}': {err_mesh}"
                )
            # Local vertices: Blender Z-up -> Solver Y-up
            V_solver = np.ascontiguousarray(
                (V_bl.astype(np.float64) @ _R_Z2Y.T).astype("<f4")
            )
            F_solver = np.ascontiguousarray(F_u4.astype("<u4"))
            transforms = _sample_emitter_transforms(context, obj, start_frame, frame_count)

            if em.aim == "OBJECT_AXIS":
                # Local +Z in Blender becomes local +Y in Solver Y-up
                vel_solver = [0.0, float(em.speed), 0.0]
                follow = True
            else:
                vel_solver = [float(x) for x in _swap_axes(tuple(em.velocity))]
                follow = False

            if em.use_frame_range:
                t_start = max(0.0, float(frame_to_time(int(em.frame_start), fps, start_frame)))
                t_end = float(frame_to_time(int(em.frame_end), fps, start_frame))
                if t_end <= t_start:
                    raise ValueError(
                        f"流体模拟器 '{sim.name}' 的发射器 '{obj.name}': 结束帧必须在起始帧之后"
                    )
            else:
                t_start = 0.0
                t_end = -1.0

            em_name = (obj.name or em.name or f"emitter-{em_idx}").strip()
            base_name = em_name
            suffix = 1
            while em_name in used_emitter_names:
                em_name = f"{base_name}-{suffix}"
                suffix += 1
            used_emitter_names.add(em_name)

            emitters_out.append({
                "name": em_name,
                "vert": _chunk_bytes(V_solver.tobytes()),
                "face": _chunk_bytes(F_solver.tobytes()),
                "transforms": _chunk_bytes(np.ascontiguousarray(transforms, dtype="<f4").tobytes()),
                "t0": 0.0,
                "dt": 1.0 / float(fps),
                "velocity": vel_solver,
                "follow": follow,
                "start": t_start,
                "end": t_end,
            })

        sim_entry = {
            "name": sim.name,
            "cell_size": float(eff_cell),
            "max_cells": int(sim.max_cells),
            "air_density": float(sim.air_density),
            "wind": [float(x) for x in _swap_axes(tuple(sim.wind))],
            "vorticity": float(sim.vorticity),
            "detail": float(sim.detail),
            "surface_cells": int(sim.surface_cells),
            "levels": int(sim.levels),
            "rebuild_every": int(sim.rebuild_every),
            "max_iterations": int(sim.max_iterations),
            "residual": float(sim.residual),
            "residual_speed": float(sim.residual_speed),
            "sweeps": int(sim.sweeps),
            "stop_unsolved": bool(sim.stop_unsolved),
            "two_way": bool(sim.two_way),
            "objects": objects_by_sim[sim.name],
            "strand_diameter": strands_by_sim[sim.name],
            "emitters": emitters_out,
        }
        encoded_sims.append(sim_entry)

    return {"sims": encoded_sims}
