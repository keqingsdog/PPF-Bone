"""Original AutoClose v3 geometry with PPF source IDs and contact ownership."""
import os

import numpy as np


def _load_windows_rtree():
    # Rtree 1.4.1's DLL finder strips whitespace and trailing semicolons
    # before temporarily extending PATH, then restores the stripped value.
    # Restore the exact process value; do not loosen the build fingerprint.
    original_path = os.environ.get("PATH")
    try:
        from rtree import index as _index
    except (ImportError, OSError, AttributeError) as exc:
        raise ValueError("AutoClose 需要同一运行库的 Rtree 及匹配的空间索引 DLL，请修复依赖后重试") from exc
    finally:
        current = os.environ.get("PATH")
        # Only undo the exact Rtree 1.4.1 normalisation. Any unrelated
        # mutation stays visible to the enclosing build fingerprint.
        if current != original_path and current == (original_path or "").strip().rstrip(";"):
            if original_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = original_path


def _load_autoclose():
    if os.name == "nt":
        _load_windows_rtree()
    try:
        from .ppf_autoclose.core import Config, BuildError, build_selected
    except (ImportError, OSError) as exc:
        raise ValueError("AutoClose 依赖缺失或加载失败，请修复当前运行库，不会更改模型") from exc
    return Config, BuildError, build_selected


def _tetgen_preserving_cap(vertices,faces,options=None):
    # Same no-bisection frontend mesher already used for the ordinary Solid
    # build. Restore exact passed-in vertex positions/indices before audit.
    # No options override: no new solver or quality threshold.
    from ._mixed_cells_ import _tetgen, _canonical, _restore_ids
    nodes=list(vertices)
    raw,surface,tets=_tetgen(vertices,_canonical(faces),options or {})
    mapped=_restore_ids(nodes,faces,raw,surface,tets)
    return np.asarray(nodes,dtype=np.float64),mapped


def build_native(x, faces, selected, basis, *, thickness=None, mode="auto",
                 parent_policy="auto", direction_policy="auto", rest_translation=None, rest_scaling=1., adaptive=True):
    """Generate a physical domain without replacing any original vertex/face."""
    Config, BuildError, build_selected = _load_autoclose()
    transform = np.eye(3) if basis is None else np.asarray(basis, dtype=np.float64)
    if (transform.shape != (3, 3) or not np.isfinite(transform).all()
            or np.linalg.det(transform) <= 0 or np.linalg.cond(transform) > 1e6):
        raise ValueError("网格世界空间变换不可逆，无法识别封底方向")
    world = np.asarray(x, dtype=np.float64) @ transform.T
    cfg = Config(mode=mode, thickness=thickness, parent_policy=parent_policy,
                 direction_policy=direction_policy, allow_proxy=False,
                 allow_invalid_collision_source=False, collision_repair="strict",
                 native_rest_translation=None if rest_translation is None else tuple(rest_translation),
                 native_rest_scaling=rest_scaling)
    try:
        result = build_selected(world, faces, selected, cfg, _constrained_mesher=_tetgen_preserving_cap)
    except BuildError as exc:
        details = "；".join(
            f"{row['route']}: {row.get('reason', '')}" for row in exc.trace)
        raise ValueError(f"AutoClose v3 保原网格构建失败：{exc}"
                         + (f"（{details}）" if details else "")) from exc
    components = result.metadata['components']
    if adaptive and mode == "auto" and len(components) == 1 and components[0]["route"] in (
            "nonplanar_cap_alternate_tetgen", "planar_cap_alternate_tetgen"):
        try:
            from .ppf_autoclose.adaptive_plane import suggest_for_v3
            result = suggest_for_v3(world, faces, result, cfg)
        except (ImportError, OSError, ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
            # Preserve exact V3 points, topology, solve contracts, and warnings.
            # No uninformed thickness fallthrough after a certified V3 result.
            print(f"[PPF Solid] 自适应平底未获验证，保留原边直接封盖：{exc}", flush=True)
            components[0]["adaptive_cap_refusal"] = str(exc)
    from dataclasses import replace
    from .ppf_autoclose.core import check_native_rest, repair_native_interior, GeometryError
    try:
        condition=check_native_rest(result.vertices,result.tets,rest_translation,scaling=rest_scaling,
            margin=any(c["route"]=="nonplanar_cap_adaptive_planes_tetgen" for c in result.metadata["components"]))
    except GeometryError:
        # Retain the order of valid large-volume routes before any thickness.
        # Native incompatibility cannot pass as finished geometry.
        def rest_safe_mesher(v,f):
            attempts=[]
            for options in ({},{"min_ratio":1.35},{"min_ratio":1.10}):
                try:
                    a,b=_tetgen_preserving_cap(v,f,options)
                    from .ppf_autoclose.geometry import orient_tets
                    b=orient_tets(a,b)
                    a=repair_native_interior(a,b,len(v))
                    check_native_rest(a,b,margin=False)
                    return a,b
                except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                    attempts.append(str(exc))
            raise GeometryError("paired TetGen native rest check: "+str(attempts))
        try:
            result=build_selected(world,faces,selected,replace(cfg,require_native_rest=True),_constrained_mesher=rest_safe_mesher)
            condition=check_native_rest(result.vertices,result.tets,rest_translation,margin=False,scaling=rest_scaling)
        except (BuildError,GeometryError) as exc:
            details="；".join(f"{e['route']}: {e.get('reason','')}" for e in getattr(exc,'trace',[]))
            raise ValueError(f"AutoClose 无符合求解器原生静止形状精度的自动封底：{exc}（{details}）") from exc
        result.metadata["native_rest_retry"]=True
    result.metadata["native_rest_condition"]=condition
    ids = result.source_vertex_ids
    mi, mw = result.map_indices, result.map_weights
    retained = mi[:, 0]
    if (not result.metadata["native_surface"]
            or not result.metadata["source_collision_valid"]
            or len(np.unique(retained)) != len(ids)
            or not np.array_equal(mw, np.broadcast_to([1., 0., 0., 0.], mw.shape))
            or not np.array_equal(result.vertices[retained], world[ids])
            or not np.array_equal(np.sort(result.boundary_source_face_index[result.boundary_is_original]),
                                  np.arange(len(selected)))
            or np.any(result.boundary_collision_enabled[~result.boundary_is_original])):
        raise ValueError("AutoClose 输出改变了原网格或打开了补面碰撞")
    to_global = np.full(len(result.vertices), -1, dtype=np.int64)
    to_global[retained] = ids
    new_boundary = np.setdiff1d(np.unique(result.boundary_faces), retained)
    # Prism routes emit n source nodes followed by their n copies.
    # Track exact provenance per component, including multi-island batches.
    # Non-prism nodes (including star centers) have no source identity.
    back = np.full(len(result.vertices), -1, dtype=np.int64)
    for part in result.metadata["components"]:
        if part["route"] not in ("heightfield_thickness", "heightfield_flat_bottom", "normal_prism"):
            continue
        first, stop = part["physical_vertex_range"]
        local = (retained >= first) & (retained < stop)
        n = int(local.sum())
        if 2 * n != stop - first or not np.array_equal(np.sort(retained[local]), np.arange(first, first+n)):
            raise ValueError("AutoClose 棱柱点的来源不明确，请重新构建")
        back[retained[local] + n] = ids[local]
    result.metadata["boundary_source_ids"] = back[new_boundary].tolist()
    to_global[new_boundary] = np.arange(len(x), len(x) + len(new_boundary))
    inverse = np.linalg.inv(transform).T
    nodes = np.vstack((x, result.vertices[new_boundary] @ inverse))
    generated = to_global[result.boundary_faces[~result.boundary_is_original]]
    interior = np.flatnonzero(to_global < 0)
    to_global[interior] = -1 - np.arange(len(interior))
    prebuilt = (to_global[result.tets], result.vertices[interior] @ inverse, result.metadata)
    return nodes, generated, prebuilt
