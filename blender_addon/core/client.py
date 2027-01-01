# Fork modification: changed from the upstream baseline.
# File: client.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Re-exports the event-driven ``CommunicatorFacade`` as the ``communicator``
# singleton, plus the helpers operators and UI code call directly. State
# transitions go through the pure ``transition()`` function in
# ``core/transitions.py``.
#
# The ``communicator`` re-export here is a backward-compatible surface for
# legacy UI and MCP call sites; new core code should import the singleton
# directly from ``core/facade.py`` (its definition site, which is import-cycle
# free) rather than going through this module.

import collections
import os
import re
import sys
import threading
import time

import bpy  # pyright: ignore
import numpy

from ..models.console import console
from ..models.groups import get_addon_data, iterate_active_object_groups
from .facade import communicator, engine
from .pc2 import (
    append_pc2_frame,
    cache_placement_is_stale,
    clear_gap_tracking,
    close_live_pc2_writer,
    close_live_pc2_writers,
    create_pc2_file,
    ensure_curve_handler,
    fill_gap_frames,
    fsync_pc2_paths,
    get_pc2_path,
    has_static_deform_animation,
    get_static_deform_cache,
    live_append_pc2_frame,
    live_overwrite_pc2_frame,
    live_pc2_writer,
    load_curve_cache,
    mark_real_frame,
    needs_cache_visibility_keys,
    object_pc2_key,
    object_pc2_key_readonly,
    overwrite_pc2_frame,
    read_pc2_frame_count,
    read_pc2_n_verts,
    register_live_pc2_writer,
    setup_mesh_cache_modifier,
)
from .status import (
    CommunicatorInfo,
    ConnectionInfo,
    RemoteStatus,
)
from .transform import inv_world_matrix


# Per-target apply state. ``needs_per_frame`` is True for meshes of any
# object type whose matrix_world can vary across frames (fcurves, NLA,
# drivers, parent chain, constraints). For those, ``constant_inv`` is
# None and the apply loop refreshes the inverse from a per-tick
# ``scene.frame_set`` before each write. For everyone else
# ``constant_inv`` carries a pre-snapshotted ``inv_world_matrix(obj)``
# numpy (4,4) and the loop skips the per-frame depsgraph eval.
_ApplyTarget = collections.namedtuple(
    "_ApplyTarget",
    ["uuid", "obj", "map", "object_type", "needs_per_frame", "constant_inv"],
)

_applying_animation = False
_pending_fsync_pc2_paths: set[str] = set()
_pc2_fsync_threads = []
# Monotonic time of the most recent live PC2 append.  Idle FramePump ticks
# between solver frames must not fsync 571 files after every single frame;
# a quiet-period flush commits them once, while end/error/clear still flush.
_last_pc2_write_at = 0.0
_LIVE_FSYNC_QUIET_S = 2.0
# obj.as_pointer() -> (uuid, blend_filepath, key, pc2_path).  Avoids re-running
# object_pc2_key()/get_pc2_path() (and their disk existence probes) for every
# object on every frame.
_PC2_IDENTITY_CACHE: dict = {}
# Last built apply-target list, reused across FramePump ticks of one session.
_APPLY_TARGET_CACHE = {
    "scene": None, "map": None, "epoch": None,
    "targets": None, "any_per_frame": False,
}
# (session_id, packet_generation, epoch) once mesh ownership was proven.
_OWNERSHIP_CONFIRMED = None
# Live display-commit coalescing (see `_apply_animation_impl`).  The solver
# output is persisted frame by frame immediately (bone pose cache, statistics,
# PC2 files), but the expensive display commit — tagging every written mesh,
# one `scene.frame_set` (full-scene depsgraph) and one viewport redraw — is
# coalesced while a live backlog is draining, at most once per interval (or
# immediately when the queue becomes empty so the final frame is never left
# unshown).  ``_LIVE_DISPLAY_PENDING`` keeps the not-yet-displayed frame
# across pump ticks; ``_last_commit`` stores the last commit timestamp.
_LIVE_DISPLAY_MIN_INTERVAL_S = 0.75
_LIVE_DISPLAY_PENDING: dict = {}


def _flush_pending_pc2_fsync(background: bool = False) -> None:
    if not _pending_fsync_pc2_paths:
        return
    paths = list(_pending_fsync_pc2_paths)
    _pending_fsync_pc2_paths.clear()
    if background:
        # Live idle flush: 571 FlushFileBuffers calls can block the main
        # thread for tens of seconds on Windows.  Durability is preserved,
        # only the waiting moves off the UI thread.  The PC2 bytes were
        # already written + flushed by the writer, so readers are unaffected.
        def _run():
            try:
                fsync_pc2_paths(paths)
            except Exception:
                pass
        thread = threading.Thread(target=_run, name="ppf-pc2-fsync", daemon=True)
        _pc2_fsync_threads[:] = [t for t in _pc2_fsync_threads if t.is_alive()]
        _pc2_fsync_threads.append(thread)
        thread.start()
        return
    fsync_pc2_paths(paths)


def wait_for_pc2_fsync():
    """Wait for submitted background flushes before a writer can close."""
    for thread in _pc2_fsync_threads:
        thread.join()
    _pc2_fsync_threads.clear()


def _cached_pc2_key_path(obj):
    """Return (key, pc2_path) for obj with a per-object/per-UUID cache."""
    from .uuid_registry import get_object_uuid
    uid = get_object_uuid(obj)
    if uid:
        rec = _PC2_IDENTITY_CACHE.get(obj.as_pointer())
        if rec is not None and rec[0] == uid and rec[1] == bpy.data.filepath:
            return rec[2], rec[3]
        key = object_pc2_key(obj)
        path = get_pc2_path(key)
        _PC2_IDENTITY_CACHE[obj.as_pointer()] = (uid, bpy.data.filepath, key, path)
        return key, path
    return object_pc2_key(obj), None


def _invalidate_apply_target_cache() -> None:
    global _OWNERSHIP_CONFIRMED
    _APPLY_TARGET_CACHE["scene"] = None
    _APPLY_TARGET_CACHE["map"] = None
    _APPLY_TARGET_CACHE["epoch"] = None
    _APPLY_TARGET_CACHE["targets"] = None
    _APPLY_TARGET_CACHE["any_per_frame"] = False
    _OWNERSHIP_CONFIRMED = None


@bpy.app.handlers.persistent
def clear_animation_caches(*_args):
    """Drop snapshots whose Blender IDs can change on clear, undo, or load."""
    _invalidate_apply_target_cache()
    _PC2_IDENTITY_CACHE.clear()
    _LIVE_DISPLAY_PENDING.clear()


def _id_has_frame_dependency(id_block):
    """Conservative check for a single ID (and its shape keys)."""
    ad = getattr(id_block, "animation_data", None)
    if ad is not None:
        try:
            if ad.action is not None or list(ad.nla_tracks) or list(ad.drivers):
                return True
        except Exception:
            return True
    try:
        if len(getattr(id_block, "constraints", ())) > 0:
            return True
    except Exception:
        pass
    try:
        if getattr(id_block, "rigid_body", None) is not None:
            return True
    except Exception:
        pass
    data = getattr(id_block, "data", None)
    sk = getattr(data, "shape_keys", None) if data is not None else None
    if sk is not None:
        adk = getattr(sk, "animation_data", None)
        if adk is not None:
            try:
                if adk.action is not None or list(adk.drivers):
                    return True
            except Exception:
                return True
    return False


def _known_mmd_ik_toggle_callback():
    """Recognize the audited MMD callback that updates only bone constraints.

    Unknown providers and versions retain the per-frame path. Inspect the
    actual RNA descriptor callback, so an override is not mistaken for MMD.
    """
    try:
        descriptor = getattr(bpy.types.PoseBone, "mmd_ik_toggle", None)
        callback = descriptor.keywords.get("update") if descriptor is not None else None
        module_name = getattr(callback, "__module__", "")
        suffix = ".properties.pose_bone"
        if not module_name.endswith("mmd_tools" + suffix):
            return False
        provider = sys.modules.get(module_name)
        package = sys.modules.get(module_name[:-len(suffix)])
        return (provider is not None and package is not None
                and getattr(provider, "_pose_bone_update_mmd_ik_toggle", None) is callback
                and getattr(package, "MMD_TOOLS_VERSION", None) == "4.5.7")
    except (AttributeError, TypeError):
        return False


def _armature_action_pose_only(arm, get_id_fcurves, cache):
    """Prove an armature OBJECT matrix is unaffected by its own action.

    Layered actions must resolve the assigned slot; an unresolved slot and an
    empty or unreadable action always take the conservative path.
    """
    action = arm.animation_data.action
    slot = getattr(arm.animation_data, "action_slot", None)
    key = (arm.as_pointer(), action.as_pointer(), slot.as_pointer() if slot is not None else None)
    if key in cache:
        return cache[key]
    safe = False
    try:
        if getattr(action, "is_action_layered", False):
            if slot is not None:
                curves = []
                for layer in action.layers:
                    for strip in layer.strips:
                        bag = strip.channelbag(slot)
                        if bag is not None:
                            curves.extend(bag.fcurves)
            else:
                curves = []
        else:
            curves = get_id_fcurves(arm) if get_id_fcurves is not None else []
        def pose_path_does_not_move_object(fc):
            path = str(fc.data_path)
            if re.fullmatch(r'pose\.bones\["(?:[^"\\]|\\.)*"\]\.(?:location|rotation_euler|rotation_quaternion|rotation_axis_angle|scale)', path):
                return True
            # Re-evaluated at the next pump. An absent optional MMD property
            # is inert; when present, only the audited provider is accepted.
            if re.fullmatch(r'pose\.bones\["(?:[^"\\]|\\.)*"\]\.mmd_ik_toggle', path):
                try:
                    arm.path_resolve(path)
                except (ValueError, AttributeError):
                    return True
                return _known_mmd_ik_toggle_callback()
            return False
        safe = bool(curves) and all(pose_path_does_not_move_object(fc) for fc in curves)
    except Exception:
        safe = False
    cache[key] = safe
    return safe


def _needs_per_frame_matrix(obj, *, allow_pose_only=False, pose_cache=None):
    """True only if obj's matrix_world can actually vary across frames.

    Walk obj's own and parent-chain animation/constraints/drivers/rigid body.
    A static OBJECT-parent chain with no animation keeps a constant matrix
    and must not pay a per-frame ``scene.frame_set`` + inverse rebuild; bone
    or vertex parenting and any animated/constrained/rigid-body link stay
    on the conservative per-frame path.
    """
    try:
        from .utils import get_id_fcurves
    except Exception:
        get_id_fcurves = None
    cur = obj
    depth = 0
    if pose_cache is None:
        pose_cache = {}
    while cur is not None and depth < 64:
        ad = getattr(cur, "animation_data", None)
        if ad is not None:
            if ad.action is not None:
                if not (allow_pose_only and cur.type == "ARMATURE"
                        and _armature_action_pose_only(cur, get_id_fcurves, pose_cache)):
                    return True
            elif get_id_fcurves is not None:
                try:
                    if get_id_fcurves(cur):
                        return True
                except Exception:
                    return True
            try:
                if list(ad.nla_tracks) or list(ad.drivers):
                    return True
            except Exception:
                return True
        if len(getattr(cur, "constraints", ())) > 0:
            return True
        if getattr(cur, "rigid_body", None) is not None:
            return True
        parent = getattr(cur, "parent", None)
        if parent is not None:
            # Bone/vertex parenting follows deformed/skeletal data.
            if getattr(cur, "parent_type", "OBJECT") != "OBJECT" or getattr(cur, "parent_bone", ""):
                return True
        cur = parent
        depth += 1
    return cur is not None


def _apply_matrix_np(mat, positions):
    """Apply a 4x4 mathutils.Matrix to an (N,3) numpy array. Returns (N,3) float64."""
    m = numpy.array(mat, dtype=numpy.float64)
    return positions @ m[:3, :3].T + m[:3, 3]


def _needs_after_deformers(object_type, obj):
    """True when the object's MESH_CACHE must sit after upstream deformers.

    STATIC colliders always need it (captured-deformation or fcurve
    animation flows into the simulator). SHELL/SOLID/ROD cloths inherit
    the same need whenever they carry a deforming modifier stack
    (Armature, Lattice, ...) that would otherwise re-deform the solver's
    PC2 output on top of itself.
    """
    from .utils import has_deforming_modifier_stack
    return object_type == "STATIC" or has_deforming_modifier_stack(obj)


# ---------------------------------------------------------------------------
# Animation helpers (main-thread only)
# ---------------------------------------------------------------------------

def _group_type_of(obj):
    """The object type of the active group *obj* is assigned to, or None."""
    from .uuid_registry import get_object_uuid
    uid = get_object_uuid(obj)
    if not uid:
        return None
    for group in iterate_active_object_groups(bpy.context.scene):
        if any(a.uuid == uid for a in group.assigned_objects):
            return group.object_type
    return None


_STITCH_EDGE_CACHE: dict = {}


def _cached_stitch_edges(mesh):
    """Return cached (v1, v2) loose/st stitch edge endpoints for *mesh*, or None.

    Keyed by mesh pointer and element counts; an edited topology (different
    vertex/edge/loop count) or a new mesh datablock re-runs detection.
    """
    sig = (mesh.as_pointer(), len(mesh.vertices), len(mesh.edges), len(mesh.loops))
    key = mesh.as_pointer()
    entry = _STITCH_EDGE_CACHE.get(key)
    if entry is not None and entry[0] == sig:
        return entry[1]
    from .encoder import detect_stitch_edges
    sd = detect_stitch_edges(mesh)
    edges = None
    if sd:
        Ind = sd[0]
        edges = (numpy.asarray(Ind[:, 0], dtype=numpy.intp),
                 numpy.asarray(Ind[:, 1], dtype=numpy.intp))
    if len(_STITCH_EDGE_CACHE) > 4096:
        _STITCH_EDGE_CACHE.clear()
    _STITCH_EDGE_CACHE[key] = (sig, edges)
    return edges


_POST_SNAP_PLAN = {"key": None, "cross": [], "intra": [], "checks": []}


def _post_snap_plan_key(scene, state):
    """Cheap change detector for the cached post-snap stitch plan.

    - scene identity / session (new scene or file reload resets),
    - ``state.overlay_version`` (bumped by group/material edits),
    - merge-pair cross-stitch payloads.
    Per-object mesh topology is additionally verified on every call against
    the cached pointer + element counts.
    """
    try:
        merge_sig = tuple(getattr(p, "cross_stitch_json", "")
                          for p in state.merge_pairs)
    except Exception:
        merge_sig = ()
    return (scene.as_pointer(), int(scene.session_uid),
            int(getattr(state, "overlay_version", 0)), merge_sig)


def _get_post_snap_plan(scene):
    """Build (once) and return the stitch-edge plan for the current scene."""
    state = get_addon_data(scene).state
    key = _post_snap_plan_key(scene, state)
    cache = _POST_SNAP_PLAN
    if cache.get("key") == key:
        # bpy RNA reads are expensive (~0.1 ms x 571 objects); validate the
        # cached topology at most every 5 s.  UI edits bump overlay_version
        # (in the key) and rebuild immediately; a silent mesh-topology change
        # during a live solve is picked up within this window.
        now_m = time.monotonic()
        if now_m - cache.get("checked_at", 0.0) < 5.0:
            return cache
        cache["checked_at"] = now_m
        ok = True
        for name, dptr, nv, ne, nl in cache["checks"]:
            o = bpy.data.objects.get(name)
            if (o is None or o.data is None
                    or o.data.as_pointer() != dptr
                    or len(o.data.vertices) != nv
                    or len(o.data.edges) != ne
                    or len(o.data.loops) != nl):
                ok = False
                break
        if ok:
            return cache
    import json
    from .encoder.mesh import use_object_contact_lengths
    from .encoder.params import group_contact_lengths
    from .uuid_registry import get_object_uuid, resolve_assigned
    cross = []
    for pair in state.merge_pairs:
        if not pair.cross_stitch_json:
            continue
        try:
            data = json.loads(pair.cross_stitch_json)
        except Exception:
            continue
        src_uid = data.get("source_uuid")
        tgt_uid = data.get("target_uuid")
        if src_uid and tgt_uid:
            cross.append((src_uid, tgt_uid, data))
    intra = []
    checks = []
    for group in iterate_active_object_groups(scene):
        # Skip ROD: every rod edge is "loose", so averaging endpoints would
        # corrupt the rod.
        if group.object_type == "ROD":
            continue
        per_object = use_object_contact_lengths(group)
        threshold = None
        for obj_ref in group.assigned_objects:
            if not obj_ref.included:
                continue
            obj = resolve_assigned(obj_ref)
            if not obj or obj.type != "MESH" or obj.data is None:
                continue
            uid = get_object_uuid(obj)
            if not uid:
                continue
            mesh = obj.data
            checks.append((obj.name, mesh.as_pointer(), len(mesh.vertices),
                           len(mesh.edges), len(mesh.loops)))
            edges = _cached_stitch_edges(mesh)
            if edges is None:
                continue
            if per_object:
                gap, offset = group_contact_lengths(group, obj=obj)
                threshold = 2 * gap + offset
            elif threshold is None:
                gap, offset = group_contact_lengths(group)
                threshold = 2 * gap + offset
            intra.append((uid, edges[0], edges[1], float(threshold)))
    cache = {"key": key, "cross": cross, "intra": intra, "checks": checks,
             "checked_at": time.monotonic()}
    _POST_SNAP_PLAN.clear()
    _POST_SNAP_PLAN.update(cache)
    return _POST_SNAP_PLAN


def _apply_post_snap_closure(context, world_by_uuid):
    """Snap every stitched source vertex exactly onto its target, in world
    space, across the per-object reconstructed position arrays.

    ``world_by_uuid`` maps object uuid -> ndarray (N, 3) of that object's
    deformed positions for the frame, indexed by the object's local vertex
    (mesh) or sample (rod) index, which is the same index space the stitch
    data uses. Arrays are mutated in place. Handles both the cross-object
    snap/merge stitches (every supported type pair, solids reconstructed via
    surface embedding upstream) and the intra-object loose-edge stitches.
    The caller gates this on the global ``post_snap_exactly`` toggle.

    The stitch plan (cross JSON rows, per-object loose-edge endpoint arrays
    and contact thresholds) is cached; rebuilding it every frame used to cost
    ~150 ms on the 571-target scene even when no stitches existed.
    """
    try:
        plan = _get_post_snap_plan(context.scene)
        cross = plan["cross"]
        intra = plan["intra"]
        if not cross and not intra:
            return

        # Snapshot so chained stitches read original (pre-move) targets.
        snap = {uid: arr.copy() for uid, arr in world_by_uuid.items()}

        # Cross-object stitches (snap/merge pairs, all supported type pairs).
        for src_uid, tgt_uid, data in cross:
            if src_uid not in world_by_uuid or tgt_uid not in snap:
                continue
            src_arr = world_by_uuid[src_uid]
            tgt = snap[tgt_uid]
            n_src, n_tgt = len(src_arr), len(tgt)
            for row, wt in zip(data.get("ind", []), data.get("w", [])):
                # The snap-time JSON keeps the source as a single Blender
                # vertex (the SOLID-source tet re-projection is solver-only),
                # so this Blender-space closure snaps that source vertex onto
                # the target barycentric point. New rows are 6-wide
                # [s, s, s, t0, t1, t2] / [1, 0, 0, a, b, c] (target bary in
                # slots 3..5); legacy rows are 4-wide [s, t0, t1, t2] /
                # [1, a, b, c]. Accept both so pre-migration scenes still
                # snap until they are re-snapped.
                if len(row) >= 6 and len(wt) >= 6:
                    si = int(row[0])
                    t0, t1, t2 = int(row[3]), int(row[4]), int(row[5])
                    a, b, c = float(wt[3]), float(wt[4]), float(wt[5])
                elif len(row) >= 4 and len(wt) >= 4:
                    si = int(row[0])
                    t0, t1, t2 = int(row[1]), int(row[2]), int(row[3])
                    a, b, c = float(wt[1]), float(wt[2]), float(wt[3])
                else:
                    continue
                if si >= n_src or t0 >= n_tgt or t1 >= n_tgt or t2 >= n_tgt:
                    continue
                src_arr[si] = a * tgt[t0] + b * tgt[t1] + c * tgt[t2]

        # Intra-object loose-edge stitches.
        for uid, v1, v2, thr in intra:
            arr = world_by_uuid.get(uid)
            if arr is None:
                continue
            base = snap[uid]
            ok = (v1 < len(arr)) & (v2 < len(arr))
            v1f, v2f = v1[ok], v2[ok]
            close = numpy.linalg.norm(base[v1f] - base[v2f], axis=1) < thr
            v1f, v2f = v1f[close], v2f[close]
            mid = 0.5 * (base[v1f] + base[v2f])
            arr[v1f] = mid
            arr[v2f] = mid

    except Exception as e:
        console.write(f"post-snap closure failed: {e}")


def _validate_curve_mapping(display_name, map_indices, vert, spline_meta):
    # display_name is used ONLY for human-readable error text. Internal
    # routing is UUID-based via the tuples constructed in apply_animation.
    if len(map_indices) == 0:
        raise ValueError(f"Missing animation mapping for curve '{display_name}'.")
    mi = numpy.asarray(map_indices)
    if numpy.any((mi < 0) | (mi >= len(vert))):
        raise ValueError(f"Curve mapping out of range for '{display_name}'.")
    required = 0
    for meta in spline_meta:
        required += len(meta.get("params", []))
    if len(map_indices) < required:
        raise ValueError(
            f"Curve mapping too short for '{display_name}': need {required}, got {len(map_indices)}."
        )


def _validate_pc2_positions(display_name, positions, expected_count):
    """Admission only: PC2 must contain finite, exactly shaped float32 XYZ.

    No sign/range constraint on valid embedding coefficients or geometry.
    Validate before publication; finite float64 can still overflow PC2 float32.
    """
    try:
        values = numpy.asarray(positions)
        if values.shape != (expected_count, 3) or not numpy.isfinite(values).all():
            raise ValueError("non-finite or incorrectly shaped XYZ")
        with numpy.errstate(over="ignore", invalid="ignore"):
            stored = values.astype(numpy.float32)
        if not numpy.isfinite(stored).all():
            raise ValueError("XYZ exceeds finite PC2 float32 range")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid animation positions for '{display_name}': {exc}") from exc


def _validate_mesh_mapping(display_name, obj, map_indices, surface_map, vert):
    # display_name is used ONLY for human-readable error text.
    n_verts = len(obj.data.vertices)
    mi = numpy.asarray(map_indices)
    if surface_map is None:
        if len(mi) < n_verts:
            raise ValueError(
                f"Mesh mapping too short for '{display_name}': need {n_verts}, got {len(mi)}."
            )
        used = mi[:n_verts]
        if numpy.any((used < 0) | (used >= len(vert))):
            raise ValueError(f"Mesh mapping out of range for '{display_name}'.")
        return

    tri_indices, coefs, surf_tri = surface_map
    coefficients = numpy.asarray(coefs)
    if (coefficients.ndim != 2 or coefficients.shape[1] != 3
            or not numpy.isfinite(coefficients).all()):
        raise ValueError(f"Surface coefficients must be finite XYZ triples for '{display_name}'.")
    if len(tri_indices) < n_verts or len(coefs) < n_verts:
        raise ValueError(
            f"Surface mapping too short for '{display_name}': need {n_verts} entries."
        )
    ti_arr = numpy.asarray(tri_indices[:n_verts])
    if numpy.any((ti_arr < 0) | (ti_arr >= len(surf_tri))):
        raise ValueError(f"Surface triangle index out of range for '{display_name}'.")
    st_arr = numpy.asarray(surf_tri)
    tris_used = st_arr[ti_arr]
    if tris_used.shape[1] != 3:
        raise ValueError(f"Surface triangle shape is invalid for '{display_name}'.")
    if numpy.any((tris_used < 0) | (tris_used >= len(mi))):
        raise ValueError(f"Surface map index out of range for '{display_name}'.")
    mapped = mi[tris_used]
    if numpy.any((mapped < 0) | (mapped >= len(vert))):
        raise ValueError(f"Surface vertex mapping out of range for '{display_name}'.")


def _gap_fill_poses(obj, n_verts):
    """Compute the per-frame poses used to fill frames before the first
    real simulation frame arrives.

    Returns ``(rest_co, sd_cache_world)``:

    - ``rest_co``: ``(n_verts, 3)`` fallback pose, in object-LOCAL space. The
      object's rest cage, replaced by the deform-evaluated pose (Geometry
      Nodes, Armature, ...) at the CURRENT frame when the stack deforms
      vertices, and by the curve rest CVs for a CURVE. The MESH_CACHE
      modifier is excluded from the eval so we don't read prior solver
      output back in. The caller re-evaluates the deformed pose at each gap
      frame's own frame; this snapshot is only its last-resort fallback.
    - ``sd_cache_world``: ``(n_frames, n_verts, 3)`` for a Case-3 STATIC
      collider that carries a captured-deformation cache, else ``None``. When
      present, gap frame ``i`` should use ``sd_cache_world[i]`` (the
      depsgraph-baked pose) in preference to ``rest_co``.

    The cache is returned in WORLD space, deliberately un-projected. MESH_CACHE
    reads object-LOCAL positions and Blender re-applies the object's own
    animated transform on top, so each gap frame has to be divided by the
    matrix_world of ITS OWN frame. Projecting the whole cache here with a single
    matrix would silently bake in whichever frame the scene happened to be
    parked on; the caller does the per-frame projection.
    """
    if obj.type == "CURVES":
        from .hair_curves import eval_local_positions, local_positions
        pose = eval_local_positions(obj, bpy.context)
        return local_positions(obj) if pose is None else pose, None
    if obj.type == "CURVE":
        from .curve_rod import get_rod_rest_cvs
        return get_rod_rest_cvs(obj, bpy.context), None

    rest_co = numpy.empty(n_verts * 3, dtype=numpy.float64)
    obj.data.vertices.foreach_get("co", rest_co)
    rest_co = rest_co.reshape(n_verts, 3)
    # A deform-only modifier stack (Geometry Nodes, Armature, ...) makes
    # the visible pose diverge from the rest cage. Gap-fill from the
    # deform-evaluated pose so frames before the first sim arrival (notably
    # PC2 frame 0 / scene frame 1) match the shape the solver started from,
    # instead of showing the flat rest mesh for one frame.
    from .utils import (
        eval_deform_local_positions,
        has_deforming_modifier_stack,
    )
    if has_deforming_modifier_stack(obj):
        from .pc2 import display_only_modifier_names
        deform_co = eval_deform_local_positions(
            obj, exclude_modifier_names=display_only_modifier_names(
                obj, _group_type_of(obj),
            ),
        )
        if deform_co is not None and len(deform_co) == n_verts:
            rest_co = deform_co.astype(numpy.float64)
    # Case 3 STATIC: gap-fill from the captured-deformation cache instead
    # of the undeformed rest mesh, so frames before the first sim arrival
    # still show the depsgraph-baked pose at each gap frame.
    sd_cache_world = None
    if has_static_deform_animation(obj) and _group_type_of(obj) != "MIXED":
        try:
            sd_cache = get_static_deform_cache(obj)
        except (OSError, ValueError) as exc:
            from ..i18n import pgettext_iface as iface_
            message = iface_("Cannot read the Static capture for '{object}' while fetching animation. Recapture Deformation and fetch again.")
            raise ValueError(message.format(object=obj.name)) from exc
        if sd_cache is not None and sd_cache.shape[1] == n_verts:
            sd_cache_world = sd_cache.astype(numpy.float64)
    return rest_co, sd_cache_world


def _append_leading_gap_frames(pc2_path, frame_idx, n_verts, obj, start_frame):
    """Append gap frames covering PC2 indices ``[0, frame_idx)`` so the
    next appended real frame lands at PC2 index ``frame_idx``.

    Uses the Case-3 captured-deformation pose per frame when available,
    falling back to the deform-evaluated pose re-read at each gap frame.
    Shared by the file-create path and the recovery path that finds an
    existing but 0-frame (header-only) PC2 file on disk.

    Every gap frame must be built AT ITS OWN FRAME (PC2 index ``i`` is
    Blender frame ``i + start_frame``), the same way the real-frame path
    does, in both branches:

    - The captured cache is in world space, so each gap frame is divided
      by the matrix_world of its own frame. Using one matrix for every gap
      frame instead offsets the frame by exactly how far the object travels
      between the frame the scene is parked on and the gap frame, which
      surfaced as a moving STATIC being visibly out of place on the first
      frame while every later frame landed on its captured pose exactly.
    - The fallback pose is object-LOCAL, so no matrix is involved, but the
      evaluated pose itself (armature, shape keys, Geometry Nodes, ...) is
      frame-dependent and must be re-read with the scene set to each gap
      frame. A single snapshot bakes in the parked frame's pose: fetch
      never downloads solver frame 0 (the initial state), so PC2 index 0
      always comes from this gap-fill, and an armature-driven SOLID
      collider showed the parked frame's pose on Blender frame 1 while
      every later frame was correct.
    """
    if frame_idx <= 0:
        return
    rest_co, sd_cache_world = _gap_fill_poses(obj, n_verts)
    if sd_cache_world is None:
        if obj.type not in ("MESH", "CURVES"):
            # CURVE gap frames use the rest CVs; rod playback has no
            # depsgraph-evaluated per-frame local pose to draw from.
            for _ in range(frame_idx):
                append_pc2_frame(pc2_path, rest_co, n_verts, sync=False)
            return
        from .pc2 import display_only_modifier_names
        from .utils import eval_deform_local_positions
        hidden = display_only_modifier_names(obj, _group_type_of(obj))
        scene = bpy.context.scene
        saved_frame = scene.frame_current
        saved_subframe = scene.frame_subframe
        try:
            for gap_i in range(frame_idx):
                scene.frame_set(gap_i + start_frame)
                co = eval_deform_local_positions(
                    obj, exclude_modifier_names=hidden,
                )
                if co is None or len(co) != n_verts:
                    co = rest_co
                append_pc2_frame(
                    pc2_path, numpy.asarray(co, dtype=numpy.float64), n_verts,
                    sync=False,
                )
        finally:
            if (scene.frame_current != saved_frame
                    or scene.frame_subframe != saved_subframe):
                scene.frame_set(saved_frame, subframe=saved_subframe)
        return

    # A collider whose matrix_world is the same on every frame (no animation,
    # parent, constraint or driver) needs the matrix read only once.
    per_frame = _needs_per_frame_matrix(obj)
    scene = bpy.context.scene
    saved_frame = scene.frame_current
    saved_subframe = scene.frame_subframe
    constant_inv = (
        None if per_frame
        else numpy.array(inv_world_matrix(obj), dtype=numpy.float64)
    )
    try:
        for gap_i in range(frame_idx):
            if gap_i >= sd_cache_world.shape[0]:
                append_pc2_frame(pc2_path, rest_co, n_verts, sync=False)
                continue
            if per_frame:
                scene.frame_set(gap_i + start_frame)
                inv = numpy.array(inv_world_matrix(obj), dtype=numpy.float64)
            else:
                inv = constant_inv
            local = sd_cache_world[gap_i] @ inv[:3, :3].T + inv[:3, 3]
            append_pc2_frame(pc2_path, local, n_verts, sync=False)
    finally:
        if per_frame and (scene.frame_current != saved_frame
                          or scene.frame_subframe != saved_subframe):
            scene.frame_set(saved_frame, subframe=saved_subframe)


def _write_mesh_frame_to_pc2(obj, map_vert, blender_frame, start_frame,
                              n_verts_override=None,
                              place_after_deformers=False, validated=False,
                              tag_objects=True):
    if obj.type in ('CURVE', 'CURVES'):
        from .curve_output import legacy_new_output
        key=object_pc2_key(obj)
        with legacy_new_output(obj,key,get_pc2_path(key)):
            return _write_mesh_frame_to_pc2_impl(obj,map_vert,blender_frame,start_frame,
                                                  n_verts_override,place_after_deformers,
                                                  validated=validated,
                                                  tag_objects=tag_objects)
    return _write_mesh_frame_to_pc2_impl(obj,map_vert,blender_frame,start_frame,
                                         n_verts_override,place_after_deformers,
                                         validated=validated,
                                         tag_objects=tag_objects)


def _write_mesh_frame_to_pc2_impl(obj, map_vert, blender_frame, start_frame,
                                   n_verts_override=None,
                                   place_after_deformers=False, validated=False,
                                   tag_objects=True):
    """Write a single frame to the object's PC2 file.

    Works for both mesh objects (vertex positions) and curve objects
    (CV positions in Blender's modifier layout).

    The PC2 file is keyed on the object's UUID so it survives renames;
    ``object_pc2_key`` migrates a legacy ``{obj.name}.pc2`` to the new
    location the first time it's accessed.

    Creates the file + MESH_CACHE modifier on the first arriving frame
    (regardless of frame index).  Fills gap frames when frames are
    skipped during live simulation preview. For STATIC meshes with a
    captured-deformation cache, the gap-fill draws from the cache so
    pre-real-frame display matches the depsgraph-baked pose at each
    gap frame, not the undeformed rest mesh.
    """
    global _last_pc2_write_at
    n_verts = n_verts_override if n_verts_override is not None else len(obj.data.vertices)
    if not validated:
        _validate_pc2_positions(obj.name, map_vert, n_verts)
    key, pc2_path = _cached_pc2_key_path(obj)
    if not pc2_path:
        pc2_path = get_pc2_path(key)
    if obj.type == "CURVES":
        from .curve_output import preflight_write
        preflight_write(obj)
    if obj.type == "CURVE":
        from .curve_output import preflight_write
        preflight_write(obj)
        from .pc2 import preflight_curve_handle_restore
        preflight_curve_handle_restore(obj)
        if not os.path.exists(pc2_path):
            from .pc2 import note_new_curve_output_author
            note_new_curve_output_author(obj)
    # PC2 index 0 is the solve's first frame, which plays back at Blender frame
    # ``start_frame``; the MESH_CACHE modifier carries the same offset so the
    # index and the timeline stay in step.
    frame_idx = blender_frame - start_frame

    # Fast path: steady-state mesh frames use the cached unbuffered write
    # handle.  No per-frame open/read-header/close, no exists() probes and no
    # duplicate validation (Phase 3 already validated every output).  First
    # creation, gaps and mismatched files fall through to the full path.
    if obj.type == "MESH":
        writer = live_pc2_writer(pc2_path, n_verts)
        if writer is not None and writer.frame_count >= 1:
            if frame_idx == writer.frame_count:
                live_append_pc2_frame(writer, map_vert, n_verts, sync=False)
                _pending_fsync_pc2_paths.add(pc2_path)
                mark_real_frame(key, frame_idx)
                _last_pc2_write_at = time.perf_counter()
                if tag_objects:
                    obj.update_tag(refresh={"DATA"})
                return
            if frame_idx < writer.frame_count:
                live_overwrite_pc2_frame(writer, frame_idx, map_vert, n_verts)
                mark_real_frame(key, frame_idx)
                _last_pc2_write_at = time.perf_counter()
                if tag_objects:
                    obj.update_tag(refresh={"DATA"})
                return
            # frame_idx > writer.frame_count: fill_gap_frames must extend the
            # file through the legacy path; release the cached handle first.
            close_live_pc2_writer(pc2_path)
        elif writer is not None:
            close_live_pc2_writer(pc2_path)

    # If the cache on disk was recorded with a different vertex count
    # (e.g. the user edited the mesh and re-transferred), discard it and
    # start fresh — appending/overwriting against a stale header produces
    # a corrupt PC2 that MESH_CACHE silently ignores.
    if os.path.exists(pc2_path):
        try:
            cached_n_verts = read_pc2_n_verts(pc2_path)
        except Exception:
            cached_n_verts = -1
        if cached_n_verts != n_verts:
            close_live_pc2_writer(pc2_path)
            try:
                os.remove(pc2_path)
            except OSError:
                pass
            clear_gap_tracking(key)

    # An existing file whose header reports 0 frames (header-only: an
    # interrupted write between create and the first append, a disk-full
    # error mid-sequence, or external truncation) has no frame 0 to
    # duplicate, so it cannot go through the fill_gap_frames path below.
    # Treat it like a missing file and re-run the create/gap-fill flow so
    # the appended real frame still lands at PC2 index ``frame_idx``.
    file_present = os.path.exists(pc2_path)
    if file_present:
        try:
            file_present = read_pc2_frame_count(pc2_path) >= 1
        except Exception:
            file_present = False

    if not file_present:
        # First frame to arrive (or a 0-frame file we discard): create
        # PC2, gap-fill up to this frame, and write the real data.
        close_live_pc2_writer(pc2_path)
        os.makedirs(os.path.dirname(pc2_path), exist_ok=True)
        if obj.type == "MESH" and frame_idx == 0:
            from .pc2 import create_live_pc2_first_frame
            create_live_pc2_first_frame(pc2_path, map_vert, n_verts)
        else:
            create_pc2_file(pc2_path, n_verts, start=0.0, sampling=1.0)
            # Fill gap frames [0, frame_idx).
            _append_leading_gap_frames(pc2_path, frame_idx, n_verts, obj, start_frame)
            append_pc2_frame(pc2_path, map_vert, n_verts, sync=False)
        _pending_fsync_pc2_paths.add(pc2_path)
        mark_real_frame(key, frame_idx)
        if obj.type == "CURVES":
            from .pc2 import load_hair_cache
            from .hair_curves import setup_cache_modifier
            load_hair_cache(key)
            setup_cache_modifier(obj)
            ensure_curve_handler()
            from .curve_output import commit_new_output
            commit_new_output(obj, key, pc2_path)
        elif obj.type == "CURVE":
            # Curves use persistent handlers (MESH_CACHE doesn't work with curves)
            load_curve_cache(key)
            ensure_curve_handler()
            from .curve_output import commit_new_output
            commit_new_output(obj, key, pc2_path)
        else:
            # Defensive try/except: if ID-write is momentarily denied,
            # the next PPF_OT_FramePump tick heals the modifier.
            try:
                setup_mesh_cache_modifier(
                    obj, pc2_path, frame_start=float(start_frame),
                    place_after_deformers=place_after_deformers,
                )
            except Exception:
                pass
            if frame_idx != 0:
                register_live_pc2_writer(pc2_path, n_verts)
    else:
        current_frame_count = read_pc2_frame_count(pc2_path)
        if frame_idx >= current_frame_count:
            if frame_idx > current_frame_count:
                close_live_pc2_writer(pc2_path)
                fill_gap_frames(
                    pc2_path, current_frame_count - 1, frame_idx, n_verts,
                    obj_key=key,
                )
            append_pc2_frame(pc2_path, map_vert, n_verts, sync=False)
            _pending_fsync_pc2_paths.add(pc2_path)
        else:
            overwrite_pc2_frame(pc2_path, frame_idx, map_vert, n_verts)
        if obj.type == "CURVES":
            from .pc2 import load_hair_cache
            load_hair_cache(key)
            ensure_curve_handler()
            from .curve_output import commit_new_output
            commit_new_output(obj, key, pc2_path)
        elif obj.type == "CURVE":
            load_curve_cache(key)
            ensure_curve_handler()
            from .curve_output import commit_new_output
            commit_new_output(obj, key, pc2_path)
        elif obj.type == "MESH":
            register_live_pc2_writer(pc2_path, n_verts)
        mark_real_frame(key, frame_idx)

    # PC2 is external data: rewriting it at the current frame does not
    # automatically dirty Blender's evaluated mesh or the overlay snapshot.
    # Target only this object; the overlay producer observes the depsgraph update.
    if obj.type in ("CURVE", "CURVES"):
        from .playback_origin import CURVE_START_FRAME
        if obj.get(CURVE_START_FRAME) != start_frame:
            obj[CURVE_START_FRAME] = int(start_frame)
    elif obj.type == "MESH":
        if tag_objects:
            obj.update_tag(refresh={"DATA"})
    _last_pc2_write_at = time.perf_counter()


# ---------------------------------------------------------------------------
# apply_animation — called from main-thread timer
# ---------------------------------------------------------------------------

# Per-tick cap on apply work during a "Fetch All" batch. The FramePump
# modal fires every 0.1s; processing one frame per tick lets the main
# thread yield between frames so tag_redraw can paint and the progress
# bar advances visibly. Without a cap the worker thread refills the
# queue as fast as the consumer drains it and the loop never exits,
# blocking redraws for the entire fetch. Live uses a larger bounded batch.
_BATCH_FRAMES_PER_TICK = 2
_LIVE_FRAMES_PER_TICK = 16
# Blender 5.x: one completed frame costs ~30ms of PC2/stats Python writes,
# while each apply call also pays one frame_set (~55-100ms) and one viewport
# redraw (~120-250ms in Layout) after returning to the event loop.  A 16ms
# budget stopped after a single frame per redraw, capping the GUI pipeline at
# about 2-3.4 fps even though the solver delivers 4.27 fps.  Allow a bounded
# batch (~2-3 frames) so the fixed frame_set/redraw cost is amortised while
# still yielding to the event loop between ticks.
_LIVE_APPLY_BUDGET_S = 0.080


def _get_curve_cv_count(obj):
    """Return total CV count for a curve in Blender's modifier layout."""
    total = 0
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            total += 3 * len(spline.bezier_points)
        else:
            total += len(spline.points)
    return total


def _display_pins_by_uuid(display_pin_map, display_pin_frame, n):
    """Group solver frame ``n``'s display-pin positions by object.

    Returns ``{uuid: [(blender_index, world_positions), ...]}`` holding only
    the blocks still pinned at that frame, or ``{}`` when the session writes
    no display pins. ``display_pin_frame`` is ``(active, positions)`` as the
    effect runner parsed it from ``display_pin_<n>.bin``.
    """
    if not display_pin_map:
        return {}
    if display_pin_frame is None:
        raise ValueError(
            f"client: display pins are missing for solver frame {n}"
        )
    active, positions = display_pin_frame
    blocks = display_pin_map["blocks"]
    if len(active) != len(blocks) or len(positions) != display_pin_map["n_total"]:
        raise ValueError(
            f"client: display pins for solver frame {n} hold {len(active)} "
            f"blocks and {len(positions)} positions, but the session's map "
            f"has {len(blocks)} blocks and {display_pin_map['n_total']} positions"
        )
    grouped = {}
    for (uuid, blender_index, offset), is_active in zip(blocks, active, strict=True):
        if not is_active:
            continue
        rows = positions[offset:offset + blender_index.size]
        grouped.setdefault(uuid, []).append((blender_index, rows))
    return grouped


def _apply_single_frame(context, n, vert, map_by_uuid, surface_map_by_uuid,
                        target_objects, world_inv_by_uuid, start_frame,
                        curve_fit_cache=None, *, display_pins_by_uuid,
                        tag_objects=True):
    """Process one simulation frame: write vertex/CV data to PC2 files.

    Both mesh and curve objects are written to PC2 without calling
    frame_set() here — the caller has already done so for frame N when
    any target needs a per-frame matrix. World-to-local conversion picks
    the per-frame inverse from ``world_inv_by_uuid`` for targets with an
    animated matrix_world, falling back to the target's pre-snapshotted
    ``constant_inv`` for everyone else.

    ``curve_fit_cache`` is an optional ``{uuid: (cache_list, params_data)}``
    dict pre-populated by :func:`apply_animation` so each curve's
    pseudo-inverse is computed once per fetch session instead of once per
    frame. The fit matrix only depends on the spline parameterisation
    (segment indices, ``t``, weights, cyclic flag), which is frame-
    invariant.
    """
    # Solver frame 0 is the pose at the starting frame, so solver frame n
    # displays on Blender frame n + start_frame.
    blender_frame = n + start_frame
    vert = numpy.asarray(vert)
    if vert.ndim != 2 or vert.shape[1] != 3 or not numpy.isfinite(vert).all():
        raise ValueError(f"Animation frame {blender_frame} must contain finite XYZ vertices.")

    from .curve_rod import apply_fit_cached, build_fit_cache

    # Phase 1: reconstruct every object's deformed positions for this frame,
    # carried in WORLD space so the post-snap closure can move stitched
    # vertices across objects in one common frame. Solid surfaces are
    # reconstructed in LOCAL space first (their embedding normal coef is in
    # local units) then converted to world; the world->local matrix is
    # reapplied at write time.
    world_by_uuid = {}
    records = []
    for target in target_objects:
        uid = target.uuid
        obj = target.obj
        map = target.map
        if target.needs_per_frame:
            mat = world_inv_by_uuid[uid]
        else:
            mat = target.constant_inv

        if obj.type == "CURVE":
            cached = curve_fit_cache.get(uid) if curve_fit_cache is not None else None
            if cached is None:
                cached = build_fit_cache(obj)
                if curve_fit_cache is not None:
                    curve_fit_cache[uid] = cached
            cache_list, params_data = cached
            if not params_data.get("splines"):
                continue
            _validate_curve_mapping(uid, map, vert, params_data["splines"])
            # Rod samples are already world-space solver output.
            world_sim = numpy.array(vert[map], dtype=numpy.float64)
            world_by_uuid[uid] = world_sim
            records.append({
                "kind": "curve", "obj": obj, "mat": mat, "world": world_sim,
                "cache_list": cache_list, "params": params_data,
            })
            continue

        if obj.type == "CURVES":
            from .hair_curves import point_count
            points = numpy.asarray(map)
            if points.ndim != 1 or len(points) != point_count(obj) or numpy.any(points < 0) or numpy.any(points >= len(vert)):
                raise ValueError(f"Hair {obj.name!r}: invalid solver point mapping")
            world_sim = numpy.asarray(vert[points], dtype=numpy.float64)
            world_by_uuid[uid] = world_sim
            records.append({"kind": "hair", "obj": obj, "mat": mat, "world": world_sim})
            continue
        # STATIC colliders (and any cloth with a deforming modifier stack)
        # need their MESH_CACHE after the upstream deformers so PC2 wins.
        place_after_deformers = _needs_after_deformers(target.object_type, obj)

        # --- Mesh path ---
        surface_map = surface_map_by_uuid.get(uid)
        _validate_mesh_mapping(uid, obj, map, surface_map, vert)
        if surface_map is not None:
            # Frame-embedding reconstruction p' = x0' + c1*b1' + c2*b2' + c3*n.
            # Done in LOCAL space (corners converted via mat first) because c3
            # carries local-space length units; mixing it with world-space
            # corners would inject a scale-dependent rest-pose offset.
            tri_indices_arr, coefs_arr, surf_tri_arr = surface_map
            n_verts = len(obj.data.vertices)
            ti = numpy.asarray(tri_indices_arr[:n_verts])
            c = numpy.asarray(coefs_arr[:n_verts], dtype=numpy.float64)
            tris = numpy.asarray(surf_tri_arr)[ti]
            v0 = _apply_matrix_np(mat, vert[map[tris[:, 0]]])
            v1 = _apply_matrix_np(mat, vert[map[tris[:, 1]]])
            v2 = _apply_matrix_np(mat, vert[map[tris[:, 2]]])
            b1 = v1 - v0
            b2 = v2 - v0
            nrm = numpy.cross(b1, b2)
            n_sq = numpy.einsum("ij,ij->i", nrm, nrm)
            # Guard against deformed degenerate triangles: drop the normal
            # term instead of dividing by ~0. Matches the kernel's fallback.
            safe = n_sq > 1e-20
            inv_nlen = numpy.zeros_like(n_sq)
            inv_nlen[safe] = 1.0 / numpy.sqrt(n_sq[safe])
            n_hat = nrm * inv_nlen[:, None]
            map_vert_local = (
                v0 + c[:, 0:1] * b1 + c[:, 1:2] * b2 + c[:, 2:3] * n_hat
            )
            mat_to_world = numpy.linalg.inv(numpy.array(mat, dtype=numpy.float64))
            world_vert = _apply_matrix_np(mat_to_world, map_vert_local)
        else:
            # Hair Curves and legacy Curve targets were handled above.
            n_verts = len(obj.data.vertices)
            world_vert = numpy.array(vert[map[:n_verts]], dtype=numpy.float64)
        # A vertex an exact pin holds goes where its script puts it. The
        # solver evaluated that script at this frame's time
        # (display_pin_<N>.bin), so the vertex is not reconstructed from a
        # tetrahedral surface that cannot represent it exactly.
        for blender_index, rows in display_pins_by_uuid.get(uid, ()):
            if blender_index.size and int(blender_index.max()) >= len(world_vert):
                raise ValueError(
                    f"client: display pins for '{obj.name}' reach vertex "
                    f"{int(blender_index.max())}, but it has {len(world_vert)}"
                )
            world_vert[blender_index] = rows
        world_by_uuid[uid] = world_vert
        records.append({
            "kind": "mesh", "obj": obj, "mat": mat, "world": world_vert,
            "after": place_after_deformers,
        })

    # Phase 2: snap every stitched source vertex exactly onto its target
    # (world space), across all object types, when the global toggle is on.
    if get_addon_data(context.scene).state.post_snap_exactly:
        _apply_post_snap_closure(context, world_by_uuid)

    # Phase 3: stage and validate ALL local outputs before publishing any PC2.
    # This protects a valid prefix when later reconstruction/float32 conversion fails.
    pending_writes = []
    for rec in records:
        obj = rec["obj"]
        mat = rec["mat"]
        if rec["kind"] == "curve":
            sim_pos = _apply_matrix_np(mat, rec["world"])
            params_data = rec["params"]
            cache_list = rec["cache_list"]
            all_cvs = []
            vi_offset = 0
            for si, spline_meta in enumerate(params_data["splines"]):
                if si >= len(obj.data.splines):
                    continue
                n_sp_verts = len(spline_meta["params"])
                sp_sim = sim_pos[vi_offset : vi_offset + n_sp_verts]
                cvs = apply_fit_cached(sp_sim, cache_list[si])
                all_cvs.append(cvs)
                vi_offset += n_sp_verts
            if all_cvs:
                curve_cvs = numpy.concatenate(all_cvs, axis=0)
                n_cvs = _get_curve_cv_count(obj)
                positions = curve_cvs[:n_cvs]
                _validate_pc2_positions(obj.name, positions, n_cvs)
                pending_writes.append((obj, positions, {"n_verts_override": n_cvs, "validated": True, "tag_objects": tag_objects}))
        elif rec["kind"] == "hair":
            from .hair_curves import point_count
            positions = _apply_matrix_np(mat, rec["world"])
            count = point_count(obj)
            _validate_pc2_positions(obj.name, positions, count)
            pending_writes.append((obj, positions, {"n_verts_override": count, "validated": True, "tag_objects": tag_objects}))
        else:
            map_vert = _apply_matrix_np(mat, rec["world"])
            _validate_pc2_positions(obj.name, map_vert, len(obj.data.vertices))
            pending_writes.append((obj, map_vert, {"place_after_deformers": rec["after"], "validated": True, "tag_objects": tag_objects}))

    # Phase 4: numeric admission is complete. IO errors are still propagated;
    # this is not a general filesystem transaction or rollback guarantee.
    for obj, positions, options in pending_writes:
        _write_mesh_frame_to_pc2(obj, positions, blender_frame, start_frame, **options)

    return blender_frame, [obj for obj, _positions, _options in pending_writes]


_heal_logged: set = set()


def _heal_hair_cache(obj):
    """Guarantee a Hair Curves object with a solve on disk carries a bound
    ContactSolverCache at the cut of its stack.

    The Hair Curves half of :func:`heal_mesh_caches_if_stale`: a modifier the
    artist deleted comes back, and a stack that gained or lost a modifier in
    front of the cache gets the cache re-placed, so no modifier in front of it
    deforms the solver output a second time. A solve recorded with another
    point count is left alone; the next fetch replaces its file.
    """
    key = object_pc2_key_readonly(obj)
    if not key:
        return
    from .curve_output import detached, resolve_read_path
    if detached(obj):
        return
    pc2 = resolve_read_path(obj)
    if not pc2 or not os.path.exists(pc2):
        return
    from .hair_curves import cache_modifier_is_bound, setup_cache_modifier
    if cache_modifier_is_bound(obj):
        return
    try:
        if read_pc2_n_verts(pc2) != len(obj.data.points):
            return
        setup_cache_modifier(obj)
    except Exception as e:
        log_key = (pc2, type(e).__name__)
        if log_key not in _heal_logged:
            _heal_logged.add(log_key)
            from ..models.console import console
            console.write(
                f"[heal_mesh_caches] skipping {obj.name}: could not bind "
                f"its cache: {e}"
            )


def heal_mesh_caches_if_stale():
    """For every assigned object in an active group, guarantee that a
    correctly-configured `ContactSolverCache` MESH_CACHE modifier exists
    whenever the current RNA owns playback and a matching PC2 file is on disk:

      * no modifier    → recreate only for a current fetched/bone-cache session
      * broken modifier (cache_format != PC2 or empty filepath) → rebind
      * modifier placed above a deformer it has to follow → re-place
        (see :func:`cache_placement_is_stale`)
      * vertex count mismatch between live mesh and PC2 → skip (the next
        fresh frame arrival will delete the stale PC2 and start over)

    Runs from the main-thread timer where ID writes are permitted. Each
    rebind is wrapped in try/except because certain Blender states briefly
    deny ID writes — the next tick will retry. Fast early-out when
    everything is already fine.
    """
    try:
        scene = bpy.context.scene
        if scene is None:
            return
        from ..ui.dynamics.group_ops import cleanup_identity_rebuilding
        from .bone_author_follow import _identity_rebuilding
        if _identity_rebuilding or cleanup_identity_rebuilding():return
        from .single_bake_restore import available
        if available(scene):return
        from .uuid_registry import resolve_assigned
        from ..models.groups import iterate_active_object_groups
        from .playback_origin import cache_start_frame
        # Hoisted: this timer fires every 0.1s, so resolve the offset once
        # per tick rather than once per object. Defaulted rather than raised:
        # the timer can tick during addon register, and a bare raise here
        # would be swallowed by the outer except and silently stop healing.
        heal_frame_start = float(cache_start_frame(scene))
        groups = list(iterate_active_object_groups(scene))
        resolve_for_heal = resolve_assigned
        if sum(len(group.assigned_objects) for group in groups) >= 128:
            # One callback only; never retain RNA handles across timers/undo.
            from . import uuid_registry as registry
            by_uuid = {}
            for object_in_file in bpy.data.objects:
                uid = registry._safe_obj_uuid(object_in_file)
                if uid:
                    by_uuid.setdefault(uid, []).append(object_in_file)

            def resolve_for_heal(assigned):
                uid = getattr(assigned, "uuid", "")
                if not uid:
                    raise ValueError(f"resolve_assigned: AssignedObject has empty UUID (name={getattr(assigned, 'name', '?')})")
                owners = by_uuid.get(uid)
                if not owners:
                    return None
                obj = registry.resolve_uuid_owner(owners, registry._prev_names.get(uid))
                if obj is None:
                    raise registry._unresolved_uuid(uid)
                if (registry._owner_session_uids.get(uid) != int(obj.session_uid)
                        or registry._cache.get(uid) != obj.name):
                    registry._remember_uuid_owner(uid, obj)
                if hasattr(assigned, "name") and assigned.name != obj.name:
                    registry._sync_all_names(uid, obj.name)
                return obj

        for g in groups:
            for assigned in g.assigned_objects:
                if not assigned.included:
                    continue
                try:
                    obj = resolve_for_heal(assigned)
                except Exception as e:
                    # A bad or ambiguous assignment must not starve every
                    # following object in the same repair pass.
                    log_key = ("resolve-assigned", getattr(assigned, "uuid", ""), type(e).__name__)
                    if log_key not in _heal_logged:
                        _heal_logged.add(log_key)
                        try:
                            from ..models.console import console
                            console.write(f"[heal_mesh_caches] skipping ambiguous or invalid assignment: {e}")
                        except Exception:
                            pass
                    continue
                if obj is not None and obj.type == "CURVES":
                    _heal_hair_cache(obj)
                    continue
                if obj is None or obj.type != "MESH":
                    continue
                # Read-only key: this timer fires every 0.1s, and the
                # side-effecting variant runs an O(N) duplicate scan per
                # object (O(N^2) across the scene). An object that owns a
                # cache already has a UUID, so an empty key means "no
                # cache" and there is nothing to heal.
                key = object_pc2_key_readonly(obj)
                if not key:
                    continue
                # Decide whether the modifier needs (re)binding BEFORE
                # touching the PC2 file. In steady state every modifier is
                # already healthy, so this skips the per-object PC2 header
                # read (1.6k file reads/tick on a large scene) that only
                # exists to validate vertex count before a rebind.
                mod = obj.modifiers.get("SHOWER1ContactSolverCache")
                if mod is None:
                    # Undo restores RNA, but cannot remove external PC2 files.
                    # A file alone must not resurrect an undone playback session
                    # and permanently block ordinary author proxy following.
                    from .rigid_pose import CACHE_KEY
                    if (not scene.get(CACHE_KEY)
                            and not get_addon_data(scene).state.convert_fetched_frames_to_list()):
                        continue
                needs_setup = (
                    mod is None
                    or mod.cache_format != "PC2"
                    or not mod.filepath
                    # Existing fetched data keeps its own origin. Pending
                    # start-frame edits only take effect after a new Transfer.
                    or mod.frame_start != heal_frame_start
                    # A cache bound before the visibility keying existed, or
                    # whose keys the user deleted. Gated on a late start inside
                    # the helper, so the common frame-1 scene never pays the
                    # fcurve walk.
                    or needs_cache_visibility_keys(obj, heal_frame_start)
                    # The cache sits at whatever index it was BOUND at, and
                    # a bind only happens when no PC2 exists yet, so a stack
                    # that gains a deformer after a solve keeps the cache
                    # above it and re-deforms the solver output on top of
                    # itself. Nothing else re-places it: a re-run appends to
                    # the PC2 already on disk instead of rebinding. Gated
                    # on the stack holding more than the cache itself: a
                    # lone cache has only one possible index, so the common
                    # case pays no deformer scan.
                    or (
                        len(obj.modifiers) > 1
                        and cache_placement_is_stale(
                            obj, _needs_after_deformers(g.object_type, obj)
                        )
                    )
                )
                if not needs_setup:
                    continue
                pc2 = get_pc2_path(key)
                if not os.path.exists(pc2):
                    continue
                try:
                    if read_pc2_n_verts(pc2) != len(obj.data.vertices):
                        continue
                except Exception as e:
                    # Log once per (pc2, error-kind) so a broken file doesn't
                    # spam the console on every heal tick.
                    log_key = (pc2, type(e).__name__)
                    if log_key not in _heal_logged:
                        _heal_logged.add(log_key)
                        from ..models.console import console
                        console.write(
                            f"[heal_mesh_caches] skipping {obj.name}: could "
                            f"not read {pc2}: {e}"
                        )
                    continue
                try:
                    setup_mesh_cache_modifier(
                        obj, pc2, frame_start=heal_frame_start,
                        place_after_deformers=_needs_after_deformers(
                            g.object_type, obj
                        ),
                    )
                except Exception:
                    # ID-write may be briefly blocked; next tick retries.
                    pass
    except Exception:
        pass


def _capture_paused_bone_display(scene, receipt):
    """Keep the visible rig at a time the pose cache cannot replay exactly."""
    from .rigid_pose import _targets, is_constrained_kinematic_bone
    arms = {arm for _row, arm, _pb in _targets(scene, receipt)}
    return [(arm, [(pb.name, pb.matrix_basis.copy(), bool(pb.bone.use_connect),
                    pb.bone.inherit_scale)
                   for pb in arm.pose.bones if not is_constrained_kinematic_bone(pb)])
            for arm in arms]


def _restore_paused_bone_display(display):
    from .rigid_pose import _write_connections, is_constrained_kinematic_bone
    connections = {}
    for arm, bones in display:
        for name, _basis, connected, _inherit in bones:
            pb = arm.pose.bones.get(name)
            if (pb is not None and not is_constrained_kinematic_bone(pb)
                    and bool(pb.bone.use_connect) != connected):
                connections.setdefault(arm, {})[name] = connected
    _write_connections(connections)
    # Edit-mode connection writes can invalidate PoseBone references.
    for arm, bones in display:
        for name, basis, _connected, inherit in bones:
            pb = arm.pose.bones.get(name)
            if pb is not None and not is_constrained_kinematic_bone(pb):
                pb.bone.inherit_scale = inherit
                pb.matrix_basis = basis
        arm.update_tag()


def _build_apply_targets(context, map_by_uuid):
    targets = []
    pose_cache = {}
    for group in iterate_active_object_groups(context.scene):
        for assigned in group.assigned_objects:
            if not assigned.uuid:
                raise ValueError(
                    f"client: assigned object has empty UUID"
                    f" (name={getattr(assigned, 'name', '?')})"
                )
            if assigned.uuid in map_by_uuid:
                from .uuid_registry import get_object_by_uuid
                obj = get_object_by_uuid(assigned.uuid)
                if obj is None or obj.type not in ("MESH", "CURVE", "CURVES"):
                    continue
                # ROD sims fold faces freely, so the Wireframe modifier's
                # even-offset compensation produces huge frame-to-frame
                # extrusion jumps. Force it off on every fetch so existing
                # scenes (and any user-added Wireframe modifier) stay stable.
                if group.object_type == "ROD" and obj.type == "MESH":
                    for m in obj.modifiers:
                        if m.type == "WIREFRAME" and m.use_even_offset:
                            m.use_even_offset = False
                # Any mesh whose matrix_world actually varies across frames
                # needs the per-frame inverse; a static parent chain does not.
                needs_per_frame = (
                    obj.type in ("MESH", "CURVES") and _needs_per_frame_matrix(
                        obj, allow_pose_only=(group.object_type == "PDRD" and bool(obj.get("s1_bone_proxy_owned"))),
                        pose_cache=pose_cache)
                )
                constant_inv = (
                    None if needs_per_frame
                    else numpy.array(inv_world_matrix(obj), dtype=numpy.float64)
                )
                targets.append(_ApplyTarget(
                    uuid=assigned.uuid,
                    obj=obj,
                    map=map_by_uuid[assigned.uuid],
                    object_type=group.object_type,
                    needs_per_frame=needs_per_frame,
                    constant_inv=constant_inv,
                ))
    return targets


def _pose_proxy_targets_valid(targets):
    """Recheck static proxy assumptions after author edits, before consumption."""
    pose_cache = {}
    for target in targets:
        obj = target.obj
        if target.needs_per_frame or target.object_type != "PDRD" or obj.type != "MESH":
            continue
        # A previously owned proxy can lose its marker after an edit. Its old
        # fixed matrix must then be proved under ordinary object rules too.
        owned = bool(obj.get("s1_bone_proxy_owned"))
        if _needs_per_frame_matrix(obj, allow_pose_only=owned, pose_cache=pose_cache):
            return False
        if not numpy.array_equal(numpy.asarray(inv_world_matrix(obj), dtype=numpy.float64),
                                 target.constant_inv):
            return False
    return True


def _apply_animation_impl(context=None):
    """Drain queued animation frames, writing vertex/CV data to PC2.

    One call handles both live simulation (``total==0``) and batch fetch
    (``total>0``):

    - During batch fetch: apply at most ``_BATCH_FRAMES_PER_TICK`` frames
      then yield, so the FramePump modal can return PASS_THROUGH and the
      progress bar repaint between ticks. Without this cap the worker
      thread refills the queue as fast as the consumer drains it and
      the main thread stays inside this function for the entire fetch,
      blocking redraws. Dispatches
      ``ProgressUpdated(0.5 + 0.5*applied/total)`` so the bar fills
      0.5 → 1.0 across ticks, and ``AllFramesApplied`` on full drain.
    - During live sim: apply up to eight frames per call. A paused scrub
      leaves frames in the bounded producer queue; resuming catches up over
      multiple modal ticks without monopolizing Blender's event loop.

    Must be driven from PPF_OT_FramePump.modal (a modal-operator timer
    context) — Blender 5.x denies the State / modifier / scene.frame_*
    ID writes this performs when called from bpy.app.timers callbacks.
    """
    global _OWNERSHIP_CONFIRMED
    context = context if context is not None else bpy.context
    producer_scene = context.scene
    # Retire the old generation, including in-flight producers and backlog,
    # before they can write to the newly baked author scene.
    if context.scene.get("s1_single_bake_session_stale"):
        from .state import Activity
        runner = communicator._runner
        pending = (runner.has_pending_animation_frames()
                   or runner.has_live_backlog_work())
        if pending or engine.state.activity in (Activity.FETCHING, Activity.APPLYING):
            from .effects import DoClearAnimation
            runner.execute(DoClearAnimation())
            if engine.state.activity in (Activity.FETCHING, Activity.APPLYING):
                from .events import FetchFailed
                from .facade import tick
                from ..i18n import pgettext_iface as iface_
                engine.dispatch(FetchFailed(reason=iface_("Baked results retired the previous animation session")))
                tick()
        return
    com = communicator
    from . import live_timeline
    from . import playback
    epoch = com._runner.animation_epoch()
    # A native drag holds Blender's own frame-change state. Do not consume
    # packets or change RNA while it owns the playhead. Keep the queue intact.
    if playback.is_scrubbing(context):
        live_timeline.pause(context.scene, epoch)
        return
    state = get_addon_data(context.scene).state
    live_timeline.sync_epoch(epoch)
    if playback.is_playing(context):
        live_timeline.pause(context.scene, epoch)
    # The transport continues appending under its own lock. Even an apparently
    # static mesh can seek in gap-fill to sample its evaluated rest pose, and
    # bone packets can seek while capturing the author's basis. Defer all
    # application while the artist owns the playhead.
    paused_follow = not live_timeline.is_following(context.scene)
    # Keep receiving/installing while the artist owns the playhead. Restore
    # that frame after this bounded batch; never resume follow implicitly.
    # Mesh and bone playback share the fetched generation's time origin.
    # Editing pending transfer settings must not retime only the mesh cache.
    with com._runner._anim_lock:
        start_frame = com._runner._anim_playback_origin
    if start_frame is None:
        return
    # Snapshotted so a mid-fetch error can return the user to their
    # original frame instead of stranding the playhead wherever the
    # exception landed. Success leaves frame_current at the latest
    # written frame (existing intentional behavior for live preview).
    original_frame = context.scene.frame_current
    original_subframe = context.scene.frame_subframe
    paused_bone_display = None

    try:
        target_objects = None
        # Per-fetch-session cache of {uuid: (per_spline_cache_list, params)}.
        # build_fit_cache runs once per curve and is reused across every
        # frame in the loop below.
        curve_fit_cache = {}
        max_blender_frame = None
        last_bone_packet = None
        last_applied = 0
        last_total = 0
        # Snapshot before we start filling the set: if it was empty,
        # this is the first apply call in the current run and we should
        # OVERWRITE scene.frame_end (which still carries Blender's 250
        # default). On subsequent calls we clamp non-decreasing so an
        # out-of-order chunk (lower max_blender_frame than a previous
        # call) cannot make the timeline go backward, which surfaced as
        # ``advanced_first10: [3, 2, 4, ...]`` on macOS CI.
        first_apply_in_run = len(state.fetched_frame) == 0
        applied_this_tick = 0
        any_per_frame = False
        last_written_objects = []
        display_committed = False
        import time
        apply_started = time.perf_counter()

        while True:
            (frame, map_by_uuid, surface_map_by_uuid, display_pin_map,
             statistics_manifest, applied, total) = com.take_one_animation_frame()
            last_applied, last_total = applied, total
            if frame is None:
                break

            n, vert, statistics_blobs, display_pin_frame = frame[:4]
            # The producer identity travels with the packet; a newly connected
            # session must not claim a packet queued by an earlier connection.
            packet_sid = frame[5] if len(frame) > 5 else None
            packet_generation = frame[6] if len(frame) > 6 else None
            if packet_generation is not None and (
                    packet_generation != com._runner.animation_epoch()[0]
                    or packet_sid != com.session_id):
                raise RuntimeError("Animation producer session changed before frame application")
            if total == 0:
                live_timeline.begin(context.scene, epoch)
            bone_packet = frame[4] if len(frame) > 4 else None
            if n < 0:
                continue
            from .rigid_pose import accept_frame, has_enabled_bones
            if bone_packet is not None:
                if paused_follow and paused_bone_display is None:
                    paused_bone_display = _capture_paused_bone_display(
                        context.scene, bone_packet['receipt'])
                # Never pre-plan bone display transforms before scene.frame_set()
                # has evaluated the target frame: arm.matrix_world, non-physical
                # parent matrices, and constrained kinematic bones still reflect
                # the previous frame here. Validate and persist the frame now;
                # bone_pose_frame_change builds the exact plan once frame_set()
                # lands on the target frame.
                with live_timeline.own_frame_change():
                    accept_frame(
                        context.scene,
                        bone_packet,
                        apply_now=False,
                        flush_index=False,
                        cache_prepared=True,
                        prepare_display=False,
                    )
                last_bone_packet = bone_packet
            elif has_enabled_bones(context.scene):
                raise ValueError("Bone physics frames require the current build binding receipt; transfer and build this scene again")

            if statistics_manifest:
                from .statistics_cache import install_manifest, write_frame_blob

                manifest = install_manifest(statistics_manifest)
                if not statistics_blobs:
                    raise ValueError(
                        f"client: statistics are missing for solver frame {n}"
                    )
                # The vertex frame index bounds the statistics: each blob
                # belongs to a frame already fetched, and the last one is the
                # frame this iteration carries.
                statistics_frames = [
                    write_frame_blob(blob, manifest, max_solver_frame=n)
                    for blob in statistics_blobs
                ]
                statistics_frame = statistics_frames[-1]
                if statistics_frame != n:
                    raise ValueError(
                        "client: statistics frame mismatch "
                        f"(vertices={n}, statistics={statistics_frame})"
                    )

            if target_objects is None:
                _tc = _APPLY_TARGET_CACHE
                if (_tc["targets"] is not None
                        and _tc["scene"] is context.scene
                        and _tc["map"] is map_by_uuid
                        and _tc["epoch"] == epoch
                        and _pose_proxy_targets_valid(_tc["targets"])):
                    target_objects = _tc["targets"]
                    any_per_frame = _tc["any_per_frame"]
                else:
                    from .animation import validate_fetch_scene_membership
                    validate_fetch_scene_membership(context.scene, map_by_uuid)
                    target_objects = _build_apply_targets(context, map_by_uuid)
                    any_per_frame = any(t.needs_per_frame for t in target_objects)
                    _tc.update(
                        scene=context.scene, map=map_by_uuid, epoch=epoch,
                        targets=target_objects, any_per_frame=any_per_frame,
                    )

            # For targets whose matrix_world varies per frame, we must
            # evaluate Blender's depsgraph at frame N to read the true
            # playback matrix_world before computing PC2_local. This is
            # the cost of letting PC2 + MESH_CACHE display the solver's
            # world-space output against the user's preserved
            # fcurves/parents/constraints without drift.
            world_inv_by_uuid = {}
            if any_per_frame:
                if bone_packet is not None:
                    from . import rigid_pose
                    before_serial = rigid_pose.playback_apply_serial()
                    with live_timeline.own_frame_change(), rigid_pose.propagate_playback_errors():
                        context.scene.frame_set(n + start_frame)
                    if rigid_pose.playback_apply_serial() == before_serial:
                        with live_timeline.own_frame_change(), rigid_pose.propagate_playback_errors():
                            rigid_pose.bone_pose_frame_change(context.scene)
                else:
                    with live_timeline.own_frame_change():
                        context.scene.frame_set(n + start_frame)
                for t in target_objects:
                    if t.needs_per_frame:
                        world_inv_by_uuid[t.uuid] = numpy.array(
                            inv_world_matrix(t.obj), dtype=numpy.float64,
                        )

            if (context.scene != producer_scene or bpy.context.scene != producer_scene
                    or (packet_generation is not None and (
                        packet_generation != com._runner.animation_epoch()[0]
                        or packet_sid != com.session_id))):
                raise RuntimeError("Animation scene or producer session changed before frame application")
            # Live frames are persisted to their caches immediately; the
            # display tags/frame_set/redraw are coalesced after the loop so a
            # draining backlog does not pay one full-scene depsgraph + one
            # viewport redraw per frame.
            defer_display = (total == 0 and not any_per_frame and not paused_follow)
            with live_timeline.own_frame_change():
                bf, written_objects = _apply_single_frame(
                    context, n, vert, map_by_uuid, surface_map_by_uuid,
                    target_objects, world_inv_by_uuid, start_frame,
                    curve_fit_cache=curve_fit_cache,
                    display_pins_by_uuid=_display_pins_by_uuid(
                        display_pin_map, display_pin_frame, n,
                    ),
                    tag_objects=not defer_display,
                )
            last_written_objects = written_objects
            if (packet_sid and packet_sid == com.session_id
                    and packet_generation == com._runner.animation_epoch()[0]
                    and context.scene == producer_scene and bpy.context.scene == producer_scene
                    and _OWNERSHIP_CONFIRMED != (packet_sid, packet_generation, epoch)):
                from . import pc2
                # Build only when a frame has multiple written objects; a
                # single target retains the original early-exit scan.
                key_counts = None
                for obj in written_objects:
                    key = pc2.object_pc2_key_readonly(obj)
                    if len(written_objects) == 1:
                        duplicate = any(
                            other != obj and pc2.object_pc2_key_readonly(other) == key
                            for other in bpy.data.objects)
                    else:
                        if key_counts is None:
                            key_counts = {}
                            object_pointers = set()
                            for other in bpy.data.objects:
                                object_pointers.add(other.as_pointer())
                                other_key = pc2.object_pc2_key_readonly(other)
                                key_counts[other_key] = key_counts.get(other_key, 0) + 1
                        duplicate = key_counts.get(key, 0) > (
                            1 if obj.as_pointer() in object_pointers else 0)
                    if (duplicate                            or any(other != context.scene and other.objects.get(obj.name) == obj
                                   for other in bpy.data.scenes)):
                        continue
                    owned = obj.type == "MESH" and pc2.mesh_output_matches_session(
                        context.scene, obj, packet_sid)
                    if obj.type in ("CURVE", "CURVES"):
                        from . import curve_output
                        from .curve_rod import curve_data_external_users
                        owned = (not obj.library and not obj.data.library
                                 and obj.is_editable and curve_data_external_users(obj) == 1
                                 and key in pc2.assigned_uuids_in_active_groups(context.scene)
                                 and key in pc2._curve_cache
                                 and os.path.realpath(curve_output._live_paths.get(key, ""))
                                 == os.path.realpath(pc2.get_pc2_path(key)))
                    if owned:
                        state.last_session_id = packet_sid
                        _OWNERSHIP_CONFIRMED = (packet_sid, packet_generation, epoch)
                        break
            max_blender_frame = bf if max_blender_frame is None else max(max_blender_frame, bf)
            state.add_fetched_frame(n)
            applied_this_tick += 1
            # Yield between batches, including a live backlog accumulated
            # while the artist scrubbed, so resume does not lock the UI.
            budget = _BATCH_FRAMES_PER_TICK if total > 0 else _LIVE_FRAMES_PER_TICK
            if (applied_this_tick >= budget
                    or time.perf_counter() - apply_started >= _LIVE_APPLY_BUDGET_S):
                break

        if max_blender_frame is not None:
            from . import rigid_pose
            rigid_pose.flush_dirty_indices(force=(last_total > 0 and last_applied >= last_total))
            context.scene.frame_start = start_frame
            # Track the latest fetched frame; first apply in a run
            # overwrites Blender's 250 default, later calls clamp
            # non-decreasing so async out-of-order chunks can't
            # walk the timeline backward.
            if first_apply_in_run:
                context.scene.frame_end = max_blender_frame
            else:
                context.scene.frame_end = max(
                    context.scene.frame_end, max_blender_frame
                )
            commit_display = True
            coalesce_live = (last_total == 0 and not any_per_frame
                             and not paused_follow)
            if coalesce_live:
                scene_ptr = context.scene.as_pointer()
                last_commit = _LIVE_DISPLAY_PENDING.get("_last_commit", 0.0)
                queue_empty = not com.has_pending_animation_frames()
                now_t = time.perf_counter()
                commit_display = (
                    queue_empty
                    or (now_t - last_commit) >= _LIVE_DISPLAY_MIN_INTERVAL_S
                )
                if commit_display:
                    # Tag only the objects of the frame that is actually put on
                    # screen now; intermediate frames' PC2 data is already on
                    # disk and will be evaluated when the playhead reaches them.
                    if last_written_objects:
                        for _obj in last_written_objects:
                            if _obj.type == "MESH":
                                _obj.update_tag(refresh={"DATA"})
                    _LIVE_DISPLAY_PENDING.pop(scene_ptr, None)
            if commit_display:
                # For per-frame targets the loop already ran frame_set on the
                # last processed frame (and its handler already displayed it);
                # do not pay a second full-scene depsgraph for the same frame.
                already_on_frame = (
                    any_per_frame
                    and context.scene.frame_current == max_blender_frame
                    and context.scene.frame_subframe == 0.0
                )
                if not paused_follow and not already_on_frame:
                    before_serial = rigid_pose.playback_apply_serial()
                    with live_timeline.own_frame_change(), rigid_pose.propagate_playback_errors():
                        context.scene.frame_set(max_blender_frame)
                    if (last_bone_packet is not None
                            and rigid_pose.playback_apply_serial() == before_serial):
                        with live_timeline.own_frame_change(), rigid_pose.propagate_playback_errors():
                            rigid_pose.bone_pose_frame_change(context.scene)
                # Rods play back via a frame_change_post handler, not MESH_CACHE.
                # A per-frame frame_set earlier in this tick (STATIC per-frame
                # matrices) can run that handler before this tick's curve cache
                # was loaded, leaving the rod a frame behind the meshes during
                # live fetch. Force a fresh curve apply at the final frame so
                # rods stay in lockstep.
                from .pc2 import refresh_curves_at_current_frame
                if not paused_follow:
                    refresh_curves_at_current_frame(context.scene)
                else:
                    with live_timeline.own_frame_change():
                        context.scene.frame_set(original_frame, subframe=original_subframe)
                    if paused_bone_display is not None:
                        from . import rigid_pose
                        index = rigid_pose._cache.get(context.scene.get(rigid_pose.CACHE_KEY), {})
                        selected = original_frame - index.get('receipt', {}).get('start_frame', original_frame)
                        exact_pose = (original_subframe == 0.0
                                      and str(selected) in index.get('frames', {}))
                        if not exact_pose:
                            _restore_paused_bone_display(paused_bone_display)
                    refresh_curves_at_current_frame(context.scene)
                _LIVE_DISPLAY_PENDING["_last_commit"] = time.perf_counter()
                display_committed = True
            elif coalesce_live:
                # Keep the accepted frame's pending prepared pose and remember
                # what still needs to go on screen on the next pump tick.
                _LIVE_DISPLAY_PENDING[scene_ptr] = {
                    "max_frame": max_blender_frame,
                    "has_bone": last_bone_packet is not None,
                    "objects": tuple((obj.name, obj.session_uid) for obj in last_written_objects),
                }
        elif not paused_follow:
            scene_ptr = context.scene.as_pointer()
            pending = _LIVE_DISPLAY_PENDING.get(scene_ptr)
            if pending is not None:
                from . import rigid_pose
                for name, session_uid in pending["objects"]:
                    obj = bpy.data.objects.get(name)
                    if obj is not None and obj.session_uid == session_uid and obj.type == "MESH":
                        obj.update_tag(refresh={"DATA"})
                before_serial = rigid_pose.playback_apply_serial()
                with live_timeline.own_frame_change(), rigid_pose.propagate_playback_errors():
                    context.scene.frame_set(pending["max_frame"])
                if pending["has_bone"] and rigid_pose.playback_apply_serial() == before_serial:
                    with live_timeline.own_frame_change(), rigid_pose.propagate_playback_errors():
                        rigid_pose.bone_pose_frame_change(context.scene)
                from .pc2 import refresh_curves_at_current_frame
                refresh_curves_at_current_frame(context.scene)
                _LIVE_DISPLAY_PENDING.pop(scene_ptr, None)
                _LIVE_DISPLAY_PENDING["_last_commit"] = time.perf_counter()

        if last_total > 0:
            if last_applied >= last_total:
                _flush_pending_pc2_fsync()
                from .events import AllFramesApplied
                engine.dispatch(AllFramesApplied())
            else:
                # Each phase (FETCHING, APPLYING) owns its own 0→1 bar.
                # The apply side must only drive progress while activity
                # is APPLYING — dispatching during FETCHING would fight
                # the download-side value and flicker the bar.
                from .state import Activity
                if engine.state.activity == Activity.APPLYING:
                    from .events import ProgressUpdated
                    engine.dispatch(ProgressUpdated(
                        progress=last_applied / last_total
                    ))
        elif applied_this_tick == 0 and _pending_fsync_pc2_paths:
            # Live frames arrive tens of ms apart; do not fsync hundreds of
            # PC2 files on the very first idle tick between two frames.
            # Commit once the stream has been quiet for a couple of seconds
            # (end/error paths still flush explicitly).
            if time.perf_counter() - _last_pc2_write_at >= _LIVE_FSYNC_QUIET_S:
                _flush_pending_pc2_fsync(background=True)
    except Exception as e:
        # Flush any already-accepted bone frames and PC2 writes so on-disk
        # caches stay consistent, then restore the playhead.
        try:
            _flush_pending_pc2_fsync()
        except Exception:
            pass
        try:
            from .rigid_pose import flush_dirty_indices
            flush_dirty_indices(force=True)
        except Exception:
            pass
        try:
            if (context.scene.frame_current != original_frame
                    or context.scene.frame_subframe != original_subframe):
                with live_timeline.own_frame_change():
                    context.scene.frame_set(original_frame, subframe=original_subframe)
            if paused_follow and paused_bone_display is not None:
                _restore_paused_bone_display(paused_bone_display)
        except Exception:
            pass
        console.write(f"Error applying animation frame: {e}")
        from .events import FetchFailed
        engine.dispatch(FetchFailed(reason=f"apply: {e}"))


def apply_animation(context=None):
    """Apply on Blender's main thread, ignoring nested pump invocations."""
    global _applying_animation
    from .live_timeline import assert_main_thread
    assert_main_thread()
    if _applying_animation:
        return
    _applying_animation = True
    try:
        from .encoder.captured_bone_motion import has_capture, preserve_during_output
        context = context if context is not None else bpy.context
        if (has_capture(context.scene)
                and communicator.has_pending_animation_frames()):
            with preserve_during_output(context):
                _apply_animation_impl(context)
        else:
            _apply_animation_impl(context)
    finally:
        _applying_animation = False
