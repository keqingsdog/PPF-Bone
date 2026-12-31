# Fork modification: changed from the upstream baseline.
# File: animation.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

from ..models.groups import get_addon_data, iterate_active_object_groups
from .pc2 import cleanup_mesh_cache, has_mesh_cache, preflight_cache_cleanup
from .cache_ownership_index import build_cache_ownership_index
from .utils import get_id_fcurves


def validate_fetch_scene_membership(scene, map_by_uuid=None):
    """Reject result targets that no longer belong to the producing Scene."""
    from .uuid_registry import get_object_by_uuid

    scene_objects = {obj.as_pointer() for obj in scene.objects}
    for group in iterate_active_object_groups(scene):
        for assigned in group.assigned_objects:
            uid = assigned.uuid
            if not uid or (map_by_uuid is not None and uid not in map_by_uuid):
                continue
            obj = get_object_by_uuid(uid)
            if obj is not None and obj.type in {"MESH", "CURVE", "CURVES"}:
                if obj.as_pointer() not in scene_objects:
                    raise ValueError(
                        f"Fetch target '{obj.name}' is not in the current Scene; "
                        "remove the stale group membership or restore the object."
                    )


def sync_scene_timeline_to_sim(scene, state) -> None:
    """Expand the Blender timeline to contain every simulation frame."""
    from .encoder import resolve_start_frame

    required_end = resolve_start_frame(state) + int(state.frame_count) - 1
    scene.frame_end = max(int(scene.frame_end), required_end)


def preflight_clear_animation_ownership(context, *, _index=None):
    """Refuse cross-owner Clear effects before timeline/cache/session mutation.

    This validates ownership and known IO refusals, not filesystem atomicity.
    Mesh modifiers belong to Objects, so independent Mesh Objects may share
    geometry; Curve playback/restoration writes its underlying data directly.

    Builds the reusable per-pass cache-ownership index once and returns it
    so the subsequent cleanup pass reuses the same mapping instead of
    rescanning every Object/modifier. Pass ``_index`` to reuse an index the
    caller already built.
    """
    from .uuid_registry import resolve_assigned
    scene = context.scene
    if _index is None:
        _index = build_cache_ownership_index()
    scene_objects = {obj.as_pointer() for obj in scene.objects}
    seen = set()
    for group in iterate_active_object_groups(scene):
        for assigned in group.assigned_objects:
            obj = resolve_assigned(assigned)
            if obj is None or obj.type not in {"MESH", "CURVE", "CURVES"}:
                continue
            pointer = obj.as_pointer()
            if pointer in seen or not has_mesh_cache(obj):
                continue
            seen.add(pointer)
            if pointer not in scene_objects:
                raise ValueError(f"Clear Local Animation target '{obj.name}' is not in this Scene; "
                                 "remove the stale group membership first.")
            if len(obj.users_scene) > 1:
                raise ValueError(f"Clear Local Animation target '{obj.name}' belongs to multiple Scenes; "
                                 "make its ownership independent first.")
            from .curve_rod import curve_data_external_users
            if obj.type in ("CURVE", "CURVES") and curve_data_external_users(obj) > 1:
                raise ValueError(f"Clear Local Animation Curve '{obj.name}' shares its geometry; "
                                 "restoring it would also change another Object.")
            # Default Clear intentionally leaves unproven external Mesh files
            # alone. Check actual deletions, not paths it will never touch.
            if obj.type == "CURVE":
                from .pc2 import preflight_curve_handle_restore
                preflight_curve_handle_restore(obj)
            preflight_cache_cleanup(obj, allow_unproven_mesh=True, _index=_index)
    return _index


def clear_animation_data(context, move_to_frame: bool = True, *, preflight: bool = True, ownership=None):
    """Remove solver caches/animation for the objects assigned to active groups.

    By default this re-runs the ownership preflight once (standalone callers
    keep that behaviour). A caller that already ran
    :func:`preflight_clear_animation_ownership` may pass the returned
    ``ownership`` index and ``preflight=False`` so the shared-reference
    check reuses that index instead of building another one; the index is
    also forwarded to every :func:`cleanup_mesh_cache` call in the pass.
    """
    if preflight:
        ownership = preflight_clear_animation_ownership(context, _index=ownership)
    elif ownership is None:
        ownership = None
    from .rigid_pose import clear_bone_pose_cache
    warnings = clear_bone_pose_cache(context.scene)
    if warnings:
        from ..models.console import console
        for warning in warnings:
            console.write(f"Clear Local Animation: {warning}")
    if move_to_frame:
        from .encoder import resolve_start_frame
        context.scene.frame_set(
            resolve_start_frame(get_addon_data(context.scene).state)
        )
    get_addon_data(context.scene).state.clear_fetched_frames()
    from .statistics_cache import clear_statistics_cache
    clear_statistics_cache()
    from .pc2 import close_live_pc2_writers
    close_live_pc2_writers()
    try:
        from .client import _invalidate_apply_target_cache
        _invalidate_apply_target_cache()
    except Exception:
        pass
    for group in iterate_active_object_groups(context.scene):
        for assigned in group.assigned_objects:
            from .uuid_registry import resolve_assigned
            obj = resolve_assigned(assigned)
            if not obj:
                continue
            if group.object_type == "STATIC":
                # UI-op static objects get MESH_CACHE when they're
                # animated via move/spin/scale ops; drop it here. Rest-
                # pose and fcurve-driven static objects have no cache,
                # so cleanup_mesh_cache is a no-op for them.
                if obj.type in ("MESH", "CURVE", "CURVES"):
                    cleanup_mesh_cache(obj, _index=ownership)
                continue
            # Hair Curves playback uses an owned attribute and node modifier;
            # its original groom is never overwritten. Clear via the hair
            # cache path, not the legacy spline restore path.
            if obj.type == "CURVES":
                if has_mesh_cache(obj):
                    cleanup_mesh_cache(obj, _index=ownership)
                continue
            # Clear curve animation (MESH_CACHE + PC2)
            if obj.type == "CURVE":
                cleanup_mesh_cache(obj, _index=ownership)
                continue
            if obj.type != "MESH":
                continue
            # Remove the output MESH_CACHE modifier and its PC2 file.
            # Keyframed-pin PC2 caches use a separate key and are left
            # intact — their playback handler keeps driving the mesh.
            cleanup_mesh_cache(obj, _index=ownership)

    return warnings


def _iterate_dynamic_objects(scene):
    for group in iterate_active_object_groups(scene):
        if group.object_type == "STATIC":
            continue
        for assigned in group.assigned_objects:
            from .uuid_registry import resolve_assigned
            obj = resolve_assigned(assigned)
            if not obj:
                continue
            # Snapshot only types whose original geometry is written by
            # playback. Hair uses a separate position attribute, so neither
            # Run nor Fetch should copy simulated points into the groom.
            if obj.type in ("MESH", "CURVE"):
                yield obj


def _capture_object_geometry(obj):
    if obj.type == "MESH":
        return ("MESH", [vert.co.copy() for vert in obj.data.vertices])
    spline_snapshot = []
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            spline_snapshot.append(
                (
                    "BEZIER",
                    [
                        (
                            bp.co.copy(),
                            bp.handle_left.copy(),
                            bp.handle_right.copy(),
                            bp.handle_left_type,
                            bp.handle_right_type,
                        )
                        for bp in spline.bezier_points
                    ],
                )
            )
        else:
            spline_snapshot.append(("POINTS", [tuple(pt.co) for pt in spline.points]))
    return ("CURVE", spline_snapshot)


def _restore_object_geometry(obj, snapshot):
    obj_type, data = snapshot
    if obj_type == "MESH":
        for vert, co in zip(obj.data.vertices, data, strict=False):
            vert.co = co
        return
    for spline, spline_snapshot in zip(obj.data.splines, data, strict=False):
        snapshot_type, points = spline_snapshot
        if snapshot_type == "BEZIER":
            for bp, point in zip(spline.bezier_points, points, strict=False):
                co, hl, hr, hl_type, hr_type = point
                bp.co = co
                bp.handle_left = hl
                bp.handle_right = hr
                bp.handle_left_type = hl_type
                bp.handle_right_type = hr_type
        else:
            for pt, point in zip(spline.points, points, strict=False):
                pt.co = point


# Mesh ID-property that records "the current shape in
# ``vertices[i].co`` is the preserved frame-1 anchor". Written by
# ``_insert_frame_one_keys`` and read by ``_has_frame_one_geometry_keys``.
# Keying every pinned vertex's ``vertices[N].co`` here instead would
# fan out to hundreds of per-axis fcurves across several meshes and
# tip Blender 5.x's parallel animation evaluator into heap corruption
# on the next ``frame_set``. The pose already lives in the mesh's
# vertex buffer, so a single bool property carries the same signal
# with zero per-frame evaluator load.
_FRAME_ONE_MARKER = "_pcs_frame_one_preserved"


def _insert_frame_one_keys(obj, context):
    if obj.type == "MESH":
        # The pose was just placed into ``vertices[i].co`` by
        # ``_restore_object_geometry``; setting the marker tells
        # ``_has_frame_one_geometry_keys`` not to re-snapshot on the
        # next ``prepare_animation_targets`` pass. The pin encoder
        # gates on the ``EMBEDDED_MOVE`` sentinel for fcurve reads,
        # so it sees nothing here either way.
        obj.data[_FRAME_ONE_MARKER] = True
    # Curves use PC2; no frame-1 keyframes needed.


def _has_frame_one_geometry_keys(obj):
    # Objects with a MESH_CACHE modifier are considered "ready":
    # their geometry is already driven.
    if has_mesh_cache(obj):
        return True
    if obj.type == "MESH" and obj.data.get(_FRAME_ONE_MARKER):
        return True
    if not obj.data.animation_data or not obj.data.animation_data.action:
        return False
    if obj.type == "MESH":
        path_prefixes = ("vertices[",)
    elif obj.type == "CURVE":
        path_prefixes = ("splines[",)
    else:
        return False
    # Curves anchor on ``splines[N].co`` fcurves (no heap-corruption
    # issue at this volume) and a marker-less mesh file may carry the
    # anchor as a frame-1 keyframe on each pinned vertex's ``co``
    # fcurve. Both are still recognized so the check is correct on
    # those layouts; the next ``prepare_animation_targets`` pass on a
    # marker-less mesh writes the marker, after which this branch
    # short-circuits above.
    #
    # The literal 1 is deliberate and does NOT follow the Starting Frame
    # setting: this branch only ever reads files saved before the marker
    # existed, and back then every solve started at frame 1, so 1 is where
    # their anchor key actually sits.
    for fc in get_id_fcurves(obj.data):
        if not fc.data_path.startswith(path_prefixes):
            continue
        for kp in fc.keyframe_points:
            if round(kp.co[0]) == 1:
                return True
    return False


def prepare_animation_targets(context, *, clear_existing: bool):
    """Preserve the current visible shape as frame 1 before run/fetch work begins."""
    from .encoder.captured_bone_motion import preserve_during_output
    with preserve_during_output(context):
        _prepare_animation_targets(context, clear_existing=clear_existing)


def _prepare_animation_targets(context, *, clear_existing):
    from .uuid_registry import get_or_create_object_uuid

    scene = context.scene
    snapshots = {}
    for obj in _iterate_dynamic_objects(scene):
        uid = get_or_create_object_uuid(obj)
        if uid:
            snapshots[uid] = _capture_object_geometry(obj)
    if clear_existing:
        clear_animation_data(context, move_to_frame=False)
    for obj in _iterate_dynamic_objects(scene):
        uid = get_or_create_object_uuid(obj)
        if not uid:
            continue
        snapshot = snapshots.get(uid)
        if snapshot is None:
            continue
        if clear_existing or not _has_frame_one_geometry_keys(obj):
            _restore_object_geometry(obj, snapshot)
            _insert_frame_one_keys(obj, context)
