"""Session-local snapshots produced by successful shared deformation capture."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys

import bpy
from bpy.app.handlers import persistent

_capture = None
_pending = None
_requested_origin = None
_idle = object()
_evaluating = _idle


def _source(context):
    from . import resolve_solver_fps, resolve_start_frame
    from .transfer_bone_stage import _callback_token
    from ...models.groups import get_addon_data, iterate_active_object_groups
    from ..uuid_registry import resolve_assigned

    scene = context.scene
    state = get_addon_data(scene).state
    groups = tuple(iterate_active_object_groups(scene))
    active = []
    sources = []
    for group in groups:
        members = []
        for item in group.assigned_objects:
            mode = item.pdrd_motion_mode if group.object_type == "PDRD" else "NORMAL"
            if item.included and mode != "NORMAL":
                obj = resolve_assigned(item)
                reference = item.pdrd_motion_reference
                sources.extend(x for x in (obj, reference) if x is not None)
                settings = (obj.as_pointer() if obj else None, mode,
                            item.pdrd_force_basis if mode == "FORCE" else None,
                            reference.as_pointer() if reference else None,
                            reference.name_full if reference else None,
                            item.pdrd_motion_reference_bone)
            else:
                settings = ()
            members.append((item.uuid, item.included, settings))
        active.append((group.uuid, group.object_type, tuple(members)))
    timing = (resolve_start_frame(state), int(state.frame_count), float(state.world_scaling),
              resolve_solver_fps(state), context.preferences.filepaths.use_scripts_auto_execute)
    origin = (scene.as_pointer(), context.view_layer.as_pointer(), bpy.data.filepath, context.mode)
    return (origin, timing, tuple(active), _callback_token()), sources


def _trusted_evaluation_callback(callback):
    module = getattr(callback, "__module__", "")
    if module.startswith(__package__.split(".core.", 1)[0] + "."):
        return True
    # Goo 4.3 installs a stock lighting handler alongside depsgraph callbacks.
    # It only updates shader/light-group bitmaps and has no transform writes.
    goo = sys.modules.get("goo_engine_light_groups")
    if module == "goo_engine_light_groups" and callback is getattr(goo, "sync_dg_handler", None):
        startup = Path(bpy.utils.system_resource("SCRIPTS")) / "startup" / "goo_engine_light_groups.py"
        return Path(callback.__code__.co_filename).resolve() == startup.resolve()
    return False


def capture_dependencies(context, *, extra_sources=()):
    from .captured_bone_motion import _motion_dependencies

    signature, sources = _source(context)
    shading_sources = set()
    dependencies, unknown = _motion_dependencies(
        context.scene, roots=(*sources, *extra_sources), shading_sources=shading_sources)
    return signature, dependencies, unknown, shading_sources


def _scripted_inputs(captured_drivers):
    rows = []
    for owner, curve in captured_drivers:
        driver = curve.driver
        variables = tuple((v.name, v.type, tuple(
            (target.id.as_pointer() if target.id is not None else None,
             target.data_path, target.bone_target, target.transform_type, target.transform_space)
            for target in v.targets)) for v in driver.variables)
        rows.append((owner.as_pointer(), curve.data_path, curve.array_index, curve.mute,
                     driver.type, driver.expression, driver.use_self, variables))
    return tuple(rows)


def _snapshot(context, plan, *, explicit=False):
    if not plan.finished:
        raise ValueError("PDRD drive capture is incomplete")
    sources = tuple(source for reference in plan.references.references.values() for source in reference.observed_sources)
    signature, dependencies, unknown, shading_sources = capture_dependencies(context, extra_sources=sources)
    external = any(not _trusted_evaluation_callback(fn) for handlers in signature[-1] for fn in handlers)
    drivers = tuple(
        driver for reference in plan.references.references.values() for driver in reference.scripted_drivers)
    if external or (unknown and not (explicit and drivers)):
        return None
    return {
        "signature": signature, "dependencies": dependencies, "shading_sources": shading_sources,
        "records": deepcopy(plan.output), "references": deepcopy(plan.references.output),
        "drivers": drivers, "driver_inputs": _scripted_inputs(drivers),
        "playhead": (context.scene.frame_current, context.scene.frame_subframe),
    }



def publish(context, plan):
    """Commit only a complete capture after the operator has restored the scene."""
    global _capture, _requested_origin
    _capture = _snapshot(context, plan, explicit=True)
    _requested_origin = _source(context)[0][0]
    return _capture is not None


def stage_refresh(context, plan):
    global _pending
    if _evaluating is not _idle and _requested_origin is not None:
        if _source(context)[0][0] == _requested_origin:
            _pending = _snapshot(context, plan)


def commit_refresh(context):
    global _capture
    if _matches(_pending, context):
        _capture = _pending
        _capture["playhead"] = context.scene.frame_current, context.scene.frame_subframe
    discard_refresh()


def discard_refresh():
    global _pending
    _pending = None


@contextmanager
def refresh_transaction(context):
    discard_refresh()
    try:
        yield
        commit_refresh(context)
    finally:
        discard_refresh()


def _matches(proof, context):
    if proof is None or proof["signature"] != _source(context)[0]:
        return False
    try:
        return proof["driver_inputs"] == _scripted_inputs(proof["drivers"])
    except ReferenceError:
        return False


def for_encode(context):
    return _capture if _matches(_capture, context) else None


def materialize(context, groups):
    """Reuse samples while applying live spring stiffness, damping and axes."""
    proof = active_snapshot()
    if not _matches(proof, context):
        return None
    from ..bone_author_follow import transfer_author_geometry_changed
    from .pdrd_animation import spring_coefficients

    if transfer_author_geometry_changed():
        return None
    forced, springs = {}, {}
    for group in groups:
        if group.object_type != "PDRD":
            continue
        for item in group.assigned_objects:
            row = proof["records"].get(item.uuid)
            if row is None:
                continue
            row = deepcopy(row)
            if item.pdrd_motion_mode == "SPRING":
                row.update(spring_coefficients(item))
                springs[item.uuid] = row
            else:
                forced[item.uuid] = row
    proof["used"] = True
    return forced, springs, deepcopy(proof["references"])


def active_snapshot():
    return _capture if _capture is not None and _evaluating is _capture else None


@contextmanager
def evaluating(proof):
    global _evaluating
    previous = _evaluating
    _evaluating = proof
    try:
        yield
    finally:
        _evaluating = previous


@persistent
def _author_graph_updated(scene, graph):
    global _capture
    if _evaluating is not _idle:
        return
    # No active/proof capture: walking every update to check dependency
    # pointers cannot produce a result, so skip the per-update RNA walk.
    if _capture is None and _pending is None:
        return
    from .captured_bone_motion import irrelevant_object_shading

    for update in graph.updates:
        original = getattr(update.id, "original", update.id)
        pointer = original.as_pointer()
        if (_capture is not None and pointer in _capture["dependencies"]
                and not irrelevant_object_shading(update, original, _capture["shading_sources"])):
            _capture = None
        if (_pending is not None and pointer in _pending["dependencies"]
                and not irrelevant_object_shading(update, original, _pending["shading_sources"])):
            discard_refresh()


@persistent
def _author_frame_changed(scene, _graph=None):
    global _capture
    if _evaluating is _idle:
        frame = scene.frame_current, scene.frame_subframe
        if _capture is not None and frame != _capture["playhead"]:
            _capture = None
        if _pending is not None and frame != _pending["playhead"]:
            discard_refresh()


@persistent
def clear(*_):
    global _capture, _requested_origin
    _capture = None
    _requested_origin = None
    discard_refresh()


def _handlers():
    return ((bpy.app.handlers.depsgraph_update_post, _author_graph_updated),
            (bpy.app.handlers.frame_change_post, _author_frame_changed),
            (bpy.app.handlers.load_pre, clear),
            (bpy.app.handlers.undo_pre, clear),
            (bpy.app.handlers.redo_pre, clear))


def register():
    for handlers, callback in _handlers():
        if callback not in handlers:
            handlers.append(callback)


def unregister():
    clear()
    for handlers, callback in _handlers():
        if callback in handlers:
            handlers.remove(callback)
