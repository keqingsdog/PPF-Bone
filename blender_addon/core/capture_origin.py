"""Origin guards for frame-sampling jobs; never redirect a job to a new Scene."""
import bpy

from .frame_time import set_scene_frame


_joint_owner = None


def active_joint_capture():
    return _joint_owner


def claim_joint_capture(owner):
    global _joint_owner
    if _joint_owner is not None and _joint_owner is not owner:
        raise RuntimeError("Another deformation capture is in progress")
    _joint_owner = owner


def release_joint_capture(owner):
    global _joint_owner
    if _joint_owner is owner:
        _joint_owner = None


def abort_joint_before_save():
    if _joint_owner is not None:
        _joint_owner.abort_for_save()


def remember_origin(job, scene):
    from .uuid_registry import get_object_by_uuid
    entries = job.get('objects', job.get('entries', ()))
    targets = freeze_sampling_targets(
        scene, [get_object_by_uuid(entry['obj_uuid']) for entry in entries])
    job.update(origin_sampling_targets=targets,
               origin_scene=scene, origin_pointer=scene.as_pointer(),
               origin_filepath=bpy.data.filepath,
               saved_subframe=float(scene.frame_subframe))


def require_origin(job, context):
    try:
        scene = job.get('origin_scene')
        valid = (scene is not None and scene.as_pointer() == job.get('origin_pointer')
                 and context.scene == scene
                 and bpy.data.filepath == job.get('origin_filepath'))
    except (ReferenceError, RuntimeError):
        valid = False
    if not valid:
        raise RuntimeError('Capture source Scene or project changed; capture cancelled')


def freeze_capture_ranges(scene, objects):
    """Freeze effective sampling bounds, not unrelated timeline/profile fields."""
    from .uuid_registry import get_object_uuid
    from ..ui.dynamics.static_deform_ops import _effective_frame_range
    result = []
    for obj in objects:
        start, end, _ = _effective_frame_range(scene, obj)
        result.append({'obj_uuid': get_object_uuid(obj),
                       'frame_start': start, 'frame_end': end})
    return tuple(result)


def require_capture_ranges(scene, entries):
    """Refuse stale buffers before publication; never undo authored settings."""
    from .uuid_registry import get_object_by_uuid
    from ..ui.dynamics.static_deform_ops import _effective_frame_range
    ranges = {}
    for entry in entries:
        uid = entry['obj_uuid']
        if uid not in ranges:
            obj = get_object_by_uuid(uid)
            if obj is None:
                raise RuntimeError('Capture range target is no longer available; capture cancelled')
            ranges[uid] = _effective_frame_range(scene, obj)
        current = ranges[uid][:2]
        if 'pin_pointer' in entry:
            from ..ui.dynamics.pin_capture_ops import _resolve_capture_pin, _effective_pin_frame_range
            pin = _resolve_capture_pin(scene, entry, identity_only=True)[0]
            obj = get_object_by_uuid(uid)
            current = _effective_pin_frame_range(scene, obj, pin, base_range=ranges[uid])[:2]
        if current != (entry['frame_start'], entry['frame_end']):
            raise RuntimeError('Effective capture frame range changed; capture cancelled')


def restore_frame(job):
    """Restore the original surviving Scene, never the newly active Scene."""
    scene = job.get('origin_scene')
    try:
        if (scene is not None and scene.as_pointer() == job.get('origin_pointer')
                and any(item == scene for item in bpy.data.scenes)):
            set_scene_frame(scene, int(job['saved_frame']),
                            float(job.get('saved_subframe', 0.0)))
    except (ReferenceError, RuntimeError):
        pass  # The originating Scene may have been removed or the file reloaded.


def abort_before_save(job):
    """Do not serialize transient frame/cache visibility during modal capture.

    Leave the active job marked aborted so its owning modal/coordinator removes
    its own timer on the next event rather than continuing to a queued phase.
    """
    if not job.get('active'):
        return
    owner = job.get('owner')
    if getattr(owner, '_combined_capture_owner', False):
        owner.abort_for_save()
        return
    if owner is not None:
        owner._capture_cancelled = True
        if hasattr(owner, '_queue'):
            owner._queue = []
    job['aborted'] = True
    job['error'] = 'Capture cancelled before saving the project'
    restore_frame(job)


from contextlib import contextmanager


def freeze_sampling_targets(scene, objects):
    """Remember only this RecaptureAll queue's object/data identities."""
    from .uuid_registry import get_object_uuid
    targets = []
    seen = {}
    for obj in objects:
        uid = get_object_uuid(obj) if obj is not None else None
        if not uid or obj.name not in scene.objects:
            raise RuntimeError('Queued capture object no longer belongs to the source Scene')
        if uid in seen:
            if seen[uid] != obj.as_pointer():
                raise RuntimeError('Queued capture objects share an ambiguous UUID')
            continue
        seen[uid] = obj.as_pointer()
        targets.append({'obj_uuid': uid, 'obj_pointer': obj.as_pointer(),
                        'data_pointer': obj.data.as_pointer() if obj.data else 0})
    return tuple(targets)


def sampling_targets(job, fallback):
    """Keep both phases hidden, including targets of an already finished phase."""
    owner = job.get('owner')
    targets = getattr(owner, '_capture_sampling_targets', None)
    if targets is None:
        targets = job.get('origin_sampling_targets')
    if targets is None:
        return fallback
    from .uuid_registry import get_object_by_uuid
    scene = job.get('origin_scene')
    for entry in targets:
        obj = get_object_by_uuid(entry['obj_uuid'])
        if (obj is None or obj.as_pointer() != entry['obj_pointer']
                or (obj.data.as_pointer() if obj.data else 0) != entry['data_pointer']
                or scene is None or obj.name not in scene.objects):
            raise RuntimeError('Queued capture object identity changed; capture cancelled')
    return targets


_timeline_batch_depth = 0


_PACKAGE_ROOT = (__package__ or 'shower1_contact_solver').rsplit('.core', 1)[0]
_BATCH_CHECKERS = (
    ('core.encode_progress', 'is_active'),
    ('ui.solver', 'is_bake_running'),
    ('ui.dynamics.bone_capture', 'is_active'),
    ('ui.dynamics.pin_capture_ops', 'is_pin_capture_running'),
    ('ui.dynamics.static_deform_ops', 'is_capture_running'),
    ('core.encoder.transfer_bone_stage', 'active'),
)


def is_timeline_batch_active():
    """True while any timeline-sampling / encode / bake batch is active.

    O(1) lookup of already-imported operation modules; unimplemented or
    torn-down optional hooks are treated as inactive. This is called from hot
    per-frame handlers, so it must never scan sys.modules.
    """
    if _timeline_batch_depth > 0:
        return True
    if active_joint_capture() is not None:
        return True
    import sys
    root = _PACKAGE_ROOT
    for module_name, attr in _BATCH_CHECKERS:
        module = sys.modules.get(root + '.' + module_name)
        if module is None:
            continue
        try:
            fn = getattr(module, attr, None)
            if fn is not None and fn():
                return True
        except Exception:
            continue
    return False


@contextmanager
def timeline_batch():
    """Mark a batch of internal frame_set/sample steps by a capture operator."""
    global _timeline_batch_depth
    _timeline_batch_depth += 1
    try:
        yield
    finally:
        _timeline_batch_depth -= 1


_sampling_cache_scopes = []


def _restore_cache_scope(saved):
    errors = []
    while saved:
        mod = saved.pop()
        try:
            mod.show_viewport = True
        except ReferenceError:
            pass  # The original modifier was removed by a callback.
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise errors[0]


def restore_sampling_cache_display():
    """Flush temporary visibility before a reentrant save serializes Blender data."""
    for saved in reversed(_sampling_cache_scopes):
        _restore_cache_scope(saved)


@contextmanager
def sampling_cache_scope():
    """Temporarily bypass solver PC2 playback during a deformation sample.

    Blender can evaluate dependencies outside the capture queue, view layer,
    or scene, including object references in Geometry Nodes. Its Python
    depsgraph iterators omit some of those dependencies. Check the original
    objects in the open file, and touch only enabled PPF output modifiers.
    Enter after frame_set has evaluated the authored visibility for the sample
    frame, so restoration returns to that frame's visibility before yielding.
    """
    from .pc2 import MODIFIER_NAME

    saved = []
    _sampling_cache_scopes.append(saved)
    try:
        for obj in bpy.data.objects:
            if obj.type != 'MESH':
                continue
            mod = obj.modifiers.get(MODIFIER_NAME)
            if (mod is None or mod.type != 'MESH_CACHE' or mod.cache_format != 'PC2'
                    or not mod.show_viewport):
                continue
            mod.show_viewport = False
            saved.append(mod)
        yield
    finally:
        _sampling_cache_scopes.pop()
        _restore_cache_scope(saved)


def owns_capture_job(job, token):
    return token is not None and job.get('token') is token


def detach_capture_timer(operator, context=None):
    timer = getattr(operator, '_timer', None)
    operator._timer = None
    if timer is None:
        return
    wm = getattr(operator, '_capture_wm', None)
    if wm is None and context is not None:
        wm = context.window_manager
    try:
        if wm is not None:
            wm.event_timer_remove(timer)
    except (ReferenceError, RuntimeError):
        pass  # The old file's window manager may already be disposed.


def cancel_capture_jobs(*, restore=True):
    """Invalidate modal owners before teardown; Undo must not re-evaluate RNA."""
    from ..ui.dynamics import static_deform_ops, pin_capture_ops
    from ..ui.dynamics.bone_capture import cancel_active
    cancel_active(restore=restore)
    from .encoder.captured_bone_motion import clear
    clear()
    errors = []
    joint = active_joint_capture()
    if joint is not None:
        joint._capture_cancelled = True
        if not restore:
            joint.restored = True
        operator = getattr(joint, '_timer_owner', None)
        try:
            if operator is not None and getattr(operator, '_joint_capture', None) is joint:
                operator._cleanup_active(None)
            else:
                joint.close()
        except Exception as exc:
            errors.append(exc)
        finally:
            try:
                joint.close()
            except Exception as exc:
                errors.append(exc)
            if operator is not None:
                try:
                    operator._end_timer(None, {"CANCELLED"})
                except Exception as exc:
                    errors.append(exc)
                finally:
                    detach_capture_timer(operator)
                    if getattr(operator, '_joint_capture', None) is joint:
                        operator._joint_capture = None
                    operator._phase = None
    combined_seen = set()
    for module in (static_deform_ops, pin_capture_ops):
        job = module._capture_job
        token = job.get('token')
        owner = job.get('owner')
        if owner is not None:
            owner._capture_cancelled = True
            if hasattr(owner, '_queue'):
                owner._queue = []
        try:
            if getattr(owner, '_combined_capture_owner', False):
                if id(owner) not in combined_seen:
                    combined_seen.add(id(owner))
                    if restore:
                        owner._restore_once()
                    else:
                        owner.restored = True
                    operator = getattr(owner, '_timer_owner', None)
                    if operator is not None:
                        operator._end_timer(None, {"CANCELLED"})
                        operator._cleanup_active(None)
            elif job.get('active') and restore:
                module._restore_frame(None)
        except Exception as exc:
            errors.append(exc)
        finally:
            if job.get('token') is token:
                module._reset_job()
            if owner is not None:
                owner._capture_sampling_targets = None
                detach_capture_timer(owner)
    if errors:
        raise errors[0]


def require_capture_token(job, token):
    if not owns_capture_job(job, token):
        raise RuntimeError('Capture job was cancelled or replaced')
