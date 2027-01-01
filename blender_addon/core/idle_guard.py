"""Shared idle guards for persistent timers and draw handlers.

The add-on registers several persistent timers at registration time. In a
large scene (thousands of objects, hundreds of bones/proxies) an enabled-but-
unused add-on must let those timers sleep instead of waking up on a short
cadence to enumerate scene objects, bones or meshes.

Every helper here is deliberately O(1) over the add-on's own bookkeeping:
- :func:`gpu_display_enabled` only reads the per-scene GPU master switch.
- :func:`busy_context` only inspects Blender's window/modal state.

Scene/object/bone enumeration stays inside the feature modules, and only runs
after these cheap guards decide there is something to do.
"""
import bpy  # pyright: ignore

#: Low-frequency cadence while the timer stays armed but has no pending work.
IDLE_INTERVAL = 0.5
#: Long cadence when nothing can change without an external event waking us.
LONG_IDLE_INTERVAL = 1.0
#: Cadence while the solver, playback or an interactive transform is active.
ACTIVE_INTERVAL = 0.1


def gpu_display_enabled() -> bool:
    """True when any scene has the GPU master switch on.

    O(number of scenes) only; never touches scene objects, bones or meshes.
    """
    for scene in bpy.data.scenes:
        display = getattr(scene, 's1_bone_display', None)
        if display is not None and getattr(display, 'enabled', False):
            return True
    return False


def timeline_batch_active() -> bool:
    """True while a timeline/capture batch is driving the scene."""
    try:
        from .capture_origin import is_timeline_batch_active
        return bool(is_timeline_batch_active())
    except Exception:
        return False


def playback_active() -> bool:
    """True when any Blender window is playing back the timeline."""
    wm = getattr(bpy.context, 'window_manager', None)
    if wm is None:
        return False
    try:
        return any(
            bool(getattr(getattr(win, 'screen', None), 'is_animation_playing', False))
            for win in wm.windows
        )
    except Exception:
        return False


def transform_active() -> bool:
    """True while an interactive transform operator holds a modal session."""
    wm = getattr(bpy.context, 'window_manager', None)
    if wm is None:
        return False
    try:
        for win in wm.windows:
            for op in getattr(win, 'modal_operators', ()):
                bl_id = getattr(op, 'bl_idname', '') or ''
                rna_id = getattr(getattr(op, 'bl_rna', None), 'identifier', '') or ''
                if bl_id.startswith('TRANSFORM_OT_') or rna_id.startswith('TRANSFORM_OT_'):
                    return True
    except Exception:
        return False
    return False


def busy_context() -> bool:
    """True while the scene is being captured, played back or transformed.

    In those states feature timers must keep a responsive cadence so UI
    previews follow the interaction; at rest this is False and the timer may
    return a long idle interval.
    """
    return timeline_batch_active() or playback_active() or transform_active()
