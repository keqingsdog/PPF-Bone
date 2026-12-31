"""Event-driven, one-shot timer arming for idle-free add-on operation.

The add-on must not keep any timer registered at rest:

* a scene that never uses the add-on must have zero timers and zero periodic
  scans;
* a scene that uses the add-on must have zero timer callbacks while the user
  is idle.

Modules therefore register their timer callback only when real work exists
(state change, pending queue entry, explicit user action, pending compute).
The callback must return ``None`` once its work is finished, so Blender drops
it from the timer list.  :func:`arm` may be called from any thread: Blender's
``bpy.app.timers.register`` is mutex protected and always invokes callbacks on
the main thread (verified on Blender 5.2 GUI).
"""
import contextlib
import threading

import bpy  # pyright: ignore


@contextlib.contextmanager
def ui_context():
    """Yield a Blender context that has a window/active object.

    Timer callbacks run with ``bpy.context.window is None``; the panel helpers
    read ``context.object``/``context.mode``.  When the ambient context lacks
    them, temporarily override with the first window's VIEW_3D region so the
    one-shot callback does the same work the old resident timer did.
    """
    ctx = bpy.context
    try:
        if getattr(ctx, 'window', None) is not None and getattr(ctx, 'object', None) is not None:
            yield ctx
            return
    except (AttributeError, RuntimeError):
        yield ctx
        return
    wm = getattr(ctx, 'window_manager', None)
    if wm is None:
        yield ctx
        return
    try:
        windows = list(wm.windows)
    except (AttributeError, RuntimeError):
        yield ctx
        return
    for win in windows:
        try:
            area = next((a for a in win.screen.areas if a.type == 'VIEW_3D'), None)
            region = (next((r for r in area.regions if r.type == 'WINDOW'), None)
                      if area is not None else None)
            if area is not None and region is not None:
                with bpy.context.temp_override(window=win, area=area, region=region):
                    yield bpy.context
                return
            with bpy.context.temp_override(window=win):
                yield bpy.context
            return
        except (AttributeError, ReferenceError, RuntimeError, StopIteration):
            continue
    yield ctx


def arm(fn, delay: float = 0.0) -> bool:
    """Register one-shot timer *fn* if it is not already scheduled.

    Safe from any thread.  Returns ``True`` only when this call registered it.
    """
    try:
        if bpy.app.timers.is_registered(fn):
            return False
        bpy.app.timers.register(fn, first_interval=max(0.0, float(delay)))
        return True
    except (ValueError, RuntimeError):
        return False


def disarm(fn) -> None:
    """Unregister timer *fn* if registered; never raises."""
    try:
        if bpy.app.timers.is_registered(fn):
            bpy.app.timers.unregister(fn)
    except (ValueError, RuntimeError):
        pass


def is_registered(fn) -> bool:
    try:
        return bool(bpy.app.timers.is_registered(fn))
    except (ValueError, RuntimeError):
        return False