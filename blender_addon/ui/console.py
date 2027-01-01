# File: console.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Blender text editor integration for the console.
# Console class and singleton live in models.console; this module
# provides the on-demand Blender timer callback and registration.

import bpy  # pyright: ignore

from ..core.utils import get_timer_wait_time
from ..core import on_demand
from ..models.console import console


def _mcp_has_pending_task() -> bool:
    """True when an MCP task is still queued in the main-thread queue.

    Reads only the module-level list under the same lock the task system
    uses; no RNA or scene access. Returns conservatively True when the
    task system cannot be inspected, so a queue we cannot see is never
    starved.
    """
    try:
        from ..mcp import task_system
        with task_system._mcp_lock:
            return bool(task_system._mcp_task_queue)
    except Exception:
        return True


def _process_mcp_tasks():
    # Also process MCP tasks in the main thread
    try:
        from ..mcp.task_system import process_mcp_tasks

        process_mcp_tasks()
    except ImportError:
        # MCP server module not available, skip
        pass
    except Exception as e:
        # Log error but don't crash the timer
        console.write(f"MCP task processing error: {e}")


def timer_callback():
    """One-shot main-thread drain of console messages and MCP tasks.

    Registered only by :func:`wake` when a message or task is queued and
    unregisters itself (``return None``) as soon as both queues are empty.
    An idle Blender therefore has zero console timer callbacks.
    """
    with console.lock:
        has_messages = bool(console.messages)
    if has_messages:
        console.process_messages()
    if _mcp_has_pending_task():
        _process_mcp_tasks()
    with console.lock:
        remaining = bool(console.messages)
    if remaining or _mcp_has_pending_task():
        return get_timer_wait_time()
    return None


def wake(delay: float = 0.0) -> None:
    """Arm the one-shot drain; safe from worker threads."""
    on_demand.arm(timer_callback, delay)


def register():
    """Register the console without leaving an idle timer behind."""
    on_demand.disarm(timer_callback)


def unregister():
    """Unregister the console timer."""
    on_demand.disarm(timer_callback)