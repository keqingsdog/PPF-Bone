# File: core/encode_progress.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""Progress state for the synchronous scene-encode phase.

Encoding the scene (validation, mesh extraction, CBOR) and the click-time
drift check run on Blender's main thread inside the Transfer / Run / Resume
operators, so they block the UI while they run. Before the upload/build is
even dispatched there is no server status to drive the panel's progress bar,
which is why a heavy scene used to show a frozen cursor with no feedback.

The staged-modal driver in :class:`core.async_op.AsyncOperator` publishes a
``(done, total, label)`` snapshot here between stages; the solver panel renders
it as a labeled progress bar. Only one encode runs at a time: the action
operators gate ``poll()`` on ``not is_active()`` here (``com.busy()`` alone is
not enough, since the engine is only dispatched on the final stage and stays
un-busy for the encode window), so this single-writer module global needs no
locking.
"""

import bpy

_state = {
    "active": False,
    "done": 0,
    "total": 1,
    "label": "",
    "warning": "",
    "cancellable": False,
    "cancel_requested": False,
    "scope": "transfer",
}


def begin(
    total: int,
    label: str = "",
    *,
    warning: str = "",
    cancellable: bool = False,
    scope: str = "transfer",
) -> None:
    """Start a new encode-progress run with ``total`` stages."""
    _state.update(
        active=True,
        done=0,
        total=max(1, int(total)),
        label=str(label),
        warning=str(warning or ""),
        cancellable=bool(cancellable),
        cancel_requested=False,
        scope=str(scope or "transfer"),
    )


def update(done: int, label: "str | None" = None) -> None:
    """Advance to ``done`` completed stages; optionally set the status label."""
    _state["done"] = int(done)
    if label is not None:
        _state["label"] = str(label)


def end() -> None:
    """Clear the run so the panel stops drawing the encode bar."""
    _state.update(
        active=False,
        done=0,
        total=1,
        label="",
        warning="",
        cancellable=False,
        cancel_requested=False,
        scope="transfer",
    )


def is_active() -> bool:
    """True while a staged encode is publishing progress."""
    return bool(_state["active"])


def snapshot() -> "tuple[int, int, str]":
    """``(done, total, label)`` for the UI; ``done`` is stages completed."""
    return (int(_state["done"]), int(_state["total"]), str(_state["label"]))


def warning_text() -> str:
    """Return the active progress warning text, or empty string when inactive."""
    return str(_state["warning"]) if _state["active"] else ""


def is_cancellable() -> bool:
    """True when the active progress run supports user cancellation."""
    return bool(_state["active"] and _state["cancellable"])


def request_cancel() -> None:
    """Mark the active cancellable progress run as cancellation-requested."""
    if _state["active"] and _state["cancellable"]:
        _state["cancel_requested"] = True


def is_cancel_requested() -> bool:
    """True when cancellation has been requested for the active run."""
    return bool(_state["active"] and _state["cancel_requested"])


def _char_display_width(ch: str) -> int:
    return 2 if ord(ch) > 0x7F else 1


def _wrap_warning_lines(text: str, max_width: int = 38) -> "list[str]":
    """Wrap warning text by display width so narrow sidebars never clip prose."""
    lines = []
    for raw_line in str(text).splitlines() or ("",):
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        current = []
        width = 0
        last_break = -1
        for ch in raw_line:
            w = _char_display_width(ch)
            if width + w > max_width and current:
                if last_break >= 0:
                    head = "".join(current[: last_break + 1]).rstrip()
                    tail = list("".join(current[last_break + 1 :]).lstrip())
                else:
                    head = "".join(current).rstrip()
                    tail = []
                if head:
                    lines.append(head)
                current = tail
                width = sum(_char_display_width(c) for c in current)
                last_break = -1
                if not current and ch == " ":
                    continue
            current.append(ch)
            width += w
            if ch in (" ", "、", "，", "。", "：", "；", ",", ".", ";", ":"):
                last_break = len(current) - 1
        tail_str = "".join(current).strip()
        if tail_str:
            lines.append(tail_str)
    return lines


def active_scope() -> str:
    """Return the UI scope owning the active progress bar."""
    return str(_state["scope"]) if _state["active"] else ""


def draw_progress_bar(layout, *, scope: "str | None" = None) -> bool:
    """Draw the shared progress bar, compact one-line warning, and cancel button."""
    if not is_active():
        return False
    if scope is not None and _state["scope"] != scope:
        return False
    from ..i18n import pgettext_iface as iface_

    done, total, label = snapshot()
    factor = min(1.0, max(0.0, done / total)) if total else 0.0
    col = layout.column(align=True)
    col.progress(
        factor=factor,
        type="BAR",
        text=label or "Preparing scene data...",
    )
    warning = warning_text()
    if warning:
        warn_row = col.row(align=True)
        warn_row.alert = True
        warn_row.label(text=iface_(warning), icon="ERROR", translate=False)
    if is_cancellable():
        row = col.row(align=True)
        cancelling = is_cancel_requested()
        row.enabled = not cancelling
        row.operator(
            "s1_ppf.cancel_active_progress",
            text="正在取消并撤回..." if cancelling else "取消",
            icon="CANCEL",
        )
    return True


class PPF_OT_CancelActiveProgress(bpy.types.Operator):
    bl_idname = "s1_ppf.cancel_active_progress"
    bl_label = "取消当前进度"
    bl_description = "请求取消当前正在执行的计算并安全撤回改动"

    @classmethod
    def poll(cls, context):
        return is_active() and is_cancellable() and not is_cancel_requested()

    def execute(self, context):
        request_cancel()
        from .utils import redraw_all_areas

        redraw_all_areas(context)
        return {"FINISHED"}


def register():
    from .. import i18n as _ppf_i18n

    _ppf_i18n.register_class(PPF_OT_CancelActiveProgress)


def unregister():
    if getattr(PPF_OT_CancelActiveProgress, "is_registered", False):
        try:
            bpy.utils.unregister_class(PPF_OT_CancelActiveProgress)
        except RuntimeError:
            pass
