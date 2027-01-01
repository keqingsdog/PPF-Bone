"""Ownership-isolated Blender app-handler registration for SHOWER1.

Every handler registered through this module gets:
1. A unique ``_s1_`` function ``__name__`` prefix so legacy upstream
   ``ppf_contact_solver`` (which sweeps handlers by bare ``__name__``) can
   never collide with or remove SHOWER1's handlers.
2. Strict ``__module__`` package-root ownership filtering so SHOWER1's
   register/unregister paths never remove handlers belonging to upstream
   ``ppf_contact_solver`` or any third-party add-on.
"""
from __future__ import annotations

_ADDON_ROOT = __package__.rsplit(".", 1)[0]
_PREFIX = "_s1_"


def is_own_handler(handler) -> bool:
    """True iff *handler* belongs to this add-on package (including prior reloads)."""
    mod = getattr(handler, "__module__", "") or ""
    return mod == _ADDON_ROOT or mod.startswith(_ADDON_ROOT + ".")


def tag_handler(fn):
    """Ensure *fn* carries the unique ``_s1_`` prefix on ``__name__``."""
    name = getattr(fn, "__name__", "")
    if name and not name.startswith(_PREFIX):
        try:
            fn.__name__ = _PREFIX + name
        except (AttributeError, TypeError):
            pass
    return fn


def register_handler(handler_list, fn) -> None:
    """Register *fn* idempotently without touching any foreign add-on's handlers."""
    tag_handler(fn)
    target_name = getattr(fn, "__name__", "")
    for existing in list(handler_list):
        if existing is fn:
            return
        if is_own_handler(existing) and getattr(existing, "__name__", "") == target_name:
            try:
                handler_list.remove(existing)
            except ValueError:
                pass
    handler_list.append(fn)


def unregister_handler(handler_list, fn_or_name) -> None:
    """Remove only this add-on's own matching handler(s) from *handler_list*."""
    if isinstance(fn_or_name, str):
        names = {fn_or_name, _PREFIX + fn_or_name} if not fn_or_name.startswith(_PREFIX) else {fn_or_name}
        target_fn = None
    else:
        target_fn = fn_or_name
        raw_name = getattr(fn_or_name, "__name__", "")
        names = {raw_name}
        if raw_name.startswith(_PREFIX):
            names.add(raw_name[len(_PREFIX):])
        elif raw_name:
            names.add(_PREFIX + raw_name)
    for existing in list(handler_list):
        if existing is target_fn:
            try:
                handler_list.remove(existing)
            except ValueError:
                pass
            continue
        if is_own_handler(existing) and getattr(existing, "__name__", "") in names:
            try:
                handler_list.remove(existing)
            except ValueError:
                pass
