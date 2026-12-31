# Fork modification: changed from the upstream baseline.
# File: cache_ownership_index.py
# License: Apache v2.0

"""Per-Pass ownership index for MESH_CACHE output paths.

A Clear Local Animation pass calls ``preflight_cache_cleanup`` on every
owned object and then ``cleanup_mesh_cache`` on the same objects again.
The legacy shared-reference check scanned every Object and every modifier
for each call, resolving each MESH_CACHE filepath with ``realpath`` every
time: over ~2000 objects / ~571 proxies that is a million-level repeated
traversal and the operation appeared to hang.

This module builds one ``normalized_path -> [(obj_pointer, mod_pointer)]``
index for a pass and answers the shared-reference check in O(k) against
the entries that actually resolve to that path. Semantics are kept
identical to the legacy scan:

* Every Object in ``bpy.data.objects`` is scanned, across all Scenes.
* Only MESH_CACHE modifiers with a non-empty ``filepath`` count.
* The exact ``(owner, owned_modifier)`` pair is exempted; when
  ``owned_modifier is None`` nothing is exempted, so the owner's other
  MESH_CACHE modifiers still keep the file.
* Paths are resolved the same way the legacy scan did:
  ``bpy.path.abspath(mod.filepath, library=...)`` followed by
  ``os.path.normcase(os.path.realpath(...))``.
"""

import os

try:
    import bpy  # pyright: ignore
except ImportError:
    bpy = None


def _normalize_reference(mod, obj):
    """Resolve a MESH_CACHE modifier filepath to its normalized real path."""
    reference = bpy.path.abspath(mod.filepath, library=getattr(obj, "library", None))
    return os.path.normcase(os.path.realpath(reference))


def build_cache_ownership_index():
    """Scan every Object / MESH_CACHE modifier once.

    Returns ``{normalized_path: [(obj_pointer, mod_pointer), ...]}``.
    The returned mapping is a plain dict owned by the caller; the pointers
    remain valid for the duration of the pass (no modifier is removed
    before this index is built).
    """
    index = {}
    if bpy is None:
        return index
    for other in bpy.data.objects:
        for mod in other.modifiers:
            if mod.type != "MESH_CACHE" or not mod.filepath:
                continue
            path = _normalize_reference(mod, other)
            index.setdefault(path, []).append((other.as_pointer(), mod.as_pointer()))
    return index


def is_shared(index, path, owner, owned_modifier):
    """True when any other MESH_CACHE modifier references *path*.

    ``index`` is the mapping returned by :func:`build_cache_ownership_index`.
    Only the exact ``(owner, owned_modifier)`` pair is exempted; when
    ``owned_modifier is None`` nothing is exempted, matching the legacy
    ``_mesh_output_path_shared`` behaviour.
    """
    entries = index.get(path)
    if not entries:
        return False
    owner_pointer = owner.as_pointer() if owner is not None else None
    owned_pointer = owned_modifier.as_pointer() if owned_modifier is not None else None
    for obj_pointer, mod_pointer in entries:
        if obj_pointer == owner_pointer and mod_pointer == owned_pointer:
            continue
        return True
    return False
