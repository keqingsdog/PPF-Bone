"""One-redraw UUID index using the registry's established ownership policy.

The index lives only during the current UI draw, and is discarded immediately.
No Blender object wrapper survives a redraw, frame, scene switch or Undo.
"""
import bpy
from ...core import uuid_registry as registry


def object_resolver():
    by_uid = {}
    for obj in bpy.data.objects:
        uid = registry._safe_obj_uuid(obj)
        if uid:
            by_uid.setdefault(uid, []).append(obj)

    def resolve(uid):
        if not uid:
            raise ValueError("get_object_by_uuid called with empty/None UUID")
        owners = by_uid.get(uid)
        if not owners:
            return None
        obj = registry.resolve_uuid_owner(owners, None)
        if obj is None:
            raise registry._unresolved_uuid(uid)
        registry._remember_uuid_owner(uid, obj)
        return obj

    return resolve
