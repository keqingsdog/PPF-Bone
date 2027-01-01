"""Reconcile captured derived density with this transfer's PDRD material."""
import math
import numbers
import struct
import uuid


def _positive_f32(value):
    try:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return None
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            return None
        result = struct.unpack('<f', struct.pack('<f', value))[0]
        return result if math.isfinite(result) and result > 0 else None
    except (ValueError, TypeError, OverflowError, struct.error):
        return None


def _uuid(value):
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value and uuid.UUID(value).int != 0
    except (ValueError, AttributeError, TypeError):
        return False


def reconcile_mass_densities(document, groups):
    """Return a shallow copy only when validated MASS rows need reconciliation.

    The group density and frozen density are redundant when an explicit target
    mass owns the final mass. Both must remain positive and agree to the same
    2e-6 relative tolerance used by the material authoring code. Invalid or
    ambiguous requests remain untouched for the native contract to refuse.
    """
    if not isinstance(document, dict):
        return document
    intent = document.get('bone_mass_intent_v1')
    if not isinstance(intent, dict) or set(intent) != {'kind', 'version', 'directives'}:
        return document
    if intent['kind'] != 'ppf.bone_mass_intent' or type(intent['version']) is not int or intent['version'] != 1:
        return document
    directives = intent['directives']
    if not isinstance(directives, list) or not directives:
        return document
    fields = {'armature_uuid', 'bone_uuid', 'body_uuid', 'proxy_object_uuid', 'target_mass_kg', 'physical_model', 'source'}
    ids = ('armature_uuid', 'bone_uuid', 'body_uuid', 'proxy_object_uuid')
    by_body = {}
    for row in directives:
        if (not isinstance(row, dict) or set(row) != fields
                or any(not _uuid(row[k]) for k in ids)
                or row['body_uuid'] in by_body
                or row['proxy_object_uuid'] != row['body_uuid']
                or row['physical_model'] != 'PDRD_UNIFORM_POINTS_V1'
                or row['source'] != 'AUTHOR_TARGET_KG'
                or _positive_f32(row['target_mass_kg']) is None):
            return document
        by_body[row['body_uuid']] = row
    bindings = document.get('bindings')
    if not isinstance(bindings, list):
        return document
    group_by_body = {}
    for group in groups:
        if not isinstance(group, (list, tuple)) or len(group) <= 2 or not isinstance(group[0], dict):
            continue
        for body in group[2]:
            if body in by_body:
                group_by_body.setdefault(body, []).append(group[0])
    result = document
    copied_bindings = None
    seen = set()
    for index, row in enumerate(bindings):
        if not isinstance(row, dict):
            continue
        body = row.get('body_uuid')
        directive = by_body.get(body)
        if directive is None:
            continue
        if body in seen:
            return document
        seen.add(body)
        candidates = group_by_body.get(body, [])
        physics = row.get('physics')
        if (row.get('enabled') is not True or row.get('proxy_object_uuid', body) != body
                or any(row.get(key) != directive[key] for key in ('armature_uuid', 'bone_uuid', 'body_uuid'))
                or len(candidates) != 1 or candidates[0].get('model') != 'pdrd'
                or not isinstance(physics, dict)):
            continue
        group_density = _positive_f32(candidates[0].get('density'))
        authored = _positive_f32(physics.get('density_kg_per_m3'))
        if (group_density is None or authored is None or group_density == authored
                or not math.isclose(group_density, authored, rel_tol=2e-6, abs_tol=0.0)):
            continue
        if copied_bindings is None:
            result = dict(document)
            copied_bindings = list(bindings)
            result['bindings'] = copied_bindings
        replacement = dict(row)
        replacement['physics'] = dict(physics, density_kg_per_m3=group_density)
        copied_bindings[index] = replacement
    return result
