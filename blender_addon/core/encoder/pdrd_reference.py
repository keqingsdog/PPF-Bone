"""Resolve and sample authored coordinate frames for PDRD drives."""

import ast
from dataclasses import dataclass, replace
from math import atan2, hypot, isfinite

import bpy

from ..uuid_registry import resolve_assigned

KEY = "pdrd-reference-frames-v1"


@dataclass(frozen=True)
class DriveReference:
    obj: object
    bone: str = ""
    body_uuid: str | None = None
    frozen: bool = False
    scripted_drivers: tuple = ()
    observed_sources: tuple = ()

    @property
    def key(self):
        return f"{len(self.obj.name_full)}:{self.obj.name_full}{self.bone}"

    @property
    def label(self):
        return f"{self.obj.name}/{self.bone}" if self.bone else self.obj.name

    def matrix(self, depsgraph=None):
        obj = self.obj.evaluated_get(depsgraph) if depsgraph is not None else self.obj
        if self.bone:
            return obj.matrix_world @ obj.pose.bones[self.bone].matrix
        return obj.matrix_world

    def sample(self, depsgraph):
        matrix = self.matrix(depsgraph)
        for owner, fcurve in self.scripted_drivers:
            if not fcurve.is_valid or not fcurve.driver.is_valid:
                raise ValueError(
                    f"PDRD drive reference '{self.label}': Blender could not evaluate scripted driver "
                    f"'{owner.name}:{fcurve.data_path}[{fcurve.array_index}]'"
                )
        origin, rotation, scale = matrix.decompose()
        if (not all(isfinite(value) for row in matrix for value in row)
                or min(scale) <= 0.0):
            raise ValueError(f"PDRD drive reference '{self.label}': invalid or reflected transform")
        return origin, rotation


def _memberships(groups, obj):
    uid = obj.get("_solver_uuid")
    if not uid:
        return []
    return [(group, item) for group in groups for item in group.assigned_objects
            if item.uuid == uid and resolve_assigned(item) == obj]


def _constraint_targets(constraints):
    for constraint in constraints:
        if constraint.mute:
            continue
        for prop in constraint.bl_rna.properties:
            if prop.type == "POINTER" and prop.identifier != "rna_type":
                target = getattr(constraint, prop.identifier, None)
                if isinstance(target, bpy.types.Object):
                    yield target, getattr(constraint, "subtarget", "")
        for target in getattr(constraint, "targets", ()):
            if target.target is not None:
                yield target.target, getattr(target, "subtarget", "")


def _named_lookup(node, collection):
    if isinstance(node, ast.Subscript):
        source, key = node.value, node.slice
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
          and node.func.attr == "get" and node.args):
        source, key = node.func.value, node.args[0]
    else:
        return None, None
    if (isinstance(source, ast.Attribute) and source.attr == collection
            and isinstance(key, ast.Constant) and isinstance(key.value, str)):
        return source.value, key.value
    return None, None


def _scripted_targets(expression):
    """Recognize literal Blender object and pose-bone lookups without running Python."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return
    objects = {}
    for node in ast.walk(tree):
        owner, name = _named_lookup(node, "objects")
        if owner is None or ast.unparse(owner) not in {"bpy.data", "bpy.context.scene"}:
            continue
        registry = bpy.data.objects if ast.unparse(owner) == "bpy.data" else bpy.context.scene.objects
        obj = registry.get(name)
        if obj is not None:
            objects[node] = obj
            yield obj, ""
    for node in ast.walk(tree):
        owner, name = _named_lookup(node, "bones")
        if isinstance(owner, ast.Attribute) and owner.attr == "pose" and owner.value in objects:
            yield objects[owner.value], name


def _dependencies(obj, bone, scripted_drivers):
    if obj.parent is not None:
        yield obj.parent, obj.parent_bone if obj.parent_type == "BONE" else ""
    yield from _constraint_targets(obj.constraints)
    if bone:
        pose_bone = obj.pose.bones.get(bone)
        if pose_bone is not None:
            if pose_bone.parent is not None:
                yield obj, pose_bone.parent.name
            yield from _constraint_targets(pose_bone.constraints)
    for datablock in (obj, obj.data):
        animation = getattr(datablock, "animation_data", None)
        if animation is not None:
            for driver in animation.drivers:
                if driver.mute:
                    continue
                if driver.driver.type == "SCRIPTED" and (
                        not driver.driver.is_simple_expression or driver.driver.use_self):
                    scripted_drivers.add((datablock, driver))
                    yield from _scripted_targets(driver.driver.expression)
                for variable in driver.driver.variables:
                    for target in variable.targets:
                        if isinstance(target.id, bpy.types.Object):
                            name = target.bone_target
                            if not name and target.data_path.startswith('pose.bones["'):
                                name = target.data_path.partition('"]')[0][len('pose.bones["'):]
                            yield target.id, name


def _check_authored_dependencies(groups, driven, reference):
    pending = [(reference.obj, reference.bone)]
    visited = set()
    scripted_drivers = set()
    while pending:
        obj, name = pending.pop()
        if (obj, name) in visited:
            continue
        visited.add((obj, name))
        bone = obj.data.bones.get(name) if obj.type == "ARMATURE" and name else None
        if (obj == driven or any(item.included and group.object_type != "STATIC"
                                 for group, item in _memberships(groups, obj))
                or (bone and bone.ppf_bone_physics.enabled
                    and bone.ppf_bone_physics.physical_model in {"RIGID", "SOFT"})):
            raise ValueError(
                f"PDRD drive on '{driven.name}': authored reference '{reference.label}' "
                f"depends on simulated '{obj.name}{'/' + name if name else ''}'"
            )
        pending.extend(_dependencies(obj, name, scripted_drivers))
    return tuple(scripted_drivers), tuple({obj for obj, _ in visited})


def resolve_reference(groups, assigned, driven, *, required=False):
    obj = assigned.pdrd_motion_reference
    bone_name = assigned.pdrd_motion_reference_bone
    if obj is None:
        if required:
            raise ValueError(f"PDRD drive on '{driven.name}': select a reference object")
        return None
    if obj == driven:
        raise ValueError(f"PDRD drive on '{driven.name}': a body cannot reference itself")
    if driven.users_scene and not any(scene.objects.get(obj.name) == obj for scene in driven.users_scene):
        raise ValueError(f"PDRD drive on '{driven.name}': reference '{obj.name}' must be in the scene")
    membership = _memberships(groups, obj)
    if len(membership) > 1:
        raise ValueError(f"PDRD drive on '{driven.name}': ambiguous reference '{obj.name}' group")
    if membership:
        group, member = membership[0]
        if not member.included:
            raise ValueError(f"PDRD drive on '{driven.name}': reference '{obj.name}' is excluded")
        if group.object_type == "PDRD":
            return DriveReference(obj, body_uuid=member.uuid)
        if group.object_type != "STATIC":
            return DriveReference(obj, frozen=True)
    if obj.type == "ARMATURE" and bone_name:
        bone = obj.data.bones.get(bone_name)
        if bone is None:
            raise ValueError(f"PDRD drive on '{driven.name}': reference bone '{bone_name}' is missing")
        settings = bone.ppf_bone_physics
        if settings.enabled and settings.physical_model in {"RIGID", "SOFT"}:
            from ...models.bone_bindings import validate_proxy_owner
            validate_proxy_owner(obj, bone)
            expected = "PDRD" if settings.physical_model == "RIGID" else "SOLID"
            members = _memberships(groups, settings.proxy) if settings.proxy is not None else []
            if not settings.body_uuid or not any(group.object_type == expected and item.included
                                                 for group, item in members):
                raise ValueError(f"PDRD drive on '{driven.name}': reference bone '{bone_name}' needs an included physical proxy")
            return DriveReference(obj, bone_name, body_uuid=settings.body_uuid)
    reference = DriveReference(obj, bone_name if obj.type == "ARMATURE" else "")
    drivers, sources = _check_authored_dependencies(groups, driven, reference)
    return replace(reference, scripted_drivers=drivers, observed_sources=sources)


class ReferencePlan:
    """The rigid-channel sampler owns timeline evaluations for these sources."""

    def __init__(self):
        self.references = {}
        self.frozen = {}
        self.initial_only = {}
        self.output = {}

    def add(self, reference):
        table = self.frozen if reference.frozen else self.references
        table.setdefault(reference.key, reference)
        self.output.setdefault(reference.key, {"samples": []})

    def sample(self, depsgraph, initial):
        if initial:
            for reference in self.initial_only.values():
                reference.sample(depsgraph)
            for key, reference in self.frozen.items():
                self._append(key, 0, *reference.sample(depsgraph))
        return {key: reference.sample(depsgraph) for key, reference in self.references.items()}

    def _append(self, key, offset, origin, rotation):
        self.output[key]["samples"].append(dict(
            frame_offset=offset, origin_world_xyz=list(origin), rotation_world_wxyz=list(rotation),
        ))

    def append(self, offset, values):
        for key, (origin, rotation) in values.items():
            self._append(key, offset, origin, rotation)

    def linear_error(self, first, last, actual, ratio, location_tolerance):
        for key, (origin, rotation) in actual.items():
            p0, q0 = first[key]
            p1, q1 = last[key]
            position_error = (p0.lerp(p1, ratio) - origin).length
            relative = q0.slerp(q1, ratio).rotation_difference(rotation)
            angle_error = 2 * atan2(hypot(relative.x, relative.y, relative.z), abs(relative.w))
            if position_error > location_tolerance or angle_error > 1e-4:
                return self.references[key]
        return None


def has_reference_inputs(groups):
    return any(
        item.included and item.pdrd_motion_reference is not None
        and (item.pdrd_motion_mode in {"SPRING", "KEYFRAMED"}
             or (item.pdrd_motion_mode == "FORCE" and item.pdrd_force_basis == "REFERENCE"))
        for group in groups if group.object_type == "PDRD"
        for item in group.assigned_objects
    )
