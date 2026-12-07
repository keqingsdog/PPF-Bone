"""Exercise referenced PDRD drives in a fresh Blender background scene."""

from contextlib import nullcontext
from math import pi
from types import SimpleNamespace

import bpy
from mathutils import Vector

from ..core.compat import set_pose_bone_selected
from ..core.effect_runner import EffectRunner
from ..core.encoder import captured_pdrd_motion, params, pdrd_animation, pdrd_force, prepare_upload
from ..core.encoder import pdrd_reference
from ..core.encoder.pdrd_reference import DriveReference
from ..core.encoder.cbor_encode import dumps_envelope
from ..core.module import get_cbor2
from ..models.groups import get_addon_data, iterate_active_object_groups
from ..ops.api import solver
from ..ui.dynamics import pdrd_force as controls
from ..ui.solver import SOLVER_OT_Transfer
from ..ui.dynamics.capture_joint_schedule import JointCapture


def _cube(name, x):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, 0, 0))
    obj = bpy.context.object
    obj.name = name
    return obj


def _near(got, expected):
    assert max(abs(a - b) for a, b in zip(got, expected)) < 1e-5, (got, expected)


class _Layout:
    def __init__(self):
        self.fields = []

    def prop(self, data, name, **options):
        getattr(data, name)
        self.fields.append((name, options.get("text")))

    def prop_search(self, data, name, source, collection):
        getattr(source, collection)
        self.prop(data, name)

    def row(self, **options):
        return self

    def label(self, **options):
        pass


def _check_update(document):
    payload = dumps_envelope("Param", document)
    caps = dict(pdrd_object_motion_v1=True, pdrd_object_spring_v1=True,
                pdrd_reference_motion_v1=True)
    requests = []
    backend = SimpleNamespace(query=lambda *_: (caps, True),
                              upload_atomic=lambda *args, **_: requests.append(args))
    ticket = (0, backend, "scene")
    runner = SimpleNamespace(
        _collision_ticket=lambda: ticket, _collision_current=lambda _: True,
        _collision_lock=nullcontext(), _collision_expected=None,
        _body_expected=None, _call_owned=lambda call, *args, **kwargs: call(*args, **kwargs),
        _chunk_size=1024, _owned_callback=lambda cb: cb, _owned_interrupt=lambda cb: cb,
        _engine=SimpleNamespace(dispatch=lambda _: None),
    )
    EffectRunner._do_upload_atomic(runner, "root", b"", payload, "", "")
    assert len(requests) == 1 and requests[0][1] == b"" and requests[0][2] == payload
    for feature in ("pdrd_object_spring_v1", "pdrd_reference_motion_v1"):
        caps[feature] = False
        try:
            EffectRunner._do_upload_atomic(runner, "root", b"", payload, "", "")
        except RuntimeError as exc:
            assert "does not support" in str(exc)
        else:
            raise AssertionError(f"Parameter-only update accepted missing capability {feature}")
        finally:
            caps[feature] = True
    assert len(requests) == 1


def run(*, trusted_scripted_drivers=False):
    context = bpy.context
    scene = context.scene
    state = get_addon_data(scene).state
    scene.frame_start = 1
    state.use_scene_frame_start = True
    state.frame_count = 4
    state.world_scaling = 0.25

    reference, spring, forced, force = (_cube(name, x) for x, name in enumerate(
        ("Reference Body", "Spring Body", "Forced Body", "Force Body"), 1))
    reference.rotation_euler.z = pi / 2
    reference.keyframe_insert(data_path="rotation_euler", index=2, frame=1)
    reference.rotation_euler.z = pi
    reference.keyframe_insert(data_path="rotation_euler", index=2, frame=4)
    spring.parent = reference
    for body in (spring, forced):
        body.location = (2, 1, 3)
        body.keyframe_insert(data_path="location", index=0, frame=1)
        body.rotation_euler.y = 0.1
        body.keyframe_insert(data_path="rotation_euler", index=1, frame=1)
        body.location.x = 3
        body.keyframe_insert(data_path="location", index=0, frame=4)
        body.rotation_euler.y = 0.25
        body.keyframe_insert(data_path="rotation_euler", index=1, frame=4)
    spring.rotation_euler.z = pi / 4

    handle = solver.create_group("PDRD Drive Test", "PDRD")
    for body in (reference, spring, forced, force):
        handle.add(body.name)
    group = next(g for g in iterate_active_object_groups(scene) if g.name == "PDRD Drive Test")
    r, a, b, c = (group.assigned_objects[body.name] for body in (reference, spring, forced, force))
    assert r.pdrd_motion_mode == "NORMAL"
    a.pdrd_motion_mode = "SPRING"
    a.pdrd_spring_axis_space = "WORLD"
    a.pdrd_spring_linear_stiffness = 0
    a.pdrd_spring_angular_damping = 0
    b.pdrd_motion_mode = "KEYFRAMED"
    c.pdrd_motion_mode = "FORCE"
    c.pdrd_force_basis = "REFERENCE"
    c.pdrd_force_vector = (2, 0, 0)
    for assigned in (a, b, c):
        assigned.pdrd_motion_reference = reference

    scene.frame_set(2, subframe=0.25)
    document = params._build_param_dict(context)
    assert (scene.frame_current, scene.frame_subframe) == (2, 0.25)
    row = document[pdrd_animation.SPRING_KEY][a.uuid]
    assert document[pdrd_animation.WORLD_SCALING_KEY] == 0.25
    assert row["translation_mask"] == 1 and row["rotation_mask"] == 2
    assert row["axis_space"] == "WORLD" and row["reference_body_uuid"] == r.uuid
    assert row["linear_stiffness_n_m"] == row["angular_damping_nms_rad"] == 0
    assert row["linear_damping_ns_m"] == 10 and row["angular_stiffness_nm_rad"] == 10
    assert row["samples"][0]["translation"] == [2, 1, 3]
    assert row["samples"][-1]["translation"] == [3, 1, 3]
    _near(row["reference_origin"], (1, 0, 0))
    _near(row["reference_body_rotation_world_wxyz"], (2**-0.5, 0, 0, 2**-0.5))
    _near(document[pdrd_force.KEY][c.uuid]["reference_rotation_world_wxyz"],
          (2**-0.5, 0, 0, 2**-0.5))
    assert document[pdrd_animation.CHANNELS_KEY][b.uuid]["reference_body_uuid"] == r.uuid

    layout = _Layout()
    controls.draw_motion_mode(layout, a)
    names = [name for name, _ in layout.fields]
    assert names == ["pdrd_motion_mode", "pdrd_motion_reference", "pdrd_spring_axis_space",
                     "pdrd_spring_linear_stiffness", "pdrd_spring_linear_damping",
                     "pdrd_spring_angular_stiffness", "pdrd_spring_angular_damping"]
    for assigned in (b, c):
        layout = _Layout()
        controls.draw_motion_mode(layout, assigned)
        assert "pdrd_motion_reference" in dict(layout.fields)

    seen = []
    plan = pdrd_animation.CapturePlan(context, [group], 1, 4, 0.25)
    job = JointCapture(context, [], [], rigid_plan=plan, frame_reader=lambda _, __, at: seen.append(at))
    try:
        while job.tick():
            pass
        assert all(seen.count(frame) == 1 for frame in (1, 2, 3, 4))
        assert len(seen) == len(set(seen))
        assert plan.output[a.uuid]["samples"][-1]["translation"] == [3, 1, 3]
        assert plan.output[b.uuid]["samples"][-1]["translation"] == [3, 1, 3]
    finally:
        job.close()
    assert (scene.frame_current, scene.frame_subframe) == (2, 0.25)

    scene.frame_set(1)
    x = Vector((1, 0, 0))
    _near(controls._basis_rotation(spring, "WORLD") @ x, (1, 0, 0))
    _near(controls._basis_rotation(spring, "WORLD", DriveReference(reference)) @ x, (0, 1, 0))
    _near(controls._basis_rotation(spring, "LOCAL", DriveReference(reference)) @ x,
          spring.matrix_world.to_quaternion() @ x)

    _check_update(document)
    c.pdrd_motion_reference = force
    try:
        params._build_param_dict(context)
    except ValueError as exc:
        assert "cannot reference itself" in str(exc)
    else:
        raise AssertionError("Self reference was accepted")
    c.pdrd_motion_reference = reference
    r.included = False
    try:
        params._build_param_dict(context)
    except ValueError as exc:
        assert "is excluded" in str(exc)
    else:
        raise AssertionError("Excluded reference was accepted")
    r.included = True

    driver_target = bpy.data.objects.new("Kinematic Controller", None)
    scene.collection.objects.link(driver_target)
    driver_target.location.y = 2
    driver_target.keyframe_insert(data_path="location", index=1, frame=1)
    driver_target.location.y = 5
    driver_target.keyframe_insert(data_path="location", index=1, frame=4)
    reference_frame = bpy.data.objects.new("Constraint Reference", None)
    scene.collection.objects.link(reference_frame)
    follow = reference_frame.constraints.new("COPY_LOCATION")
    follow.target = driver_target
    rotation = reference_frame.driver_add("rotation_euler", 2)
    rotation.driver.expression = "frame / 10"

    deformable = _cube("Frozen Deformable Reference", 20)
    solver.create_group("Frozen Soft Test", "SOLID").add(deformable.name)
    deformable.keyframe_insert(data_path="location", index=0, frame=1)
    deformable.location.x = 30
    deformable.keyframe_insert(data_path="location", index=0, frame=4)
    c.pdrd_motion_reference = deformable
    b.pdrd_motion_reference = reference_frame
    spring.parent = None
    a.pdrd_motion_reference = reference_frame
    scene.frame_set(2, subframe=0.4)
    document = params._build_param_dict(context)
    frames = document[pdrd_reference.KEY]
    moving_id = document[pdrd_animation.SPRING_KEY][a.uuid]["reference_frame_id"]
    assert document[pdrd_animation.CHANNELS_KEY][b.uuid]["reference_frame_id"] == moving_id
    frozen_id = document[pdrd_force.KEY][c.uuid]["reference_frame_id"]
    assert len(frames[frozen_id]["samples"]) == 1
    _near(frames[frozen_id]["samples"][0]["origin_world_xyz"], (20, 0, 0))
    assert len(frames[moving_id]["samples"]) > 4
    _near(frames[moving_id]["samples"][0]["origin_world_xyz"], (0, 2, 0))
    _near(frames[moving_id]["samples"][-1]["origin_world_xyz"], (0, 5, 0))

    bpy.ops.object.armature_add(location=(9, 10, 11))
    arm = context.object
    bone = arm.pose.bones[0]
    bone.location.x = 3
    bone.keyframe_insert(data_path="location", index=0, frame=1)
    bone.location.x = 7
    bone.keyframe_insert(data_path="location", index=0, frame=4)
    c.pdrd_motion_reference = arm
    c.pdrd_motion_reference_bone = bone.name
    document = params._build_param_dict(context)
    bone_id = document[pdrd_force.KEY][c.uuid]["reference_frame_id"]
    bone_samples = document[pdrd_reference.KEY][bone_id]["samples"]
    _near(bone_samples[0]["origin_world_xyz"], (12, 10, 11))
    _near(bone_samples[-1]["origin_world_xyz"], (16, 10, 11))
    layout = _Layout()
    controls.draw_motion_mode(layout, c)
    assert "pdrd_motion_reference_bone" in dict(layout.fields)

    # The same coordinate sources are included by the shared Capture Button plan.
    groups = list(iterate_active_object_groups(scene))
    plan = pdrd_animation.CapturePlan(context, groups, 1, 4, 0.25)
    seen.clear()
    job = JointCapture(context, [], [], rigid_plan=plan, frame_reader=lambda _, __, at: seen.append(at))
    try:
        while job.tick():
            pass
        assert len(seen) == len(set(seen))
        _near(plan.references.output[bone_id]["samples"][-1]["origin_world_xyz"], (16, 10, 11))
        _near(plan.references.output[moving_id]["samples"][-1]["origin_world_xyz"], (0, 5, 0))
    finally:
        job.close()

    context.view_layer.update()
    assert captured_pdrd_motion.publish(context, plan)
    assert captured_pdrd_motion.for_encode(context) is not None
    original_sample = pdrd_animation.CapturePlan.sample_current
    sampled = []

    def count_sample(self, context, depsgraph, at):
        sampled.append(at)
        return original_sample(self, context, depsgraph, at)

    pdrd_animation.CapturePlan.sample_current = count_sample
    try:
        transfer = SimpleNamespace(
            _upload_steps=None, _transfer_frame=(scene.frame_current, scene.frame_subframe),
            _upload_stamp=None, _upload_mode=context.mode, _upload_layer=context.view_layer.as_pointer(),
        )
        prepared = None
        while prepared is None:
            prepared = SOLVER_OT_Transfer._advance_upload_steps(transfer, context)
        data, encoded, _, _ = prepared
        assert data and encoded and not sampled
        assert captured_pdrd_motion.for_encode(context) is not None
        a.pdrd_spring_linear_stiffness = 12
        _, updated, _, _ = prepare_upload(context, want_data=False)
        assert not sampled
        updated_doc = get_cbor2().loads(updated)["payload"]
        assert updated_doc[pdrd_animation.SPRING_KEY][a.uuid]["linear_stiffness_n_m"] == 12
        curve = next(pdrd_animation._action_curves(driver_target.animation_data.action,
                                                  getattr(driver_target.animation_data, "action_slot", None)))
        curve.keyframe_points[-1].co.y = 6
        curve.update()
        driver_target.animation_data.action.update_tag()
        context.view_layer.update()
        _, updated, _, _ = prepare_upload(context, want_data=False)
        assert sampled
        updated_doc = get_cbor2().loads(updated)["payload"]
        _near(updated_doc[pdrd_reference.KEY][moving_id]["samples"][-1]["origin_world_xyz"], (0, 6, 0))
        assert captured_pdrd_motion.for_encode(context) is not None
        sampled.clear()
        a.pdrd_spring_linear_stiffness = 24
        _, updated, _, _ = prepare_upload(context, want_data=False)
        assert not sampled
        updated_doc = get_cbor2().loads(updated)["payload"]
        assert updated_doc[pdrd_animation.SPRING_KEY][a.uuid]["linear_stiffness_n_m"] == 24
    finally:
        pdrd_animation.CapturePlan.sample_current = original_sample

    follow.target = spring
    try:
        params._build_param_dict(context)
    except ValueError as exc:
        assert "depends on simulated" in str(exc)
    else:
        raise AssertionError("Reference depending on its driven body was accepted")
    follow.target = driver_target
    if trusted_scripted_drivers:
        python_reference = bpy.data.objects.new("Python Reference", None)
        scene.collection.objects.link(python_reference)
        a.pdrd_motion_reference = python_reference
        scripted = python_reference.driver_add("location", 2)
        scripted.driver.expression = "(lambda value: value / 10)(frame)"
        scene.frame_set(2, subframe=0.4)
        assert not scripted.driver.is_simple_expression
        assert scripted.driver.is_valid and scripted.is_valid
        python_id = DriveReference(python_reference).key
        plan = pdrd_animation.CapturePlan(context, groups, 1, state.frame_count, 0.25)
        seen.clear()
        job = JointCapture(context, [], [], rigid_plan=plan, frame_reader=lambda _, __, at: seen.append(at))
        try:
            while job.tick():
                pass
            assert len(seen) == len(set(seen))
            samples = plan.references.output[python_id]["samples"]
            _near(samples[0]["origin_world_xyz"], (0, 0, 0.1))
            _near(samples[-1]["origin_world_xyz"], (0, 0, state.frame_count / 10))
        finally:
            job.close()
        assert captured_pdrd_motion.publish(context, plan)
        original_sample = pdrd_animation.CapturePlan.sample_current
        sampled.clear()
        pdrd_animation.CapturePlan.sample_current = count_sample
        try:
            a.pdrd_spring_linear_stiffness += 1
            _, encoded, _, _ = prepare_upload(context, want_data=False)
            assert not sampled
            scripted.driver.expression = "(lambda value: value / 5)(frame)"
            _, encoded, _, _ = prepare_upload(context, want_data=False)
            assert sampled
            doc = get_cbor2().loads(encoded)["payload"]
            samples = doc[pdrd_reference.KEY][python_id]["samples"]
            _near(samples[-1]["origin_world_xyz"], (0, 0, state.frame_count / 5))
            assert captured_pdrd_motion.for_encode(context) is None
        finally:
            pdrd_animation.CapturePlan.sample_current = original_sample

        scripted.driver.expression = f"bpy.data.objects[{spring.name!r}].location.z"
        try:
            params._build_param_dict(context)
        except ValueError as exc:
            assert "depends on simulated" in str(exc)
        else:
            raise AssertionError("Literal scripted feedback to the driven object was accepted")
        scripted.driver.expression = "ppf_test_missing_python_callable(frame)"
        scene.frame_set(2, subframe=0.4)
        try:
            params._build_param_dict(context)
        except ValueError as exc:
            assert "could not evaluate scripted driver" in str(exc)
        else:
            raise AssertionError("Invalid scripted driver was silently sampled")
        a.pdrd_motion_reference = reference_frame

    state.world_scaling = 1.0
    bone_data = arm.data.bones[bone.name]
    bone_data.ppf_bone_physics.enabled = True
    arm.data.bones.active = bone_data
    set_pose_bone_selected(bone, True)
    bpy.ops.object.mode_set(mode="POSE")
    assert bpy.ops.ppf.bone_proxy_update() == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    document = params._build_param_dict(context)
    dynamic_bone = document[pdrd_force.KEY][c.uuid]
    assert dynamic_bone["reference_body_uuid"] == bone_data.ppf_bone_physics.body_uuid
    assert "reference_frame_id" not in dynamic_bone
    assert bone_id not in document[pdrd_reference.KEY]
    start = scene.frame_current, scene.frame_subframe
    scene.frame_set(1)
    matrix = arm.matrix_world @ arm.pose.bones[bone_data.name].matrix
    _near(dynamic_bone["reference_rotation_world_wxyz"], matrix.to_quaternion())
    scene.frame_set(start[0], subframe=start[1])

    soft = bone_data.ppf_bone_physics
    bpy.ops.object.mode_set(mode="POSE")
    assert bpy.ops.ppf.bone_physical_body_change(physical_body="SOFT", scope="SELECTED") == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    document = params._build_param_dict(context)
    assert document[pdrd_force.KEY][c.uuid]["reference_body_uuid"] == soft.body_uuid
    assert "reference_frame_id" not in document[pdrd_force.KEY][c.uuid]
    native_rows = document["blender_bones_v1"]["bindings"]
    soft_row = next(row for row in native_rows if row["body_uuid"] == soft.body_uuid)
    assert soft_row["parent_body_uuid"] is None
    assert any(soft.body_uuid in row[2] and row[0]["model"] in {"arap", "snhk"} for row in document["group"])
    print("PDRD_REFERENCED_DRIVES_PASS", flush=True)
