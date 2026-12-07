"""Run in a fresh Blender background scene to exercise rigid animation authoring."""

from math import isclose

import bpy  # pyright: ignore

from ..core.encoder import params, pdrd_animation
from ..core.utils import finish_encode_steps
from ..models.groups import get_addon_data, iterate_active_object_groups
from ..ops.api import solver as solver_api


def run():
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    obj.name = "PPF Animation Test"
    parent = bpy.data.objects.new("PPF Reference", None)
    scene.collection.objects.link(parent)
    parent.location = (3, 10, 7)
    parent.scale = (2, 2, 2)
    obj.parent = parent

    obj.rotation_mode = "YZX"
    obj.location = (1, 4, 9)
    obj.rotation_euler = (0.1, 0.2, 0.3)
    obj.keyframe_insert(data_path="location", index=0, frame=1)
    obj.keyframe_insert(data_path="rotation_euler", index=2, frame=1)
    obj.location.x = 2
    obj.rotation_euler.z = 1.1
    obj.keyframe_insert(data_path="rotation_euler", index=2, frame=2.5)
    obj.rotation_euler.z = 1.3
    obj.keyframe_insert(data_path="location", index=0, frame=4)
    obj.keyframe_insert(data_path="rotation_euler", index=2, frame=4)

    animation = obj.animation_data
    action = animation.action
    slot = getattr(animation, "action_slot", None)

    if slot is not None:
        other = bpy.data.objects.new("PPF Separate Animation Slot", None)
        scene.collection.objects.link(other)
        other_anim = other.animation_data_create()
        other_anim.action = action
        other_anim.action_slot = action.slots.new(id_type="OBJECT", name=other.name)
        other.keyframe_insert(data_path="location", index=1, frame=1)

    handle = solver_api.create_group("PPF Animation Group", "PDRD")
    handle.add(obj.name)
    group = next(group for group in iterate_active_object_groups(scene)
                 if group.name == "PPF Animation Group")
    assigned = group.assigned_objects[0]

    def sample():
        return finish_encode_steps(pdrd_animation.sample_animation_channels_steps(bpy.context, [group], 1, 4))

    scene.frame_set(2, subframe=0.25)
    assert assigned.pdrd_motion_mode == "NORMAL" and sample() == {}
    assigned.pdrd_force_vector = (1, 5, 10)
    assigned.pdrd_motion_mode = "FORCE"
    assert sample() == {}
    assigned.pdrd_motion_mode = "KEYFRAMED"
    track = animation.nla_tracks.new()
    strip = track.strips.new("PPF Animation Clip", 1, action)
    if slot is not None:
        strip.action_slot = slot
    animation.action = None

    record = sample()[assigned.uuid]
    assert tuple(assigned.pdrd_force_vector) == (1, 5, 10)
    assert (scene.frame_current, scene.frame_subframe) == (2, 0.25)
    assert record["translation_mask"] == 1 and record["rotation_mask"] == 4
    assert record["euler_order"] == "YZX"
    assert record["reference_origin"] == [3, 7, -10]
    assert record["samples"][0]["translation"] == [2, 8, 18]
    assert record["samples"][-1]["translation"] == [4, 8, 18]
    assert isclose(record["samples"][-1]["rotation"][2], 1.3, abs_tol=1e-6)
    assert record["samples"][-1]["rotation"][:2] == record["samples"][0]["rotation"][:2]
    subframe = next(sample for sample in record["samples"] if sample["frame_offset"] == 1.5)
    assert isclose(subframe["rotation"][2], 1.1, abs_tol=1e-6)
    state = get_addon_data(scene).state
    state.use_scene_frame_start = True
    state.frame_count = 10
    state.world_scaling = 0.25
    uploaded = params._build_param_dict(bpy.context)
    assert uploaded[pdrd_animation.WORLD_SCALING_KEY] == 0.25
    encoded = uploaded[pdrd_animation.CHANNELS_KEY][assigned.uuid]
    assert encoded["translation_mask"] == 1 and encoded["rotation_mask"] == 4
    assert encoded["samples"][-1]["frame_offset"] == 9
    assert encoded["samples"][-1]["translation"] == [4, 8, 18]

    progress = pdrd_animation.sample_animation_channels_steps(bpy.context, [group], 1, 4)
    next(progress)
    progress.close()
    assert (scene.frame_current, scene.frame_subframe) == (2, 0.25)

    track.mute = True
    assert sample() == {}
    track.mute = False
    strip.use_animated_influence = True
    strip.influence = 0.0
    assert sample() == {}
    strip.influence = 1.0
    strip.keyframe_insert(data_path="influence", frame=3)
    weight = next(curve for curve in strip.fcurves if curve.data_path == "influence")
    weight.keyframe_points[0].interpolation = "CONSTANT"
    try:
        sample()
    except ValueError as exc:
        assert "discontinuous NLA influence" in str(exc)
    else:
        raise AssertionError("A stepped NLA influence was silently ramped")
    strip.use_animated_influence = False

    keys = record["samples"]
    assert len(keys) > 5  # Authored Bezier curvature needs extra intervals.
    for index in range(1, 120):
        offset = index / 40
        right_index = next(i for i, key in enumerate(keys) if key["frame_offset"] >= offset)
        left, right = keys[right_index - 1], keys[right_index]
        ratio = (offset - left["frame_offset"]) / (right["frame_offset"] - left["frame_offset"])
        expected = left["translation"][0] + ratio * (right["translation"][0] - left["translation"][0])
        whole = int(offset + 1)
        scene.frame_set(whole, subframe=offset + 1 - whole)
        actual = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).location.x * 2
        assert abs(actual - expected) < 1.2e-4, (offset, actual, expected)

    # A constant curve with a changed endpoint is a discontinuity. Do not send
    # a linear ramp that moves before the authored jump.
    location_curve = next(curve for curve in pdrd_animation._action_curves(action, slot)
                          if curve.data_path == "location")
    location_curve.keyframe_points[0].interpolation = "CONSTANT"
    scene.frame_set(2, subframe=0.25)
    try:
        sample()
    except ValueError as exc:
        assert "discontinuous CONSTANT key" in str(exc)
        assert (scene.frame_current, scene.frame_subframe) == (2, 0.25)
    else:
        raise AssertionError("A discontinuous transform was silently ramped")
    location_curve.keyframe_points[0].interpolation = "BEZIER"

    modifier = location_curve.modifiers.new("NOISE")
    try:
        sample()
    except ValueError as exc:
        assert "F-curve modifiers are unsupported" in str(exc)
    else:
        raise AssertionError("A curve modifier can alias the adaptive probes")
    modifier.mute = True
    assert sample()
    location_curve.modifiers.remove(modifier)
    strip.use_animated_time = True
    try:
        sample()
    except ValueError as exc:
        assert "animated NLA strip time is unsupported" in str(exc)
    else:
        raise AssertionError("Arbitrarily retimed animation was silently approximated")
    strip.use_animated_time = False

    parent.keyframe_insert(data_path="location", index=2, frame=1)
    try:
        sample()
    except ValueError as exc:
        assert "static Object parent" in str(exc)
    else:
        raise AssertionError("Animated parent accepted by static chart")

    print("PDRD_ANIMATION_AUTHORING_PASS", flush=True)
