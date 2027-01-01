"""Session-scoped motion captured explicitly in the Blender authoring scene."""

from contextlib import contextmanager

import bpy
from bpy.app.handlers import persistent

from ...i18n import pgettext_iface as iface_

_captured = None
_evaluating = None
_watch = None


def _motion_dependencies(scene, *, roots=None, shading_sources=None, dependency_ids=None, checkpoint=None):
    """Collect RNA IDs reachable from participating rigs and their controllers."""
    pending = list(roots) if roots is not None else []
    if roots is None:
        for obj in scene.objects:
            if checkpoint is not None:
                checkpoint()
            if obj.type == 'ARMATURE':
                for bone in obj.data.bones:
                    if checkpoint is not None:
                        checkpoint()
                    if bone.s1_bone_physics.enabled:
                        pending.append(obj)
                        break
    seen = set()
    unknown = False
    def references(owner, *, collections=True):
        for prop in owner.bl_rna.properties:
            if checkpoint is not None:
                checkpoint()
            if prop.identifier == 'rna_type':
                continue
            if prop.type == 'POINTER':
                target = getattr(owner, prop.identifier, None)
                if isinstance(target, bpy.types.ID):
                    pending.append(target)
            elif collections and prop.type == 'COLLECTION':
                for entry in getattr(owner, prop.identifier, ()):
                    if checkpoint is not None:
                        checkpoint()
                    for field in entry.bl_rna.properties:
                        if field.type == 'POINTER' and field.identifier != 'rna_type':
                            target = getattr(entry, field.identifier, None)
                            if isinstance(target, bpy.types.ID):
                                pending.append(target)

    def strips(items):
        for strip in items:
            if checkpoint is not None:
                checkpoint()
            pending.append(strip.action)
            strips(strip.strips)

    while pending:
        if checkpoint is not None:
            checkpoint()
        item = pending.pop()
        if item is None:
            continue
        try:
            pointer = item.as_pointer()
            if pointer in seen:
                continue
            seen.add(pointer)
            if dependency_ids is not None:
                dependency_ids.append(item)
            if isinstance(item, bpy.types.Collection):
                pending.extend(item.objects)
                pending.extend(item.children)
            if isinstance(item, bpy.types.Object):
                pending.extend((item.data, item.parent))
                constraints = list(item.constraints)
                if item.type == 'ARMATURE':
                    for bone in item.pose.bones:
                        if checkpoint is not None:
                            checkpoint()
                        constraints.extend(bone.constraints)
                    for bone in item.data.bones:
                        if checkpoint is not None:
                            checkpoint()
                        if bone.s1_bone_physics.enabled:
                            pending.append(bone.s1_bone_physics.proxy)
                for constraint in constraints:
                    references(constraint)
                for modifier in item.modifiers:
                    references(modifier)
                    if modifier.type == 'NODES':
                        unknown = True
            if isinstance(item, (bpy.types.Mesh, bpy.types.Curve, bpy.types.Texture)):
                # Direct IDs include a Curve's taper/bevel objects and a
                # displacement Texture's Image. Do not enumerate vertices,
                # spline points or other large geometry collections.
                references(item, collections=False)
                if isinstance(item, bpy.types.Texture) and item.use_nodes:
                    unknown = True
            shape_keys = getattr(item, 'shape_keys', None)
            if shape_keys is not None:
                pending.append(shape_keys)
            animation = getattr(item, 'animation_data', None)
            if animation is not None:
                pending.append(animation.action)
                for track in animation.nla_tracks:
                    strips(track.strips)
                for curve in animation.drivers:
                    driver = curve.driver
                    if driver.type == 'SCRIPTED' and (
                            not getattr(driver, 'is_simple_expression', False)
                            or getattr(driver, 'use_self', False)):
                        unknown = True
                    for variable in curve.driver.variables:
                        if variable.type == 'CONTEXT_PROP':
                            unknown = True
                        for target in variable.targets:
                            target_id = target.id
                            pending.append(target_id)
                            if (shading_sources is not None and isinstance(target_id, bpy.types.Object)
                                    and variable.type == "SINGLE_PROP"):
                                shading_sources.add(target_id.as_pointer())
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            unknown = True
    return seen, unknown


def _modifier_stamp(modifier):
    values = []
    for prop in modifier.bl_rna.properties:
        if prop.is_readonly or prop.type not in {'BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM'}:
            continue
        value = getattr(modifier, prop.identifier)
        if getattr(prop, 'is_array', False):
            value = tuple(value)
        elif isinstance(value, set):
            value = tuple(sorted(value))
        values.append((prop.identifier, value))
    points = tuple((point.frame, point.min, point.max)
                   for point in getattr(modifier, 'control_points', ()))
    return modifier.type, tuple(values), points


def _driver_stamp(items):
    """Catch driver edits that Blender does not always report as graph updates."""
    rows = []
    for item in items:
        animation = getattr(item, 'animation_data', None)
        if animation is None:
            continue
        for curve in animation.drivers:
            driver = curve.driver
            variables = []
            for variable in driver.variables:
                targets = []
                for target in variable.targets:
                    target_id = target.id
                    targets.append((target_id.as_pointer() if target_id else 0,
                                    target.data_path, target.bone_target,
                                    target.transform_type, target.transform_space))
                variables.append((variable.name, variable.type, tuple(targets)))
            rows.append((item.as_pointer(), curve.data_path, curve.array_index,
                         driver.type, driver.expression, driver.use_self, tuple(variables),
                         tuple(_modifier_stamp(mod) for mod in curve.modifiers)))
    return tuple(rows)


def _has_driver_modifiers(items):
    return any(curve.modifiers for item in items
               for animation in (getattr(item, 'animation_data', None),) if animation
               for curve in animation.drivers)


def _drivers_current(owner):
    try:
        return _driver_stamp(owner.dependency_ids) == owner.driver_stamp
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return False


def irrelevant_object_shading(update, obj, shading_sources):
    """The Goo renderer can queue shading-only Object updates after each redraw."""
    return (isinstance(obj, bpy.types.Object)
            and obj.as_pointer() not in shading_sources
            and update.is_updated_shading
            and not update.is_updated_transform and not update.is_updated_geometry)


def goo_render_notification_only(graph, shading_sources):
    """Recognize Goo's viewport shading refresh and its companion ID tags."""
    import sys
    if "goo_engine_light_groups" not in sys.modules:
        return False

    saw_shading = False
    for update in graph.updates:
        obj = getattr(update.id, "original", update.id)
        if irrelevant_object_shading(update, obj, shading_sources):
            saw_shading = True
        elif (isinstance(obj, bpy.types.Scene)
              and not (update.is_updated_transform or update.is_updated_geometry or update.is_updated_shading)):
            continue
        elif (isinstance(obj, bpy.types.Collection) and update.is_updated_geometry
              and not (update.is_updated_transform or update.is_updated_shading)):
            continue
        else:
            return False
    return saw_shading


def _timing(scene):
    from ...models.groups import get_addon_data
    from . import resolve_start_frame, resolve_solver_fps
    state = get_addon_data(scene).state
    return resolve_start_frame(state), int(state.frame_count), resolve_solver_fps(state)


class CaptureWatch:
    def __init__(self):
        global _watch
        clear()
        self.valid = True
        self.scene = bpy.context.scene
        self.playhead = self.scene.frame_current, self.scene.frame_subframe
        self.shading_sources = set()
        self.dependency_ids = []
        self.dependencies, self.unknown = _motion_dependencies(
            self.scene, shading_sources=self.shading_sources, dependency_ids=self.dependency_ids)
        self.driver_stamp = _driver_stamp(self.dependency_ids)
        self.timing = _timing(self.scene)
        _watch = self

    def require_current(self):
        if not self.valid or not _drivers_current(self):
            raise ValueError(iface_("Bone motion source changed during capture; start capture again"))

    def close(self):
        global _watch
        if _watch is self:
            _watch = None


class TransferCaptureWatch(CaptureWatch):
    """Stage a normal Transfer's first automatic bone sample for reuse."""
    def __init__(self):
        super().__init__()
        self.proof = None
        self.document = None

    def consume(self, context, state, plan):
        self.require_current()
        if plan is not None:
            from .transfer_bone_stage import _signature
            self.proof = _signature(plan, state, include_scale_sources=False)
        return None

    def record(self, document):
        self.require_current()
        self.document = document

    def publish_if_complete(self, context):
        self.require_current()
        if self.proof is None or self.document is None:
            self.close()
            return None
        proof, document = self.proof, self.document
        self.close()
        publish(context, proof, document)
        _captured.used = True
        return _captured


class CapturedBoneMotion:
    def __init__(self, context, proof, document, *, start_proxy_frames=None, start_bone_frames=None):
        from .transfer_bone_stage import _callback_token

        self.scene = context.scene
        self.layer = context.view_layer.as_pointer()
        self.filepath = bpy.data.filepath
        self.mode = context.mode
        self.playhead = (self.scene.frame_current, self.scene.frame_subframe)
        self.callbacks = _callback_token()
        self.proof = proof
        self.document = document
        self.start_proxy_frames = start_proxy_frames
        self.start_bone_frames = start_bone_frames
        self.valid = True
        self.used = False
        self.pending_proof = None
        self.pending_document = None
        self.shading_sources = set()
        self.dependency_ids = []
        self.dependencies, self.unknown = _motion_dependencies(
            self.scene, shading_sources=self.shading_sources, dependency_ids=self.dependency_ids)
        self.driver_stamp = _driver_stamp(self.dependency_ids)
        self.timing = _timing(self.scene)

    def matches_origin(self, context):
        from .transfer_bone_stage import _callback_token

        return (self.valid and _drivers_current(self)
                and context.scene == self.scene and _timing(self.scene) == self.timing
                and context.view_layer.as_pointer() == self.layer
                and bpy.data.filepath == self.filepath and context.mode == self.mode
                and _callback_token() == self.callbacks)

    def consume(self, context, state, plan):
        from ..bone_author_follow import transfer_author_geometry_changed
        from .transfer_bone_stage import _signature

        if not self.valid:
            raise ValueError(iface_("Bone motion source changed during Transfer; start Transfer again"))

        def author_geometry_changed():
            try:
                return transfer_author_geometry_changed()
            except RuntimeError:
                # Read-only parameter fingerprint outside a transfer transaction:
                # there is no deferred author rebuild to report as changed.
                return False

        if (not self.used and _evaluating is self and plan is not None
                and not author_geometry_changed()
                and _signature(plan, state, include_scale_sources=False) == self.proof):
            self.used = True
            return self.document
        if self.valid and _evaluating is self and plan is not None:
            self.pending_proof = _signature(plan, state, include_scale_sources=False)
        return None

    def record(self, document):
        if not self.valid:
            raise ValueError(iface_("Bone motion source changed during Transfer; start Transfer again"))
        if self.pending_proof is not None:
            self.pending_document = document

    def refresh_start_proxy_frames(self, context):
        """Adopt author-record stamps rewritten by Transfer's own author sync.

        Matrices stay frozen; only the record stamp is refreshed.  Real edits
        still invalidate this capture through author_graph_updated before the
        sync refresh runs, so a stale capture cannot be revived here.
        """
        from types import MappingProxyType

        if not self.start_proxy_frames or context.scene != self.scene:
            return
        proxies = {}
        for obj in self.scene.objects:
            try:
                if obj.get('s1_bone_proxy_owned', False):
                    proxies[obj.as_pointer()] = obj
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                return
        changed = False
        refreshed = {}
        for proxy_ptr, entry in self.start_proxy_frames.items():
            proxy = proxies.get(proxy_ptr)
            if proxy is None:
                return
            try:
                arm_ptr, arm_uuid, bone_name, old_stamp, matrix = entry
                stamp = str(proxy.get('s1_bone_author_follow_v1', '') or '')
                if stamp != old_stamp:
                    refreshed[proxy_ptr] = (arm_ptr, arm_uuid, bone_name, stamp, matrix)
                    changed = True
                else:
                    refreshed[proxy_ptr] = entry
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                return
        if changed:
            self.start_proxy_frames = MappingProxyType(refreshed)

    def _start_proxy_frames_current(self, context):
        """Carry frozen start frames across a pending re-publish only if intact."""
        if not self.start_proxy_frames or context.scene != self.scene:
            return False
        if not _drivers_current(self):
            return False
        arms = {}
        proxies = {}
        for obj in self.scene.objects:
            try:
                if (obj.type == 'ARMATURE' and not obj.library
                        and obj.data is not None and not obj.data.library):
                    arms[obj.as_pointer()] = obj
                if obj.get('s1_bone_proxy_owned', False):
                    proxies[obj.as_pointer()] = obj
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                return False
        for proxy_ptr, entry in self.start_proxy_frames.items():
            proxy = proxies.get(proxy_ptr)
            if proxy is None:
                return False
            try:
                arm_ptr, arm_uuid, bone_name, record_stamp, _matrix = entry
                arm = arms.get(arm_ptr)
                if arm is None or arm.s1_armature_uuid != arm_uuid:
                    return False
                bone = arm.data.bones.get(bone_name)
                if bone is None:
                    return False
                settings = bone.s1_bone_physics
                if not settings.enabled or settings.proxy is not proxy:
                    return False
                stamp = str(proxy.get('s1_bone_author_follow_v1', '') or '')
                if stamp != record_stamp:
                    return False
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                return False
        return True

    def _start_bone_frames_current(self, context):
        """Carry frozen start-frame bone frames only while armatures stay intact."""
        if not self.start_bone_frames or context.scene != self.scene:
            return False
        if not _drivers_current(self):
            return False
        arms = {}
        for obj in self.scene.objects:
            try:
                if (obj.type == 'ARMATURE' and not obj.library
                        and obj.data is not None and not obj.data.library):
                    arms[obj.as_pointer()] = obj
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                return False
        for (arm_ptr, arm_uuid, bone_name), _entry in self.start_bone_frames.items():
            try:
                arm = arms.get(arm_ptr)
                if arm is None or arm.s1_armature_uuid != arm_uuid:
                    return False
                bone = arm.data.bones.get(bone_name)
                if bone is None:
                    return False
                settings = bone.s1_bone_physics
                if not settings.enabled or settings.proxy is None:
                    return False
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                return False
        return True

    def publish_if_complete(self, context):
        if not self.valid:
            raise ValueError(iface_("Bone motion source changed during Transfer; start Transfer again"))
        if self.pending_document is None:
            return self
        if not self.matches_origin(context):
            raise ValueError(iface_("Bone motion source changed during Transfer; start Transfer again"))
        frames = self.start_proxy_frames if self._start_proxy_frames_current(context) else None
        bone_frames = self.start_bone_frames if self._start_bone_frames_current(context) else None
        publish(context, self.pending_proof, self.pending_document,
                start_proxy_frames=frames, start_bone_frames=bone_frames)
        _captured.used = True
        return _captured

    def require_upload_ready(self, context):
        if self.used and not self.matches_origin(context):
            raise ValueError(iface_("Captured bone motion changed before upload; start Transfer again"))

    def after_display_cleanup(self, context):
        if self.valid and context.scene == self.scene:
            self.playhead = (context.scene.frame_current, context.scene.frame_subframe)
            self.used = False


def publish(context, proof, document, *, start_proxy_frames=None, start_bone_frames=None):
    global _captured
    clear()
    _captured = CapturedBoneMotion(
        context, proof, document, start_proxy_frames=start_proxy_frames,
        start_bone_frames=start_bone_frames)


def refresh_active_start_proxy_frames(context):
    """Let an active explicit capture follow Transfer's internal author sync."""
    owners = []
    if isinstance(_evaluating, CapturedBoneMotion):
        owners.append(_evaluating)
    if _captured is not None and _captured is not _evaluating:
        owners.append(_captured)
    for owner in owners:
        if (owner.valid and owner.scene == context.scene
                and owner.start_proxy_frames):
            try:
                if owner.matches_origin(context):
                    owner.refresh_start_proxy_frames(context)
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                continue


def start_proxy_frames_for(scene, context=None):
    """Return frozen first-frame proxy placement only for a valid live capture."""
    if (isinstance(_evaluating, CapturedBoneMotion) and _evaluating.valid
            and _evaluating.scene == scene and _evaluating.start_proxy_frames):
        return _evaluating.start_proxy_frames
    if (_captured is not None and _captured.valid and _captured.scene == scene
            and _captured.start_proxy_frames
            and (context is None or _captured.matches_origin(context))
            and not _has_driver_modifiers(_captured.dependency_ids)):
        return _captured.start_proxy_frames
    return None


def has_frozen_start_frames(scene):
    """True while a valid capture with frozen start placement is active."""
    if (isinstance(_evaluating, CapturedBoneMotion) and _evaluating.valid
            and _evaluating.scene == scene and _evaluating.start_bone_frames):
        return True
    return bool(_captured is not None and _captured.valid
                and _captured.scene == scene and _captured.start_bone_frames)


def start_bone_frames_for(scene, context=None):
    """Return frozen start-frame bone matrices only for a valid live capture."""
    if (isinstance(_evaluating, CapturedBoneMotion) and _evaluating.valid
            and _evaluating.scene == scene and _evaluating.start_bone_frames):
        return _evaluating.start_bone_frames
    if (_captured is not None and _captured.valid and _captured.scene == scene
            and _captured.start_bone_frames
            and (context is None or _captured.matches_origin(context))
            and not _has_driver_modifiers(_captured.dependency_ids)):
        return _captured.start_bone_frames
    return None


def for_transfer(context):
    if _captured is not None:
        if _captured.matches_origin(context) and not _has_driver_modifiers(_captured.dependency_ids):
            _captured.used = False
            _captured.pending_proof = None
            _captured.pending_document = None
            return _captured
        clear()
    return None


def has_capture(scene):
    return _captured is not None and _captured.valid and _captured.scene == scene


def for_display_cleanup(context):
    if _captured is not None and _captured.matches_origin(context):
        return _captured
    return None


@contextmanager
def preserve_during_output(context):
    """Keep a source snapshot across a synchronous output-only operation."""
    if not has_capture(context.scene):
        yield
        return
    # Flush any author updates queued before this operation takes ownership.
    context.view_layer.update()
    motion = for_display_cleanup(context)
    with evaluating(motion):
        yield
        if motion is not None:
            context.view_layer.update()
    if motion is not None:
        motion.after_display_cleanup(context)


def clear():
    global _captured, _watch
    if _captured is not None:
        _captured.valid = False
        _captured = None
    if _watch is not None:
        _watch.valid = False
        _watch = None


@contextmanager
def evaluating(motion):
    """Ignore evaluations caused by one synchronous Transfer callback."""
    global _evaluating
    previous = _evaluating
    _evaluating = motion
    try:
        yield
    finally:
        if motion is not None and motion is _watch:
            motion.playhead = motion.scene.frame_current, motion.scene.frame_subframe
        _evaluating = previous


@persistent
def author_graph_updated(_scene, graph):
    owner = _watch or _captured
    if owner is None or _evaluating is owner:
        return
    if _timing(owner.scene) != owner.timing:
        clear()
        return
    if owner.unknown and goo_render_notification_only(graph, owner.shading_sources):
        return
    for update in graph.updates:
        original = getattr(update.id, 'original', update.id)
        if not owner.unknown and irrelevant_object_shading(update, original, owner.shading_sources):
            continue
        if owner.unknown or original.as_pointer() in owner.dependencies:
            clear()
            return




def register():
    from . import captured_pdrd_motion
    captured_pdrd_motion.register()
    for handlers, callback in ((bpy.app.handlers.depsgraph_update_post, author_graph_updated),):
        if callback not in handlers:
            handlers.append(callback)


def unregister():
    from . import captured_pdrd_motion
    captured_pdrd_motion.unregister()
    clear()
    for handlers, callback in ((bpy.app.handlers.depsgraph_update_post, author_graph_updated),):
        if callback in handlers:
            handlers.remove(callback)
