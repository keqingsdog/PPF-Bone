"""Private shared-frame coordinator; samples only, does not publish."""
import time
import numpy as np

from ...core import capture_origin as origin
from ...core.uuid_registry import get_object_by_uuid
from . import capture_frame_batch as frame, pin_capture_ops as pin, static_deform_ops as static


class JointCapture:
    _combined_capture_owner = True
    _capture_cancelled = False

    def __init__(self, context, static_objects, pin_specs, *, frame_reader=None, bone_sampling=None, rigid_plan=None):
        # Optional prototype extension point. The reader owns transaction-local
        # scratch and must not publish or write Blender state. This is not a
        # validity proof or an input-cache contract for a later Transfer.
        self._frame_reader = frame_reader
        self.rigid_plan = rigid_plan
        self.bone_sampling = bone_sampling
        from ...core.rigid_pose import _capture_native_channels
        self.pose_channels = [(arm.name, arm.as_pointer(), arm.data, pb.name, _capture_native_channels(pb))
                              for arm in context.scene.objects if arm.type == 'ARMATURE'
                              for pb in arm.pose.bones] if bone_sampling is not None and context.mode == 'POSE' else []
        self.bone_watch = None
        self._reader_done_frame = None
        self.context = context
        self.scene = context.scene
        self._origin = {"objects": [], "saved_frame": int(self.scene.frame_current)}
        origin.remember_origin(self._origin, self.scene)
        self.saved_frame = int(self.scene.frame_current)
        self.saved_subframe = float(self.scene.frame_subframe)
        self.layer = context.view_layer.as_pointer()
        self.world = frame._world_stamp(self.scene)
        self.callbacks = frame._callback_stamp()
        self._capture_sampling_targets = None
        self.jobs = []
        self.closed = self.restored = self.complete = False
        self.seeded = None
        self.frame_sets = 0
        from .bone_capture import is_active as bone_running
        if origin.active_joint_capture() is not None or bone_running() or static.is_capture_running() or pin.is_pin_capture_running():
            raise RuntimeError("Another deformation capture is in progress")
        errors = []
        static_rows = static._build_entries(self.scene, static_objects, errors)
        pins = [pin._build_entry(self.scene, *spec, errors) for spec in pin_specs]
        if errors or len(static_rows) != len(static_objects) or any(row is None for row in pins):
            raise RuntimeError(errors[0] if errors else "A queued deformation target is no longer valid")
        self._capture_sampling_targets = origin.freeze_sampling_targets(
            self.scene, [get_object_by_uuid(row['obj_uuid']) for row in static_rows + pins])
        if not self._capture_sampling_targets and self.rigid_plan is None:
            raise RuntimeError("No valid capture work to start")
        origin.claim_joint_capture(self)
        try:
            for kind, module, rows in (("STATIC", static, static_rows), ("PIN", pin, pins)):
                if not rows:
                    continue
                old_token = module._capture_job.get('token')
                try:
                    ok, why = module._start_job(context, rows, _joint_owner=self)
                finally:
                    job = module._capture_job
                    if job.get('owner') is self and job.get('token') is not old_token:
                        self.jobs.append((kind, module, job, job['token'], rows))
                if not ok:
                    raise RuntimeError(why)
            self._guard()
            if self.bone_sampling is not None:
                context.view_layer.update()
                from ...core.encoder.captured_bone_motion import CaptureWatch
                self.bone_watch = CaptureWatch()
        except BaseException:
            self.close()
            raise

    def _guard(self):
        if self.closed or self._capture_cancelled:
            raise RuntimeError("Combined deformation capture cancelled")
        if (self.context.scene != self.scene or self.context.view_layer.as_pointer() != self.layer
                or frame._world_stamp(self.scene) != self.world
                or not frame._same_callbacks(self.callbacks)):
            raise RuntimeError("Capture scene or evaluation callbacks changed; capture cancelled")
        for _, _, job, token, rows in self.jobs:
            if job.get('aborted'):
                raise RuntimeError(job.get('error') or "Combined deformation capture cancelled")
            frame._require_supported(self.context, job, token, self.layer, self.world, self.callbacks)
        if self.bone_sampling is not None:
            self.bone_sampling.require_valid(self.context)
        if self.jobs:
            origin.sampling_targets(self.jobs[0][2], ())
        if self.restored:
            if (self.scene.frame_current != self.saved_frame
                    or self.scene.frame_subframe != self.saved_subframe):
                raise RuntimeError("Capture frame changed after restoring author state")
        elif self.seeded is not None and (
                abs(self.scene.frame_current + self.scene.frame_subframe - self.seeded) > 1e-6):
            raise RuntimeError("Capture sampling frame changed; capture cancelled")

    def _ranges(self):
        for kind, mod, _, _, rows in self.jobs:
            if kind == 'STATIC':
                origin.require_capture_ranges(self.scene, rows)
            else:
                mod._require_capture_range_settings(self.scene, rows)

    def _pending(self):
        frames = [f for _, _, _, _, rows in self.jobs
                  if (f := frame._pending_frame(rows)) is not None]
        if self.bone_sampling is not None and self.bone_sampling.pending is not None:
            frames.append(self.bone_sampling.pending)
        if self.rigid_plan is not None and self.rigid_plan.pending_integer is not None:
            frames.append(self.rigid_plan.pending_integer)
        return min(frames, default=None)

    def tick(self, context=None, *, budget_ms=40):
        """Sample union frames; return whether more samples remain."""
        if context is not None:
            self.context = context
        if self.restored:
            raise RuntimeError("Combined capture frame was already restored")
        try:
            from ...core.encoder.sampling_scope import sampling_fast_scope
            with sampling_fast_scope(self.context):
                return self._tick_scoped(budget_ms)
        except BaseException:
            self.close()
            raise

    def _tick_scoped(self, budget_ms):
        try:
            if self.bone_watch is not None:
                self.bone_watch.require_current()
                from ...core.encoder.captured_bone_motion import evaluating
                with evaluating(self.bone_watch):
                    more = self._tick(budget_ms)
                    if more:
                        # Finish graph work queued by this slice while the
                        # capture still owns evaluation of the sampled frame.
                        self.context.view_layer.update()
                        self._guard()
                    return more
            return self._tick(budget_ms)
        except BaseException:
            self.close()
            raise

    def _tick(self, budget_ms):
        if budget_ms <= 0:
            raise ValueError("Capture budget must be positive")
        self._guard()
        self._ranges()
        deadline = time.perf_counter() + budget_ms / 1000
        while True:
            f = self._pending()
            fractional = False
            if f is None and self.rigid_plan is not None and not self.rigid_plan.finished:
                f = self.rigid_plan.advance(self.context)
                if f is False:
                    if time.perf_counter() >= deadline:
                        break
                    continue
                fractional = f is not None
            if f is None:
                break
            if self.seeded != f:
                whole = int(f // 1)
                self.scene.frame_set(whole, subframe=f - whole)
                self.frame_sets += 1
                self.seeded = f
                if (self.pose_channels and f == self.bone_sampling.start
                        and f == self.bone_sampling.job['saved_frame']
                        and not self.bone_sampling.job['saved_subframe']):
                    self._restore_pose()
                self._guard()
            # Same hide-after-frame-set rule as the standalone production path.
            with origin.sampling_cache_scope():
                graph = self.context.evaluated_depsgraph_get()
                self._guard()
                if self._frame_reader is not None and self._reader_done_frame != f:
                    self._frame_reader(self.context, graph, f)
                    self._guard()
                    self._reader_done_frame = f
                if self.rigid_plan is not None and (fractional or self.rigid_plan.pending_integer == f):
                    self.rigid_plan.sample_current(self.context, graph, f)
                if self.bone_sampling is not None and not fractional:
                    self.bone_sampling.sample(self.context, f)
                    self._guard()
                expired = False
                for kind, mod, job, _, rows in self.jobs:
                    for row in rows:
                        if row['frames_done'] >= len(row['frames']) or row['frame_start'] + row['frames_done'] != f:
                            continue
                        if kind == 'PIN':
                            pins = mod._resolve_capture_pins(self.scene, rows)
                            mod._require_capture_range_settings(self.scene, rows, pins)
                            ok, why = mod._process_one_frame(self.scene, graph, row, f)
                        else:
                            origin.require_capture_ranges(self.scene, rows)
                            ok, why = mod._process_one_frame(self.context, graph, row, f)
                        self._guard()
                        if not ok:
                            raise RuntimeError(why or "Cannot sample deformation")
                        job['total_frames_processed'] += 1
                        job['status'] = f"{kind} | {row['obj_name']} | frame {f}"
                        if time.perf_counter() >= deadline:
                            expired = True
                            break
                    if expired:
                        break
            if expired or time.perf_counter() >= deadline:
                break
        self._guard()
        self._ranges()
        self.complete = self._pending() is None and (self.rigid_plan is None or self.rigid_plan.finished)
        return not self.complete

    def _restore_once(self):
        if not self.restored:
            self.restored = True
            origin.restore_frame(self._origin)
            self._restore_pose()

    def _restore_pose(self):
        from .bone_capture import restore_sampled_author_pose
        restore_sampled_author_pose(self.context, self.scene, self.pose_channels)

    def tasks(self, context=None):
        """Return live writer inputs; also usable as prepublication recheck.

        The visible frame is restored before returning any handles. Restoration
        can evaluate callbacks, so revalidate tokens, world, ranges, and Pin
        operation/reference constraints *after* restoration, never after a write.
        Call synchronously, with no UI turn between this and the transaction.
        """
        if context is not None:
            self.context = context
        if not self.complete:
            raise RuntimeError("Combined capture is incomplete")
        self._guard()
        self._restore_once()
        self._guard()
        self._ranges()
        tasks = []
        for kind, mod, _, _, rows in self.jobs:
            if kind == 'PIN':
                # The hot range guard only checks explicit settings. Full
                # provenance validation is mandatory before publication.
                origin.require_capture_ranges(self.scene, rows)
                pins = mod._resolve_capture_pins(self.scene, rows)
            else:
                pins = [None] * len(rows)
            for row, item in zip(rows, pins):
                obj = get_object_by_uuid(row['obj_uuid'])
                if obj is None or row['frames_done'] != len(row['frames']) or not np.isfinite(row['frames']).all():
                    raise RuntimeError("Combined capture target has incomplete or invalid samples")
                if item is not None and (any(op.op_type == 'TORQUE' for op in item.operations)
                                         or mod._pin_has_vertex_co_fcurves(item)):
                    raise RuntimeError("Pin author motion changed during capture")
                tasks.append((kind, obj, row, item))
        self._guard()
        return tasks

    def abort_for_save(self):
        # Called through either native job while Blender saves the project.
        # Never save a partial capture or let the next timer resume.
        self._capture_cancelled = True
        for _, _, job, token, _ in self.jobs:
            if origin.owns_capture_job(job, token):
                job['aborted'] = True
                job['error'] = 'Capture cancelled before saving the project'
        self._restore_once()

    def close(self):
        if self.closed:
            return
        try:
            if self.bone_watch is not None:
                self.bone_watch.close()
            self._restore_once()
        finally:
            for _, mod, job, token, _ in self.jobs:
                if origin.owns_capture_job(job, token):
                    mod._reset_job()
            self.closed = True
            origin.release_joint_capture(self)
            self._capture_sampling_targets = None
            self._frame_reader = None
            self.bone_sampling = None
            from ...core.utils import redraw_all_windows
            redraw_all_windows('VIEW_3D')
