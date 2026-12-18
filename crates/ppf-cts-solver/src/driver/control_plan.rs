//! One pre-sampled interval for controlled rigid bodies and the rest of the
//! scene. This module plans endpoints; it never runs the solver or retries.
use super::{scene::{Fatal, FatalResult}, state::SolverState};
use crate::joint_root_motion_state::{
    native_step_before_boundary, native_step_before_scene_boundary, NativeStep,
};

pub(super) fn driven(state: &SolverState) -> bool {
    state.object_motion.active() || state.object_force.springs.active()
}

/// This is called before host uploads, and again when consuming the plan.
/// All comparisons are against the original accepted scene clock. A root
/// transaction can only be bounded from inside, never extended for a pin.
pub(super) fn plan(
    state: &SolverState, start: f64, requested: f32, playback: f32, next_scene_event: Option<f64>,
) -> FatalResult<NativeStep> {
    if !driven(state) {
        return native_step_before_scene_boundary(start, requested, next_scene_event, playback)
            .map_err(|e| Fatal::invariant(format!("KINEMATICS_PLAN: {e}")));
    }
    if (state.object_motion.active() || state.roots.transaction.is_some()
        || state.fem_roots.runtime.is_some()) && playback != 1.0
    {
        return Err(Fatal::invariant("PDRD_OBJECT_ANIMATION: hard channels and root clocks require unit playback"));
    }
    let event = [
        next_scene_event, state.object_motion.next_key_after(start),
        state.object_force.springs.next_key_after(start),
    ].into_iter().flatten().min_by(f64::total_cmp);
    let mut step = native_step_before_scene_boundary(start, requested, event, playback)
        .map_err(|e| Fatal::invariant(format!("CONTROL_PLAN: {e}")))?;
    if state.roots.transaction.is_some() {
        let root = state.roots.plan_step(start, requested)?;
        if root.end_s <= step.end_s { step = root; }
    }
    if let Some(bound) = state.object_motion.step_bound(start, step.end_s)? {
        step = native_step_before_boundary(start, requested, Some(bound), true)
            .map_err(|e| Fatal::invariant(format!("CONTROL_PLAN: {e}")))?;
    }
    state.fem_roots.plan(start, requested, step)
}

/// For a short CCD prefix, the physical integration dt is the narrowed f32
/// returned by B3. Otherwise retain the exact f64 authored endpoint, including
/// a key whose f32 duration is in the same cell as the nominal request.
pub(super) fn endpoint(plan: NativeStep, physical_dt: f32, playback: f32) -> f64 {
    if physical_dt.to_bits() == plan.integration_dt_s.to_bits() {
        plan.end_s
    } else {
        plan.start_s + f64::from(physical_dt / playback)
    }
}

/// Coordinator durations are in scene seconds. In particular a spring-only
/// scene can use non-unit playback. Never halve physical dt as if it were h.
pub(super) fn scene_h(plan: NativeStep, physical_dt: f32, playback: f32) -> f32 {
    if playback == 1.0 {
        physical_dt
    } else if physical_dt.to_bits() == plan.integration_dt_s.to_bits() {
        (plan.end_s - plan.start_s) as f32
    } else {
        physical_dt / playback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_spring_refusals_use_scene_seconds_after_event_or_b3() {
        for playback in [0.5, 1.5, 2.0] {
            let step = native_step_before_scene_boundary(0., 0.01, Some(0.0027), playback).unwrap();
            assert_eq!(scene_h(step, step.integration_dt_s, playback), 0.0027_f32);
            let cut = step.integration_dt_s * 0.25;
            assert_eq!(scene_h(step, cut, playback), cut / playback);
        }
    }

    #[test]
    fn exact_key_and_short_ccd_prefix_have_distinct_clock_semantics() {
        let start = 0.001;
        let key = 0.0131;
        let plan = native_step_before_boundary(start, 0.02, Some(key), true).unwrap();
        assert_ne!(start + f64::from(plan.integration_dt_s), key);
        assert_eq!(endpoint(plan, plan.integration_dt_s, 1.), key);
        let cut = plan.integration_dt_s * 0.5;
        assert_eq!(endpoint(plan, cut, 1.), start + f64::from(cut));
        assert_eq!(endpoint(plan, cut, 2.), start + f64::from(cut / 2.));
    }
}
