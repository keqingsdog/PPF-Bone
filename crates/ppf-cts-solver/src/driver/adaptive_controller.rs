//! Versioned host outer-loop lifecycle, shared by production and host tests.
//! Only authored dt is restored; native-written time/prev_dt are never copied.
use super::adaptive_retry::RetryRun;

pub const POLICY: &str = "sticky-ceiling-v2";
const INTERVAL_POLICY: &str = "local-interval-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdaptiveCgPolicy {
    Disabled,
    Sticky,
    Interval,
}

impl AdaptiveCgPolicy {
    pub(crate) fn enabled(self) -> bool {
        self != Self::Disabled
    }
}

/// Unfinished endpoints in reverse traversal order. The last endpoint is
/// attempted next. Native accepted time remains the only simulation clock.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PendingIntervals(Vec<f64>);

impl PendingIntervals {
    pub(crate) fn validate(&self, time: f64, nominal: f32) -> Result<(), String> {
        if !time.is_finite() || !nominal.is_finite() || nominal <= 0.0
            || self.0.len() > 256
            || self.0.iter().any(|&end| !end.is_finite() || end <= time)
            || self.0.windows(2).any(|pair| pair[0] <= pair[1])
            || self.0.first().is_some_and(|&end| end > time + f64::from(nominal))
        {
            return Err("CHECKPOINT_ADAPTIVE_INTERVAL_INVALID: pending endpoints".into());
        }
        Ok(())
    }

    fn trial_h(&self, start: f64, nominal: f32) -> f32 {
        self.0.last().map_or(nominal, |end| ((*end - start) as f32).min(nominal))
    }

    fn commit(&mut self, start: f64, outcome: &RetryRun) {
        // Each failed trial left a right sibling. The enclosing target may
        // already be pending after a previous accepted substep.
        let trials = outcome.events.iter().map(|event| event.requested_h)
            .chain((!outcome.events.is_empty()).then_some(outcome.requested_h));
        for h in trials {
            let end = start + f64::from(h);
            if self.0.last().is_none_or(|&previous| end < start + f64::from((previous - start) as f32)) {
                self.0.push(end);
            }
        }
        while self.0.last().is_some_and(|&end| {
            let representable_end = start + f64::from((end - start) as f32);
            outcome.result.time >= end.min(representable_end)
        }) {
            self.0.pop();
        }
    }
}

pub trait DtParameter {
    fn authored_dt(&self) -> f32;
    fn set_dt(&mut self, dt: f32);
}

pub use crate::checkpoint_values::Controller;

#[derive(Clone, Copy)]
pub struct Selection {
    pub logical_step: u64,
    pub authored_nominal_h: f32,
    pub controller_ceiling_h: f32,
    pub initial_trial_h: f32,
}

struct RestoreAuthored<'a, P: DtParameter> {
    param: &'a mut P,
    authored: f32,
}
impl<P: DtParameter> Drop for RestoreAuthored<'_, P> {
    fn drop(&mut self) { self.param.set_dt(self.authored); }
}

/// Production owns the real schedule sampler and full attempt preparation;
/// this helper owns their ordering, authored-dt restoration and sticky state.
/// Decreases clip the ceiling; increases keep the last safe ceiling. No growth.
/// The ordinary lane does not update a ceiling or pending intervals. It
/// restores only the authored dt even when a host callback needs a smaller
/// uncommitted attempt; accepted clock and previous dt belong to the solver.
pub(crate) fn logical_step<P, S, R>(
    enabled: bool,
    preserve_authored_on_host_retry: bool,
    controller: &mut Controller,
    intervals: Option<&mut PendingIntervals>,
    param: &mut P,
    start: f64,
    configuration: &str,
    cg_limit: u32,
    cg_tolerance: f32,
    sample: S,
    run: R,
) -> RetryRun
where P: DtParameter, S: FnOnce(&mut P), R: FnOnce(&mut P, Selection) -> RetryRun,
{
    if !enabled {
        sample(param);
        let nominal = param.authored_dt();
        let restore = RestoreAuthored { param, authored: nominal };
        return run(&mut *restore.param, Selection {
            logical_step: controller.accepted,
            authored_nominal_h: nominal,
            controller_ceiling_h: nominal,
            initial_trial_h: nominal,
        });
    }
    let mut restore = RestoreAuthored { param, authored: controller.authored };
    let previous_ceiling=controller.ceiling;
    restore.param.set_dt(controller.authored);
    sample(restore.param);
    let authored = restore.param.authored_dt();
    assert!(authored.is_finite() && authored > 0.0 && start.is_finite(), "CG_ADAPTIVE_V2_INVALID_AUTHORED_OR_START");
    restore.authored = authored;
    controller.authored = authored;
    controller.ceiling = controller.ceiling.min(authored);
    let policy = if intervals.is_some() { INTERVAL_POLICY } else { POLICY };
    let initial_trial_h = intervals.as_ref().map_or(authored.min(controller.ceiling), |pending| pending.trial_h(start, authored));
    let selection = Selection { logical_step: controller.accepted, authored_nominal_h: authored, controller_ceiling_h: controller.ceiling, initial_trial_h };
    // Direct stdout is deliberate: these opt-in evidence records must survive
    // RUST_LOG=warn. println's write error panics rather than fabricating output.
    println!("CG_ADAPTIVE_V2_BEGIN: policy={} config={} logical_step={} start={:.17e} authored_nominal_h={:.9e} controller_ceiling_h={:.9e} initial_trial_h={:.9e} cg_limit={} cg_tolerance={:.9e} rejection_budget=16", policy, configuration, selection.logical_step, start, authored, selection.controller_ceiling_h, selection.initial_trial_h, cg_limit, cg_tolerance);
    let outcome = run(restore.param, selection);
    for event in &outcome.events {
        println!("CG_ADAPTIVE_V2_RETRY: policy={} config={} logical_step={} start={:.17e} attempt={} requested_h={:.9e} iterations={} residual={:.9e} native_rejections={} next_h={:.9e} remaining_after={}", policy, configuration, selection.logical_step, start, event.attempt_index, event.requested_h, event.iterations, event.residual, event.native_rejections, event.next_h, event.remaining_budget);
    }
    if outcome.save_requested {
        controller.ceiling=previous_ceiling;
    } else if outcome.result.success() {
        let advance = outcome.result.time - start;
        assert!(advance.is_finite() && advance > 0.0, "CG_ADAPTIVE_V2_COMMIT_INVALID");
        let remaining = outcome.final_remaining_budget.unwrap_or_else(||outcome.events.last().map_or(16, |event| event.remaining_budget).checked_sub(outcome.result.retry_rejections).expect("CG_ADAPTIVE_V2_ACCEPTED_BUDGET_INVALID"));
        let next_h = if let Some(pending) = intervals {
            pending.commit(start, &outcome);
            controller.ceiling = authored;
            pending.trial_h(outcome.result.time, authored)
        } else {
            controller.ceiling = outcome.cg_ceiling_candidate.unwrap_or(outcome.requested_h).min(authored);
            controller.ceiling
        };
        controller.accepted = controller.accepted.checked_add(1).expect("adaptive accepted counter overflow");
        println!("CG_ADAPTIVE_V2_ACCEPTED: policy={} config={} logical_step={} start={:.17e} accepted_count={} attempt={} requested_h={:.9e} actual_advance={:.17e} endpoint={:.17e} next_ceiling_h={:.9e} native_rejections={} remaining_after={}", policy, configuration, selection.logical_step, start, controller.accepted, outcome.retry_count, outcome.requested_h, advance, outcome.result.time, next_h, outcome.result.retry_rejections, remaining);
    } else {
        if preserve_authored_on_host_retry {controller.ceiling=previous_ceiling;}
        println!("CG_ADAPTIVE_V2_REFUSED: policy={} config={} logical_step={} start={:.17e} attempt={} requested_h={:.9e} retry_reason={} iterations={} residual={:.9e} native_rejections={} ceiling_unchanged_h={:.9e}", policy, configuration, selection.logical_step, start, outcome.retry_count, outcome.requested_h, outcome.result.retry_reason, outcome.result.retry_iterations, outcome.result.retry_residual, outcome.result.retry_rejections, controller.ceiling);
    }
    // Drop restores authored dt on success, refusal and unwinding, while
    // preserving the actual accepted clock, previous dt and all other fields.
    drop(restore);
    outcome
}

#[cfg(test)]
mod interval_tests {
    use super::*;
    use crate::data::StepResult;
    use crate::driver::adaptive_retry::{run_adaptive_attempts, ClosureRetryAttemptOps, RetryAttempt, REASON_PCG_CAP};

    struct Param(f32);
    impl DtParameter for Param {
        fn authored_dt(&self) -> f32 { self.0 }
        fn set_dt(&mut self, dt: f32) { self.0 = dt; }
    }

    fn advance(controller: &mut Controller, pending: &mut PendingIntervals, start: f64, caps: u32, shorten: f32) -> RetryRun {
        let mut param = Param(1.0);
        let outcome = logical_step(
            true, false, controller, Some(pending), &mut param, start, "test", 16, 0.001,
            |_| {},
            |p, selection| {
                let mut ops = ClosureRetryAttemptOps::new(
                    |h, index, _, _| {
                        p.set_dt(h);
                        if index < caps {
                            return RetryAttempt {
                                result: StepResult { retry_reason: REASON_PCG_CAP, retry_iterations: 16, retry_residual: 0.01, ..Default::default() },
                                continuation: u64::from(index) + 1,
                            };
                        }
                        RetryAttempt {
                            result: StepResult {
                                time: start + f64::from(h * shorten), ccd_success: true, pcg_success: true,
                                intersection_free: true, newton_progress: true, pin_feasible: true,
                                contact_separated: true, ..Default::default()
                            },
                            continuation: 0,
                        }
                    },
                    |_| {},
                    || {},
                );
                run_adaptive_attempts(&mut ops, selection.initial_trial_h, start, 16)
            },
        );
        assert_eq!(param.0, 1.0);
        outcome
    }

    #[test]
    fn g08_nested_caps_restore_due_siblings_after_checkpoint() {
        let mut controller = Controller::new(1.0);
        let mut pending = PendingIntervals::default();
        let first = advance(&mut controller, &mut pending, 1.0, 2, 1.0);
        assert_eq!(first.requested_h, 0.25);
        assert_eq!(first.result.time, 1.25);
        pending.validate(first.result.time, 1.0).unwrap();
        let bytes = bincode::serialize(&(controller, pending)).unwrap();
        let (mut controller, mut pending) = bincode::deserialize(&bytes).unwrap();
        let mut start = first.result.time;
        for h in [0.25, 0.5, 1.0] {
            let outcome = advance(&mut controller, &mut pending, start, 0, 1.0);
            assert_eq!(outcome.requested_h, h);
            assert_eq!(outcome.result.time, start + f64::from(h));
            start = outcome.result.time;
        }
        assert!(pending.0.is_empty());
    }

    #[test]
    fn g08_accepting_a_shorter_ccd_step_only_consumes_advanced_time() {
        let mut controller = Controller::new(1.0);
        let mut pending = PendingIntervals::default();
        let first = advance(&mut controller, &mut pending, 1.0, 1, 0.5);
        assert_eq!(first.result.time, 1.25);
        let left = advance(&mut controller, &mut pending, first.result.time, 0, 1.0);
        assert_eq!(left.requested_h, 0.25);
        let right = advance(&mut controller, &mut pending, left.result.time, 0, 1.0);
        assert_eq!(right.requested_h, 0.5);
        assert_eq!(right.result.time, 2.0);
        assert!(pending.0.is_empty());
    }
}


#[cfg(test)]
mod ordinary_nominal_tests {
    use super::*;
    use crate::data::StepResult;

    struct Clock { dt: f32, previous: f32, time: f64 }
    impl DtParameter for Clock {
        fn authored_dt(&self) -> f32 { self.dt }
        fn set_dt(&mut self, dt: f32) { self.dt = dt; }
    }

    fn outcome(time: f64, accepted: bool, requested_h: f32) -> RetryRun {
        RetryRun {
            save_requested: false,
            result: StepResult {
                time, ccd_success: true, pcg_success: true, intersection_free: true,
                newton_progress: accepted, pin_feasible: true, contact_separated: true,
                ..Default::default()
            },
            requested_h, retry_count: 1, events: Vec::new(),
            cg_ceiling_candidate: None, final_remaining_budget: None,
        }
    }

    #[test]
    fn ordinary_restores_sampled_nominal_on_accept_and_refusal_without_rewriting_clock() {
        let mut param = Clock { dt: 0.25, previous: 0.125, time: 1.0 };
        let mut controller = Controller::new(param.dt);
        let accepted = logical_step(false, false, &mut controller, None, &mut param, 1.0,
            "ordinary", 20, 0.01, |p| p.dt = 0.125, |p, selected| {
                assert_eq!(selected.initial_trial_h, 0.125);
                p.dt = 0.0625;
                // Native may accept less than the retried request by TOI.
                p.previous = 0.03125;
                p.time = 1.03125;
                outcome(p.time, true, p.dt)
            });
        assert!(accepted.result.success());
        assert_eq!((param.dt, param.previous, param.time), (0.125, 0.03125, 1.03125));
        let start = param.time;
        let refused = logical_step(false, false, &mut controller, None, &mut param, start,
            "ordinary", 20, 0.01, |_| {}, |p, selected| {
                assert_eq!(selected.initial_trial_h, 0.125);
                p.dt = 0.0625;
                outcome(p.time, false, p.dt)
            });
        assert!(!refused.result.success());
        assert_eq!((param.dt, param.previous, param.time), (0.125, 0.03125, 1.03125));
        assert_eq!(controller.accepted, 0);
        assert_eq!(controller.ceiling, 0.25);
    }
}
