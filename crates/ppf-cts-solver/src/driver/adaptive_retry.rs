//! Bounded retry policy for the ordinary and explicitly adaptive host lanes.
//! Only the native step may prove a typed precommit refusal; scope, rollback
//! and input resampling are prerequisites, not inferred from a log message.

use crate::data::StepResult;

pub const MAX_REJECTIONS: u32 = 16;
/// Ordinary rollback is deliberately bounded more tightly than the legacy
/// controller, with one shared budget for either refusal.
pub(crate) const ORDINARY_MAX_REJECTIONS: u32 = 4;
/// Internal StepResult reason, minted only after the native ordinary
/// rigid-contact Newton-cap rollback. Not used by the legacy C entries.
pub(crate) const REASON_ORDINARY_NEWTON_CAP: u32 = 3;
/// Identifies the typed, bounded pre-C5 FEM material retry host contract.
pub(crate) const FEM_RETRY_HOST_CAPABILITY: &str = "typed_b32_v1";
pub const REASON_NONE: u32 = crate::data::RETRY_REASON_NONE;
pub const REASON_PCG_CAP: u32 = crate::data::RETRY_REASON_PCG_MAX_ITERATIONS;
pub const REASON_UNSUPPORTED: u32 = crate::data::RETRY_REASON_UNSUPPORTED_STATE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KinematicsRetryPolicy {
    Hybrid,
    Legacy,
}

pub(crate) fn parse_kinematics_retry_policy(raw: Option<&str>) -> KinematicsRetryPolicy {
    match raw {
        Some("0" | "off" | "OFF" | "legacy" | "LEGACY") => KinematicsRetryPolicy::Legacy,
        _ => KinematicsRetryPolicy::Hybrid,
    }
}

pub(crate) fn kinematics_retry_policy() -> KinematicsRetryPolicy {
    static POLICY: std::sync::OnceLock<KinematicsRetryPolicy> = std::sync::OnceLock::new();
    *POLICY.get_or_init(|| {
        parse_kinematics_retry_policy(
            std::env::var("PPF_KINEMATICS_RETRY_POLICY").ok().as_deref(),
        )
    })
}

/// Compute the next strictly shorter step for `O::KinematicsShortened`.
/// In `Hybrid` mode, after two consecutive crawls (`actual_h > 0.5 * prev_h`),
/// clamp to `min(actual_h * 0.99, prev_h * 0.5)` so 16 retries cover true
/// exponential halving while keeping fast `0.99 * actual_h` on isolated cuts.
/// Returns `Some((next_h, used_half))` or `None` on invalid/underflowing steps.
pub(crate) fn next_kinematics_h(
    prev_h: f32,
    actual_h: f32,
    start: f64,
    crawl_streak: &mut u32,
    policy: KinematicsRetryPolicy,
) -> Option<(f32, bool)> {
    const KINEMATICS_RETRY_MARGIN: f32 = 0.99;
    if !prev_h.is_finite()
        || prev_h <= 0.0
        || !actual_h.is_finite()
        || actual_h <= 0.0
        || actual_h >= prev_h
        || !start.is_finite()
        || start + f64::from(actual_h) <= start
    {
        return None;
    }
    let margin_h = actual_h * KINEMATICS_RETRY_MARGIN;
    let (next_h, used_half) = match policy {
        KinematicsRetryPolicy::Legacy => {
            *crawl_streak = 0;
            (margin_h, false)
        }
        KinematicsRetryPolicy::Hybrid => {
            if actual_h > 0.5 * prev_h {
                *crawl_streak = crawl_streak.saturating_add(1);
            } else {
                *crawl_streak = 0;
            }
            if *crawl_streak >= 2 {
                let half_h = next_half_h(prev_h, start)?;
                (margin_h.min(half_h), half_h <= margin_h)
            } else {
                (margin_h, false)
            }
        }
    };
    if !next_h.is_finite()
        || next_h < f32::MIN_POSITIVE
        || next_h >= prev_h
        || start + f64::from(next_h) <= start
        || !(start + f64::from(next_h)).is_finite()
    {
        return None;
    }
    Some((next_h, used_half))
}

#[cfg(test)]
pub struct RetryAttempt {
    pub result: StepResult,
    pub continuation: u64,
}

pub struct RetryEvent {
    pub attempt_index: u32,
    pub requested_h: f32,
    pub iterations: u32,
    pub residual: f32,
    pub native_rejections: u32,
    pub next_h: f32,
    pub remaining_budget: u32,
}

pub struct RetryRun {
    pub save_requested: bool,
    pub result: StepResult,
    pub requested_h: f32,
    pub retry_count: u32,
    pub events: Vec<RetryEvent>,
    pub final_remaining_budget: Option<u32>,
}

/// Scripted CPU tests use the same coordinator as the live backend.
#[cfg(test)]
pub trait RetryAttemptOps {
    fn prepare_and_advance(
        &mut self,
        requested_h: f32,
        attempt_index: u32,
        continuation: u64,
        remaining_budget: u32,
    ) -> RetryAttempt;
    fn cancel(&mut self, continuation: u64);
    fn finish(&mut self);
}

#[cfg(test)]
pub struct ClosureRetryAttemptOps<A, C, F> {
    attempt: A,
    cancel: C,
    finish: F,
}

#[cfg(test)]
impl<A, C, F> ClosureRetryAttemptOps<A, C, F> {
    pub fn new(attempt: A, cancel: C, finish: F) -> Self {
        Self { attempt, cancel, finish }
    }
}

#[cfg(test)]
impl<A, C, F> RetryAttemptOps for ClosureRetryAttemptOps<A, C, F>
where
    A: FnMut(f32, u32, u64, u32) -> RetryAttempt,
    C: FnMut(u64),
    F: FnMut(),
{
    fn prepare_and_advance(&mut self, h:f32, index:u32, token:u64, budget:u32) -> RetryAttempt {
        (self.attempt)(h,index,token,budget)
    }
    fn cancel(&mut self, token:u64) { (self.cancel)(token); }
    fn finish(&mut self) { (self.finish)(); }
}

#[cfg(test)]
pub fn run_adaptive_attempts<O: RetryAttemptOps>(
    ops: &mut O, nominal_h: f32, start_time: f64, budget: u32,
) -> RetryRun {
    run_script(ops, nominal_h, start_time, budget, false)
}

#[cfg(test)]
pub(crate) fn run_ordinary_attempts<O: RetryAttemptOps>(
    ops: &mut O, nominal_h: f32, start_time: f64,
) -> RetryRun {
    run_script(ops, nominal_h, start_time, ORDINARY_MAX_REJECTIONS, true)
}

pub(crate) fn ordinary_retryable(result: &StepResult) -> bool {
    if result.success() || !result.ccd_success || !result.intersection_free
        || !result.pin_feasible || !result.contact_separated
    {
        return false;
    }
    match result.retry_reason {
        REASON_PCG_CAP => !result.pcg_success && result.newton_progress
            && result.retry_iterations > 0 && result.retry_residual.is_finite(),
        REASON_ORDINARY_NEWTON_CAP => result.pcg_success && !result.newton_progress,
        _ => false,
    }
}

/// Turn the C entry's result into a typed decision. Do not infer a PCG
/// refusal from a generic failed step, or promote a generic Newton failure.
pub(crate) fn classify_entry(
    result: StepResult, continuation: u64, requested: f32, ordinary: bool,
) -> super::HostAdvanceOutcome {
    use super::HostAdvanceOutcome as O;
    if result.success() {
        O::Accepted(result)
    } else if ordinary {
        O::OrdinaryRetry {result, continuation, failed_dt: requested}
    } else if result.retry_reason == REASON_PCG_CAP {
        O::PcgCap {result, continuation, failed_dt: requested}
    } else {
        O::Refused(result)
    }
}

#[cfg(test)]
fn run_script<O: RetryAttemptOps>(
    ops: &mut O, h: f32, start: f64, budget: u32, ordinary: bool,
) -> RetryRun {
    let ops = std::cell::RefCell::new(ops);
    run_host_attempts(
        |h,i,token,remaining| {
            let a = ops.borrow_mut().prepare_and_advance(h, i, token, remaining);
            Ok(classify_entry(a.result, a.continuation, h, ordinary))
        },
        |token| { ops.borrow_mut().cancel(token); Ok(()) },
        || { ops.borrow_mut().finish(); Ok(()) }, h, start, budget,
    ).unwrap()
}

/// All rejected physical candidates share one immutable start, continuation
/// lifecycle and rejection budget. Halve the actual failed duration after any
/// event or CCD cut, never the larger authored request.
fn half_retry(
    start: f64, requested: f32, failed: f32, remaining: u32, native: u32,
) -> Option<(f32, u32)> {
    let next = next_half_h(failed, start)?;
    (next < requested).then_some((next, remaining_after(remaining, native, true)?))
}

/// Single production coordinator for ordinary CPU, controlled rigid motion,
/// host kinematics, and the explicit adaptive lanes. The callback re-plans and
/// re-samples all authored inputs from the same accepted start on each attempt.
pub fn run_host_attempts<A,C,F>(mut attempt:A,mut cancel:C,mut finish:F,initial_h:f32,start:f64,budget:u32)
    ->Result<RetryRun,super::scene::Fatal>
where A:FnMut(f32,u32,u64,u32)->Result<super::HostAdvanceOutcome,super::scene::Fatal>,
      C:FnMut(u64)->Result<(),super::scene::Fatal>,F:FnMut()->Result<(),super::scene::Fatal> {
    use super::HostAdvanceOutcome as O;
    let mut h=initial_h;let mut remaining=budget;let mut token=0u64;let mut count=0u32;let mut events=Vec::new();
    let mut kinematics_crawl_streak=0u32;
    let kin_policy=kinematics_retry_policy();
    let mut fem_first:Option<String>=None;let mut fem_last:Option<String>=None;
    let mut swing_first:Option<String>=None;let mut swing_last:Option<String>=None;
    let mut chart_first:Option<String>=None;let mut chart_last:Option<String>=None;
    let outcome=(||->Result<RetryRun,super::scene::Fatal>{loop {
        let next=match attempt(h,count,token,remaining){Ok(v)=>v,Err(mut original)=>{
            if token!=0 {if let Err(e)=cancel(token){original.detail.push_str(&format!("; host continuation cancellation failed: {}",e.detail));}}
            return Err(original);
        }};
        token=0;
        match next {
            O::KinematicsShortened { actual_h, continuation, source } => {
                let next_budget = remaining_after(remaining, 0, true);
                if continuation == 0 || next_budget.is_none() || !actual_h.is_finite()
                    || actual_h <= 0.0 || actual_h >= h || start + f64::from(actual_h) <= start {
                    if continuation != 0 { cancel(continuation)?; }
                    return Err(super::scene::Fatal::invariant(format!(
                        "KINEMATICS_RETRY_UNRESOLVED: source={source} no strictly shorter valid step or retry budget exhausted"
                    )));
                }
                let Some((next_h, used_half)) =
                    next_kinematics_h(h, actual_h, start, &mut kinematics_crawl_streak, kin_policy)
                else {
                    cancel(continuation)?;
                    return Err(super::scene::Fatal::invariant(format!(
                        "KINEMATICS_RETRY_UNRESOLVED: source={source} margin underflow"
                    )));
                };
                let new_budget = next_budget.unwrap();
                ::log::info!(
                    "KINEMATICS_RETRY attempt={count} source={source} policy={kin_policy:?} crawl={kinematics_crawl_streak} halved={used_half} start={start:.17e} prev_h={h:.9e} actual_h={actual_h:.9e} next_h={next_h:.9e} remaining={new_budget}"
                );
                h = next_h;
                remaining = new_budget;
                token = continuation;
                count += 1;
            }
            O::SaveRequested{continuation}=>{
                if continuation==0 {return Err(super::scene::Fatal::invariant("HOST_SAVE: missing continuation"));}
                cancel(continuation)?;
                let mut result=StepResult::default();result.newton_progress=false;
                return Ok(RetryRun{save_requested:true,result,requested_h:h,retry_count:count,events,final_remaining_budget:Some(remaining)});
            }
            O::Accepted(result)=>{
                remaining=remaining_after(remaining,result.retry_rejections,false).ok_or_else(||super::scene::Fatal::invariant("HOST_RETRY: native rejection budget overflow"))?;
                return Ok(RetryRun{save_requested:false,result,requested_h:h,retry_count:count,events,final_remaining_budget:Some(remaining)});
            }
            O::Refused(result)=>{
                remaining=remaining_after(remaining,result.retry_rejections,false).ok_or_else(||super::scene::Fatal::invariant("HOST_RETRY: refused native rejection budget overflow"))?;
                return Ok(RetryRun{save_requested:false,result,requested_h:h,retry_count:count,events,final_remaining_budget:Some(remaining)});
            }
            O::OrdinaryRetry{result, continuation, ..} if !ordinary_retryable(&result) => {
                if continuation != 0 { cancel(continuation)?; }
                return Ok(RetryRun{save_requested:false,result,requested_h:h,retry_count:count,events,final_remaining_budget:Some(remaining)});
            }
            O::OrdinaryRetry{result, continuation, failed_dt} |
            O::PcgCap{result,continuation,failed_dt} => {
                kinematics_crawl_streak = 0;
                let retry = half_retry(start, h, failed_dt, remaining, result.retry_rejections)
                    .filter(|_| continuation != 0);
                let Some((new_h, new_budget)) = retry else {
                    if continuation!=0 {if let Err(error)=cancel(continuation){return Err(super::scene::Fatal::invariant(format!("PCG cap iterations={} residual={:?} requested_h={:?}; cancellation failed: {}",result.retry_iterations,result.retry_residual,h,error.detail)));}}
                    return Ok(RetryRun{save_requested:false,result,requested_h:h,retry_count:count,events,final_remaining_budget:Some(remaining)});
                };
                events.push(RetryEvent{attempt_index:count,requested_h:h,iterations:result.retry_iterations,residual:result.retry_residual,native_rejections:result.retry_rejections,next_h:new_h,remaining_budget:new_budget});
                h=new_h;remaining=new_budget;token=continuation;count+=1;
            }
            O::PrescribedRejected{refusal, continuation} => {
                kinematics_crawl_streak = 0;
                let retry = half_retry(start, h, refusal.failed_dt, remaining, refusal.native_rejections)
                    .filter(|_| continuation != 0);
                let Some((new_h, new_budget)) = retry else {
                    let mut original = refusal.original;
                    if continuation != 0 {
                        if let Err(e) = cancel(continuation) {
                            original.detail.push_str(&format!("; prescribed continuation cancellation failed: {}", e.detail));
                        }
                    }
                    original.detail.push_str(&format!("; PDRD_OBJECT_ANIMATION_SWEEP_UNRESOLVED: {:?} after {count} retries, budget exhausted or dt cannot advance", refusal.cause));
                    return Err(original);
                };
                ::log::info!("PRESCRIBED_RETRY cause={:?} start={start:.17e} requested={h:.9e} failed_h={:.9e} retry_h={new_h:.9e} remaining={new_budget}", refusal.cause, refusal.failed_dt);
                h = new_h;
                remaining = new_budget;
                token = continuation;
                count += 1;
            }
            O::NewtonCapRejected{refusal,continuation}=>{
                let next_budget=remaining_after(remaining,refusal.native_rejections,true);
                let next_h=next_half_h(refusal.failed_dt,start);
                if continuation==0 || next_budget.is_none() || next_h.is_none(){
                    let mut original=refusal.original;
                    if continuation!=0 {if let Err(e)=cancel(continuation){original.detail.push_str(&format!("; Newton continuation cancellation failed: {}",e.detail));}}
                    original.detail.push_str("; NEWTON_CAP_UNRESOLVED: budget exhausted or dt cannot advance");return Err(original);
                }
                ::log::info!("NEWTON_CAP_RETRY generation={} start_bits={:016x} step={} toi={:?} failed_h={:?} retry_h={:?}",refusal.generation,refusal.start_bits,refusal.step,refusal.last_toi,refusal.failed_dt,next_h.unwrap());
                h=next_h.unwrap();remaining=next_budget.unwrap();token=continuation;count+=1;
            }
            O::FemMaterialRejected{refusal,continuation}=>{
                let evidence=format!("fault={} row={} side={} generation={} start_bits={:016x} failed_h_bits={:08x} vertices={:?} statuses={:?} reason={:?} original={}",
                    refusal.token.fault,refusal.token.row,refusal.token.side,refusal.token.generation,refusal.token.start_bits,refusal.token.dt_bits,refusal.token.vertices,refusal.token.statuses,refusal.token.reason,refusal.original.detail);
                if fem_first.is_none(){fem_first=Some(evidence.clone());}fem_last=Some(evidence);
                let next_budget=remaining_after(remaining,refusal.native_rejections,true);
                let failed=f32::from_bits(refusal.token.dt_bits);let next_h=next_half_h(failed,start);
                if continuation==0 || next_budget.is_none() || next_h.is_none(){
                    let mut original=refusal.original;
                    if continuation!=0 {if let Err(e)=cancel(continuation){original.detail.push_str(&format!("; FEM continuation cancellation failed: {}",e.detail));}}
                    original.detail.push_str("; FEM_MATERIAL_DOMAIN_UNRESOLVED: rejection budget exhausted or dt cannot advance");return Err(original);
                }
                let new_h=next_h.unwrap();remaining=next_budget.unwrap();
                ::log::info!("FEM_MATERIAL_RETRY row={} side={} failed_h={:?} retry_h={:?} remaining={}",refusal.token.row,refusal.token.side,failed,new_h,remaining);
                h=new_h;token=continuation;count+=1;
            }
            O::MaterialSpinRejected{refusal,continuation}=>{
                let next_budget=remaining_after(remaining,refusal.native_rejections,true);
                let next_h=next_half_h(refusal.failed_dt,start);
                if continuation==0 || next_budget.is_none() || next_h.is_none(){
                    let mut original=refusal.original;
                    if continuation!=0 {if let Err(e)=cancel(continuation){original.detail.push_str(&format!("; material continuation cancellation failed: {}",e.detail));}}
                    original.detail.push_str("; MATERIAL_LOCAL_STEP_UNRESOLVED: rejection budget exhausted or dt cannot advance");return Err(original);
                }
                ::log::info!("MATERIAL_LOCAL_STEP_RETRY generation={} start_bits={:016x} failed_h={:?} retry_h={:?}",refusal.generation,refusal.start_bits,refusal.failed_dt,next_h.unwrap());
                h=next_h.unwrap();remaining=next_budget.unwrap();token=continuation;count+=1;
            }
            O::ChartPathRejected{refusal,continuation}=>{
                let evidence=format!("reason={:?} generation={} start_bits={:016x} failed_h_bits={:08x} original={}",refusal.token.reason,refusal.token.trial,refusal.token.start_bits,refusal.token.dt_bits,refusal.original.detail);
                if chart_first.is_none(){chart_first=Some(evidence.clone());}chart_last=Some(evidence);
                let next_budget=remaining_after(remaining,refusal.native_rejections,true);
                let failed=f32::from_bits(refusal.token.dt_bits);let next_h=next_half_h(failed,start);
                if continuation==0 || next_budget.is_none() || next_h.is_none(){
                    let mut original=refusal.original;
                    if continuation!=0 {if let Err(e)=cancel(continuation){original.detail.push_str(&format!("; chart continuation cancellation failed: {}",e.detail));}}
                    original.detail.push_str("; CONTINUOUS_CHART_PATH_UNRESOLVED: rejection budget exhausted or dt cannot advance");return Err(original);
                }
                let new_h=next_h.unwrap();remaining=next_budget.unwrap();
                ::log::info!("CONTINUOUS_CHART_PATH_RETRY reason={:?} failed_h={:?} retry_h={:?} remaining={}",refusal.token.reason,failed,new_h,remaining);
                h=new_h;token=continuation;count+=1;
            }
            O::SwingSampleRejected{refusal,continuation}=>{
                let sample=refusal.token.sample;
                let evidence=format!("fault={} joint={} bodies=({},{}) sample_sequence={} origin_sequence={} generation={} start_bits={:016x} failed_h_bits={:08x} source=B31_Iterate original={}",
                    sample.code,sample.joint_index,sample.body_a,sample.body_b,sample.call_sequence,refusal.token.origin_sequence,
                    refusal.token.generation,refusal.token.start_bits,refusal.token.dt_bits,refusal.original.detail);
                if swing_first.is_none(){swing_first=Some(evidence.clone());}swing_last=Some(evidence);
                let next_budget=remaining_after(remaining,refusal.native_rejections,true);
                let failed=f32::from_bits(refusal.token.dt_bits);let next_h=next_half_h(failed,start);
                if continuation==0 || next_budget.is_none() || next_h.is_none(){
                    let mut original=refusal.original;
                    if continuation!=0 {if let Err(e)=cancel(continuation){original.detail.push_str(&format!("; swing continuation cancellation failed: {}",e.detail));}}
                    original.detail.push_str("; CONTINUOUS_SWING_DOMAIN_UNRESOLVED: rejection budget exhausted or dt cannot advance");return Err(original);
                }
                let new_h=next_h.unwrap();remaining=next_budget.unwrap();
                ::log::info!("CONTINUOUS_SWING_SAMPLE_RETRY joint={} sequence={} failed_h={:?} retry_h={:?} remaining={}",sample.joint_index,sample.call_sequence,failed,new_h,remaining);
                h=new_h;token=continuation;count+=1;
            }
        }
    }})();
    let cleanup=finish();
    let result=match (outcome,cleanup) {(Err(mut original),Err(e))=>{original.detail.push_str(&format!("; host retry cleanup failed: {}",e.detail));Err(original)},(Err(e),_)=>Err(e),(Ok(_),Err(e))=>Err(e),(Ok(r),Ok(()))=>Ok(r)};
    result.map_err(|mut error|{
        if let Some(first)=fem_first {error.detail.push_str(&format!("; preceding FEM first=[{first}] last=[{}]",fem_last.unwrap_or_default()));}
        if let Some(first)=swing_first {error.detail.push_str(&format!("; preceding swing sample first=[{first}] last=[{}]",swing_last.unwrap_or_default()));}
        if let Some(first)=chart_first {error.detail.push_str(&format!("; preceding chart path first=[{first}] last=[{}]",chart_last.unwrap_or_default()));}
        error
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcgCap {
    pub iterations: u32,
    pub iteration_limit: u32,
    pub relative_residual: f32,
    pub tolerance: f32,
}

/// The five non-PCG StepResult gates must all remain true. A cap is retryable
/// only when the enum already says MaxIterations and all numeric evidence is
/// internally consistent and finite.
pub fn classify_finite_cap(cap: PcgCap, other_gates: [bool; 5]) -> bool {
    other_gates.into_iter().all(|gate| gate)
        && cap.iteration_limit > 0
        && cap.iterations == cap.iteration_limit
        && cap.relative_residual.is_finite()
        && cap.relative_residual > cap.tolerance
        && cap.tolerance.is_finite()
        && cap.tolerance >= 0.0
}

pub fn classify_no_progress(cap: PcgCap, other_gates: [bool; 5]) -> bool {
    other_gates.into_iter().all(|gate| gate)
        && cap.iterations > 0 && cap.iterations < cap.iteration_limit
        && cap.relative_residual.is_finite() && cap.tolerance.is_finite()
        && cap.tolerance >= 0.0 && cap.relative_residual >= cap.tolerance
}

/// Halve a positive finite candidate only when both the f32 native dt and its
/// f64 host endpoint can advance. Callers retain the immutable nominal dt.
pub fn next_half_h(current_h: f32, start_time: f64) -> Option<f32> {
    if !current_h.is_finite() || current_h <= 0.0 || !start_time.is_finite() {
        return None;
    }
    let next = current_h * 0.5;
    let end = start_time + f64::from(next);
    if !next.is_finite() || next < f32::MIN_POSITIVE || end <= start_time || !end.is_finite() {
        None
    } else {
        Some(next)
    }
}

/// Consume native root/chart rejections plus the current failed CG candidate
/// from one logical-step budget. `None` means the caller must not continue.
pub fn remaining_after(budget: u32, native_rejections: u32, cg_candidate_rejected: bool) -> Option<u32> {
    let spent = native_rejections.checked_add(u32::from(cg_candidate_rejected))?;
    if spent <= budget {
        Some(budget - spent)
    } else {
        None
    }
}

pub fn continuation_matches(open_token: u64, requested_token: u64, start_time: f64, current_time: f64) -> bool {
    requested_token != 0 && open_token == requested_token
        && start_time.is_finite() && current_time.is_finite()
        && start_time == current_time
}

/// The native entry only opens/reuses a token when another CG rejection can
/// still be charged after native root/chart candidates already spent budget.
pub fn may_continue(retry_reason: u32, native_rejections: u32, budget: u32) -> bool {
    retry_reason == REASON_PCG_CAP && native_rejections < budget
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_success()->StepResult {StepResult{time:1.000625,ccd_success:true,pcg_success:true,intersection_free:true,newton_progress:true,pin_feasible:true,contact_separated:true,..Default::default()}}
    fn host_fem(h:f32,continuation:u64)->super::super::HostAdvanceOutcome {
        super::super::HostAdvanceOutcome::FemMaterialRejected{continuation,refusal:super::super::step::FemHostRefusal{
            token:super::super::soft_joints::MaterialFrameCandidateRejection{generation:1,start_bits:1f64.to_bits(),dt_bits:h.to_bits(),row:1,side:1,vertices:[0,1,2,3],fault:259,statuses:[0,259,0,0],reason:super::super::soft_joints::MaterialFrameRejectReason::StrictF32Negative},
            original:super::super::scene::Fatal::invariant("material frame prepare: row 1, native fault 259"),native_rejections:0}}
    }

    fn prescribed(h: f32, continuation: u64, native_rejections: u32) -> super::super::HostAdvanceOutcome {
        use super::super::{step::{PrescribedCause, PrescribedRefusal}, HostAdvanceOutcome, scene::Fatal};
        HostAdvanceOutcome::PrescribedRejected {
            continuation,
            refusal: PrescribedRefusal {
                failed_dt: h, cause: PrescribedCause::CurvedSweep, native_rejections,
                original: Fatal::invariant("controlled C2"),
            },
        }
    }

    #[test]
    fn controlled_event_ccd_and_solver_caps_share_one_budget() {
        use super::super::HostAdvanceOutcome as O;
        let mut attempts = vec![];
        let mut finished = 0;
        let run = run_host_attempts(|h, index, token, remaining| {
            attempts.push((h, token, remaining));
            Ok(match index {
                0 => O::KinematicsShortened { actual_h: 0.006, continuation: 7, source: "test" },
                1 => prescribed(0.004, 9, 1), // earlier key than requested
                2 => {
                    let mut result = host_success();
                    result.pcg_success = false;
                    result.retry_reason = REASON_PCG_CAP;
                    O::PcgCap { result, continuation: 11, failed_dt: 0.001 }
                }
                3 => O::Accepted(host_success()),
                _ => panic!("unexpected retry"),
            })
        }, |_| panic!("must consume the continuation exactly once"),
        || { finished += 1; Ok(()) }, 0.008, 1., 4).unwrap();
        assert_eq!(attempts, [(0.008,0,4), (0.006 * 0.99,7,3), (0.002,9,1), (0.0005,11,0)]);
        assert_eq!(run.final_remaining_budget, Some(0));
        assert_eq!(run.retry_count, 3);
        assert_eq!(finished, 1);
    }

    #[test]
    fn controlled_exhaustion_cancels_once_without_losing_the_first_error() {
        use super::super::scene::Fatal;
        for (failed, start, budget) in [(0.004, 0., 0), (0.004, 1e18, 16), (f32::NAN, 0., 16)] {
            let mut cancelled = vec![];
            let mut finished = 0;
            let outcome = run_host_attempts(|_, i, _, _| {
                assert_eq!(i, 0);
                Ok(prescribed(failed, 7, 0))
            }, |token| { cancelled.push(token); Err(Fatal::invariant("cancel failed")) },
            || { finished += 1; Err(Fatal::invariant("finish failed")) }, 0.008, start, budget);
            let err = outcome.err().expect("no viable next step");
            for text in ["controlled C2", "CurvedSweep", "cancel failed", "finish failed"] {
                assert!(err.detail.contains(text), "{}", err.detail);
            }
            assert_eq!(cancelled, [7]);
            assert_eq!(finished, 1);
        }
    }

    #[test] fn host_chart_swing_and_cg_share_one_budget() {
        use super::super::{HostAdvanceOutcome as O,scene::Fatal,step::{ChartHostRefusal,SwingHostRefusal},joints::{test_chart_token,test_swing_token}};
        let mut samples=Vec::new();let mut finished=0;
        let run=run_host_attempts(|h,i,_,_|{samples.push(h);Ok(match i {
            0=>O::ChartPathRejected{refusal:ChartHostRefusal{token:test_chart_token(h),original:Fatal::invariant("chart source"),native_rejections:0},continuation:1},
            1=>O::SwingSampleRejected{refusal:SwingHostRefusal{token:test_swing_token(h),original:Fatal::invariant("swing source"),native_rejections:0},continuation:2},
            2=>{let mut result=host_success();result.newton_progress=false;result.retry_reason=REASON_PCG_CAP;O::PcgCap{result,continuation:3,failed_dt:h}},
            _=>O::Accepted(host_success())
        })},|_|Ok(()),||{finished+=1;Ok(())},0.008,1.,16).unwrap();
        assert_eq!(samples,vec![0.008,0.004,0.002,0.001]);assert_eq!(run.final_remaining_budget,Some(13));assert_eq!(finished,1);
        assert_eq!(run.requested_h,0.001);
    }
    #[test] fn host_chart_and_swing_keep_causes_through_budget_and_cleanup_failure() {
        use super::super::{HostAdvanceOutcome as O,scene::Fatal,step::{ChartHostRefusal,SwingHostRefusal},joints::{test_chart_token,test_swing_token}};
        let error=match run_host_attempts(|h,i,_,_|Ok(if i==0 {
            O::ChartPathRejected{refusal:ChartHostRefusal{token:test_chart_token(h),original:Fatal::invariant("chart original"),native_rejections:0},continuation:1}
        }else {
            O::SwingSampleRejected{refusal:SwingHostRefusal{token:test_swing_token(h),original:Fatal::invariant("swing original"),native_rejections:0},continuation:2}
        }),|_|Err(Fatal::invariant("cancel failure")),||Err(Fatal::invariant("finish failure")),0.008,1.,1){Err(e)=>e,Ok(_)=>panic!("budget exhaustion must fail")};
        assert!(error.detail.contains("chart original"));assert!(error.detail.contains("swing original"));
        assert!(error.detail.contains("CONTINUOUS_SWING_DOMAIN_UNRESOLVED"));assert!(error.detail.contains("cancel failure"));assert!(error.detail.contains("finish failure"));
    }
    #[test] fn host_fem_and_cg_share_budget_with_local_halving() {
        use super::super::HostAdvanceOutcome as O;
        let mut samples=Vec::new();let mut finished=0;
        let run=run_host_attempts(|h,i,_,_|{samples.push(h);Ok(match i {
            0=>host_fem(h,1),
            1=>{let mut r=host_success();r.newton_progress=false;r.retry_reason=REASON_PCG_CAP;O::PcgCap{result:r,continuation:2,failed_dt:h}},
            2=>host_fem(h,3),_=>O::Accepted(host_success())})},|_|Ok(()),||{finished+=1;Ok(())},0.005,1.,16).unwrap();
        assert_eq!(samples,vec![0.005,0.0025,0.00125,0.000625]);assert_eq!(run.requested_h,0.000625);
        assert_eq!(run.final_remaining_budget,Some(13));assert_eq!(finished,1);
        let run=run_host_attempts(|h,i,_,_|Ok(if i==0{host_fem(h,7)}else{O::Accepted(host_success())}),|_|Ok(()),||Ok(()),0.005,1.,16).unwrap();
        assert_eq!(run.requested_h,0.0025);assert_eq!(run.final_remaining_budget,Some(15));
        let run=run_host_attempts(|h,i,_,_|Ok(match i {0=>{let mut r=host_success();r.newton_progress=false;r.retry_reason=REASON_PCG_CAP;O::PcgCap{result:r,continuation:8,failed_dt:h}},1=>host_fem(h,9),_=>O::Accepted(host_success())}),|_|Ok(()),||Ok(()),0.005,1.,16).unwrap();
        assert_eq!(run.requested_h,0.00125);assert_eq!(run.final_remaining_budget,Some(14));
        let run=run_host_attempts(|h,i,_,_|Ok(if i==0{let mut r=host_success();r.newton_progress=false;r.retry_reason=REASON_PCG_CAP;O::PcgCap{result:r,continuation:10,failed_dt:h}}else{O::Accepted(host_success())}),|_|Ok(()),||Ok(()),0.005,1.,16).unwrap();
        assert_eq!(run.requested_h,0.0025);assert_eq!(run.final_remaining_budget,Some(15));
    }
    #[test] fn root_clipped_pcg_and_newton_share_budget_using_actual_dt() {
        use super::super::{HostAdvanceOutcome as O,scene::Fatal,step::NewtonCapHostRefusal};
        let mut requested=Vec::new();
        let run=run_host_attempts(|h,i,_,_|{requested.push(h);Ok(match i {
            0=>{let mut r=host_success();r.pcg_success=false;r.retry_reason=REASON_PCG_CAP;O::PcgCap{result:r,continuation:1,failed_dt:0.003}},
            1=>O::NewtonCapRejected{refusal:NewtonCapHostRefusal{failed_dt:0.001, generation:1,start_bits:1f64.to_bits(),native_rejections:0,step:2048,last_toi:0.00001,original:Fatal::invariant("newton cap")},continuation:2},
            _=>O::Accepted(host_success())
        })},|_|Ok(()),||Ok(()),0.01,1.,16).unwrap();
        assert!(requested[1]<=0.0015 && requested[2]<=0.0005);
        assert_eq!(run.final_remaining_budget,Some(14));
        assert_eq!(run.requested_h,requested[2]);
    }
    #[test] fn save_request_cancels_pending_once_before_next_trial() {
        use super::super::{HostAdvanceOutcome as O,scene::Fatal,step::NewtonCapHostRefusal};
        let mut calls=0;let mut cancelled=0;let mut finished=0;
        let run=run_host_attempts(|h,_,token,_|{calls+=1;Ok(if token==0 {
            O::NewtonCapRejected{refusal:NewtonCapHostRefusal{failed_dt:h,generation:1,start_bits:1f64.to_bits(),native_rejections:0,step:2048,last_toi:0.00001,original:Fatal::invariant("newton cap")},continuation:7}
        } else {O::SaveRequested{continuation:token}})},|token|{assert_eq!(token,7);cancelled+=1;Ok(())},||{finished+=1;Ok(())},0.01,1.,16).unwrap();
        assert!(run.save_requested);assert_eq!((calls,cancelled,finished),(2,1,1));
    }
    #[test] fn host_fem_budget_keeps_original_cause_and_finishes_once() {
        let mut finished=0;let mut cancelled=0;
        let error=match run_host_attempts(|h,_,_,_|Ok(host_fem(h,0)),|_|{cancelled+=1;Ok(())},||{finished+=1;Ok(())},0.005,1.,0){Err(e)=>e,Ok(_)=>panic!("budget must refuse")};
        assert!(error.detail.contains("native fault 259")&&error.detail.contains("FEM_MATERIAL_DOMAIN_UNRESOLVED"));assert_eq!((finished,cancelled),(1,0));
    }
    #[test] fn host_fem_context_survives_callback_cancel_and_cleanup_failures(){
        use super::super::{HostAdvanceOutcome as O,scene::Fatal};
        let err=match run_host_attempts(|h,i,_,_|if i==0{Ok(host_fem(h,3))}else{Err(Fatal::invariant("fresh callback failed"))},|_|Err(Fatal::invariant("cancel failed")),||Err(Fatal::invariant("finish failed")),0.005,1.,16){Err(e)=>e,Ok(_)=>panic!("must refuse")};
        assert!(err.detail.starts_with("fresh callback failed")&&err.detail.contains("cancel failed")&&err.detail.contains("finish failed")&&err.detail.contains("native fault 259"));
        let err=match run_host_attempts(|h,i,_,_|Ok(if i==0{host_fem(h,4)}else{let mut r=host_success();r.newton_progress=false;r.retry_reason=REASON_PCG_CAP;r.retry_iterations=17;r.retry_residual=0.25;O::PcgCap{result:r,continuation:5,failed_dt:h}}),|_|Err(Fatal::invariant("cancel failed")),||Ok(()),0.005,1.,1){Err(e)=>e,Ok(_)=>panic!("must refuse")};
        assert!(err.detail.contains("PCG cap iterations=17")&&err.detail.contains("cancel failed")&&err.detail.contains("native fault 259"));
    }

    fn valid() -> PcgCap {
        PcgCap { iterations: 120, iteration_limit: 120, relative_residual: 0.02, tolerance: 0.005 }
    }

    #[test]
    fn only_consistent_finite_cap_is_retryable() {
        assert!(classify_finite_cap(valid(), [true; 5]));
        let mut c = valid(); c.iterations -= 1;
        assert!(!classify_finite_cap(c, [true; 5]));
        let mut c = valid(); c.relative_residual = f32::NAN;
        assert!(!classify_finite_cap(c, [true; 5]));
        let mut c = valid(); c.relative_residual = c.tolerance;
        assert!(!classify_finite_cap(c, [true; 5]));
        for i in 0..5 {
            let mut gates = [true; 5]; gates[i] = false;
            assert!(!classify_finite_cap(valid(), gates));
        }
    }

    #[test]
    fn candidate_halving_rejects_underflow_and_lost_clock_progress() {
        assert_eq!(next_half_h(0.01, 1.0), Some(0.005));
        assert_eq!(next_half_h(f32::MIN_POSITIVE, 0.0), None);
        assert_eq!(next_half_h(1.0e-10, 1.0e30), None);
        assert_eq!(next_half_h(f32::NAN, 0.0), None);
    }

    #[test]
    fn root_chart_and_cg_share_one_rejection_budget() {
        assert_eq!(remaining_after(16, 3, true), Some(12));
        assert_eq!(remaining_after(16, 16, false), Some(0));
        assert_eq!(remaining_after(16, 16, true), None);
        assert_eq!(remaining_after(0, 0, false), Some(0));
        assert_eq!(remaining_after(0, 0, true), None);
        assert_eq!(remaining_after(u32::MAX, u32::MAX, true), None);
    }

    #[test]
    fn pcg_cap_after_native_contact_subdivision_spends_shared_budget() {
        let mut ops = ClosureRetryAttemptOps::new(
            |h, index, continuation, budget| {
                if index == 0 {
                    assert_eq!(h, 0.008);
                    assert_eq!(continuation, 0);
                    assert_eq!(budget, 4);
                    let result = StepResult {
                        pcg_success: false,
                        retry_reason: REASON_PCG_CAP,
                        retry_rejections: 2,
                        ..host_success()
                    };
                    RetryAttempt {result,continuation:1}
                } else {
                    assert_eq!(index, 1);
                    assert!(h > 0.0 && h <= 0.004);
                    assert_eq!(continuation, 1);
                    assert_eq!(budget, 1);
                    RetryAttempt {result:host_success(),continuation:0}
                }
            },
            |_| panic!("the accepted retry already closed the continuation"),
            || (),
        );
        let run = run_adaptive_attempts(&mut ops, 0.008, 1.0, 4);
        assert!(run.result.success());
        assert_eq!(run.events[0].native_rejections, 2);
        assert_eq!(run.events[0].remaining_budget, 1);
    }

    #[test]
    fn retry_continuation_is_bound_to_one_uncommitted_start() {
        assert!(continuation_matches(7, 7, 1.25, 1.25));
        assert!(!continuation_matches(7, 8, 1.25, 1.25));
        assert!(!continuation_matches(7, 7, 1.25, 1.5));
        assert!(!continuation_matches(0, 0, 1.25, 1.25));
        assert!(!continuation_matches(7, 7, f64::NAN, f64::NAN));
        assert!(may_continue(REASON_PCG_CAP, 15, 16));
        assert!(!may_continue(REASON_PCG_CAP, 16, 16));
        assert!(!may_continue(REASON_UNSUPPORTED, 0, 16));
    }

    #[test]
    fn kinematics_hybrid_retry_halves_after_two_crawls_and_respects_legacy_and_underflow() {
        assert_eq!(parse_kinematics_retry_policy(None), KinematicsRetryPolicy::Hybrid);
        assert_eq!(parse_kinematics_retry_policy(Some("hybrid")), KinematicsRetryPolicy::Hybrid);
        assert_eq!(parse_kinematics_retry_policy(Some("1")), KinematicsRetryPolicy::Hybrid);
        assert_eq!(parse_kinematics_retry_policy(Some("legacy")), KinematicsRetryPolicy::Legacy);
        assert_eq!(parse_kinematics_retry_policy(Some("0")), KinematicsRetryPolicy::Legacy);
        assert_eq!(parse_kinematics_retry_policy(Some("off")), KinematicsRetryPolicy::Legacy);

        // Isolated small cut resets crawl streak and keeps 0.99 * actual_h.
        let mut streak = 0u32;
        let (h1, halved1) = next_kinematics_h(0.01, 0.0031, 6.0, &mut streak, KinematicsRetryPolicy::Hybrid).unwrap();
        assert!(!halved1);
        assert_eq!(streak, 0);
        assert!((h1 - 0.0031 * 0.99).abs() < 1e-8);

        // Repeated high-toi crawl (0.94 -> 0.93 -> 0.92) switches to true halving on 2nd crawl.
        let (h2, halved2) = next_kinematics_h(0.01, 0.0094, 6.0, &mut streak, KinematicsRetryPolicy::Hybrid).unwrap();
        assert!(!halved2);
        assert_eq!(streak, 1);
        assert!((h2 - 0.0094 * 0.99).abs() < 1e-8);

        let (h3, halved3) = next_kinematics_h(h2, h2 * 0.93, 6.0, &mut streak, KinematicsRetryPolicy::Hybrid).unwrap();
        assert!(halved3);
        assert_eq!(streak, 2);
        assert_eq!(h3, h2 * 0.5);

        let (h4, halved4) = next_kinematics_h(h3, h3 * 0.92, 6.0, &mut streak, KinematicsRetryPolicy::Hybrid).unwrap();
        assert!(halved4);
        assert_eq!(streak, 3);
        assert_eq!(h4, h3 * 0.5);

        // Legacy keeps 0.99 * actual_h unconditionally.
        let mut leg_streak = 5u32;
        let (hl, hl_half) = next_kinematics_h(0.01, 0.0094, 6.0, &mut leg_streak, KinematicsRetryPolicy::Legacy).unwrap();
        assert!(!hl_half);
        assert_eq!(leg_streak, 0);
        assert!((hl - 0.0094 * 0.99).abs() < 1e-8);

        // Underflow / lost f64 clock progress fails closed.
        assert_eq!(next_kinematics_h(1.0e-10, 0.9e-10, 1.0e30, &mut streak, KinematicsRetryPolicy::Hybrid), None);
        assert_eq!(next_kinematics_h(0.01, 0.01, 1.0, &mut streak, KinematicsRetryPolicy::Hybrid), None);
        assert_eq!(next_kinematics_h(0.01, f32::NAN, 1.0, &mut streak, KinematicsRetryPolicy::Hybrid), None);
        assert_eq!(next_kinematics_h(f32::MIN_POSITIVE, f32::MIN_POSITIVE * 0.9, 0.0, &mut streak, KinematicsRetryPolicy::Hybrid), None);

        // 16 consecutive 0.94 crawls under Hybrid must shrink by < 1e-4 (vs Legacy ~0.37).
        let mut cur = 0.01_f32;
        let mut s = 0u32;
        for _ in 0..16 {
            cur = next_kinematics_h(cur, cur * 0.94, 6.0, &mut s, KinematicsRetryPolicy::Hybrid).unwrap().0;
        }
        assert!(cur / 0.01 < 1.0e-4, "hybrid did not achieve exponential halving: ratio={}", cur / 0.01);
    }
}


#[cfg(test)]
mod ordinary_tests {
    use super::*;

    fn clean() -> StepResult {
        StepResult {
            ccd_success: true, pcg_success: true, intersection_free: true,
            newton_progress: true, pin_feasible: true, contact_separated: true,
            ..Default::default()
        }
    }

    fn pcg() -> StepResult {
        StepResult { pcg_success: false, retry_reason: REASON_PCG_CAP,
            retry_iterations: 12, retry_residual: 0.25, ..clean() }
    }

    fn newton() -> StepResult {
        StepResult { newton_progress: false, retry_reason: REASON_ORDINARY_NEWTON_CAP,
            retry_iterations: 4, ..clean() }
    }

    #[test]
    fn ordinary_requires_an_explicit_typed_numeric_refusal_and_other_gates() {
        assert!(ordinary_retryable(&pcg()));
        assert!(ordinary_retryable(&newton()));
        assert!(!ordinary_retryable(&clean()));
        assert!(!ordinary_retryable(&StepResult { retry_reason: REASON_NONE, ..newton() }));
        assert!(!ordinary_retryable(&StepResult { retry_reason: REASON_UNSUPPORTED, ..pcg() }));
        assert!(!ordinary_retryable(&StepResult { retry_residual: f32::NAN, ..pcg() }));
        assert!(!ordinary_retryable(&StepResult { retry_iterations: 0, ..pcg() }));
        assert!(!ordinary_retryable(&StepResult { ccd_success: false, ..pcg() }));
        assert!(!ordinary_retryable(&StepResult { intersection_free: false, ..newton() }));
        assert!(!ordinary_retryable(&StepResult { contact_separated: false, ..newton() }));
        assert!(!ordinary_retryable(&StepResult { pin_feasible: false, ..newton() }));
    }

    #[derive(Default)]
    struct Script {
        replies: std::collections::VecDeque<RetryAttempt>,
        calls: Vec<(f32, u32, u64, u32)>,
        cancelled: Vec<u64>,
        finished: usize,
    }
    impl RetryAttemptOps for Script {
        fn prepare_and_advance(&mut self, h: f32, i: u32, token: u64, budget: u32) -> RetryAttempt {
            self.calls.push((h, i, token, budget));
            self.replies.pop_front().expect("unexpected ordinary attempt")
        }
        fn cancel(&mut self, token: u64) { self.cancelled.push(token); }
        fn finish(&mut self) { self.finished += 1; }
    }

    #[test]
    fn two_typed_failures_share_one_bound_and_start_from_nominal() {
        let mut ops = Script::default();
        ops.replies.extend([
            RetryAttempt { result: pcg(), continuation: 7 },
            RetryAttempt { result: newton(), continuation: 7 },
            RetryAttempt { result: StepResult { time: 2.0625, ..clean() }, continuation: 0 },
        ]);
        let run = run_ordinary_attempts(&mut ops, 0.25, 2.0);
        assert_eq!(ops.calls, [(0.25, 0, 0, 4), (0.125, 1, 7, 3), (0.0625, 2, 7, 2)]);
        assert!(ops.cancelled.is_empty());
        assert_eq!(ops.finished, 1);
        assert_eq!(run.retry_count, 2);
        assert_eq!(run.result.time, 2.0625);
        assert!(run.result.success());
    }

    #[test]
    fn absent_token_exhaustion_or_clock_underflow_never_retries() {
        for (start, token, already_spent) in [(1.0, 0, 0), (1.0, 9, 4), (1.0e100, 9, 0)] {
            let mut ops = Script::default();
            ops.replies.push_back(RetryAttempt {
                result: StepResult { retry_rejections: already_spent, ..newton() },
                continuation: token,
            });
            let run = run_ordinary_attempts(&mut ops, 0.25, start);
            assert_eq!(run.retry_count, 0);
            assert!(!run.result.success());
            assert_eq!(ops.calls.len(), 1);
            assert_eq!(ops.cancelled, if token == 0 { vec![] } else { vec![token] });
            assert_eq!(ops.finished, 1);
        }
    }
}
