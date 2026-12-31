//! Detect a sustained CCD-limited pending mesh step. This decides only when to
//! enter the existing final B3 path; it grants no collision exclusion.
const LIMIT: u32 = 32;
const MAX_TOI: f32 = 0.005;
const MAX_PROGRESS_PER_32: f64 = 0.0125;

#[allow(clippy::too_many_arguments)]
pub(super) fn eligible(finish_priority: bool, local_enabled: bool, ordinary_mesh: bool,
    static_mesh: bool, preserve_host_pins: bool, preserve_root: bool,
    pending: bool, progress_ready: bool, mesh_only_cut: bool) -> bool {
    finish_priority && local_enabled && ordinary_mesh && static_mesh && preserve_host_pins
        && !preserve_root && pending && progress_ready && mesh_only_cut
}

#[inline]
pub(super) fn commit_path_allowed(base: bool, commit_shortened_enabled: impl FnOnce() -> bool) -> bool {
    base && !commit_shortened_enabled()
}

#[derive(Default)]
pub(super) struct Stall {
    count: u32,
    first_progress: f64,
    last_progress: f64,
    last_step: u32,
}

impl Stall {
    /// Called every ordinary Newton iteration, including when the caller's
    /// eligibility is false. A single interruption clears the evidence.
    pub(super) fn observe(&mut self, active: bool, step: u32, progress: f64, toi: f32) -> bool {
        if !active || !(0.5..0.99).contains(&progress)
            || !toi.is_finite() || !(0.0..MAX_TOI).contains(&toi) || toi == 0.0 {
            *self = Self::default();
            return false;
        }
        let sequential = self.count > 0 && self.last_step.checked_add(1) == Some(step);
        let advanced = progress - self.first_progress;
        let allowed = MAX_PROGRESS_PER_32 * f64::from(self.count) / 32.0;
        if !sequential || progress < self.last_progress || advanced < 0.0 || advanced >= allowed {
            *self = Self { count: 1, first_progress: progress, last_progress: progress, last_step: step };
            return false;
        }
        self.count = self.count.saturating_add(1);
        self.last_progress = progress;
        self.last_step = step;
        self.count >= LIMIT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gate_excludes_strict_rigid_other_boundaries_and_unready_steps() {
        let flags = [true, true, true, true, true, false, true, true, true];
        let call = |f: [bool; 9]| eligible(f[0],f[1],f[2],f[3],f[4],f[5],f[6],f[7],f[8]);
        assert!(call(flags));
        for i in 0..flags.len() {
            let mut changed=flags; changed[i]=!changed[i];
            assert!(!call(changed),"unexpectedly eligible after toggle {i}");
        }
    }
    #[test]
    fn never_reads_override_unless_other_conditions_match_and_refuses_commit_path() {
        let mut calls=0;
        assert!(!commit_path_allowed(false, || {calls+=1; false}));
        assert_eq!(calls,0);
        assert!(!commit_path_allowed(true, || {calls+=1; true}));
        assert_eq!(calls,1);
        assert!(commit_path_allowed(true, || {calls+=1; false}));
        assert_eq!(calls,2);
    }
    #[test]
    fn high_progress_slow_pending_triggers_only_after_32_steps() {
        let mut s=Stall::default();
        for i in 0..31 { assert!(!s.observe(true,32+i,0.782+f64::from(i)*0.0002,0.0008)); }
        assert!(s.observe(true,63,0.782+31.0*0.0002,0.0008));
    }
    #[test]
    fn any_one_step_interruption_discards_evidence() {
        for interrupted in [0,1,2,3,4,5] {
            let mut s=Stall::default();
            for i in 0..31 { assert!(!s.observe(true,32+i,0.78+f64::from(i)*0.0001,0.001)); }
            match interrupted {
                0 => assert!(!s.observe(false,63,0.7831,0.001)),
                1 => assert!(!s.observe(true,63,0.7831,0.005)),
                2 => assert!(!s.observe(true,63,0.7831,f32::NAN)),
                3 => assert!(!s.observe(true,64,0.7831,0.001)),
                4 => assert!(!s.observe(true,63,0.81,0.001)),
                _ => assert!(!s.observe(true,63,0.49,0.001)),
            }
            assert!(!s.observe(true,65,0.811,0.001));
        }
    }
    #[test]
    fn excludes_fast_progress_boundary_sliver_and_nonfinite() {
        let mut s=Stall::default();
        for i in 0..100 { assert!(!s.observe(true,32+i,0.5+f64::from(i)*0.001,0.001)); }
        for i in 0..100 { assert!(!s.observe(true,132+i,0.99,0.001)); }
        assert!(!s.observe(true,232,f64::NAN,0.001));
        assert!(!s.observe(true,233,0.8,0.0));
        assert!(!s.observe(true,234,0.8,-0.001));
    }
}
