//! Per-trial CCD pressure witnesses. Search and rigid projection are distinct
//! motions. A block on one path cannot erase evidence from the other.
type BodyPair = (u32, u32);

#[derive(Clone, Copy)]
struct Sample {
    pair: BodyPair,
    iteration: u32,
    progress: f64,
    count: u32,
}

#[derive(Default)]
pub(super) struct Streaks {
    mesh: Option<Sample>,
    rigidify: Option<Sample>,
    selected: Option<u32>,
}

impl Streaks {
    /// Called only after the replay found one body pair and the policy
    /// admitted it. Search runs before projection. Once one of them has
    /// qualified, no later sweep can replace its choice in this iteration.
    pub(super) fn observe(
        &mut self,
        source: &str,
        pair: BodyPair,
        iteration: u32,
        progress: f64,
        at_limit: bool,
    ) -> bool {
        self.with_interval(source,pair,iteration,progress,at_limit,32,0.05)
    }
    pub(super) fn early(&mut self, source: &str, pair: BodyPair, iteration: u32, progress: f64) -> bool {
        self.with_interval(source,pair,iteration,progress,false,8,0.015)
    }
    fn with_interval(&mut self, source:&str, pair: BodyPair, iteration:u32, progress:f64,
        at_limit:bool, interval:u32, max_progress:f64) -> bool {
        if self.selected == Some(iteration) || !progress.is_finite() {
            return false;
        }
        let slot = match source {
            "newton_mesh" => &mut self.mesh,
            "newton_rigidify" => &mut self.rigidify,
            _ => return false,
        };
        let count = match *slot {
            Some(old) if old.iteration == iteration => return false,
            Some(old)
                if old.pair == pair
                    && (old.iteration.checked_add(interval) == Some(iteration)
                        || (at_limit
                            && iteration > old.iteration
                            && iteration - old.iteration <= interval))
                    && progress >= old.progress
                    && progress - old.progress < max_progress =>
            {
                old.count.saturating_add(1)
            }
            _ => 1,
        };
        *slot = Some(Sample {
            pair,
            iteration,
            progress,
            count,
        });
        // An iteration cap, including a user-configured low cap, says
        // nothing about which contact is responsible for the failure.
        if count >= 3 {
            self.selected = Some(iteration);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_pressure_from_the_two_jaws() {
        let mut h = Streaks::default();
        let search = (46, 559);
        let projection = (557, 559);
        // Captured order at t=4.468099936 s. Both controls squeeze the
        // same sleeve. Replaying one path must not reset the other.
        assert!(!h.observe("newton_mesh", search, 64, 0.002, false));
        assert!(!h.observe("newton_mesh", search, 96, 0.003, false));
        assert!(!h.observe("newton_rigidify", projection, 96, 0.003, false));
        assert!(h.observe("newton_mesh", search, 128, 0.004, false));
        assert!(!h.observe("newton_rigidify", projection, 128, 0.004, false));
    }

    #[test]
    fn projection_alone_can_qualify_but_duplicate_samples_cannot() {
        let mut h = Streaks::default();
        for i in [64, 96] {
            assert!(!h.observe("newton_rigidify", (3, 5), i, 0.0, false));
            assert!(!h.observe("newton_rigidify", (3, 5), i, 0.0, false));
            assert!(!h.observe("newton_mesh", (3, i), i, 0.0, false));
        }
        assert!(h.observe("newton_rigidify", (3, 5), 128, 0.01, false));
    }

    #[test]
    fn a_gap_progress_or_new_pair_breaks_a_streak() {
        let mut h = Streaks::default();
        for (i, p, f) in [
            (64, 7, 0.0),
            (96, 7, 0.01),
            (128, 7, 0.2),
            (160, 7, 0.201),
            (224, 7, 0.202),
            (256, 8, 0.203),
            (288, 7, 0.204),
        ] {
            assert!(!h.observe("newton_mesh", (3, p), i, f, false));
        }
        assert!(!h.observe("unknown", (3, 7), 2047, 0.3, true));
        assert!(!h.observe("newton_mesh", (3, 7), 2047, 0.3, true));
        assert!(!h.observe("newton_rigidify", (8, 9), 2047, 0.3, true));
    }

    #[test]
    fn a_cap_must_confirm_an_existing_streak() {
        let mut h = Streaks::default();
        assert!(!h.observe("newton_mesh", (1, 9), 64, 0.1, false));
        assert!(!h.observe("newton_mesh", (1, 9), 96, 0.11, false));
        assert!(h.observe("newton_mesh", (1, 9), 127, 0.12, true));
        assert!(!h.observe("newton_rigidify", (2, 9), 127, 0.12, true));
    }
}
