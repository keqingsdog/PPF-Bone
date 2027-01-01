//! Additional evidence for a rigid body pinched by two different drivers.
//! The usual three-in-a-row rule remains the primary test. A CUDA traversal
//! may alternate the winning side by a few ulps at each pressure sample.

type Pair = (u32, u32);

#[derive(Default)]
pub(super) struct Alternation {
    search: Vec<Hit>,
    projection: Vec<Hit>,
}

#[derive(Copy, Clone)]
struct Hit {
    moving: u32,
    anchor: u32,
    iteration: u32,
    progress: f64,
}

impl Alternation {
    // No unresolved or unpermitted witness is ever fed into this history.
    // A skipped slot breaks continuity, even if a later replay succeeds.
    pub(super) fn sample(
        &mut self,
        source: &str,
        moving: u32,
        anchor: u32,
        iteration: u32,
        progress: f64,
        toi: f32,
        at_limit: bool,
    ) -> Option<Pair> {
        let h = match source {
            "newton_mesh" => &mut self.search,
            "newton_rigidify" => &mut self.projection,
            _ => return None,
        };
        if !(0.0..0.001).contains(&toi) || !(0.0..0.5).contains(&progress) || moving == anchor {
            h.clear();
            return None;
        }
        if let Some(last) = h.last() {
            if last.iteration >= iteration {
                return None;
            }
            let gap = iteration - last.iteration;
            if moving != last.moving
                || progress < last.progress
                || !(gap == 32 || (at_limit && gap < 32))
            {
                h.clear();
            }
        }
        if h.len() == 5 {
            h.remove(0);
        }
        h.push(Hit {
            moving,
            anchor,
            iteration,
            progress,
        });
        // Three independent observations of this exact pair, and at least
        // one of the opposing pair. Demand less than 1% progress across the
        // entire interval, not merely between two neighbouring observations.
        if h.len() < 4
            || iteration - h[0].iteration < 64
            || progress - h[0].progress >= 0.01
            || h.iter().filter(|v| v.anchor == anchor).count() < 3
        {
            return None;
        }
        let other = h.iter().find(|v| v.anchor != anchor)?.anchor;
        h.iter()
            .all(|v| v.anchor == anchor || v.anchor == other)
            .then_some((moving, other))
    }
}

pub(super) fn opposed(a: [f64; 3], b: [f64; 3]) -> bool {
    // The hull separation routine returns unit vectors pointing from the
    // common body to each driver. Contacts on the same side do not qualify.
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    dot.is_finite() && dot <= -0.8
}

#[cfg(test)]
mod tests {
    use super::*;
    const M: &str = "newton_mesh";
    const R: &str = "newton_rigidify";
    fn hit(w: &mut Alternation, step: u32, anchor: u32) -> Option<Pair> {
        w.sample(M, 0, anchor, step, 0.15, 0.00005, false)
    }
    #[test]
    fn alternating_jaws_need_three_hits_on_one_side() {
        let mut w = Alternation::default();
        for (i, a) in [(64, 1), (96, 2), (128, 1), (160, 2)] {
            assert_eq!(hit(&mut w, i, a), None);
        }
        assert_eq!(hit(&mut w, 192, 1), Some((0, 2)));
    }
    #[test]
    fn missing_duplicate_wrong_body_and_cross_sweep_do_not_vote() {
        let mut w = Alternation::default();
        for (i, a) in [(64, 1), (96, 2), (128, 1), (128, 1), (192, 1)] {
            assert!(hit(&mut w, i, a).is_none());
        }
        assert!(w.sample(R, 0, 2, 224, 0.15, 0.00005, false).is_none());
        assert!(w.sample(M, 3, 2, 224, 0.15, 0.00005, false).is_none());
        assert!(hit(&mut w, 256, 1).is_none());
    }
    #[test]
    fn advancing_and_single_driver_do_not_trigger_extra_path() {
        let mut w = Alternation::default();
        for i in [64, 96, 128, 160, 192] {
            assert!(hit(&mut w, i, 1).is_none());
        }
        assert!(w.sample(M, 0, 2, 224, 0.18, 0.00005, false).is_none());
        assert!(w.sample(M, 0, 1, 255, 0.18, 0.00005, true).is_none());
        assert!(!opposed([1., 0., 0.], [0., 1., 0.]));
        assert!(!opposed([1., 0., 0.], [f64::NAN, 0., 0.]));
        assert!(opposed([1., 0., 0.], [-1., 0., 0.]));
    }
}
