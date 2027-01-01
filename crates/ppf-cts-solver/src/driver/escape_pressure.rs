//! Per-trial CCD pressure witnesses. Search and rigid projection are distinct
//! motions. A block on one path cannot erase evidence from the other.
type BodyPair = (u32, u32);

fn local_early_requested(value:Option<&std::ffi::OsStr>)->bool {
    value==Some(std::ffi::OsStr::new("1"))
}

/// Independent consecutive search-sweep evidence, local to one trial.
#[derive(Default)]
pub(super) struct LocalEarly {
    first: Option<(u32, BodyPair, f64, f32)>,
    second: Option<(u32, BodyPair, f64, f32)>,
}

impl LocalEarly {
    pub(super) fn unique(primary:BodyPair, toi:f32, hits:&[(BodyPair,f32)]) -> bool {
        hits.iter().any(|&(p,t)|p==primary && t.to_bits()==toi.to_bits())
            && !hits.iter().any(|&(p,t)|p!=primary && t>=toi && t<=2.0*toi)
    }
    pub(super) fn enabled() -> bool {
        static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *VALUE.get_or_init(|| local_early_requested(std::env::var_os("PPF_ESCAPE_RIGID_EARLY_LOCAL").as_deref()))
    }
    pub(super) fn trace() -> bool {
        static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *VALUE.get_or_init(|| std::env::var_os("PPF_ESCAPE_RIGID_EARLY_TRACE").as_deref() == Some(std::ffi::OsStr::new("1")))
    }
    pub(super) fn wants_odd(&self, step: u32) -> bool {
        step % 2 == 1 && self.second.is_none() && self.first.is_some_and(|s| s.0.checked_add(1)==Some(step))
    }
    pub(super) fn clear(&mut self) { self.first=None; self.second=None; }
    pub(super) fn expire(&mut self, step:u32) {
        if self.second.or(self.first).is_some_and(|s| s.0.checked_add(1).is_none_or(|next| next < step)) { self.clear(); }
    }
    pub(super) fn observe(&mut self, step:u32, pair:BodyPair, progress:f64, toi:f32, eligible:bool, unique:bool) -> bool {
        if !eligible || !unique || !progress.is_finite() || !(0.0..0.25).contains(&progress)
            || !toi.is_finite() || !(toi > 0.0 && toi < 0.0005) {
            self.clear(); return false;
        }
        if let Some(first)=self.first {
            let last=self.second.unwrap_or(first);
            if last.0.checked_add(1)!=Some(step) || last.1!=pair || progress<last.2
                || progress-first.2>=0.002 || toi>last.3*1.05 {
                self.clear(); return false;
            }
        } else if step<4 || step%2!=0 { return false; }
        let sample=(step,pair,progress,toi);
        if self.first.is_none() {self.first=Some(sample); false}
        else if self.second.is_none() {self.second=Some(sample); false}
        else {self.clear(); true}
    }
}

/// Lives only inside one Newton trial. A query witness is a cut of that
/// query's own sweep. It cannot itself request a restart of the solve.
#[derive(Default)]
pub(super) struct MeshBatch {
    votes: Vec<(Sample, f32)>,
    last: Option<u32>,
}

impl MeshBatch {
    pub(super) fn enabled() -> bool {
        static ON:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        *ON.get_or_init(||std::env::var_os("PPF_ESCAPE_RIGID_BATCH").is_some_and(|s|s=="1"))
    }

    pub(super) fn sampling(step:u32, progress:f64, winner:f32)->bool {
        step>=4 && step%2==0 && (0.0..0.25).contains(&progress)
            && winner>0.0 && winner<0.001
    }

    /// Incoming hits are sorted by raw TOI, then canonical pair. Each slot
    /// is certified in the same mesh sweep, independently of the winner.
    pub(super) fn observe(&mut self,step:u32,progress:f64,winner:f32,
        primary:BodyPair,hits:&[(BodyPair,f32)],mut eligible:impl FnMut(BodyPair)->bool) {
        if self.last==Some(step) {return;}
        if !Self::sampling(step,progress,winner)
            || !hits.iter().any(|&(p,t)| p==primary && t.to_bits()==winner.to_bits())
            || !eligible(primary) {
            self.votes.clear(); self.last=None; return;
        }
        if self.last.and_then(|v|v.checked_add(2))!=Some(step) {self.votes.clear();}
        self.last=Some(step);
        for &(pair,toi) in hits.iter().take(8) {
            if pair.0>=pair.1 || !(toi>=winner && toi<=2.0*winner && toi<0.001)
                || !eligible(pair) {continue;}
            if let Some((prev,old_toi))=self.votes.iter_mut().find(|(s,_)|s.pair==pair) {
                if prev.iteration==step {continue;}
                let count=if progress>=prev.progress && progress-prev.progress<0.002 {
                    prev.count.saturating_add(1)
                } else {1};
                *prev=Sample{pair,iteration:step,progress,count};
                *old_toi=toi;
            } else {
                self.votes.push((Sample{pair,iteration:step,progress,count:1},toi));
            }
        }
        self.votes.retain(|(s,_)|s.iteration==step);
    }

    /// The ordinary, independent global detector has already decided to
    /// reject *this* trial. Never use a stale or alternate-source winner.
    pub(super) fn extras(&self,step:u32,winner:f32,primary:BodyPair)->Vec<(BodyPair,f32)> {
        if self.last!=Some(step) || !self.votes.iter().any(|(s,t)|s.pair==primary
            && s.count>=3 && s.iteration==step && t.to_bits()==winner.to_bits()) {
            return Vec::new();
        }
        let mut out:Vec<_>=self.votes.iter().filter(|(s,_)|
            s.count>=3 && s.iteration==step && s.pair!=primary).map(|(s,t)|(s.pair,*t)).collect();
        out.sort_unstable_by(|a,b|a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        out.truncate(3);
        out
    }
}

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
    pub(super) fn after_release(&mut self, source: &str, pair: BodyPair, iteration: u32, progress: f64) -> bool {
        self.with_interval(source, pair, iteration, progress, false, 4, 0.0075)
    }
    pub(super) fn early_mesh_pressure(&mut self, source: &str, pair: BodyPair, iteration: u32, progress: f64) -> bool {
        if source != "newton_mesh" { return false; }
        self.with_interval(source, pair, iteration, progress, false, 2, 0.002)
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
    #[test]
    fn local_early_switch_requires_exact_one() {
        use std::ffi::OsStr;
        assert!(!super::local_early_requested(None));
        for value in ["", "0", "01", "true", " 1", "1 "] {
            assert!(!super::local_early_requested(Some(OsStr::new(value))));
        }
        assert!(super::local_early_requested(Some(OsStr::new("1"))));
    }
    use super::*;

    #[test]
    fn local_early_requires_independent_tight_nonrecovering_unique_hits() {
        assert!(!LocalEarly::unique((1,2),0.0002,&[((1,2),0.0002),((1,3),0.0003)]));
        assert!(!LocalEarly::unique((1,2),0.0002,&[((1,3),0.0003)]));
        assert!(LocalEarly::unique((1,2),0.0002,&[((1,2),0.0002)]));
        let mut s=LocalEarly::default();
        for (i,t) in [(4,0.0006918),(5,0.0004099),(6,0.0004788)] {
            assert!(!s.observe(i,(1,2),0.001,t,true,true));
        }
        let mut s=LocalEarly::default();
        for (i,t) in [(4,0.0002874),(5,0.0001493),(6,0.0003363)] {
            assert!(!s.observe(i,(1,2),0.001,t,true,true));
        }
        let mut s=LocalEarly::default();
        assert!(!s.observe(4,(1,2),0.001,0.0003,true,true));
        assert!(s.wants_odd(5));
        assert!(!s.observe(5,(1,2),0.0011,0.0002,true,true));
        assert!(s.observe(6,(1,2),0.0012,0.00019,true,true));
        for (eligible,unique,pair,step,progress,toi) in [
            (false,true,(1,2),5,0.0011,0.0002),
            (true,false,(1,2),5,0.0011,0.0002),
            (true,true,(1,3),5,0.0011,0.0002),
            (true,true,(1,2),6,0.0011,0.0002),
            (true,true,(1,2),5,0.0031,0.0002),
            (true,true,(1,2),5,0.0011,0.0004),
        ] {
            let mut s=LocalEarly::default();
            assert!(!s.observe(4,(1,2),0.001,0.0003,true,true));
            assert!(!s.observe(step,pair,progress,toi,eligible,unique));
            assert!(!s.observe(6,(1,2),0.0012,0.00019,true,true));
        }
    }

    #[test]
    fn rigid_batch_three_independent_query_wins_and_global_trigger() {
        let mut b=MeshBatch::default();
        let main=(1,4);
        let hits=[(main,0.0001),((1,5),0.00011),((1,5),0.00012),((2,5),0.00013),
            ((2,6),0.00014),((2,7),0.00015),((1,2),0.0001),((3,8),f32::NAN)];
        for step in [4,6,8] {
            for _ in 0..2 {b.observe(step,0.1,0.0001,main,&hits,|p|p!=(1,2));}
            if step<8 {assert!(b.extras(step,0.0001,main).is_empty());}
        }
        assert_eq!(b.extras(8,0.0001,main),vec![((1,5),0.00011),((2,5),0.00013),((2,6),0.00014)]);
        assert!(b.extras(10,0.0001,main).is_empty());
        assert!(b.extras(8,0.0002,main).is_empty());
        b.observe(12,0.1,0.0001,main,&hits,|_|true);
        assert!(b.extras(12,0.0001,main).is_empty());
    }

    #[test]
    fn rigid_batch_missing_witness_forbidden_pair_and_progress_break_streaks() {
        let main=(1,4);
        let other=(2,7);
        let hits=[(main,0.0001),(other,0.0002)];
        for case in 0..8 {
            let mut b=MeshBatch::default();
            for step in [4,6,8] {
                let bad=step==6;
                let mut h=hits;
                if bad {match case {
                    0=>h[1].1=0.001, 1=>h[1].1=0.0, 2=>h[0].0=(1,6),
                    3=>h[1].0=(2,8), 4=>h[1].1=f32::INFINITY, 7=>h[1].1=0.000201, _=>()
                }}
                b.observe(step,if bad && case==5 {0.125} else {0.1},0.0001,main,
                    &h,|p|!(bad && case==6 && p==other));
            }
            assert!(b.extras(8,0.0001,main).is_empty());
        }
    }

    #[test]
    fn experimental_rigid_pressure_requires_three_consecutive_independent_samples() {
        let mut h=Streaks::default();
        assert!(!h.early_mesh_pressure("newton_mesh",(1,2),4,0.0));
        assert!(!h.early_mesh_pressure("newton_mesh",(1,2),4,0.0));
        assert!(!h.early_mesh_pressure("newton_rigidify",(1,2),6,0.001));
        assert!(!h.early_mesh_pressure("newton_mesh",(1,2),6,0.001));
        assert!(h.early_mesh_pressure("newton_mesh",(1,2),8,0.002));
        let mut h=Streaks::default();
        for (step,pair,progress) in [(4,(1,2),0.0),(6,(1,3),0.001),
            (8,(1,2),0.002),(12,(1,2),0.0),(14,(1,2),0.002),
            (16,(1,2),0.001)] {
            assert!(!h.early_mesh_pressure("newton_mesh",pair,step,progress));
        }
        assert!(!h.early_mesh_pressure("newton_mesh",(1,2),18,f64::NAN));
    }

    #[test]
    fn after_release_requires_three_independent_slow_samples() {
        let mut h = Streaks::default();
        assert!(!h.after_release("newton_mesh", (1, 2), 4, 0.001));
        assert!(!h.after_release("newton_mesh", (1, 2), 4, 0.001));
        assert!(!h.after_release("newton_rigidify", (1, 2), 8, 0.002));
        assert!(!h.after_release("newton_mesh", (1, 2), 8, 0.002));
        assert!(h.after_release("newton_mesh", (1, 2), 12, 0.003));

        let mut changed = Streaks::default();
        for (step, pair, progress) in [(4, (1, 2), 0.0), (8, (1, 3), 0.001),
            (12, (1, 2), 0.002), (16, (1, 2), 0.010), (20, (1, 2), 0.011)] {
            assert!(!changed.after_release("newton_mesh", pair, step, progress));
        }
        assert!(!changed.after_release("unknown", (1, 2), 24, 0.012));
    }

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
