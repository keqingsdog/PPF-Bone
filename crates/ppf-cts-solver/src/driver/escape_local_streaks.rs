//! Short per-source witnesses for opt-in local recovery only.
type Key = (u32, u32, bool);
type Owners = (Key, Key);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source { Mesh, Rigidify }

#[derive(Default)]
pub(super) struct MixedPressure { vote: Option<MixedVote>, finished: bool }
struct MixedVote {
    owners: Owners,
    a: Vec<u32>,
    b: Vec<u32>,
    step:u32,
    progress:f64,
    count:u32,
}

pub(super) fn mixed_capture(enabled:bool,pending:bool,scoped:bool,finish:bool,step:u32,progress:f64)->bool {
    enabled && !pending && !scoped && finish && matches!(step,8|16|24)
        && progress.is_finite() && (0.0..0.5).contains(&progress)
}
pub(super) fn mixed_sample(enabled:bool,pending:bool,scoped:bool,finish:bool,
    step:u32,progress:f64,toi:f32,source:Source)->bool {
    mixed_capture(enabled,pending,scoped,finish,step,progress)
        && source==Source::Mesh && toi.is_finite() && toi>0.0 && toi<0.0005
}
impl MixedPressure {
    pub(super) fn permits_step(&self,step:u32)->bool {
        if self.finished {return false;}
        match step {
            8=>self.vote.is_none(),
            16|24=>self.vote.as_ref().is_some_and(|v|v.step.checked_add(8)==Some(step)),
            _=>false,
        }
    }
    pub(super) fn observe(&mut self,eligible:bool,source:Source,owners:Owners,
        a:&[u32],b:&[u32],step:u32,progress:f64,toi:f32)->u32 {
        if self.finished {return 0;}
        if source!=Source::Mesh {self.finished=true;self.vote=None;return 0;}
        if self.vote.as_ref().is_some_and(|v|v.step==step) {return 0;}
        if !eligible || !mixed_sample(true,false,false,true,step,progress,toi,source)
            || owners.0==owners.1 || a.is_empty() || b.is_empty() {
            self.finished=true;self.vote=None;return 0;
        }
        if step==8 {
            self.vote=Some(MixedVote {owners,a:a.to_vec(),b:b.to_vec(),step,progress,count:1});
            return 1;
        }
        let Some(v)=self.vote.as_mut() else { self.finished=true;return 0; };
        if v.step.checked_add(8)!=Some(step) || v.owners!=owners || progress<v.progress
            || progress-v.progress>=0.002 {
            self.finished=true;self.vote=None;return 0;
        }
        v.a.retain(|id|a.contains(id));v.b.retain(|id|b.contains(id));
        if v.a.is_empty() || v.b.is_empty() {self.finished=true;self.vote=None;return 0;}
        v.step=step;v.progress=progress;v.count+=1;
        let result=v.count;
        if result>=3 {self.finished=true;}
        result
    }
}

#[derive(Clone, Copy)]
struct Vote {
    owners: Owners,
    subject: Option<Key>,
    first_step: u32,
    first_progress: f64,
    step: u32,
    progress: f64,
    count: u32,
}

#[derive(Default)]
pub(super) struct Tracker {
    mesh: [Option<Vote>; 2],
    rigidify: [Option<Vote>; 2],
    last_step: Option<u32>,
}

fn slow(from: f64, to: f64, steps: u32) -> bool {
    steps > 0 && from.is_finite() && to.is_finite() && to >= from
        && to - from < 0.0125 * f64::from(steps) / 32.0
}

pub(super) fn capture_extra(tracker: &Tracker, enabled: bool, pending: bool,
    step: u32, progress: f64, finish_priority: bool) -> bool {
    finish_priority && enabled && !pending && (0.0..0.50).contains(&progress)
        && tracker.capture_extra(step)
        && (tracker.sample_extra(Source::Mesh, step, progress)
            || tracker.sample_extra(Source::Rigidify, step, progress))
}

pub(super) fn sample(tracker: &Tracker, enabled: bool, pending: bool, step: u32,
    cap: u32, progress: f64, toi: f32, source: Source, finish_priority: bool) -> bool {
    enabled && !pending && step >= 32
        && (step % 32 == 0 || (cap > 0 && step.saturating_add(1) >= cap)
            || (finish_priority && tracker.sample_extra(source, step, progress)))
        && (0.0..0.50).contains(&progress) && (0.0..0.015).contains(&toi)
}

impl Tracker {
    fn slots(&self, source: Source) -> &[Option<Vote>; 2] {
        match source { Source::Mesh => &self.mesh, Source::Rigidify => &self.rigidify }
    }
    fn slots_mut(&mut self, source: Source) -> &mut [Option<Vote>; 2] {
        match source { Source::Mesh => &mut self.mesh, Source::Rigidify => &mut self.rigidify }
    }
    pub(super) fn capture_extra(&self, step: u32) -> bool {
        step >= 32 && step % 16 == 0 && self.mesh.iter().chain(self.rigidify.iter()).flatten()
            .any(|v| step.checked_sub(v.step).is_some_and(|gap| (16..=32).contains(&gap)))
    }
    pub(super) fn sample_extra(&self, source: Source, step: u32, progress: f64) -> bool {
        step >= 32 && step % 16 == 0 && self.slots(source).iter().flatten().any(|v|
            step.checked_sub(v.step).is_some_and(|gap| (16..=32).contains(&gap)
                && slow(v.progress, progress, gap)))
    }
    pub(super) fn observe(&mut self, source: Source, owners: Owners, subject: Option<Key>,
        step: u32, progress: f64) -> u32 {
        if !progress.is_finite() || self.last_step == Some(step) { return 0; }
        self.last_step = Some(step);
        let slots = self.slots_mut(source);
        for slot in slots.iter_mut() {
            if slot.is_some_and(|v| step <= v.step || step - v.step > 32
                || !slow(v.progress, progress, step - v.step)
                || !slow(v.first_progress, progress, step - v.first_step)) {
                *slot = None;
            }
        }
        let found = slots.iter().position(|s| s.is_some_and(|v| v.owners == owners));
        if let Some(index) = found {
            let v = slots[index].as_mut().unwrap();
            v.step = step; v.progress = progress; v.count = v.count.saturating_add(1);
            return v.count;
        }
        // A second blocker is allowed only for the same explicitly identified
        // movable subject. No second lane for ambiguous or self contact.
        if slots.iter().flatten().any(|v| subject.is_none() || v.subject != subject) {
            *slots = [None, None];
        }
        let index = slots.iter().position(Option::is_none).unwrap_or_else(|| {
            if slots[0].unwrap().step <= slots[1].unwrap().step { 0 } else { 1 }
        });
        slots[index] = Some(Vote { owners, subject, first_step: step, first_progress: progress,
            step, progress, count: 1 });
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair(a:u32,b:u32)->Owners { ((a,0,false),(b,0,false)) }
    fn subject(i:u32)->Option<Key> { Some((i,0,false)) }
    #[test]
    fn mixed_pressure_requires_three_consecutive_matching_local_samples() {
        let mut m=MixedPressure::default();let k=pair(1,2);
        assert!(m.permits_step(8));assert!(!m.permits_step(16));
        assert_eq!(m.observe(true,Source::Mesh,k,&[1,2],&[4,5],8,0.1,0.0001),1);
        assert!(!m.permits_step(8));assert!(m.permits_step(16));assert!(!m.permits_step(24));
        assert_eq!(m.observe(true,Source::Mesh,k,&[1],&[4],8,0.1,0.0001),0);
        assert_eq!(m.observe(true,Source::Mesh,k,&[1,3],&[4,6],16,0.101,0.0002),2);
        assert_eq!(m.observe(true,Source::Mesh,k,&[1],&[4],24,0.102,0.0003),3);
        assert!(!m.permits_step(24));
        assert_eq!(m.observe(true,Source::Mesh,k,&[1],&[4],24,0.102,0.0003),0);
    }
    #[test]
    fn mixed_pressure_rejects_missing_vote_disjoint_region_and_switches() {
        let k=pair(1,2);
        for (step,p,source,owners,a,b,t) in [
            (24,0.101,Source::Mesh,k,vec![1],vec![4],0.0001),
            (16,0.103,Source::Mesh,k,vec![1],vec![4],0.0001),
            (16,0.099,Source::Mesh,k,vec![1],vec![4],0.0001),
            (16,0.101,Source::Rigidify,k,vec![1],vec![4],0.0001),
            (16,0.101,Source::Mesh,pair(1,3),vec![1],vec![4],0.0001),
            (16,0.101,Source::Mesh,k,vec![2],vec![4],0.0001),
            (16,0.101,Source::Mesh,k,vec![1],vec![5],0.0001),
            (16,0.101,Source::Mesh,k,vec![1],vec![4],0.0005),
            (16,0.101,Source::Mesh,k,vec![1],vec![4],f32::NAN),
        ] {
            let mut m=MixedPressure::default();assert_eq!(m.observe(true,Source::Mesh,k,&[1],&[4],8,0.1,0.0001),1);
            assert_eq!(m.observe(true,source,owners,&a,&b,step,p,t),0);
            assert_eq!(m.observe(true,Source::Mesh,k,&[1],&[4],24,0.102,0.0001),0);
        }
        let mut m=MixedPressure::default();
        assert_eq!(m.observe(false,Source::Mesh,k,&[1],&[4],8,0.0,0.0001),0);
        assert_eq!(m.observe(true,Source::Mesh,k,&[1],&[4],16,0.0,0.0001),0);
        let mut m=MixedPressure::default();
        assert_eq!(m.observe(true,Source::Mesh,pair(1,1),&[1],&[4],8,0.0,0.0001),0);
    }
    #[test]
    fn mixed_pressure_gating_is_separate_from_legacy_tracker() {
        let h=Tracker::default();
        assert!(mixed_capture(true,false,false,true,8,0.0));
        assert!(!mixed_capture(false,false,false,true,8,0.0));
        assert!(!mixed_capture(true,true,false,true,8,0.0));
        assert!(!mixed_capture(true,false,true,true,8,0.0));
        assert!(!mixed_capture(true,false,false,false,8,0.0));
        assert!(!mixed_capture(true,false,false,true,8,0.5));
        assert!(!mixed_sample(true,false,false,true,8,0.0,0.0,Source::Mesh));
        assert!(!mixed_sample(true,false,false,true,8,0.0,0.0005,Source::Mesh));
        assert!(!mixed_sample(true,false,false,true,8,0.0,0.0001,Source::Rigidify));
        assert!(!sample(&h,true,false,8,128,0.0,0.0001,Source::Mesh,true));
        assert!(sample(&h,true,false,32,128,0.0,0.0001,Source::Mesh,true));
    }
    #[test]
    fn aabb_and_abab_only_trigger_on_three_of_one_pair() {
        for seq in [[0,0,1,1,1],[0,1,0,1,0]] {
            let mut h=Tracker::default();
            for (idx,blocker) in seq.into_iter().enumerate() {
                let step=32+16*idx as u32;
                let count=h.observe(Source::Mesh,pair(blocker,2),subject(2),step,0.001*idx as f64);
                assert_eq!(count>=3,idx==4);
            }
        }
    }
    #[test]
    fn no_duplicate_cross_source_or_unrelated_vote() {
        let mut h=Tracker::default();
        assert_eq!(h.observe(Source::Mesh,pair(0,2),subject(2),32,0.0),1);
        assert_eq!(h.observe(Source::Mesh,pair(0,2),subject(2),32,0.0),0);
        assert_eq!(h.observe(Source::Rigidify,pair(0,2),subject(2),32,0.0),0);
        assert_eq!(h.observe(Source::Rigidify,pair(0,2),subject(2),48,0.001),1);
        assert_eq!(h.observe(Source::Mesh,pair(1,3),subject(3),64,0.002),1);
        assert_eq!(h.observe(Source::Mesh,pair(0,2),subject(2),80,0.003),1);
    }
    #[test]
    fn expiry_progress_scaling_and_self_contact() {
        let mut h=Tracker::default();
        assert_eq!(h.observe(Source::Mesh,pair(0,2),subject(2),32,0.0),1);
        assert!(!h.capture_extra(40)); assert!(h.capture_extra(48));
        assert!(!h.sample_extra(Source::Mesh,48,0.007));
        assert_eq!(h.observe(Source::Mesh,pair(0,2),subject(2),48,0.007),1);
        assert_eq!(h.observe(Source::Mesh,pair(0,2),subject(2),96,0.0071),1);
        let mut h=Tracker::default();
        assert_eq!(h.observe(Source::Mesh,pair(2,2),None,32,0.0),1);
        assert_eq!(h.observe(Source::Mesh,pair(3,3),None,48,0.001),1);
        assert_eq!(h.observe(Source::Mesh,pair(2,2),None,64,0.002),1);
    }
    #[test]
    fn cadence_preserves_first_and_strict_paths_and_rejects_fast_or_unrelated_steps() {
        let mut h=Tracker::default();
        for step in 1..32 {
            assert!(!sample(&h,true,false,step,128,0.0,0.001,Source::Mesh,true));
            assert!(!capture_extra(&h,true,false,step,0.0,true));
        }
        assert!(sample(&h,true,false,32,128,0.0,0.001,Source::Mesh,true));
        assert!(!capture_extra(&h,true,false,48,0.001,true));
        assert_eq!(h.observe(Source::Mesh,pair(0,2),subject(2),32,0.0),1);
        assert!(capture_extra(&h,true,false,48,0.001,true));
        assert!(sample(&h,true,false,48,128,0.001,0.001,Source::Mesh,true));
        assert!(!sample(&h,true,false,48,128,0.001,0.001,Source::Mesh,false));
        assert!(!sample(&h,true,false,48,128,0.001,0.001,Source::Rigidify,true));
        assert!(!sample(&h,true,false,48,128,0.020,0.001,Source::Mesh,true));
        assert!(!sample(&h,true,false,48,128,0.001,0.016,Source::Mesh,true));
        assert!(!sample(&h,false,false,48,128,0.001,0.001,Source::Mesh,true));
        assert!(!sample(&h,true,true,48,128,0.001,0.001,Source::Mesh,true));
        assert!(sample(&h,true,false,64,128,0.001,0.001,Source::Mesh,false));
        assert!(sample(&h,true,false,127,128,0.001,0.001,Source::Mesh,false));
        let clean=Tracker::default();
        assert!(!capture_extra(&clean,true,false,48,0.001,true));
    }
}
