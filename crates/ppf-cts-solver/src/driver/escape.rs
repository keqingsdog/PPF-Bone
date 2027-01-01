//! Opt-in temporary PDRD contact exclusions, attached to one solver instance.
//! A rejected trial never changes the accepted pose. Only a fully restored
//! boundary can install an exclusion. Re-entry requires a convex separation
//! certificate computed without the collision filter.
use super::{
    scene::{Fatal, FatalResult},
    state::SolverState,
};
use crate::data::DataSet;
use ppf_cts_compute::Device;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Write,
    path::Path,
};

pub(crate) const INPUT: &str = "ppf_escape_v1.json";
pub(crate) const EVENTS: &str = "ppf_escape_events.jsonl";
type Pair = (u32, u32);
fn canon((a, b): Pair) -> Pair {
    (a.min(b), a.max(b))
}
fn err(s: impl std::fmt::Display) -> Fatal {
    Fatal::invariant(format!("PPF_ESCAPE: {s}"))
}
fn default_count() -> usize {
    8
}
fn default_duration() -> f64 {
    2.0
}
fn default_self() -> bool {
    true
}
fn default_mesh_acceleration() -> f64 {
    4.5
}
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Config {
    version: u32,
    enabled: bool,
    #[serde(default = "default_count")]
    max_pairs: usize,
    #[serde(default = "default_duration")]
    max_seconds: f64,
    /// Optional explicit, session-local zero-based PDRD pairs. Absence
    /// permits automatic choice only for one driven and one free body.
    #[serde(default)]
    allow_pairs: Option<Vec<Pair>>,
    #[serde(default)]
    protect_pairs: Vec<Pair>,
    #[serde(default = "default_self")]
    allow_self_contact: bool,
    #[serde(default)]
    mesh_scope: Option<super::escape_local::Scope>,
    #[serde(default = "default_mesh_acceleration")]
    mesh_acceleration: f64,
    #[serde(default)]
    allow_unresolved_end: bool,
    /// Opt-in from the 20270101 scene switch. Existing v1 sidecars stay bounded.
    #[serde(default)]
    finish_priority: bool,
}
impl Config {
    fn check(&self, count: usize) -> Result<(), String> {
        if self.version != 1
            || !self.mesh_acceleration.is_finite()
            || !(0.0..=40.0).contains(&self.mesh_acceleration)
            || !(1..=32).contains(&self.max_pairs)
            || !self.max_seconds.is_finite()
            || !(0.0 < self.max_seconds && self.max_seconds <= 60.0)
        {
            return Err("invalid version, max_pairs or max_seconds".into());
        }
        for &(a, b) in self.allow_pairs.iter().flatten().chain(&self.protect_pairs) {
            if a == b || a.max(b) as usize >= count {
                return Err(format!("invalid session body pair [{a},{b}]"));
            }
        }
        Ok(())
    }
    fn permits(&self, pair: Pair) -> bool {
        let pair = canon(pair);
        !self.protect_pairs.iter().any(|&v| canon(v) == pair)
            && self
                .allow_pairs
                .as_ref()
                .is_none_or(|list| list.iter().any(|&v| canon(v) == pair))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Report {
    pub pair: Pair,
    pub source: &'static str,
    pub toi: f32,
}
#[derive(Clone, Debug)]
struct Active {
    pair: Pair,
    anchor: u32,
    moving: u32,
    guard: Option<super::escape_rigid_soft::Guard>,
    since: f64,
    accepted: u32,
    min_gap: f64,
}
#[derive(Default)]
pub(super) struct Runtime {
    session: Option<Box<Session>>,
    pub candidate: Option<Report>,
    pub local: super::escape_local::Local,
    pub recovery: super::escape_accel::RecoveryField,
}
struct Session {
    options: Config,
    events: File,
    supported: Vec<bool>,
    members: Vec<Vec<u32>>,
    labels: Vec<Option<Binding>>,
    active: Vec<Active>,
    analytic: super::escape_analytic::PinnedCrossings,
    recent: Vec<(Pair, f64)>,
    total: u32,
    restored: u32,
    last_accepted: Option<f64>,
    smallest: f64,
    duration_warning: bool,
    simultaneous_warning: bool,
}
#[derive(Serialize, Deserialize, Clone, Debug)]
struct Binding {
    runtime_body_index: u32,
    body_uuid: String,
    #[serde(default)]
    bone_name: String,
}
#[derive(Deserialize)]
struct Payload {
    bindings: Vec<Binding>,
}
#[derive(Deserialize)]
struct Envelope {
    payload: Payload,
}

impl Session {
    fn emit(&mut self, mut value: serde_json::Value) -> FatalResult<()> {
        value["version"] = 1.into();
        let text = serde_json::to_string(&value).map_err(err)?;
        writeln!(self.events, "{text}").map_err(err)?;
        ::log::info!("PPF_ESCAPE {text}");
        Ok(())
    }
    /// Budgets are advisory only for explicitly opted-in animation runs. A
    /// warning never installs or widens a contact filter. Emit it at most once.
    fn note_count(&mut self, time: f64, local: usize) -> FatalResult<()> {
        let count = self.active.len() + self.analytic.count() + local;
        if self.options.finish_priority && count > self.options.max_pairs && !self.simultaneous_warning {
            self.simultaneous_warning = true;
            self.emit(serde_json::json!({"event":"budget_warning","kind":"simultaneous",
                "time":time,"threshold":self.options.max_pairs,"active":count}))?;
        }
        Ok(())
    }
    fn note_duration(&mut self, time: f64) -> FatalResult<()> {
        if self.options.finish_priority && !self.duration_warning {
            self.duration_warning = true;
            self.emit(serde_json::json!({"event":"budget_warning","kind":"duration",
                "time":time,"threshold":self.options.max_seconds}))?;
        }
        Ok(())
    }
    fn label(&self, p: Pair) -> [Option<&Binding>; 2] {
        [
            self.labels[p.0 as usize].as_ref(),
            self.labels[p.1 as usize].as_ref(),
        ]
    }
    fn pairs(&self) -> Vec<Pair> {
        self.active.iter().map(|a| a.pair).collect()
    }
    fn valid(&self, pair: Pair) -> bool {
        let (a, b) = pair;
        a != b
            && self.supported.get(a as usize) == Some(&true)
            && self.supported.get(b as usize) == Some(&true)
            && self.options.permits(pair)
            && !self.active.iter().any(|v| v.pair == canon(pair))
    }
}
impl Runtime {
    pub(super) fn enabled(&self) -> bool {
        self.session.is_some()
    }
    pub(super) fn finish_priority(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.options.finish_priority)
    }
    pub(super) fn automatic_rigid_retry(&self) -> bool {
        !self.local.enabled && !self.local.scoped()
            && self.session.as_ref().is_some_and(|s| {
                s.options.finish_priority && s.options.allow_pairs.is_none()
            })
    }

    /// A/B scheduling policy after a native rigid-pair release.
    pub(super) fn retry_growth_enabled(&self, data: &DataSet, n_cloth: usize, n_bodies: usize) -> bool {
        if n_cloth != 0
            || n_bodies == 0
            || data.constraint.mesh.vertex.size != 0
            || self.local.enabled
            || self.local.scoped()
            || !self.session.as_ref().is_some_and(|s| s.options.finish_priority && s.total > 0)
        {
            return false;
        }

        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("PPF_ESCAPE_RETRY_GROWTH").is_some_and(|v| v == "1"))
    }
    pub(super) fn cut_capture(
        &self, n_cloth: usize, has_static_pool: bool,
    ) -> super::contact::CutCapture {
        use super::contact::CutCapture;
        if !self.finish_priority() { return CutCapture::Disabled; }
        if self.local.enabled || (self.rigid_enabled() && (n_cloth != 0 || has_static_pool)) {
            CutCapture::Primitive
        } else if self.rigid_enabled() {
            CutCapture::Rigid
        } else {
            CutCapture::Disabled
        }
    }
    pub(super) fn rigid_enabled(&self) -> bool {
        self.session.as_ref().is_some_and(|s| {
            s.members.len() >= 2 && s.options.allow_pairs.as_ref().is_none_or(|v| !v.is_empty())
        })
    }
    pub(super) fn batch_pair_allowed(&self, pair: Pair) -> bool {
        self.session.as_ref().is_some_and(|s| s.options.finish_priority
            && s.options.allow_pairs.is_none() && s.valid(canon(pair)))
    }
    pub(super) fn observe(&mut self, p: Pair, source: &'static str, toi: f32) {
        if let Some(session) = &self.session {
            if p.0 != p.1 && toi.is_finite() && toi >= 0.0 && session.options.permits(p) {
                self.candidate = Some(Report {
                    pair: canon(p),
                    source,
                    toi,
                });
            }
        }
    }
}
pub(crate) fn configure(input: &str, output: &str, data: &DataSet) -> FatalResult<()> {
    let path = Path::new(input).join(INPUT);
    let dest = Path::new(output).join(EVENTS);
    let payload = match fs::read(&path) {
        Ok(v) => Some(serde_json::from_slice::<Config>(&v).map_err(err)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(err(e)),
    };
    let Some(mut options) = payload.filter(|p| p.enabled) else {
        // A fresh strict run can reuse a previous output directory. Clear
        // only our own marker after native initialization has succeeded.
        if dest.try_exists().map_err(err)? {
            fs::remove_file(&dest).map_err(err)?;
        }
        return Ok(());
    };
    let count = data.prop.pdrd_body.size as usize;
    options.check(count).map_err(err)?;
    let mut guard = super::SOLVER.lock().map_err(|_| err("poisoned solver"))?;
    let state = guard.as_mut().ok_or_else(|| err("not initialized"))?;
    let vertices = data.pdrd_vert_list.as_slice();
    let mut members = Vec::with_capacity(count);
    for prop in data.prop.pdrd_body.as_slice() {
        let from = prop.vertex_start as usize;
        let to = from
            .checked_add(prop.vertex_count as usize)
            .ok_or_else(|| err("body vertex overflow"))?;
        members.push(
            vertices
                .get(from..to)
                .ok_or_else(|| err("bad body range"))?
                .to_vec(),
        );
    }
    let mut labels = vec![None; count];
    if let Some(envelope) = fs::read(Path::new(input).join("blender_bone_bindings.cbor"))
        .ok()
        .and_then(|bytes| ciborium::de::from_reader::<Envelope, _>(&bytes[..]).ok())
    {
        for label in envelope.payload.bindings {
            let idx = label.runtime_body_index as usize;
            if idx < count {
                labels[idx] = Some(label);
            }
        }
    }
    let supported = super::escape_filter::supported_bodies(data);
    let mesh_scope = options.mesh_scope.is_some();
    state.escape.local.acceleration = options.mesh_acceleration;
    state.escape.local.setup(
        data,
        options.mesh_scope.take(),
        options.allow_self_contact,
        options.allow_pairs.is_some(),
    )?;
    if mesh_scope {
        options.allow_pairs = Some(Vec::new());
    }
    let mode = if mesh_scope {
        "mesh_scope"
    } else if options.allow_pairs.is_some() {
        "bone_scope"
    } else {
        "auto"
    };
    if let Some(a) = state.analytic.as_mut() {
        a.allow_prescribed_contact = mode == "auto";
    }
    // Only accept outstanding author-approved contacts after a real final frame.
    // This does not convert an error/early exit into a successful solve.
    options.allow_unresolved_end |= options.finish_priority;
    let initial = serde_json::json!({"event":"enabled","mode":mode,"bodies":count,
        "finish_priority":options.finish_priority,
        "allow_self_contact":options.allow_self_contact,"mesh_recovery":state.escape.local.enabled,
        "mesh_acceleration":options.mesh_acceleration,"allow_unresolved_end":options.allow_unresolved_end,
        "max_pairs":options.max_pairs,"max_seconds":options.max_seconds,"resume":false,
        "allowed":options.allow_pairs,"protected":options.protect_pairs,
        "max_eligible_bodies":supported.iter().filter(|b|**b).count()});
    let mut sess = Session {
        options,
        events: File::create(&dest).map_err(err)?,
        supported,
        members,
        labels,
        active: vec![],
        analytic: Default::default(),
        recent: vec![],
        total: 0,
        restored: 0,
        last_accepted: None,
        smallest: f64::INFINITY,
        duration_warning: false,
        simultaneous_warning: false,
    };
    sess.emit(initial)?;
    state.escape.session = Some(Box::new(sess));
    Ok(())
}

pub(crate) fn finish() -> FatalResult<()> {
    let mut guard = super::SOLVER.lock().map_err(|_| err("poisoned solver"))?;
    let Some(state) = guard.as_mut() else {
        return Ok(());
    };
    if let Some(s) = state.escape.session.as_mut() {
        let local = &state.escape.local;
        let mut remaining: Vec<_> = s
            .pairs()
            .into_iter()
            .map(|p| serde_json::json!(p))
            .collect();
        remaining.extend(
            local
                .remaining()
                .into_iter()
                .map(|z| serde_json::json!({"zone":z})),
        );
        remaining.extend(s.analytic.remaining());
        let accepted_overlap = s.options.allow_unresolved_end && !remaining.is_empty();
        s.emit(
            serde_json::json!({"event":"end","time":s.last_accepted,"opened":s.total+local.opened+s.analytic.opened,
            "analytic_opened":s.analytic.opened,"analytic_restored":s.analytic.restored,
            "accepted_overlap":accepted_overlap,"finish_priority":s.options.finish_priority,
            "duration_warning":s.duration_warning,"simultaneous_warning":s.simultaneous_warning,
            "restored":s.restored+local.restored+s.analytic.restored,"remaining":remaining,"mesh_opened":local.opened,
            "mesh_restored":local.restored,"min_accepted_dt":s.smallest}),
        )?;
        if accepted_overlap {
            ::log::warn!(
                "PPF_ESCAPE_UNRESOLVED_END: exporting an explicitly permitted final overlap: {:?}",
                remaining
            );
        } else if !remaining.is_empty() {
            return Err(err(format!(
                "end of animation with unresolved pairs {:?}",
                remaining
            )));
        }
    }
    Ok(())
}

fn points(x: &[f32], members: &[u32]) -> FatalResult<Vec<[f32; 3]>> {
    members
        .iter()
        .map(|&v| {
            let p = 3 * v as usize;
            x.get(p..p + 3)
                .map(|v| [v[0], v[1], v[2]])
                .ok_or_else(|| err("missing PDRD vertex"))
        })
        .collect()
}
fn gap_of(pair: Pair, s: &Session, x: &[f32]) -> FatalResult<f64> {
    let a = points(x, &s.members[pair.0 as usize])?;
    let b = points(x, &s.members[pair.1 as usize])?;
    super::escape_geometry::measure(&a, &b)
        .map(|v| v.gap)
        .ok_or_else(|| err("invalid PDRD hull in separation test"))
}
fn thicknesses(state: &SolverState, count: usize) -> FatalResult<Vec<(f64, f64)>> {
    // Vertex, edge and face parameters can be different. An unrelated thick
    // body must not keep every temporary exclusion open. Mixed-owner
    // primitives are already ineligible for this operation.
    let mut bounds = vec![(0.0_f64, 0.0_f64); count];
    let vertices = state.prop_vertex.host();
    let mut add = |index: usize, o: f32, g: f32| -> FatalResult<()> {
        let v = vertices
            .get(index)
            .ok_or_else(|| err("missing contact owner"))?;
        if let Some(i) = v.pdrd_body_index.checked_sub(1) {
            let dst = bounds
                .get_mut(i as usize)
                .ok_or_else(|| err("bad contact owner"))?;
            if !o.is_finite() || !g.is_finite() {
                return Err(err("nonfinite contact thickness"));
            }
            dst.0 = dst.0.max(f64::from(o));
            dst.1 = dst.1.max(f64::from(g));
        }
        Ok(())
    };
    for (i, p) in vertices.iter().enumerate() {
        let m = state
            .param_vertex
            .host()
            .get(p.param_index as usize)
            .ok_or_else(|| err("vertex material"))?;
        add(i, m.offset, m.ghat)?;
    }
    for (i, p) in state.prop_edge.host().iter().enumerate() {
        let m = state
            .param_edge
            .host()
            .get(p.param_index as usize)
            .ok_or_else(|| err("edge material"))?;
        let v = *state
            .mesh_edge
            .host()
            .get(2 * i)
            .ok_or_else(|| err("edge topology"))?;
        add(v as usize, m.offset, m.ghat)?;
    }
    for (i, p) in state.prop_face.host().iter().enumerate() {
        let m = state
            .param_face
            .host()
            .get(p.param_index as usize)
            .ok_or_else(|| err("face material"))?;
        let v = *state
            .mesh_face
            .host()
            .get(3 * i)
            .ok_or_else(|| err("face topology"))?;
        add(v as usize, m.offset, m.ghat)?;
    }
    Ok(bounds)
}
fn safety_distance(bounds: &[(f64, f64)], p: Pair) -> f64 {
    let (o, g) = bounds[p.0 as usize];
    let (other, h) = bounds[p.1 as usize];
    // A downgraded vertex-edge path also uses twice the vertex offset.
    let largest = o.max(other);
    2.0 * largest + (0.05 * g.max(h)).max(8.0 * f64::from(f32::EPSILON) * largest.max(1.0))
}

impl Session {
    fn stalled(
        &mut self,
        pair: Pair,
        t: f64,
        h: f64,
        nominal: f64,
        depth: u32,
        hard: bool,
    ) -> bool {
        // The window spans accepted time, not the number of Newton iterations.
        // A single rejected trial near a key is not a reason to drop a contact.
        self.recent
            .retain(|&(_, when)| when <= t && t - when <= nominal * 0.25);
        let hits = self.recent.iter().filter(|&&(p, _)| p == pair).count();
        self.recent.push((pair, t));
        if self.recent.len() > 128 {
            self.recent.remove(0);
        }
        should_release(hits, h, nominal, depth, hard)
    }
}

fn should_release(prior: usize, h: f64, nominal: f64, depth: u32, hard: bool) -> bool {
    // Two ordinary bisections, even at a key, occur in solvable cloth.
    // Require severe subdivision or a repeated time-local failure. The
    // Newton path must establish repeated pressure on the same pair.
    hard || (prior >= 1 && h <= nominal / 512.0)
        || (prior >= 2 && (depth >= 4 || h <= nominal / 64.0))
        || prior >= 5
}

pub(super) fn driven_indices(state: &SolverState) -> Vec<u32> {
    let mut driven = state
        .roots
        .transaction
        .as_ref()
        .map(|tx| tx.active_indices())
        .unwrap_or_default();
    driven.extend(state.object_motion.tracked_bodies());
    driven
}

/// Sample only sustained pressure, never the first few iterations of a
/// hard but ordinary push. A single limiting CCD query is not a stall.
#[derive(Default)]
pub(super) struct Pressure {
    streaks: super::escape_pressure::Streaks,
    early: Option<super::escape_pressure::Streaks>,
    after_release: Option<super::escape_pressure::Streaks>,
    early_mesh_pressure: Option<super::escape_pressure::Streaks>,
    #[cfg(feature = "cuda")]
    pinch: super::cuda_pinch::Alternation,
    pub stop: bool,
}
impl Pressure {
    pub fn new(native_rigid_cuts: bool, after_release: bool, early_mesh_pressure: bool) -> Self {
        Self { early:native_rigid_cuts.then(Default::default),
            after_release:(native_rigid_cuts && after_release).then(Default::default),
            early_mesh_pressure:(native_rigid_cuts && early_mesh_pressure).then(Default::default), ..Self::default() }
    }
    pub(super) fn early_mesh_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("PPF_ESCAPE_RIGID_EARLY_PRESSURE").is_some_and(|v| v == "1"))
    }
    fn early_mesh_tight(step: u32, progress: f64, toi: f32) -> bool {
        super::contact::CutCapture::early_pressure_step(step)
            && (0.0..0.25).contains(&progress) && toi > 0.0 && toi < 0.001
    }
    fn one_driven_mesh_pair(source: &str, pair: Pair, driven: &[u32]) -> bool {
        source == "newton_mesh" && (driven.contains(&pair.0) ^ driven.contains(&pair.1))
    }
    fn after_release_tight(step: u32, progress: f64, toi: f32) -> bool {
        super::contact::CutCapture::after_release_step(step)
            && (0.0..0.25).contains(&progress) && (0.0..0.005).contains(&toi)
    }
    // Three independent minima from the same sweep and same authorized pair
    // with <1.5% progress per eight iterations. Never sample ordinary short
    // steps or treat an iteration count alone as a collision diagnosis.
    fn tight(step: u32, progress: f64, toi: f32) -> bool {
        step>=16 && step%8==0 && (0.0..0.25).contains(&progress) && (0.0..0.005).contains(&toi)
    }
    pub fn sampling(&self, step:u32, cap:u32, progress:f64, toi:f32)->bool {
        Self::sample(step,cap,progress,toi)
            || (self.early.is_some() && Self::tight(step,progress,toi))
            || (self.after_release.is_some() && Self::after_release_tight(step,progress,toi))
    }
    pub fn sampling_mesh(&self, step:u32, cap:u32, progress:f64, toi:f32)->bool {
        self.sampling(step,cap,progress,toi)
            || (self.early_mesh_pressure.is_some() && Self::early_mesh_tight(step,progress,toi))
    }
    pub fn sample(step: u32, cap: u32, progress: f64, toi: f32) -> bool {
        step >= 64
            && (step % 32 == 0 || (cap > 0 && step.saturating_add(1) >= cap))
            && (0.0..0.5).contains(&progress)
            && (0.0..0.05).contains(&toi)
    }
    pub fn seen<D: Device>(
        &mut self,
        _device: &mut D,
        state: &mut SolverState,
        p: Pair,
        step: u32,
        cap: u32,
        progress: f64,
        toi: f32,
        source: &'static str,
    ) -> FatalResult<()> {
        let pair = canon(p);
        let Some(s) = state.escape.session.as_ref() else {
            return Ok(());
        };
        if !s.valid(pair) {
            return Ok(());
        }
        let at_limit = cap > 0 && step.saturating_add(1) >= cap;
        if self.early_mesh_pressure.is_some() && Self::early_mesh_tight(step,progress,toi)
            && Self::one_driven_mesh_pair(source,pair,&driven_indices(state))
            && self.early_mesh_pressure.as_mut().is_some_and(|s|s.early_mesh_pressure(source,pair,step,progress)) {
            ::log::info!("PPF_ESCAPE_EARLY_PRESSURE pair={pair:?} step={step} progress={progress:.9} toi={toi:.9e}");
            state.escape.observe(pair,source,toi);
            self.stop = !at_limit;
            return Ok(());
        }
        if Self::after_release_tight(step,progress,toi)
            && self.after_release.as_mut().is_some_and(|s|s.after_release(source,pair,step,progress)) {
            state.escape.observe(pair,source,toi);
            self.stop = !at_limit;
            return Ok(());
        }
        if Self::tight(step,progress,toi)
            && self.early.as_mut().is_some_and(|s|s.early(source,pair,step,progress)) {
            state.escape.observe(pair,source,toi);
            self.stop = !at_limit;
            return Ok(());
        }
        // Faster probes must not contaminate the established 32-step streak
        // or the alternating two-driver detector.
        if !Self::sample(step,cap,progress,toi) {return Ok(());}
        if self.streaks.observe(source, pair, step, progress, at_limit) {
            state.escape.observe(pair, source, toi);
            self.stop = !at_limit;
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if _device.info().backend == "cuda" && state.escape.candidate.is_none() {
            // Only an independently replayed, authorised pair reaches this point.
            // Two different driven neighbours may alternate as the CCD minimum.
            // Keep the search and rigidification histories separate.
            let driven = driven_indices(state);
            let (body, anchor) = match (driven.contains(&pair.0), driven.contains(&pair.1)) {
                (false, true) => pair,
                (true, false) => (pair.1, pair.0),
                _ => return Ok(()),
            };
            let Some((_, other)) = self.pinch.sample(source, body, anchor, step, progress, toi, at_limit)
            else { return Ok(()) };
            let opposing = canon((body, other));
            if !driven.contains(&other) || !s.valid(opposing) { return Ok(()); }
            // Recheck the actual accepted hulls. Two busy contacts on the same
            // side, a remote driver and a hull with no separation certificate
            // must not promote a sporadic hit into a release.
            let bounds = thicknesses(state, s.members.len())?;
            state.positions.download(_device)?;
            let x = state.positions.host();
            let center = points(x, &s.members[body as usize])?;
            let side = |id: u32| -> FatalResult<Option<[f64;3]>> {
                let wall = points(x, &s.members[id as usize])?;
                let (a,ga) = bounds[body as usize];
                let (b,gb) = bounds[id as usize];
                let range = 2.0 * a.max(b) + ga.max(gb);
                Ok(super::escape_geometry::measure(&center, &wall)
                    .filter(|h| h.gap >= 0.0 && h.gap <= range)
                    .map(|h| h.axis))
            };
            if let (Some(a), Some(b)) = (side(anchor)?, side(other)?) {
                if super::cuda_pinch::opposed(a,b) {
                    state.escape.observe(pair, source, toi);
                    self.stop = !at_limit;
                }
            }
        }
        Ok(())
    }
}
/// Entry only after the native caller has restored the full trial and has
/// checked the clock. Recompute from the accepted state, never move an endpoint.
pub(super) fn retry<D: Device>(
    device: &mut D,
    data: &DataSet,
    state: &mut SolverState,
    start: f64,
    nominal: f32,
    failed: f32,
    depth: u32,
    hard: bool,
) -> FatalResult<bool> {
    retry_impl(device, data, state, start, nominal, failed, depth, hard, &[])
}

/// Extras are independent, per-trial CCD witnesses from the caller. This
/// function still revalidates authorization and constructs each guard from
/// the restored pose before committing a single filter update.
pub(super) fn retry_batch<D: Device>(
    device: &mut D,
    data: &DataSet,
    state: &mut SolverState,
    start: f64,
    nominal: f32,
    failed: f32,
    depth: u32,
    hard: bool,
    extras: &[(Pair, f32)],
) -> FatalResult<bool> {
    retry_impl(device, data, state, start, nominal, failed, depth, hard, extras)
}

fn one_driven(pair: Pair, driven: &[u32]) -> bool {
    driven.contains(&pair.0) ^ driven.contains(&pair.1)
}

fn batch_extras(
    primary: Pair, extras: &[(Pair, f32)], driven: &[u32],
    valid: impl Fn(Pair) -> bool,
) -> Vec<(Pair, f32)> {
    let primary = canon(primary);
    if !one_driven(primary, driven) { return Vec::new(); }
    let mut selected = Vec::with_capacity(3);
    for &(pair, toi) in extras {
        let pair = canon(pair);
        if selected.len() == 3 { break; }
        if pair == primary || !toi.is_finite() || !(toi > 0.0 && toi < 0.001)
            || !one_driven(pair, driven) || !valid(pair)
            || selected.iter().any(|&(prior, _)| prior == pair) {
            continue;
        }
        selected.push((pair, toi));
    }
    selected
}

fn retry_impl<D: Device>(
    device: &mut D,
    data: &DataSet,
    state: &mut SolverState,
    start: f64,
    nominal: f32,
    failed: f32,
    depth: u32,
    hard: bool,
    extras: &[(Pair, f32)],
) -> FatalResult<bool> {
    let Some(report) = state.escape.candidate.take() else {
        return Ok(false);
    };
    let driven = driven_indices(state);
    let auto_rigid = state.rigid.n_cloth == 0 && data.constraint.mesh.vertex.size == 0
        && !state.escape.local.enabled && !state.escape.local.scoped();
    let Some(session) = state.escape.session.as_mut() else {
        return Ok(false);
    };
    let pair = report.pair;
    if !session.valid(pair) || !failed.is_finite() || failed <= 0.0 {
        return Ok(false);
    }
    if !session.stalled(
        pair,
        start,
        f64::from(failed),
        f64::from(nominal),
        depth,
        hard,
    ) {
        return Ok(false);
    }
    if !session.options.finish_priority
        && session.active.len() + state.escape.local.count() + session.analytic.count() >= session.options.max_pairs
    {
        session.emit(
            serde_json::json!({"event":"limit","time":start,"pair":pair,"active":session.pairs()}),
        )?;
        return Err(err(
            "simultaneous pair limit reached, no additional collision released",
        ));
    }
    state.positions.download(device)?;
    let gap = gap_of(pair, session, state.positions.host())?;
    let (anchor, moving) = if driven.contains(&pair.0) {
        pair
    } else {
        (pair.1, pair.0)
    };
    let guard = super::escape_rigid_soft::Guard::capture(
        &points(state.positions.host(), &session.members[anchor as usize])?,
        &points(state.positions.host(), &session.members[moving as usize])?,
    );
    let mut pending = vec![(Active {
        pair, anchor, moving, guard, since: start, accepted: 0, min_gap: gap,
    }, report.source, report.toi)];
    if auto_rigid && session.options.finish_priority && session.options.allow_pairs.is_none()
        && report.source == "newton_mesh" && report.toi > 0.0 && report.toi < 0.001 {
        for (extra, toi) in batch_extras(pair, extras, &driven, |candidate| session.valid(candidate)) {
            let Ok(gap) = gap_of(extra, session, state.positions.host()) else { continue };
            let (anchor, moving) = if driven.contains(&extra.0) { extra } else { (extra.1, extra.0) };
            let Ok(anchor_points) = points(state.positions.host(), &session.members[anchor as usize]) else { continue };
            let Ok(moving_points) = points(state.positions.host(), &session.members[moving as usize]) else { continue };
            let Some(guard) = super::escape_rigid_soft::Guard::capture(&anchor_points, &moving_points) else { continue };
            pending.push((Active { pair:extra, anchor, moving, guard:Some(guard),
                since:start, accepted:0, min_gap:gap }, "newton_mesh", toi));
        }
    }
    let mut pairs = session.pairs();
    pairs.extend(pending.iter().map(|(entry, _, _)| entry.pair));
    let batch = pending.len() > 1;
    if batch {
        let replacement = state.prepare_escape_pairs(device, data, &pairs)?;
        let previous = state.swap_escape_pairs(replacement);
        // Publish all bookkeeping before freeing the previous overlay. If the
        // device free fails, the fatal return still leaves the live overlay and
        // active set describing the same pairs.
        let s = state.escape.session.as_mut().unwrap();
        for (entry, _, _) in &pending {
            s.active.push(entry.clone());
            s.total += 1;
            s.recent.retain(|&(p, _)| p != entry.pair);
        }
        if let Some(mut previous) = previous { previous.free(device)?; }
    } else {
        state.replace_escape_pairs(device, data, &pairs)?;
    }
    let s = state.escape.session.as_mut().unwrap();
    for (entry, source, toi) in pending {
        let pair = entry.pair;
        let gap = entry.min_gap;
        if !batch {
            s.active.push(entry);
            s.total += 1;
            s.recent.retain(|&(p, _)| p != pair);
        }
        s.emit(serde_json::json!({"event":"release","time":start,"pair":pair,"labels":s.label(pair),
            "active":s.active.len(),"source":source,"toi":toi,"rejections_in_chain":depth+1,
            "failed_dt":failed,"nominal_dt":nominal,"initial_gap_bound_m":gap}))?;
    }
    s.note_count(start, state.escape.local.count())?;
    Ok(true)
}

/// The caller rolled back the rejected trial in its entirety.
pub(super) fn retry_local<D: Device>(
    device: &mut D,
    data: &DataSet,
    state: &mut SolverState,
    start: f64,
) -> FatalResult<bool> {
    let driven = driven_indices(state);
    let Some(s) = state.escape.session.as_mut() else {
        return Ok(false);
    };
    if !state.escape.local.pending() {
        return Ok(false);
    }
    if !s.options.finish_priority && s.active.len() + state.escape.local.count() + s.analytic.count() >= s.options.max_pairs {
        s.emit(serde_json::json!({"event":"limit","time":start,"zones":state.escape.local.remaining()}))?;
        return Err(err("simultaneous contact recovery limit reached"));
    }
    state.positions.download(device)?;
    state.positions_prev.download(device)?;
    let Some(event) = state.escape.local.open(
        data,
        state.positions.host(),
        state.positions_prev.host(),
        state.prop_vertex.host(),
        &driven,
        start,
    )?
    else {
        return Ok(false);
    };
    let pairs = s.pairs();
    state.replace_escape_pairs(device, data, &pairs)?;
    let s = state.escape.session.as_mut().unwrap();
    s.emit(event)?;
    s.note_count(start, state.escape.local.count())?;
    Ok(true)
}

/// Give the implicit solve a bounded, unilateral acceleration. Never overwrite
/// either endpoint, the animator's goals, or the user's external field.
pub(super) fn prepare<D: Device>(
    device: &mut D,
    data: &DataSet,
    state: &mut SolverState,
    dt: f64,
    prev_dt: f64,
) -> FatalResult<()> {
    let mut out = Vec::new();
    if let Some(s) = state.escape.session.as_ref() {
        if !s.active.is_empty() || state.escape.local.count() > 0 {
            let driven = driven_indices(state);
            state.positions.download(device)?;
            state.positions_prev.download(device)?;
            let x = state.positions.host();
            let xp = state.positions_prev.host();
            state.escape.local.accelerate(
                data,
                x,
                xp,
                prev_dt,
                dt,
                state.prop_vertex.host(),
                &driven,
                &mut out,
            )?;
            if !s.active.is_empty() {
                let bounds = thicknesses(state, s.members.len())?;
                let mut accelerations = std::collections::BTreeMap::<u32, [f32; 3]>::new();
                for v in &s.active {
                    // A pair of prescribed trajectories cannot accept a correction.
                    let a_driven = driven.contains(&v.anchor);
                    let b_driven = driven.contains(&v.moving);
                    if a_driven && b_driven {
                        continue;
                    }
                    let Some(guard) = &v.guard else { continue };
                    let a = &s.members[v.anchor as usize];
                    let b = &s.members[v.moving as usize];
                    let offset = safety_distance(&bounds, v.pair);
                    let (ap, bp) = (points(xp, a)?, points(xp, b)?);
                    if let Some((acc, _)) = guard.evaluate(
                        &points(x, a)?,
                        &points(x, b)?,
                        offset,
                        dt,
                        Some((&ap, &bp, prev_dt)),
                    ) {
                        let ratio = if a_driven {
                            [0.0, 1.0]
                        } else if b_driven {
                            [-1.0, 0.0]
                        } else {
                            // Equal and opposite centre-of-mass forces in a free pair.
                            let mass = |ids: &[u32]| {
                                ids.iter()
                                    .map(|&v| f64::from(state.prop_vertex.host()[v as usize].mass))
                                    .sum::<f64>()
                            };
                            let (ma, mb) = (mass(a), mass(b));
                            if !(ma > 0.0 && mb > 0.0 && (ma + mb).is_finite()) {
                                continue;
                            }
                            [-mb / (ma + mb), ma / (ma + mb)]
                        };
                        for (body, factor) in [(v.anchor, ratio[0]), (v.moving, ratio[1])] {
                            if factor == 0.0 {
                                continue;
                            }
                            let total = accelerations.entry(body).or_default();
                            for k in 0..3 {
                                total[k] += acc[k] * (factor as f32);
                            }
                        }
                    }
                }
                for (b, mut v) in accelerations {
                    let len = v.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
                    let limit = 36.0_f64.min(0.2 / dt);
                    if len > limit {
                        v = v.map(|x| x * (limit / len) as f32);
                    }
                    if len > 0. {
                        out.extend(s.members[b as usize].iter().map(|&i| (i, v)));
                    }
                }
            }
        }
    }
    state.escape.recovery.prepare(
        device,
        state.field.acceleration(),
        state.sizes.vertices,
        &out,
    )?;
    Ok(())
}

/// Called only after native success / actual C5 commit. Rejected attempts
/// cannot spend the time budget or reopen collision.
pub(super) fn accepted<D: Device>(
    device: &mut D,
    data: &DataSet,
    state: &mut SolverState,
    start: f64,
    end: f64,
) -> FatalResult<()> {
    let Some(s) = state.escape.session.as_mut() else {
        return Ok(());
    };
    s.last_accepted = Some(end);
    s.smallest = s.smallest.min(end - start);
    if let Some(layer) = state
        .analytic
        .as_ref()
        .filter(|a| !a.flagged_pins.is_empty() || s.analytic.count() > 0)
    {
        state.positions.download(device)?;
        let events = s.analytic.accepted(
            &layer.flagged_pins,
            state.positions.host(),
            state.prop_vertex.host(),
            state.floor.host(),
            state.sphere.host(),
            start,
            end,
        )?;
        for event in events {
            s.emit(event)?;
        }
        s.note_count(end, state.escape.local.count())?;
        if !s.options.finish_priority && s.active.len() + state.escape.local.count() + s.analytic.count() > s.options.max_pairs {
            s.emit(
                serde_json::json!({"event":"limit","time":end,"analytic":s.analytic.remaining()}),
            )?;
            return Err(err("simultaneous prescribed crossing limit reached"));
        }
        if s.analytic.expired(end, s.options.max_seconds) && s.options.finish_priority {
            s.note_duration(end)?;
        } else if s.analytic.expired(end, s.options.max_seconds) {
            s.emit(serde_json::json!({"event":"analytic_timeout","time":end,"analytic":s.analytic.remaining()}))?;
            return Err(err(
                "prescribed vertex is still inside an analytic collider",
            ));
        }
    }
    if state.escape.local.count() > 0 {
        state.positions.download(device)?;
        let (changed, events, expired) = state.escape.local.accepted(
            data,
            state.positions.host(),
            end,
            s.options.max_seconds,
            s.options.finish_priority,
        )?;
        for mut event in events {
            if event["event"] == "mesh_held" {
                event["version"] = 1.into();
                writeln!(s.events, "{event}").map_err(err)?;
            } else {
                s.emit(event)?;
            }
        }
        if expired && s.options.finish_priority {
            s.note_duration(end)?;
        } else if expired {
            return Err(err("mesh patch remains blocked past its recovery period"));
        }
        if changed {
            let pairs = s.pairs();
            state.replace_escape_pairs(device, data, &pairs)?;
        }
    }
    let s = state.escape.session.as_ref().unwrap();
    if s.active.is_empty() {
        return Ok(());
    }
    let count = s.members.len();
    let bounds = thicknesses(state, count)?;
    state.positions.download(device)?;
    let x = state.positions.host();
    let s = state.escape.session.as_mut().unwrap();
    let mut restored = Vec::new();
    let mut long_hold = false;
    for i in 0..s.active.len() {
        let p = s.active[i].pair;
        let gap = gap_of(p, s, x)?;
        let safety = safety_distance(&bounds, p);
        let v = &mut s.active[i];
        v.min_gap = v.min_gap.min(gap);
        v.accepted += 1;
        // A positive support-plane lower bound separates the *entire*
        // rigid hulls even when the animated shape exited through the other
        // side. Restore immediately. The transported normal steers the
        // response while inside, never keeps a separated rigid pair blind.
        if gap > safety && (s.options.finish_priority || end - v.since <= s.options.max_seconds) {
            let side_ok = match &v.guard {
                Some(guard) => guard
                    .clearance(
                        &points(x, &s.members[v.anchor as usize])?,
                        &points(x, &s.members[v.moving as usize])?,
                    )
                    .is_some_and(|c| c.normal_gap > safety || c.lateral_gap > safety),
                None => true,
            };
            restored.push((v.clone(), gap, safety, side_ok));
        } else if !s.options.finish_priority && end - v.since >= s.options.max_seconds {
            let elapsed = end - v.since;
            s.emit(serde_json::json!({"event":"timeout","pair":p,"time":end,"elapsed":elapsed,"gap_bound_m":gap,"required_m":safety}))?;
            return Err(err(format!(
                "pair {p:?} still not separated at {end:.10}, temporary exclusion expired"
            )));
        } else {
            long_hold |= end - v.since >= s.options.max_seconds;
            // Keep verbose progress off the interactive console. Only actual
            // accepted steps reach this file. A directional gap below zero is
            // not a penetration-depth measurement.
            let sample = serde_json::json!({"version":1,"event":"held","time":end,"pair":p,
                "steps":v.accepted,"gap_bound_m":gap,"required_m":safety,
                "remaining_s":(s.options.max_seconds-(end-v.since)).max(0.0)});
            writeln!(s.events, "{sample}").map_err(err)?;
        }
    }
    if long_hold {
        s.note_duration(end)?;
    }
    if !restored.is_empty() {
        s.active
            .retain(|a| !restored.iter().any(|(r, _, _, _)| r.pair == a.pair));
        let pairs = s.pairs();
        state.replace_escape_pairs(device, data, &pairs)?;
        let s = state.escape.session.as_mut().unwrap();
        for (v, gap, safety, side_ok) in restored {
            s.restored += 1;
            s.emit(serde_json::json!({"event":"restore","pair":v.pair,"time":end,"start":v.since,
                "steps":v.accepted,"active":s.active.len(),"original_or_lateral_exit":side_ok,"gap_bound_m":gap,"required_m":safety,"min_projection_m":v.min_gap}))?;
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_release_extras_are_distinct_authorized_and_bounded() {
        let candidates = [((10,1),0.0001), ((1,11),0.0001), ((11,1),0.0002),
            ((1,15),0.0001), ((1,2),0.0001), ((1,12),0.0),
            ((1,12),0.001), ((1,12),f32::NAN), ((2,12),0.0002),
            ((1,13),0.0003), ((1,14),0.0004)];
        let allowed = |p: Pair| p.1 < 20 && p != (1,15);
        assert_eq!(batch_extras((1,10), &candidates, &[1,2], allowed),
            vec![((1,11),0.0001), ((2,12),0.0002), ((1,13),0.0003)]);
        assert!(batch_extras((1,2), &candidates, &[1,2], allowed).is_empty());
        assert!(batch_extras((10,11), &candidates, &[1,2], allowed).is_empty());
    }

    #[test]
    fn batch_release_extras_recheck_protected_and_active_pairs() {
        let config: Config = serde_json::from_str(
            r#"{"version":1,"enabled":true,"finish_priority":true,"protect_pairs":[[4,3]]}"#,
        ).unwrap();
        let active = [(2,3)];
        let allowed = |p: Pair| config.permits(p) && !active.contains(&p) && p.1 < 7;
        let candidates = [((3,4),0.0001), ((2,3),0.0001), ((2,5),0.0001),
            ((2,8),0.0001)];
        assert_eq!(batch_extras((1,2), &candidates, &[2,4], allowed), vec![((2,5),0.0001)]);
    }
    #[test]
    fn newton_cap_is_not_contact_evidence() {
        assert!(!Pressure::sample(15, 16, 0.0001, 0.0001));
        assert!(!Pressure::sample(2047, 2048, 1.0, 0.0001));
        assert!(!Pressure::sample(2047, 2048, 0.002, 0.1203));
        assert!(!Pressure::sample(128, 2048, f64::NAN, 0.0001));
        assert!(Pressure::sample(128, 2048, 0.002, 0.0001));
    }
    #[test]
    fn early_recovery_needs_three_slow_native_samples() {
        let p=Pressure::new(true, false, false);
        assert!(!Pressure::new(false, false, false).sampling(16,2048,0.01,0.0001));
        assert!(!p.sampling(16,2048,0.01,0.02));
        assert!(!p.sampling(8,2048,0.01,0.0001));
        assert!(!p.sampling(16,2048,0.3,0.0001));
        let mut h=super::super::escape_pressure::Streaks::default();
        for (step,pr) in [(16,0.001),(24,0.003),(32,0.006)] {
            assert!(p.sampling(step,2048,pr,0.0001));
            assert_eq!(h.early("newton_mesh",(3,12),step,pr),step==32);
        }
        let mut h=super::super::escape_pressure::Streaks::default();
        for (step,pr) in [(16,0.001),(24,0.022),(32,0.024),(48,0.024),(56,0.025)] {
            assert!(!h.early("newton_mesh",(3,12),step,pr));
        }
    }
    #[test]
    fn after_release_sampling_is_rigid_only_and_requires_tight_ccd() {
        let off=Pressure::new(true, false, false);
        let mixed=Pressure::new(false, true, false);
        let on=Pressure::new(true, true, false);
        for p in [&off, &mixed] { assert!(!p.sampling(4,2048,0.01,0.0001)); }
        for step in [4,8,12] { assert!(on.sampling(step,2048,0.01,0.0001)); }
        for (step,progress,toi) in [(3,0.01,0.0001),(4,0.25,0.0001),
            (4,0.01,0.005),(4,f64::NAN,0.0001),(4,0.01,f32::NAN)] {
            assert!(!on.sampling(step,2048,progress,toi));
        }
    }
    #[test]
    fn experimental_rigid_pressure_mesh_eligibility_and_boundaries() {
        let off=Pressure::new(true, false, false);
        let mixed=Pressure::new(false, false, true);
        let on=Pressure::new(true, false, true);
        for p in [&off, &mixed] { assert!(!p.sampling_mesh(4,2048,0.01,0.0001)); }
        for step in [4,6,8] {
            assert!(on.sampling_mesh(step,2048,0.01,0.0001));
            assert!(!on.sampling(step,2048,0.01,0.0001));
        }
        for (step,progress,toi) in [(2,0.01,0.0001),(5,0.01,0.0001),
            (4,-0.01,0.0001),(4,0.25,0.0001),(4,0.01,0.0),
            (4,0.01,0.001),(4,f64::NAN,0.0001),(4,0.01,f32::NAN)] {
            assert!(!on.sampling_mesh(step,2048,progress,toi));
        }
        assert!(Pressure::one_driven_mesh_pair("newton_mesh", (1,2), &[2]));
        assert!(!Pressure::one_driven_mesh_pair("newton_rigidify", (1,2), &[2]));
        assert!(!Pressure::one_driven_mesh_pair("newton_mesh", (1,2), &[]));
        assert!(!Pressure::one_driven_mesh_pair("newton_mesh", (1,2), &[1,2]));
    }
    #[test]
    fn ordinary_curve_halving_is_not_a_stall() {
        assert!(!should_release(1, 0.00041, 0.01, 1, false));
        assert!(!should_release(1, 0.00069, 0.01, 1, false));
        assert!(should_release(1, 0.00001, 0.01, 1, false));
        assert!(should_release(2, 0.0001, 0.01, 2, false));
        assert!(should_release(0, 0.01, 0.01, 0, true));
    }
    #[test]
    fn unrelated_thickness_does_not_change_clearance() {
        let d = [(0.0003, 0.001), (0.0002, 0.002), (1.0, 2.0)];
        assert!((safety_distance(&d, (0, 1)) - 0.0007).abs() < 1e-12);
        assert!(safety_distance(&d, (2, 1)) > 2.0);
    }
    #[test]
    fn decisions_are_local_and_protection_wins() {
        let c: Config = serde_json::from_str(
            r#"{"version":1,"enabled":true,"allow_pairs":[[1,2],[3,4]],"protect_pairs":[[4,3]]}"#,
        )
        .unwrap();
        c.check(5).unwrap();
        assert!(c.permits((2, 1)));
        assert!(!c.permits((1, 3)));
        assert!(!c.permits((3, 4)));
        assert!(c.check(4).is_err());
    }
    #[test]
    fn bad_budgets_or_unknown_fields_are_refused() {
        for text in [
            r#"{"version":2,"enabled":true}"#,
            r#"{"version":1,"enabled":true,"max_seconds":0}"#,
            r#"{"version":1,"enabled":true,"max_pairs":0}"#,
            r#"{"version":1,"enabled":true,"protected":true}"#,
        ] {
            assert!(serde_json::from_str::<Config>(text).map_or(true, |c| c.check(5).is_err()));
        }
    }
}
