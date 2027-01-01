//! Contact-specific recovery for dynamic triangles, rods, and the separate
//! collision mesh. This module never modifies the accepted position buffers.
use super::escape_shell_geometry as geom;
#[path = "escape_local_streaks.rs"]
mod streaks;
pub(super) use streaks::Source;
use super::escape_witness::PrimitiveWitness;
use super::scene::{Fatal, FatalResult};
use crate::data::{DataSet, VertexProp, START_LINK_COLLISION_VERTEX as TAG};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
type P = [f32; 3];
type V = [f64; 3];
type Key = (u32, u32, bool);

fn err(s: impl std::fmt::Display) -> Fatal {
    Fatal::invariant(format!("PPF_ESCAPE: {s}"))
}
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(super) struct Scope {
    a: Region,
    b: Region,
}
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Region {
    pool: String,
    object_index: u32,
    vertices: BTreeSet<u32>,
}
impl Region {
    fn contains(&self, v: u32) -> bool {
        (self.pool == "static") == (v & TAG != 0) && self.vertices.contains(&(v & !TAG))
    }
    fn check(&self, data: &DataSet) -> FatalResult<()> {
        if !matches!(self.pool.as_str(), "static" | "dynamic") || self.vertices.is_empty() {
            return Err(err("empty mesh scope or invalid vertex pool"));
        }
        for &i in &self.vertices {
            if i >= TAG {
                return Err(err("scope vertices must be untagged"));
            }
            if self.pool == "static" {
                if i >= data.constraint.mesh.vertex.size {
                    return Err(err("fixed scope vertex outside mesh"));
                }
                // A static mesh is one native vertex pool, not one author object.
                let owners = data.statistics_static_object_index.as_slice();
                if !owners.is_empty() && owners.get(i as usize) != Some(&self.object_index) {
                    return Err(err("static scope object does not own vertex"));
                }
            } else {
                let prop = data
                    .prop
                    .vertex
                    .as_slice()
                    .get(i as usize)
                    .ok_or_else(|| err("dynamic scope vertex outside mesh"))?;
                if prop.object_index != self.object_index {
                    return Err(err("mesh scope object does not own vertex"));
                }
            }
        }
        Ok(())
    }
}
impl Scope {
    fn regions(&self, a: &[u32], b: &[u32]) -> Option<(&Region, &Region)> {
        [(&self.a, &self.b), (&self.b, &self.a)]
            .into_iter()
            .find(|(x, y)| a.iter().all(|&v| x.contains(v)) && b.iter().all(|&v| y.contains(v)))
    }
}
fn key(v: u32, props: &[VertexProp]) -> Key {
    if v & TAG != 0 {
        (u32::MAX, 0, true)
    } else {
        let p = props[v as usize];
        (p.object_index, p.pdrd_body_index, false)
    }
}
fn fixed(v: u32, props: &[VertexProp], driven: &[u32]) -> bool {
    v & TAG != 0 || {
        let p = props[v as usize];
        p.fix_index != 0
            || p.pdrd_body_index
                .checked_sub(1)
                .is_some_and(|b| driven.contains(&b))
    }
}
fn mixed_pressure_enabled()->bool {
    static ENABLED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ENABLED.get_or_init(||std::env::var_os("PPF_ESCAPE_MIXED_PRESSURE").is_some_and(|v|v=="1"))
}
fn mixed_pressure_pair(a:&[u32],b:&[u32],owners:(Key,Key),props:&[VertexProp],driven:&[u32])->bool {
    if a.is_empty() || b.is_empty() || owners.0.2 || owners.1.2
        || owners.0.0==u32::MAX || owners.1.0==u32::MAX || owners.0.0==owners.1.0
        || a.iter().chain(b).any(|&v|v&TAG!=0 || (v as usize)>=props.len()) {return false;}
    if !a.iter().all(|&v|key(v,props)==owners.0) || !b.iter().all(|&v|key(v,props)==owners.1) {return false;}
    let fixed_side=|side:&[u32]|side.iter().all(|&v|fixed(v,props,driven));
    let free_side=|side:&[u32]|side.iter().all(|&v|{
        let p=props[v as usize];p.fix_index==0 && p.pdrd_body_index==0 && p.mass.is_finite() && p.mass>0.0
    });
    let driven_side=|side:&[u32]|side.iter().all(|&v|props[v as usize].pdrd_body_index
        .checked_sub(1).is_some_and(|id|driven.contains(&id)));
    let (af,bf)=(fixed_side(a),fixed_side(b));
    (af && driven_side(a) && free_side(b)) || (bf && driven_side(b) && free_side(a))
        || (af && bf && (driven_side(a)||driven_side(b)))
}
const EARLY_DRIVER_MOTION_THRESHOLD:f64=1e-7;
fn early_driver_confirmed(driven_anchor:bool,motion:f64,relative:f64)->bool {
    driven_anchor && motion.is_finite() && relative.is_finite()
        && motion>EARLY_DRIVER_MOTION_THRESHOLD && relative>EARLY_DRIVER_MOTION_THRESHOLD
}
fn norm2(v: P) -> f32 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

#[cfg(test)]
mod mixed_pressure_tests {
    use super::*;
    #[test]
    fn mixed_pressure_early_support_requires_moving_original_driver() {
        assert!(early_driver_confirmed(true,1e-5,1e-5));
        assert!(!early_driver_confirmed(false,1e-5,1e-5));
        assert!(!early_driver_confirmed(true,0.0,1e-5));
        assert!(!early_driver_confirmed(true,-1e-5,1e-5));
        assert!(!early_driver_confirmed(true,f64::NAN,1e-5));
        assert!(!early_driver_confirmed(true,1e-5,0.0));
        assert!(!early_driver_confirmed(true,1e-5,-1e-5));
        assert!(!early_driver_confirmed(true,1e-5,f64::NAN));
        assert!(!early_driver_confirmed(true,1e-5,1e-7));
    }
    #[test]
    fn mixed_pressure_pair_requires_proved_distinct_dynamic_owners() {
        let mut props=[VertexProp::default();4];
        for p in &mut props {p.mass=1.0;}
        props[0].object_index=1;props[0].pdrd_body_index=1;
        props[1].object_index=2;props[2].object_index=2;
        props[3].object_index=3;props[3].fix_index=1;
        let owners=((1,1,false),(2,0,false));
        assert!(mixed_pressure_pair(&[0],&[1,2],owners,&props,&[0]));
        assert!(!mixed_pressure_pair(&[0],&[1,2],owners,&props,&[]),"undriven rigid is not fixed");
        assert!(!mixed_pressure_pair(&[0],&[1,3],owners,&props,&[0]),"mixed owner");
        assert!(!mixed_pressure_pair(&[TAG],&[1],((u32::MAX,0,true),owners.1),&props,&[0]));
        assert!(!mixed_pressure_pair(&[0],&[9],owners,&props,&[0]));
        assert!(!mixed_pressure_pair(&[1],&[2],((2,0,false),(2,0,false)),&props,&[]));
        assert!(mixed_pressure_pair(&[0],&[3],((1,1,false),(3,0,false)),&props,&[0]));
        assert!(!mixed_pressure_pair(&[1],&[3],((2,0,false),(3,0,false)),&props,&[]));
        props[0].pdrd_body_index=0;
        assert!(!mixed_pressure_pair(&[0],&[1],((1,0,false),(2,0,false)),&props,&[]));
    }
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn scale(a: V, s: f64) -> V {
    a.map(|v| v * s)
}
fn diff(a: P, b: P) -> V {
    std::array::from_fn(|i| f64::from(a[i]) - f64::from(b[i]))
}
fn unit(a: V) -> Option<V> {
    let len = dot(a, a).sqrt();
    (len > 1e-14 && len.is_finite()).then(|| scale(a, 1.0 / len))
}
fn xyz(data: &DataSet, x: &[f32], i: u32) -> P {
    if i & TAG != 0 {
        let p = data.constraint.mesh.vertex.as_slice()[(i & !TAG) as usize];
        [p[0], p[1], p[2]]
    } else {
        let i = 3 * i as usize;
        [x[i], x[i + 1], x[i + 2]]
    }
}
fn pts(data: &DataSet, x: &[f32], ids: &[u32]) -> Vec<P> {
    ids.iter().map(|&i| xyz(data, x, i)).collect()
}
fn mean_pos(data: &DataSet, x: &[f32], ids: &[u32]) -> V {
    let mut p = [0.0; 3];
    for &i in ids {
        let v = xyz(data, x, i);
        for k in 0..3 {
            p[k] += f64::from(v[k]);
        }
    }
    scale(p, 1.0 / ids.len() as f64)
}

#[derive(Clone, Debug)]
struct Hit {
    a: Vec<u32>,
    b: Vec<u32>,
    owners: (Key, Key),
    step: u32,
    progress: f64,
    toi: f32,
    score: f32,
    count: u32,
    curve: bool,
    early_mixed: bool,
}

/// Prefer allowing an animated, closing surface to enter the squeezed
/// material over deleting a stationary support. Require an actual nearby
/// face, opposed normal and approach along that normal at the same point.
fn opposing_driver(
    data: &DataSet,
    x: &[f32],
    prev: &[f32],
    props: &[VertexProp],
    driven: &[u32],
    hit: &Hit,
    scope: Option<&Scope>,
    allow_self: bool,
) -> Option<Hit> {
    if !hit.a.iter().all(|&i| fixed(i, props, driven))
        || hit.b.iter().any(|&i| i & TAG != 0)
        || hit.b.iter().all(|&i| fixed(i, props, driven))
    {
        return None;
    }
    let base = pts(data, x, &hit.a);
    let moving = pts(data, x, &hit.b);
    let n = geom::capture_direction(&base, &moving, 0.0)?;
    let displacement = |ids: &[u32]| {
        let a = mean_pos(data, x, ids);
        let b = mean_pos(data, prev, ids);
        std::array::from_fn(|i| a[i] - b[i])
    };
    let original_motion = dot(displacement(&hit.a), n);
    if original_motion > EARLY_DRIVER_MOTION_THRESHOLD {
        return None;
    }
    let mut choice = None;
    let mut nearest = f64::INFINITY;
    // A wrinkle can transmit the load to a wall a few edges away from the
    // actual driver. Look only on this connected patch. Require a second
    // narrow-phase proximity witness and motion towards the opposing side.
    let patch = expand_patch(data, props, &hit.b, None, 3).ok()?;
    for (j, face) in data.mesh.mesh.face.as_slice().iter().enumerate() {
        let f = [face[0], face[1], face[2]];
        if f.iter()
            .any(|v| hit.b.contains(v) || hit.a.contains(v) || !fixed(*v, props, driven))
        {
            continue;
        }
        let driver = key(f[0], props);
        if !f.iter().all(|&i| key(i, props) == driver) {
            continue;
        }
        let motion = displacement(&f);
        if dot(motion, n) >= -1e-8 {
            continue;
        }
        let mat =
            &data.param_arrays.face.as_slice()[data.prop.face.as_slice()[j].param_index as usize];
        let tri = [xyz(data, x, f[0]), xyz(data, x, f[1]), xyz(data, x, f[2])];
        for &vertex in &patch.ids {
            if fixed(vertex, props, driven) {
                continue;
            }
            // A moving alternative may only replace the original if it is
            // independently eligible. Never bypass the rigid pair policy.
            let moving_owner = key(vertex, props);
            if (driver.1 != 0 && moving_owner.1 != 0)
                || (!allow_self && driver == moving_owner)
                || scope.is_some_and(|q| q.regions(&f, &[vertex]).is_none())
            {
                continue;
            }
            let sample = xyz(data, x, vertex);
            let material =
                &data.param_arrays.vertex.as_slice()[props[vertex as usize].param_index as usize];
            let band = f64::from(0.5 * (mat.ghat + material.ghat));
            let reach =
                f64::from(mat.offset + material.offset) + band + (-dot(motion, n)).min(band);
            if box_lower(&tri, &[sample]) > reach {
                continue;
            }
            let Some(side) = geom::capture(&tri, &[sample; 3], 0.0) else {
                continue;
            };
            if side.initial_distance_m > reach || side.initial_distance_m >= nearest {
                continue;
            }
            let Some(dir) = geom::capture_direction(&tri, &[sample], 0.0) else {
                continue;
            };
            if dot(dir, n) > -0.6 || dot(motion, dir) <= 1e-8 {
                continue;
            }
            nearest = side.initial_distance_m;
            choice = Some(Hit {
                a: f.to_vec(),
                b: vec![vertex],
                owners: (driver, key(vertex, props)),
                ..hit.clone()
            });
        }
    }
    choice
}

/// Follow only the connected portion of the contact footprint. Cloth
/// elsewhere on the same object and other surfaces remain in CCD.
fn footprint(
    data: &DataSet,
    x: &[f32],
    props: &[VertexProp],
    hand: &Patch,
    ids: &[u32],
    scope: Option<&Region>,
) -> Vec<u32> {
    let owner = key(ids[0], props);
    let mut selected: BTreeSet<_> = ids.iter().copied().collect();
    let surface = pts(data, x, &hand.halo);
    for _ in 0..12 {
        let mut extra = BTreeSet::new();
        for edge in data.mesh.mesh.edge.as_slice() {
            let (a, b) = (edge[0], edge[1]);
            let (i, j) = match (selected.contains(&a), selected.contains(&b)) {
                (true, false) => (a, b),
                (false, true) => (b, a),
                _ => continue,
            };
            if hand.halo.contains(&j)
                || key(j, props) != owner
                || scope.is_some_and(|s| !s.contains(j))
            {
                continue;
            }
            let pj = xyz(data, x, j);
            let delta = diff(pj, xyz(data, x, i));
            let margin = (2.0 * hand.ghat + 2.0 * hand.offset).max(0.75 * dot(delta, delta).sqrt());
            if box_lower(&surface, &[pj]) <= margin {
                extra.insert(j);
            }
        }
        if extra.is_empty() || extra.len() + selected.len() > 256 {
            break;
        }
        selected.extend(extra);
    }
    selected.into_iter().collect()
}
/// Geometry primitives incident to an excluded vertex. Enumerate the exact
/// one-ring affected by start_link, including downgraded point/edge queries.
struct Patch {
    ids: Vec<u32>,
    halo: Vec<u32>,
    surface: Vec<Vec<u32>>,
    whole_closed: bool,
    offset: f64,
    ghat: f64,
}
struct Zone {
    id: u32,
    start: f64,
    steps: u32,
    a: Patch,
    b: Patch,
    anchor: Vec<u32>,
    other: Vec<u32>,
    normal: V,
    frame: Option<([u32; 3], V)>,
    safety: f64,
}
#[derive(Default)]
pub(super) struct Local {
    pub enabled: bool,
    pub acceleration: f64,
    allow_self: bool,
    scope: Option<Scope>,
    history: Option<Hit>,
    pressure_streaks: streaks::Tracker,
    mixed_pressure: streaks::MixedPressure,
    pub curve_witness: Option<PrimitiveWitness>,
    curve_history: Option<(f64, Hit)>,
    pending: Option<Hit>,
    zones: Vec<Zone>,
    next: u32,
    pub opened: u32,
    pub restored: u32,
}
impl Local {
    pub fn setup(
        &mut self,
        data: &DataSet,
        scope: Option<Scope>,
        allow_self: bool,
        bone_only: bool,
    ) -> FatalResult<()> {
        if let Some(q) = &scope {
            if bone_only {
                return Err(err("cannot combine mesh and bone scopes"));
            }
            q.a.check(data)?;
            q.b.check(data)?;
            if q.a.pool == q.b.pool
                && (q.a.object_index == q.b.object_index
                    || !q.a.vertices.is_disjoint(&q.b.vertices))
            {
                return Err(err("mesh scope requires two distinct objects"));
            }
        }
        self.enabled = !bone_only
            && (data.pdrd_vert_list.size < data.vertex.curr.size
                || data.constraint.mesh.vertex.size > 0);
        self.allow_self = allow_self && scope.is_none();
        self.scope = scope;
        Ok(())
    }
    pub fn scoped(&self) -> bool {
        self.scope.is_some()
    }
    pub fn begin(&mut self) {
        self.history = None;
        self.pressure_streaks = streaks::Tracker::default();
        self.mixed_pressure = streaks::MixedPressure::default();
        self.pending = None;
        self.curve_witness = None;
    }
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }
    pub(super) fn early_pending_needs_check(&self)->bool {
        self.pending.as_ref().is_some_and(|h|h.early_mixed)
    }
    /// Reject the early vote before B0 if its fixed side is not a proven
    /// moving driver, or a different opposing driver would replace it.
    pub(super) fn confirm_early_pending(&mut self,data:&DataSet,x:&[f32],prev:&[f32],
        props:&[VertexProp],driven:&[u32])->bool {
        let Some(h)=self.pending.as_ref() else {return false;};
        if !h.early_mixed {return true;}
        let anchor_driven=h.a.iter().all(|&v|v&TAG==0 && props[v as usize].pdrd_body_index
            .checked_sub(1).is_some_and(|body|driven.contains(&body)));
        let normal=geom::capture_direction(&pts(data,x,&h.a),&pts(data,x,&h.b),0.0);
        let current=mean_pos(data,x,&h.a);let previous=mean_pos(data,prev,&h.a);
        let a_delta:[f64;3]=std::array::from_fn(|i|current[i]-previous[i]);
        let current_b=mean_pos(data,x,&h.b);let previous_b=mean_pos(data,prev,&h.b);
        let b_delta:[f64;3]=std::array::from_fn(|i|current_b[i]-previous_b[i]);
        let relative_delta:[f64;3]=std::array::from_fn(|i|a_delta[i]-b_delta[i]);
        let motion=normal.map(|n|dot(a_delta,n)).unwrap_or(f64::NAN);
        let relative=normal.map(|n|dot(relative_delta,n)).unwrap_or(f64::NAN);
        let confirmed=early_driver_confirmed(anchor_driven,motion,relative);
        ::log::info!("PPF_LOCAL_MIXED_EARLY motion={motion:.9e} relative={relative:.9e} confirmed={confirmed}");
        if confirmed {true} else {self.pending=None;false}
    }
    pub fn count(&self) -> usize {
        self.zones.len()
    }
    pub fn remaining(&self) -> Vec<u32> {
        self.zones.iter().map(|z| z.id).collect()
    }
    pub fn links(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for z in &self.zones {
            for &a in &z.a.ids {
                for &b in &z.b.ids {
                    out.push(if a & TAG != 0 { (b, a) } else { (a, b) });
                }
            }
        }
        out
    }
    // Wait for a repeated, severe CCD loss of progress. An expensive linear
    // solve, an isolated impact, or hitting an iteration cap is insufficient.
    pub fn capture_extra(&self, step: u32, progress: f64, finish_priority: bool, has_driven: bool) -> bool {
        (streaks::mixed_capture(self.enabled,self.pending.is_some(),self.scope.is_some(),finish_priority,step,progress)
            && has_driven && self.mixed_pressure.permits_step(step) && mixed_pressure_enabled())
            || streaks::capture_extra(&self.pressure_streaks, self.enabled, self.pending.is_some(),
                step, progress, finish_priority)
    }
    pub fn sample(&self, step: u32, cap: u32, progress: f64, toi: f32,
        source: Source, finish_priority: bool, has_driven: bool) -> bool {
        (streaks::mixed_sample(self.enabled,self.pending.is_some(),self.scope.is_some(),finish_priority,step,progress,toi,source)
            && has_driven && self.mixed_pressure.permits_step(step) && mixed_pressure_enabled())
            || streaks::sample(&self.pressure_streaks, self.enabled, self.pending.is_some(),
                step, cap, progress, toi, source, finish_priority)
    }
    pub fn observe(
        &mut self,
        w: PrimitiveWitness,
        step: u32,
        progress: f64,
        props: &[VertexProp],
        driven: &[u32],
        source: Source,
        finish_priority: bool,
    ) -> bool {
        self.observe_inner(w, step, progress, props, driven, None, Some(source), finish_priority)
    }
    pub fn curve_rejected(
        &mut self,
        start: f64,
        retry: u32,
        props: &[VertexProp],
        driven: &[u32],
    ) -> bool {
        let Some(w) = self.curve_witness.take() else {
            self.curve_history = None;
            return false;
        };
        self.observe_inner(w, retry, 0.0, props, driven, Some(start), None, false)
    }
    fn observe_inner(
        &mut self,
        w: PrimitiveWitness,
        step: u32,
        progress: f64,
        props: &[VertexProp],
        driven: &[u32],
        curve: Option<f64>,
        source: Option<Source>,
        finish_priority: bool,
    ) -> bool {
        let (mut a, mut b) = (w.a[..w.na].to_vec(), w.b[..w.nb].to_vec());
        if a.is_empty() || b.is_empty() || a.iter().any(|v| b.contains(v)) {
            return false;
        }
        let (mut ka, mut kb) = (key(a[0], props), key(b[0], props));
        if !a.iter().all(|&v| key(v, props) == ka) || !b.iter().all(|&v| key(v, props) == kb) {
            return false;
        }
        if ka.1 != 0 && kb.1 != 0 {
            return false;
        }
        if (!self.allow_self && ka == kb)
            || self.scope.as_ref().is_some_and(|s| {
                ![&s.a, &s.b]
                    .iter()
                    .any(|r| a.iter().all(|&i| r.contains(i)) || b.iter().all(|&i| r.contains(i)))
            })
        {
            return false;
        }
        let (fa, fb) = (
            a.iter().all(|&v| fixed(v, props, driven)),
            b.iter().all(|&v| fixed(v, props, driven)),
        );
        // A driven proxy can hit a pinned wall both during Newton and in
        // the final curve sweep. Neither side receives a force. A single
        // witness never permits any exclusion, even for two authored rows.
        if fa && fb && (ka == kb || (ka.1 == 0 && kb.1 == 0 && curve.is_none())) {
            return false;
        }
        let (mut da, mut db) = (norm2(w.da), norm2(w.db));
        if (fb && (!fa || (fa && (kb.1 != 0 && ka.1 == 0 || ka.2))))
            || (!fa && !fb && (kb < ka || (ka == kb && b.iter().min() < a.iter().min())))
        {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut ka, &mut kb);
            std::mem::swap(&mut da, &mut db);
        }
        let mut h = Hit {
            a,
            b,
            owners: (ka, kb),
            step,
            progress,
            toi: w.toi,
            score: da.sqrt() + db.sqrt(),
            count: 1,
            curve: curve.is_some(),
            early_mixed: false,
        };
        if curve.is_none() && step<32 && mixed_pressure_enabled() {
            let eligible=self.enabled && finish_priority && self.scope.is_none() && self.pending.is_none()
                && mixed_pressure_pair(&h.a,&h.b,h.owners,props,driven);
            let count=self.mixed_pressure.observe(eligible,source.unwrap_or(Source::Rigidify),h.owners,
                &h.a,&h.b,step,progress,h.toi);
            if count>=3 {h.count=count;h.early_mixed=true;self.pending=Some(h);return true;}
            return false;
        }
        if let Some(start) = curve {
            if let Some((t, p)) = self.curve_history.take() {
                if start == t && h.owners == p.owners && step == p.step + 1 {
                    h.count = p.count + 1;
                }
            }
            ::log::info!(
                "PPF_LOCAL_CURVE start={start:.10} retry={step} a={:?} b={:?} toi={} votes={}",
                h.a,
                h.b,
                h.toi,
                h.count
            );
            if h.count >= 3 && (h.toi < 0.035 || step >= 6) {
                self.pending = Some(h);
                return true;
            }
            self.curve_history = Some((start, h));
            return false;
        }
        if finish_priority {
            let Some(source) = source else { return false; };
            let a_fixed = h.a.iter().all(|&v| fixed(v, props, driven));
            let b_fixed = h.b.iter().all(|&v| fixed(v, props, driven));
            let subject = (a_fixed && !b_fixed && h.owners.0 != h.owners.1).then_some(h.owners.1);
            h.count = self.pressure_streaks.observe(source, h.owners, subject, step, progress);
            if h.count == 0 { return false; }
            ::log::info!("PPF_LOCAL_WITNESS step={step} progress={progress:.7} a={:?} b={:?} owners={:?} toi={} votes={}",h.a,h.b,h.owners,h.toi,h.count);
            if h.count >= 3 { self.pending = Some(h); return true; }
            return false;
        }
        if let Some(p) = self.history.as_ref() {
            if p.step == step {
                return false;
            }
            if step > p.step
                && step - p.step <= 32
                && p.owners == h.owners
                && progress >= p.progress
                && progress - p.progress < 0.0125
            {
                h.count = p.count + 1;
            }
        }
        ::log::info!("PPF_LOCAL_WITNESS step={step} progress={progress:.7} a={:?} b={:?} owners={:?} toi={} votes={}",h.a,h.b,h.owners,h.toi,h.count);
        if h.count >= 3 {
            self.pending = Some(h);
            true
        } else {
            self.history = Some(h);
            false
        }
    }
}

fn frame(a: P, b: P, c: P) -> Option<[V; 3]> {
    let dir = unit(diff(b, a))?;
    let other = diff(c, a);
    let y = unit(std::array::from_fn(|i| other[i] - dot(dir, other) * dir[i]))?;
    let z = [
        dir[1] * y[2] - dir[2] * y[1],
        dir[2] * y[0] - dir[0] * y[2],
        dir[0] * y[1] - dir[1] * y[0],
    ];
    Some([dir, y, z])
}
fn basis(data: &DataSet, x: &[f32], f: [u32; 3]) -> Option<[V; 3]> {
    frame(xyz(data, x, f[0]), xyz(data, x, f[1]), xyz(data, x, f[2]))
}
fn material_frame(
    data: &DataSet,
    x: &[f32],
    patch: &Patch,
    seeds: &[u32],
    normal: V,
) -> Option<([u32; 3], V)> {
    let mut best = None;
    let mut high = -1.0;
    for face in patch
        .surface
        .iter()
        .filter(|f| f.len() == 3 && seeds.iter().all(|i| f.contains(i)))
    {
        let tri = [face[0], face[1], face[2]];
        if let Some(base) = basis(data, x, tri) {
            let local = base.map(|d| dot(normal, d));
            if local[2].abs() > high {
                best = Some((tri, local));
                high = local[2].abs();
            }
        }
    }
    best
}
fn expand_patch(
    data: &DataSet,
    props: &[VertexProp],
    ids: &[u32],
    region: Option<&Region>,
    rings: usize,
) -> FatalResult<Patch> {
    let tag = ids[0] & TAG;
    let owner = key(ids[0], props);
    let col = &data.constraint.mesh;
    let (edges, faces) = if tag == 0 {
        (
            data.mesh.mesh.edge.as_slice(),
            data.mesh.mesh.face.as_slice(),
        )
    } else {
        (col.edge.as_slice(), col.face.as_slice())
    };
    let mut seeds: BTreeSet<_> = ids.iter().copied().collect();
    let valid = |v| key(v, props) == owner && region.is_none_or(|r| r.contains(v));
    // Work proportional to the topology only at a new opening, never per Newton step.
    for _ in 0..rings {
        let mut more = seeds.clone();
        for e in edges {
            let (a, b) = (e[0] | tag, e[1] | tag);
            if seeds.contains(&a) && valid(b) {
                more.insert(b);
            }
            if seeds.contains(&b) && valid(a) {
                more.insert(a);
            }
        }
        if more.len() > 128 || more.len() == seeds.len() {
            break;
        }
        seeds = more;
    }
    // A link implicitly affects every edge/face incident to a vertex. Erode
    // explicit user masks and mixed-owner seams so their boundary stays strict.
    let mut remove = BTreeSet::new();
    for f in faces {
        let f = [f[0] | tag, f[1] | tag, f[2] | tag];
        if f.iter().any(|i| seeds.contains(i)) && !f.iter().all(|&v| valid(v)) {
            remove.extend(f);
        }
    }
    for e in edges {
        let e = [e[0] | tag, e[1] | tag];
        if e.iter().any(|i| seeds.contains(i)) && !e.iter().all(|&v| valid(v)) {
            remove.extend(e);
        }
    }
    seeds.retain(|v| !remove.contains(v));
    if seeds.is_empty() || !ids.iter().any(|v| seeds.contains(v)) {
        return Err(err("no interior vertex of authorized mesh patch"));
    }
    let mut halo = seeds.clone();
    let mut surface = Vec::new();
    let mut covered = BTreeSet::new();
    let mut face_edges = BTreeMap::<(u32, u32), usize>::new();
    let (mut offset, mut ghat) = (0_f64, 0_f64);
    let mut material = |o: f32, g: f32| -> FatalResult<()> {
        if !o.is_finite() || !g.is_finite() {
            return Err(err("nonfinite material"));
        }
        offset = offset.max(o.into());
        ghat = ghat.max(g.into());
        Ok(())
    };
    for (i, f) in faces.iter().enumerate() {
        let f = [f[0] | tag, f[1] | tag, f[2] | tag];
        if !f.iter().any(|v| seeds.contains(v)) {
            continue;
        }
        let p = if tag == 0 {
            data.prop.face.as_slice()[i]
        } else {
            col.prop.face.as_slice()[i]
        };
        let v = if tag == 0 {
            data.param_arrays.face.as_slice()
        } else {
            col.param_arrays.face.as_slice()
        };
        let m = v
            .get(p.param_index as usize)
            .ok_or_else(|| err("unknown face material"))?;
        material(m.offset, m.ghat)?;
        halo.extend(f);
        covered.extend(f);
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            *face_edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
        surface.push(f.to_vec());
    }
    for (i, e) in edges.iter().enumerate() {
        let (a, b) = (e[0] | tag, e[1] | tag);
        if !seeds.contains(&a) && !seeds.contains(&b) {
            continue;
        }
        let p = if tag == 0 {
            data.prop.edge.as_slice()[i]
        } else {
            col.prop.edge.as_slice()[i]
        };
        let v = if tag == 0 {
            data.param_arrays.edge.as_slice()
        } else {
            col.param_arrays.edge.as_slice()
        };
        let m = v
            .get(p.param_index as usize)
            .ok_or_else(|| err("unknown edge material"))?;
        material(m.offset, m.ghat)?;
        halo.extend([a, b]);
        covered.extend([a, b]);
        if !face_edges.contains_key(&(a.min(b), a.max(b))) {
            surface.push(vec![a, b]);
        }
    }
    for &i in &halo {
        let k = (i & !TAG) as usize;
        let p = if tag == 0 {
            props[k]
        } else {
            col.prop.vertex.as_slice()[k]
        };
        let v = if tag == 0 {
            data.param_arrays.vertex.as_slice()
        } else {
            col.param_arrays.vertex.as_slice()
        };
        let m = v
            .get(p.param_index as usize)
            .ok_or_else(|| err("unknown vertex material"))?;
        material(m.offset, m.ghat)?;
        if !covered.contains(&i) {
            surface.push(vec![i]);
        }
    }
    let whole_closed = seeds == halo
        && !face_edges.is_empty()
        && face_edges.values().all(|&count| count == 2)
        && surface.iter().all(|f| f.len() == 3);
    Ok(Patch {
        whole_closed,
        ids: seeds.into_iter().collect(),
        halo: halo.into_iter().collect(),
        surface,
        offset,
        ghat,
    })
}
impl Zone {
    fn axis(&self, data: &DataSet, x: &[f32]) -> Option<V> {
        if let Some((f, r)) = self.frame {
            let axes = basis(data, x, f)?;
            unit(std::array::from_fn(|i| {
                axes[0][i] * r[0] + axes[1][i] * r[1] + axes[2][i] * r[2]
            }))
        } else {
            Some(self.normal)
        }
    }
    fn gap(&self, data: &DataSet, x: &[f32]) -> Option<f64> {
        let n = self.axis(data, x)?;
        let a = pts(data, x, &self.anchor);
        let b = pts(data, x, &self.other);
        let primary = geom::oriented_clearance(&a, &b, n)?;
        let outer_a = pts(data, x, &self.a.halo);
        let outer_b = pts(data, x, &self.b.halo);
        // With two complete solid boundaries, one body can exit through
        // the opposite side, or lie wholly inside the other with positive
        // surface distance. Use a support-plane witness in any direction.
        if self.a.whole_closed && self.b.whole_closed {
            return super::escape_geometry::measure(&outer_a, &outer_b).map(|s| s.gap);
        }
        let full = geom::oriented_clearance(&outer_a, &outer_b, n)?;
        if full > self.safety {
            return Some(full);
        }
        // Lateral separation is valid for a patch that slipped clear of
        // an edge. A fully reversed normal alone must never close the patch.
        let center_a = mean_pos(data, x, &self.anchor);
        let center_b = mean_pos(data, x, &self.other);
        let d = std::array::from_fn(|i| center_b[i] - center_a[i]);
        if let Some(side) = unit(std::array::from_fn(|i| d[i] - dot(d, n) * n[i])) {
            let gap = geom::oriented_clearance(&outer_a, &outer_b, side)?;
            if gap > self.safety {
                return Some(gap);
            }
        }
        if primary <= self.safety {
            return Some(primary);
        }
        // The 1-ring may be concave. Certify the excluded primitives, not
        // just their seeds: a single unseparated edge keeps the zone open.
        let mut min = primary;
        let left: Vec<_> = self.a.surface.iter().map(|v| pts(data, x, v)).collect();
        let right: Vec<_> = self.b.surface.iter().map(|v| pts(data, x, v)).collect();
        for p in &left {
            for q in &right {
                let d = box_lower(p, q);
                let bound = if d > self.safety {
                    d
                } else {
                    geom::primitive_distance(p, q)?
                };
                min = min.min(bound);
                if min <= self.safety {
                    return Some(min);
                }
            }
        }
        Some(min)
    }
}
fn box_lower(a: &[P], b: &[P]) -> f64 {
    let span = |values: &[P], i: usize| {
        values
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p[i].into()), hi.max(p[i].into()))
            })
    };
    (0..3)
        .map(|i| {
            let (x, y) = span(a, i);
            let (s, t) = span(b, i);
            (x - t).max(s - y)
        })
        .fold(0., f64::max)
        * (1. - 8. * f64::EPSILON)
}

impl Local {
    pub fn open(
        &mut self,
        data: &DataSet,
        x: &[f32],
        prev: &[f32],
        props: &[VertexProp],
        driven: &[u32],
        start: f64,
    ) -> FatalResult<Option<serde_json::Value>> {
        let Some(mut hit) = self.pending.take() else {
            return Ok(None);
        };
        let original = hit.a.clone();
        if !hit.early_mixed {
        if let Some(other) = opposing_driver(data, x, prev, props, driven, &hit, self.scope.as_ref(), self.allow_self) {
            // A moving, already contacting obstacle on the opposite side of
            // the same material point takes priority over a stationary wall.
            if !self.allow_self && other.owners.0 == other.owners.1 {
                return Ok(None);
            }
            hit = other;
        }
        }
        let (ra, rb) = if let Some(q) = &self.scope {
            let Some((a, b)) = q.regions(&hit.a, &hit.b) else {
                return Ok(None);
            };
            (Some(a), Some(b))
        } else {
            (None, None)
        };
        let same = hit.owners.0 == hit.owners.1;
        let mut patches = None;
        for rings in (0..=3).rev() {
            let a = expand_patch(data, props, &hit.a, ra, rings)?;
            let contact_vertices = if rings > 0
                && hit
                    .a
                    .iter()
                    .all(|&i| i & TAG == 0 && fixed(i, props, driven))
            {
                footprint(data, x, props, &a, &hit.b, rb)
            } else {
                hit.b.clone()
            };
            let b = expand_patch(
                data,
                props,
                &contact_vertices,
                rb,
                if contact_vertices.len() > hit.b.len() {
                    1
                } else {
                    rings
                },
            )?;
            if !a.halo.iter().any(|v| b.halo.binary_search(v).is_ok()) {
                patches = Some((a, b));
                break;
            }
        }
        let Some((a, b)) = patches else {
            return Ok(None);
        };
        // A retry without a new exclusion can never make progress. Do not
        // append repeated/subset zones at the same pose even if the same
        // contact was rediscovered with opposite orientation.
        if !self.zones.is_empty() && a.ids.iter().all(|i| b.ids.iter().all(|j| {
            self.zones.iter().any(|z| {
                (z.a.ids.binary_search(i).is_ok() && z.b.ids.binary_search(j).is_ok())
                    || (z.a.ids.binary_search(j).is_ok() && z.b.ids.binary_search(i).is_ok())
            })
        })) { return Ok(None); }
        let ap = pts(data, x, &hit.a);
        let bp = pts(data, x, &hit.b);
        let Some(normal) = geom::capture_direction(&ap, &bp, 0.0) else {
            return Ok(None);
        };
        let safety = 2.0 * a.offset.max(b.offset) + (0.05 * a.ghat.max(b.ghat)).max(1.0e-6);
        let frame = material_frame(data, x, &a, &hit.a, normal);
        self.next += 1;
        let zone = Zone {
            id: self.next,
            start,
            steps: 0,
            a,
            b,
            anchor: hit.a,
            other: hit.b,
            normal,
            frame,
            safety,
        };
        let event = serde_json::json!({"event":"mesh_release","zone":zone.id,"time":start,
            "a":zone.a.ids,"b":zone.b.ids,"witness_a":zone.anchor,"witness_b":zone.other,
            "closed_hulls":zone.a.whole_closed && zone.b.whole_closed,
            "source":if hit.curve {"curve_mesh"} else {"newton_mesh"},"self_contact":same,"step":hit.step,"toi":hit.toi,"limiting_primitive":original,
            "votes":hit.count,"motion":hit.score,"required_m":safety,"normal":normal,
            "gap_bound_m":geom::oriented_clearance(&ap,&bp,normal)});
        self.zones.push(zone);
        self.curve_history = None;
        self.opened += 1;
        Ok(Some(event))
    }
    pub fn accepted(
        &mut self,
        data: &DataSet,
        x: &[f32],
        end: f64,
        max_seconds: f64,
        finish_priority: bool,
    ) -> FatalResult<(bool, Vec<serde_json::Value>, bool)> {
        let before = self.zones.len();
        let mut events = Vec::new();
        let mut expired = false;
        let mut closed = Vec::new();
        for z in &mut self.zones {
            z.steps += 1;
            let gap = z
                .gap(data, x)
                .ok_or_else(|| err("nonfinite or degenerate active patch"))?;
            let age = end - z.start;
            let event = if gap > z.safety && (finish_priority || age <= max_seconds) {
                closed.push(z.id);
                "mesh_restore"
            } else if age >= max_seconds {
                expired = true;
                if finish_priority { "mesh_held" } else { "mesh_timeout" }
            } else {
                "mesh_held"
            };
            events.push(serde_json::json!({"event":event,"zone":z.id,"time":end,"start":z.start,
                "steps":z.steps,"required_m":z.safety,"gap_bound_m":gap,"remaining_s":(max_seconds-age).max(0.0)}));
        }
        self.zones.retain(|z| !closed.contains(&z.id));
        self.restored += closed.len() as u32;
        Ok((before != self.zones.len(), events, expired))
    }
    pub fn accelerate(
        &self,
        data: &DataSet,
        x: &[f32],
        prev: &[f32],
        prev_dt: f64,
        dt: f64,
        props: &[VertexProp],
        driven: &[u32],
        out: &mut Vec<(u32, P)>,
    ) -> FatalResult<()> {
        let mut sums = BTreeMap::<u32, V>::new();
        for z in &self.zones {
            let n = z
                .axis(data, x)
                .ok_or_else(|| err("invalid material normal"))?;
            let a = pts(data, x, &z.anchor);
            let b = pts(data, x, &z.other);
            let gap = geom::oriented_clearance(&a, &b, n).ok_or_else(|| err("gap unavailable"))?;
            let desired = z.safety + 0.25 * z.a.ghat.max(z.b.ghat);
            let velocity = |ids: &[u32]| {
                if !(prev_dt > 0.0 && prev_dt.is_finite()) {
                    return 0.0;
                }
                (dot(mean_pos(data, x, ids), n) - dot(mean_pos(data, prev, ids), n)) / prev_dt
            };
            let driver_speed = velocity(&z.anchor);
            let speed = velocity(&z.other) - driver_speed;
            // Damped unilateral recovery, evaluated in the moving anchor
            // frame. Always cap both the acceleration and the velocity change.
            // Never attract a patch back to a receding hand.
            let omega = 48.0_f64.min(0.6 / dt);
            let cap = self.acceleration.min(0.12 / dt);
            let response = |distance: f64, rate: f64| {
                if distance >= desired {
                    return 0.0;
                }
                (omega * omega * (desired - distance) - 2.0 * omega * rate.max(0.0))
                    .min((0.4 - rate) / dt)
                    .clamp(0.0, cap)
            };
            let want = response(gap, speed);
            let free = |v: u32| !fixed(v, props, driven) && props[v as usize].mass > 0.0;
            let mass = |ids: &[u32]| {
                ids.iter()
                    .copied()
                    .filter(|&v| free(v))
                    .map(|i| f64::from(props[i as usize].mass))
                    .sum::<f64>()
            };
            let (ma, mb) = (mass(&z.a.ids), mass(&z.b.ids));
            if ma == 0.0 && mb > 0.0 {
                // The removed primitive pairs form a conservative stencil,
                // not a uniformly loaded cloth region. Only press points
                // under the actual driver, each using its own depth and rate.
                let driver = pts(data, x, &z.a.ids);
                let pad = (2.0 * desired).max(z.a.ghat);
                for &i in z.b.ids.iter().filter(|&&i| free(i)) {
                    let point = xyz(data, x, i);
                    let distance = geom::oriented_clearance(&a, &[point], n)
                        .ok_or_else(|| err("lost contact normal"))?;
                    let on_plane =
                        std::array::from_fn(|j| (f64::from(point[j]) - distance * n[j]) as f32);
                    if box_lower(&driver, &[on_plane]) > pad {
                        continue;
                    }
                    let correction = response(distance, velocity(&[i]) - driver_speed);
                    if correction <= 0.0 {
                        continue;
                    }
                    let sum = sums.entry(i).or_default();
                    for j in 0..3 {
                        sum[j] += correction * n[j];
                    }
                }
                continue;
            }
            if want <= 0.0 {
                continue;
            }
            let ratio = if ma > 0.0 && mb > 0.0 {
                [mb / (ma + mb), ma / (ma + mb)]
            } else {
                [1.0, 1.0]
            };
            for (ids, sign) in [(&z.a.ids, -ratio[0]), (&z.b.ids, ratio[1])] {
                for &i in ids.iter().filter(|&&i| free(i)) {
                    let sum = sums.entry(i).or_default();
                    for j in 0..3 {
                        sum[j] += sign * want * n[j];
                    }
                }
            }
        }
        for (i, d) in sums {
            let magnitude = dot(d, d).sqrt();
            let factor = if magnitude > 0.0 {
                (self.acceleration.min(0.12 / dt) / magnitude).min(1.0)
            } else {
                0.0
            };
            out.push((i, d.map(|v| (factor * v) as f32)));
        }
        Ok(())
    }
}
