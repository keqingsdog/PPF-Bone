use crate::data::{
    DataSet, EdgeParam, EdgeProp, FaceParam, FaceProp, ParamSet, VertexParam, VertexProp,
};
use ppf_cts_compute::{Device, Handle, Pod};

use super::{
    ccd,
    contact::{Contact, CutCapture, MeshRefs, Windows},
    intersection,
};

#[path = "escape_shell_witness.rs"]
mod static_collider;

#[derive(Clone, Copy)]
struct Side {
    ids: [u32; 3],
    len: usize,
    anchor: VertexProp,
    body: u32,
    fixed: bool,
    allows: bool,
    offset: f32,
    ghat: f32,
}

impl Side {
    fn new(
        ids: &[u32],
        props: &[VertexProp],
        fixed: bool,
        allows: bool,
        offset: f32,
        ghat: f32,
    ) -> Option<Self> {
        let anchor = *props.get(*ids.first()? as usize)?;
        let mut stored = [0; 3];
        stored[..ids.len()].copy_from_slice(ids);
        let mut body = anchor.pdrd_body_index;
        for &id in ids {
            if props.get(id as usize)?.pdrd_body_index != body {
                body = 0;
            }
        }
        Some(Self {
            ids: stored,
            len: ids.len(),
            anchor,
            body,
            fixed,
            allows,
            offset,
            ghat,
        })
    }

    fn vertices(&self) -> &[u32] {
        &self.ids[..self.len]
    }
}

#[derive(Default)]
struct Links {
    offsets: Vec<u32>,
    index: Vec<u32>,
    mode: u32,
}

impl Links {
    fn read(device: &mut impl Device, mesh: MeshRefs) -> Option<Self> {
        let mode = mesh.start_link.present;
        match mode {
            0 => Some(Self::default()),
            1..=3 => Some(Self {
                offsets: read(device, mesh.start_link.offset)?,
                index: read(device, mesh.start_link.index)?,
                mode,
            }),
            _ => None,
        }
    }

    fn linked(&self, a: Side, b: Side) -> Option<bool> {
        if self.mode == 0 {
            return Some(false);
        }
        let width = if self.mode == 3 { 2 } else { 1 };
        for &id in a.vertices() {
            let i = id as usize;
            let start = *self.offsets.get(i)? as usize * width;
            let end = *self.offsets.get(i + 1)? as usize * width;
            for range in self.index.get(start..end)?.chunks_exact(width) {
                if b.vertices()
                    .iter()
                    .any(|v| (range[0]..=range[width - 1]).contains(v))
                {
                    return Some(true);
                }
            }
        }
        Some(false)
    }
}

fn masks_admit(a: u32, b: u32) -> bool {
    let mask = |x| if x == 0 { u32::MAX } else { x };
    let aa = mask(a);
    let bb = mask(b);
    aa & (bb >> 16) & 0xffff != 0 && bb & (aa >> 16) & 0xffff != 0
}

fn admitted(a: Side, b: Side, links: &Links) -> Option<bool> {
    if !masks_admit(a.anchor.collision_filter, b.anchor.collision_filter)
        || (a.fixed && b.fixed)
        || (a.body != 0 && a.body == b.body)
        || (a.anchor.collider && b.anchor.collider)
        || intersection::tolerated(
            a.anchor.object_index,
            a.anchor.group_index,
            a.anchor.intersect_policy,
            b.anchor.object_index,
            b.anchor.group_index,
            b.anchor.intersect_policy,
            a.allows,
            b.allows,
        )
    {
        return Some(false);
    }
    links.linked(a, b).map(|linked| !linked)
}

fn read<T: Default + Pod>(device: &mut impl Device, handle: Handle) -> Option<Vec<T>> {
    if handle.size == 0 {
        return Some(Vec::new());
    }
    let mut values = vec![T::default(); handle.size as usize];
    // POD device buffers use a size expressed in elements. Read exactly that
    // many objects from the device handle, leaving its existing mirror alone.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            values.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(values.as_slice()),
        )
    };
    device.read(handle, 0, bytes).ok()?;
    Some(values)
}

fn positions(device: &mut impl Device, handle: Handle) -> Option<Vec<[f32; 3]>> {
    let raw = read::<f32>(device, handle)?;
    raw.len()
        .is_multiple_of(3)
        .then(|| raw.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect())
}

#[derive(Clone, Copy)]
struct SweptBox {
    lo: [f32; 3],
    hi: [f32; 3],
}

impl SweptBox {
    fn new(side: Side, frame: &ccd::SweepFrame<'_>, t: f32) -> Self {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &v in side.vertices() {
            let p = frame.x0[v as usize];
            let end = frame.x1[v as usize];
            for i in 0..3 {
                let q = p[i] + t * (end[i] - p[i]);
                lo[i] = lo[i].min(p[i]).min(q);
                hi[i] = hi[i].max(p[i]).max(q);
            }
        }
        let margin = side.offset + 0.5 * side.ghat;
        Self {
            lo: lo.map(|v| v - margin),
            hi: hi.map(|v| v + margin),
        }
    }

    fn overlaps(self, other: Self) -> bool {
        (0..3).all(|i| self.lo[i] <= other.hi[i] && other.lo[i] <= self.hi[i])
    }
}

#[derive(Clone, Copy)]
enum Sweep {
    PointPoint(u32, u32),
    PointEdge(u32, [u32; 2]),
    PointFace(u32, [u32; 3]),
    EdgeEdge([u32; 2], [u32; 2]),
}

impl Sweep {
    fn filter(self, frame: &ccd::SweepFrame<'_>, offset: f32, ghat: f32) -> ccd::Filter {
        let mut filter = ccd::Filter::new(frame.param.line_search_max_t);
        match self {
            Self::PointPoint(a, b) => ccd::point_point(frame, &mut filter, a, b, offset, ghat),
            Self::PointEdge(p, edge) => {
                ccd::point_edge(frame, &mut filter, p, edge, (p, edge[0]), offset, ghat)
            }
            Self::PointFace(p, face) => {
                ccd::point_triangle(frame, &mut filter, p, face, (p, face[0]), offset, ghat)
            }
            Self::EdgeEdge(a, b) => {
                ccd::edge_edge(frame, &mut filter, a, b, (a[0], b[0]), offset, ghat)
            }
        }
        filter
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    side: Side,
    sweep: Sweep,
    space: &'static str,
    slot: usize,
    offset: f32,
    ghat: f32,
    toi: f32,
}

struct ReplayEvidence {
    query: Option<Side>,
    candidates: Vec<Candidate>,
    static_hits: Vec<PrimitiveWitness>,
    positions: Option<WitnessPositions>,
}

struct WitnessPositions {
    start: Vec<[f32; 3]>,
    end: Vec<[f32; 3]>,
}

impl WitnessPositions {
    fn mean_displacement(&self, ids: &[u32]) -> Option<[f32; 3]> {
        let mut sum = [0.0_f64; 3];
        for &id in ids {
            if id & crate::data::START_LINK_COLLISION_VERTEX != 0 {
                continue;
            }
            let start = self.start.get(id as usize)?;
            let end = self.end.get(id as usize)?;
            for axis in 0..3 {
                sum[axis] += f64::from(end[axis]) - f64::from(start[axis]);
            }
        }
        let mean = sum.map(|value| (value / ids.len() as f64) as f32);
        mean.iter().all(|value| value.is_finite()).then_some(mean)
    }
}

fn agrees(cpu_toi: f32, gpu_toi: f32, max_t: f32) -> bool {
    cpu_toi < max_t
        && (cpu_toi == gpu_toi
            || (cpu_toi > 0.0
                && gpu_toi > 0.0
                && cpu_toi.to_bits().abs_diff(gpu_toi.to_bits()) <= 32))
}

/// The exact vertex IDs passed to the replayed narrow phase. IDs in the
/// separate static collider pool have START_LINK_COLLISION_VERTEX set.
/// A shared-vertex edge pair can be replayed as a point and the opposite
/// edge. In that case the point's source edge does not enter this witness.
#[derive(Debug, Clone, Copy)]
pub(super) struct PrimitiveWitness {
    pub a: [u32; 3],
    pub na: usize,
    pub b: [u32; 3],
    pub nb: usize,
    /// Narrow-phase TOI in chord coordinates (native sweep or legacy replay).
    pub toi: f32,
    /// Mean requested world displacement over the full unfiltered chord.
    pub da: [f32; 3],
    pub db: [f32; 3],
}

impl PrimitiveWitness {
    fn from_candidate(candidate: &Candidate) -> Self {
        Self::from_sweep(candidate.sweep, candidate.toi)
    }

    fn from_sweep(sweep: Sweep, toi: f32) -> Self {
        let (a, na, b, nb) = match sweep {
            Sweep::PointPoint(a, b) => ([a, 0, 0], 1, [b, 0, 0], 1),
            Sweep::PointEdge(a, [b, c]) => ([a, 0, 0], 1, [b, c, 0], 2),
            Sweep::PointFace(a, b) => ([a, 0, 0], 1, b, 3),
            Sweep::EdgeEdge([a, b], [c, d]) => ([a, b, 0], 2, [c, d, 0], 2),
        };
        Self {
            a,
            na,
            b,
            nb,
            toi,
            da: [0.0; 3],
            db: [0.0; 3],
        }
    }

    fn same_pair(self, other: Self) -> bool {
        fn sorted(mut ids: [u32; 3], len: usize) -> (usize, [u32; 3]) {
            ids[..len].sort_unstable();
            (len, ids)
        }
        let a = sorted(self.a, self.na);
        let b = sorted(self.b, self.nb);
        let oa = sorted(other.a, other.na);
        let ob = sorted(other.b, other.nb);
        (a == oa && b == ob) || (a == ob && b == oa)
    }
}

/// Read only the vertices of the recorded pair from this exact sweep. No
/// full position/mask download or CPU ACCD comparison on the current path.
/// A missing, stale or ambiguous native record cannot authorize a release.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn primitive<D: Device>(
    device: &mut D, contact: &mut Contact, capture: CutCapture,
    data: &DataSet, param: &ParamSet, x0: Handle, x1: Handle,
    mesh: MeshRefs, windows: Windows, query: (&str, usize), toi: f32,
) -> Result<Option<PrimitiveWitness>, ppf_cts_compute::Fault> {
    if capture == CutCapture::Disabled {
        return Ok(replay_primitive(device, data, param, x0, x1, mesh, windows, query, toi));
    }
    if capture != CutCapture::Primitive { return Ok(None); }
    let Some(slot) = contact.cut_record(device, query)? else {return Ok(None)};
    let mut failure = None;
    let witness = static_collider::decode_native(
        data, slot, query, toi, param.line_search_max_t, |vertex| {
            let offset = (vertex as usize).checked_mul(3)?;
            if offset.checked_add(3)? > (x0.size as usize).min(x1.size as usize) {
                return None;
            }
            let byte = offset.checked_mul(std::mem::size_of::<f32>())?;
            let mut start = [0.0_f32; 3];
            let mut end = [0.0_f32; 3];
            if let Err(e) = device.read(x0, byte, bytemuck::bytes_of_mut(&mut start))
                .and_then(|()| device.read(x1, byte, bytemuck::bytes_of_mut(&mut end)))
            {
                failure = Some(e);
                return None;
            }
            Some(std::array::from_fn(|i| end[i] - start[i]))
        },
    );
    if let Some(e) = failure {return Err(e);}
    if tracing() {
        super::log::message!("PPF_LOCAL_CUT start={:.17e} query={:?} kind={:#x} a={} b={} toi={:.9e} valid={}",
            param.time,query,slot[1],slot[2],slot[3],toi,witness.is_some());
    }
    Ok(witness)
}

fn homogeneous_pair(w: &PrimitiveWitness, props: &[VertexProp]) -> Option<(u32,u32)> {
    let body = |vertex: u32| props.get(vertex as usize)?.pdrd_body_index.checked_sub(1);
    let side = |ids: &[u32]| {
        let id = body(*ids.first()?)?;
        ids.iter().all(|&v| body(v) == Some(id)).then_some(id)
    };
    let a = side(w.a.get(..w.na)?)?;
    let b = side(w.b.get(..w.nb)?)?;
    (a != b).then_some((a,b))
}

/// Targets the query retained by the failed mesh CCD reduction. Eligibility
/// and narrow-phase TOI are independently replayed before returning a pair.
/// Ambiguous tied pairs fail closed, including ties across index pools.
/// Exact-pin shell vertices use dynamic indices.
#[allow(clippy::too_many_arguments)]
unsafe fn replay_primitive<D: Device>(
    device: &mut D,
    data: &DataSet,
    param: &ParamSet,
    x0: Handle,
    x1: Handle,
    mesh: MeshRefs,
    windows: Windows,
    query: (&str, usize),
    gpu_toi: f32,
) -> Option<PrimitiveWitness> {
    let evidence = replay_dynamic(
        device, data, param, x0, x1, mesh, windows, query, gpu_toi, false, true,
    )?;
    let mut witnesses: Vec<_> = evidence
        .candidates
        .iter()
        .map(PrimitiveWitness::from_candidate)
        .chain(evidence.static_hits)
        .filter(|candidate| candidate.toi < param.line_search_max_t)
        .collect();
    witnesses.sort_by(|a, b| a.toi.total_cmp(&b.toi));
    let mut witness = *witnesses.first()?;
    let matches =
        |candidate: &PrimitiveWitness| agrees(candidate.toi, gpu_toi, param.line_search_max_t);
    if !matches(&witness) {
        return None;
    }
    if !witnesses
        .iter()
        .skip(1)
        .take_while(|candidate| matches(candidate))
        .all(|candidate| witness.same_pair(*candidate))
    {
        return None;
    }
    let positions = evidence.positions?;
    witness.da = positions.mean_displacement(&witness.a[..witness.na])?;
    witness.db = positions.mean_displacement(&witness.b[..witness.nb])?;
    Some(witness)
}

struct Replay<'a> {
    frame: ccd::SweepFrame<'a>,
    query: Side,
    bounds: SweptBox,
    links: Links,
    candidates: Vec<Candidate>,
}

impl Replay<'_> {
    fn offer(
        &mut self,
        side: Side,
        space: &'static str,
        slot: usize,
        sweep: Sweep,
        offset: f32,
        ghat: f32,
    ) -> Option<()> {
        if admitted(self.query, side, &self.links)?
            && self.bounds.overlaps(SweptBox::new(
                side,
                &self.frame,
                self.frame.param.line_search_max_t,
            ))
        {
            let filter = sweep.filter(&self.frame, offset, ghat);
            self.candidates.push(Candidate {
                side,
                space,
                slot,
                sweep,
                offset,
                ghat,
                toi: filter.time_of_impact(),
            });
        }
        Some(())
    }
}

fn active(mask: &[u32], slot: usize) -> bool {
    mask.is_empty() || mask.get(slot).is_some_and(|&value| value != 0)
}

/// With flagged==0 a dynamic sweep can attach the body IDs that strictly
/// reduced its running cap. A marked ambiguous slot, an inherited seed, a
/// later sweep's different minimum and a real starting overlap are not cuts.
pub(super) fn decode_rigid_cut(words: &[u32], toi: f32) -> Option<(u32,u32)> {
    let &[0, 0x5050_4631, a, b, t, _] = words else { return None };
    if !toi.is_finite() || toi < 0.0 || t != toi.to_bits() || a == b { return None; }
    Some((a.checked_sub(1)?, b.checked_sub(1)?))
}

pub(super) fn tracing() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("PPF_ESCAPE_TRACE").as_deref() == Ok("1"))
}

/// The selected slot is the first at the actual folded minimum (vertex before
/// edge). Other equal minima are not released together. They remain in the
/// next full trial, including every protected pair. Distinct owners tied in
/// this slot cannot identify a counterparty and are explicitly rejected.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn rigid_limit<D: Device>(
    device: &mut D, contact: &mut super::contact::Contact, data: &DataSet,
    param: &ParamSet, x0: Handle, x1: Handle, mesh: MeshRefs,
    windows: Windows, toi: f32, capture: CutCapture, props: &[VertexProp],
) -> Result<Option<(u32,u32)>, ppf_cts_compute::Fault> {
    if (capture != CutCapture::Primitive && data.constraint.mesh.vertex.size != 0)
        || !toi.is_finite() || !(0.0..param.line_search_max_t).contains(&toi) {
        return Ok(None);
    }
    let Some(q) = contact.curve_reject_query(device, toi)? else { return Ok(None) };
    if capture != CutCapture::Disabled {
        let Some(record) = contact.cut_record(device, q)? else {return Ok(None)};
        let pair = if capture == CutCapture::Rigid {
            decode_rigid_cut(&record, toi)
        } else {
            // In mixed scenes, use only the IDs. The two complete primitives
            // must belong to different rigid bodies. No displacement is used.
            static_collider::decode_native(data, record, q, toi, param.line_search_max_t,
                |_| Some([0.0; 3])).and_then(|w| homogeneous_pair(&w, props))
        };
        if tracing() {
            super::log::message!("PPF_ESCAPE_CUT start={:.17e} query={:?} toi={:.9e} pair={:?}",param.time,q,toi,pair);
        }
        return Ok(pair);
    }
    Ok(replay(device,data,param,x0,x1,mesh,windows,q,toi,tracing()))
}

#[cfg(test)]
mod native_cut_tests {
    use super::*;
    #[test]
    fn cut_capture_only_on_expected_pressure_samples() {
        use CutCapture::*;
        for step in 1..=127 {
            assert_eq!(Disabled.on_step(step,128), Disabled);
            assert_eq!(Rigid.on_step(step,128)==Rigid,
                step>=16 && (step%8==0 || step==127));
            assert_eq!(Primitive.on_step(step,128)==Primitive,
                step>=32 && (step%32==0 || step==127));
        }
        assert_eq!(Primitive.on_step(31,32), Disabled);
        assert_eq!(Primitive.on_step(127,0), Disabled);
        assert_eq!(Primitive.on_step(128,0), Primitive);
    }
    #[test]
    fn accepts_only_actual_declines_with_unambiguous_owners() {
        let t = 0.8603380919_f32;
        let good = [0,0x5050_4631,558,560,t.to_bits(),0];
        assert_eq!(decode_rigid_cut(&good,t),Some((557,559)));
        for (index, value) in [(0,1),(1,0),(1,0x5050_4632),(2,0),(3,0),(3,558),(4,t.to_bits()-1)] {
            let mut changed=good;
            changed[index]=value;
            assert_eq!(decode_rigid_cut(&changed,t),None);
        }
        assert_eq!(decode_rigid_cut(&[0;6],t),None);
        assert_eq!(decode_rigid_cut(&good,0.8081963658_f32),None);
    }
}

/// Replays a completed dynamic mesh CCD query against its eligible topology.
/// This uses the host ACCD entry points. Its per-pair caps and floating-point
/// arithmetic can differ from a device traversal. Require a reproduced TOI,
/// one homogeneously owned body per side, and an unambiguous counterparty.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn replay<D: Device>(
    device: &mut D,
    data: &DataSet,
    param: &ParamSet,
    x0: Handle,
    x1: Handle,
    mesh: MeshRefs,
    windows: Windows,
    query: (&str, usize),
    gpu_toi: f32,
    log: bool,
) -> Option<(u32, u32)> {
    let result = replay_dynamic(
        device, data, param, x0, x1, mesh, windows, query, gpu_toi, log, false,
    )
    .and_then(|evidence| {
        let best = evidence.candidates.first()?;
        let owner = evidence.query?.body;
        let other = best.side.body;
        let matches = |t| agrees(t, gpu_toi, param.line_search_max_t);
        if !matches(best.toi) || owner == 0 || other == 0 || owner == other {
            return None;
        }
        if evidence
            .candidates
            .iter()
            .take_while(|c| matches(c.toi))
            .any(|c| c.side.body != other)
        {
            return None;
        }
        Some((owner - 1, other - 1))
    });
    if log && result.is_none() {
        super::log::message!(
            "PPF_ESCAPE_WITNESS start={:.17e} query={:?} gpu_toi={:.9e} pair=unresolved",
            param.time,
            query,
            gpu_toi,
        );
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn replay_dynamic<D: Device>(
    device: &mut D,
    data: &DataSet,
    param: &ParamSet,
    x0: Handle,
    x1: Handle,
    mesh: MeshRefs,
    windows: Windows,
    query: (&str, usize),
    gpu_toi: f32,
    log: bool,
    include_static: bool,
) -> Option<ReplayEvidence> {
    let max_t = param.line_search_max_t;
    let (space, slot) = query;
    if (!include_static && data.constraint.mesh.vertex.size != 0)
        || !max_t.is_finite()
        || !(0.0..max_t).contains(&gpu_toi)
        || !matches!(space, "edge-space" | "vertex-space")
    {
        return None;
    }
    let x0 = positions(device, x0)?;
    let x1 = positions(device, x1)?;
    let vp = read::<VertexProp>(device, mesh.vertex_prop)?;
    let edge = read::<u32>(device, mesh.edge)?;
    let ep = read::<EdgeProp>(device, mesh.edge_prop)?;
    let em = read::<EdgeParam>(device, mesh.edge_param)?;
    let edge_mask = read::<u32>(device, windows.edge.unwrap_or(Handle::NONE))?;
    let vertex_mask = read::<u32>(device, windows.vertex.unwrap_or(Handle::NONE))?;
    if x0.len() != vp.len()
        || x1.len() != vp.len()
        || edge.len() != 2 * ep.len()
        || !x0.iter().chain(&x1).flatten().all(|p| p.is_finite())
    {
        return None;
    }
    let edge_side = |i: usize| {
        let p = ep.get(i)?;
        let m = em.get(p.param_index as usize)?;
        Side::new(
            edge.get(2 * i..2 * i + 2)?,
            &vp,
            p.fixed,
            p.pin_allow_intersection,
            m.offset,
            m.ghat,
        )
    };
    let vm = if space == "vertex-space" {
        read::<VertexParam>(device, mesh.vertex_param)?
    } else {
        Vec::new()
    };
    let point_side = |i: usize| {
        let p = vp.get(i)?;
        let m = vm.get(p.param_index as usize)?;
        Side::new(
            &[i as u32],
            &vp,
            p.fix_index != 0,
            p.pin_allow_intersection,
            m.offset,
            m.ghat,
        )
    };
    let frame = ccd::SweepFrame {
        x0: &x0,
        x1: &x1,
        param,
    };
    let links = Links::read(device, mesh)?;
    let static_hits = if include_static && data.constraint.mesh.vertex.size != 0 {
        // The collision mesh is read from the same live DataSet that stages
        // the stationary pool in Contact::build_collider.
        unsafe { static_collider::replay(device, data, &frame, mesh, windows, query, &vp, &links)? }
    } else {
        Vec::new()
    };
    let owner = if space == "edge-space" && active(&edge_mask, slot) {
        edge_side(slot)?
    } else if space == "vertex-space"
        && slot < data.surface_vert_count as usize
        && active(&vertex_mask, slot)
    {
        point_side(slot)?
    } else {
        return Some(ReplayEvidence {
            query: None,
            candidates: Vec::new(),
            static_hits,
            positions: include_static.then_some(WitnessPositions { start: x0, end: x1 }),
        });
    };
    let bounds = SweptBox::new(owner, &frame, max_t);
    let mut replay = Replay {
        frame,
        query: owner,
        bounds,
        links,
        candidates: Vec::new(),
    };

    if space == "edge-space" {
        let a = [owner.ids[0], owner.ids[1]];
        for i in slot + 1..ep.len() {
            if !active(&edge_mask, i) {
                continue;
            }
            let side = edge_side(i)?;
            let b = [side.ids[0], side.ids[1]];
            let offset = owner.offset + side.offset;
            let ghat = 0.5 * (owner.ghat + side.ghat);
            if let Some((j, k)) =
                (0..2).find_map(|j| b.iter().position(|&id| id == a[j]).map(|k| (j, k)))
            {
                replay.offer(
                    side,
                    "edge",
                    i,
                    Sweep::PointEdge(a[1 - j], [a[j], b[1 - k]]),
                    offset,
                    ghat,
                )?;
                replay.offer(
                    side,
                    "edge",
                    i,
                    Sweep::PointEdge(b[1 - k], [a[j], a[1 - j]]),
                    offset,
                    ghat,
                )?;
            } else {
                replay.offer(side, "edge", i, Sweep::EdgeEdge(a, b), offset, ghat)?;
            }
        }
    } else {
        let p = slot as u32;
        for i in 0..slot {
            if active(&vertex_mask, i) {
                let side = point_side(i)?;
                replay.offer(
                    side,
                    "vertex",
                    i,
                    Sweep::PointPoint(p, i as u32),
                    owner.offset + side.offset,
                    0.5 * (owner.ghat + side.ghat),
                )?;
            }
        }
        let face = read::<u32>(device, mesh.face)?;
        let fp = read::<FaceProp>(device, mesh.face_prop)?;
        let fm = read::<FaceParam>(device, mesh.face_param)?;
        let face_mask = read::<u32>(device, windows.face.unwrap_or(Handle::NONE))?;
        if face.len() != 3 * fp.len() {
            return None;
        }
        for (i, prop) in fp.iter().enumerate() {
            if !active(&face_mask, i) {
                continue;
            }
            let f = [face[3 * i], face[3 * i + 1], face[3 * i + 2]];
            let m = fm.get(prop.param_index as usize)?;
            let side = Side::new(
                &f,
                &vp,
                prop.fixed,
                prop.pin_allow_intersection,
                m.offset,
                m.ghat,
            )?;
            if let Some(j) = f.iter().position(|&id| id == p) {
                replay.offer(
                    side,
                    "face",
                    i,
                    Sweep::PointEdge(p, [f[(j + 1) % 3], f[(j + 2) % 3]]),
                    2.0 * owner.offset,
                    owner.ghat,
                )?;
            } else {
                replay.offer(
                    side,
                    "face",
                    i,
                    Sweep::PointFace(p, f),
                    owner.offset + side.offset,
                    0.5 * (owner.ghat + side.ghat),
                )?;
            }
        }
        let adjacency = read::<u32>(
            device,
            if mesh.has_edge_face != 0 {
                mesh.edge_face_offset
            } else {
                Handle::NONE
            },
        )?;
        for i in 0..ep.len() {
            if !active(&edge_mask, i)
                || (!adjacency.is_empty() && adjacency.get(i + 1)? > adjacency.get(i)?)
            {
                continue;
            }
            let side = edge_side(i)?;
            if !side.vertices().contains(&p) {
                replay.offer(
                    side,
                    "edge",
                    i,
                    Sweep::PointEdge(p, [side.ids[0], side.ids[1]]),
                    owner.offset + side.offset,
                    0.5 * (owner.ghat + side.ghat),
                )?;
            }
        }
    }

    replay
        .candidates
        .sort_by(|a, b| a.toi.total_cmp(&b.toi).then_with(|| a.slot.cmp(&b.slot)));
    if log {
        log_candidates(&replay, query, gpu_toi);
    }
    Some(ReplayEvidence {
        query: Some(owner),
        candidates: replay.candidates,
        static_hits,
        positions: include_static.then_some(WitnessPositions { start: x0, end: x1 }),
    })
}

type Vec3 = nalgebra::Vector3<f64>;

fn point_segment(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let edge = b - a;
    let delta = p - a;
    let d2 = edge.norm_squared();
    let t = if d2 > 0.0 {
        (delta.dot(&edge) / d2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (delta - t * edge).norm()
}

fn point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let normal = ab.cross(&ac);
    let n2 = normal.norm_squared();
    let height = (p - a).dot(&normal);
    if n2 > 0.0 {
        let q = p - (height / n2) * normal;
        if [
            ab.cross(&(q - a)),
            (c - b).cross(&(q - b)),
            (a - c).cross(&(q - c)),
        ]
        .iter()
        .all(|cross| cross.dot(&normal) >= 0.0)
        {
            return height.abs() / n2.sqrt();
        }
    }
    point_segment(p, a, b)
        .min(point_segment(p, b, c))
        .min(point_segment(p, c, a))
}

fn segment_segment(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f64 {
    let edge_a = b - a;
    let edge_b = d - c;
    let normal = edge_a.cross(&edge_b);
    let n2 = normal.norm_squared();
    if n2 > 0.0 {
        let delta = c - a;
        let s = delta.cross(&edge_b).dot(&normal) / n2;
        let t = delta.cross(&edge_a).dot(&normal) / n2;
        if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
            return delta.dot(&normal).abs() / n2.sqrt();
        }
    }
    point_segment(a, c, d)
        .min(point_segment(b, c, d))
        .min(point_segment(c, a, b))
        .min(point_segment(d, a, b))
}

impl Sweep {
    fn distance(self, frame: &ccd::SweepFrame<'_>, t: f64) -> f64 {
        let at = |v: u32| {
            let p = Vec3::from(frame.x0[v as usize].map(f64::from));
            let q = Vec3::from(frame.x1[v as usize].map(f64::from));
            p + t * (q - p)
        };
        match self {
            Self::PointPoint(a, b) => (at(a) - at(b)).norm(),
            Self::PointEdge(p, [a, b]) => point_segment(at(p), at(a), at(b)),
            Self::PointFace(p, [a, b, c]) => point_triangle(at(p), at(a), at(b), at(c)),
            Self::EdgeEdge([a, b], [c, d]) => segment_segment(at(a), at(b), at(c), at(d)),
        }
    }
}

fn log_candidates(replay: &Replay<'_>, query: (&str, usize), gpu_toi: f32) {
    use std::collections::BTreeSet;
    let mut seen = BTreeSet::new();
    let frame = &replay.frame;
    let max_t = f64::from(frame.param.line_search_max_t);
    let t = f64::from(gpu_toi);
    let mut ranked: Vec<_> = replay
        .candidates
        .iter()
        .map(|c| (c, c.sweep.distance(frame, t)))
        .collect();
    ranked.sort_by(|(a, da), (b, db)| {
        a.toi
            .total_cmp(&b.toi)
            .then_with(|| (da - f64::from(a.offset)).total_cmp(&(db - f64::from(b.offset))))
    });
    for (candidate, distance) in ranked
        .into_iter()
        .filter(|(c, _)| seen.insert((c.side.body, c.side.anchor.object_index)))
        .take(8)
    {
        let sweep = candidate.sweep;
        let left = (t - 1.0e-3 * max_t).max(0.0);
        let right = (t + 1.0e-3 * max_t).min(max_t);
        let distance_rate = (right > left)
            .then(|| (sweep.distance(frame, right) - sweep.distance(frame, left)) / (right - left));
        super::log::message!(
            "PPF_ESCAPE_WITNESS start={:.17e} query={:?} query_vertices={:?} query_body_1based={} query_object={} candidate_kind={} candidate_slot={} candidate_vertices={:?} candidate_body_1based={} candidate_object={} gpu_toi={:.9e} cpu_toi={:.9e} distance_start_m={:.9e} distance_at_gpu_toi_m={:.9e} distance_end_m={:.9e} offset_m={:.9e} ghat_m={:.9e} gap_at_gpu_toi_m={:.9e} chord_distance_rate_m_per_unit_t={:?}",
            frame.param.time, query, replay.query.vertices(), replay.query.body, replay.query.anchor.object_index,
            candidate.space, candidate.slot, candidate.side.vertices(), candidate.side.body, candidate.side.anchor.object_index,
            gpu_toi, candidate.toi, sweep.distance(frame, 0.0), distance, sweep.distance(frame, max_t),
            candidate.offset, candidate.ghat, distance - f64::from(candidate.offset), distance_rate,
        );
    }
}
