// Replays the three static-collider CCD routes whose query slots share the
// dynamic CCD reduction. Only output IDs carry the static-namespace bit.
use super::{
    active, ccd, intersection, read, DataSet, Device, EdgeParam, EdgeProp, FaceParam, FaceProp,
    Handle, Links, MeshRefs, PrimitiveWitness, Side, Sweep, SweptBox, VertexParam, VertexProp,
    Windows,
};
use crate::data::{NO_GROUP_INDEX, NO_OBJECT_INDEX, START_LINK_COLLISION_VERTEX};
use crate::driver::scene::slice;

#[derive(Clone, Copy)]
enum StaticSweep {
    MovingPoint(u32, [u32; 3]),
    StaticPoint(u32, [u32; 3]),
    Edges([u32; 2], [u32; 2]),
}

impl StaticSweep {
    fn replay(
        self,
        frame: &ccd::SweepFrame<'_>,
        statics: &ccd::collision::StaticSide<'_>,
        offset: f32,
        ghat: f32,
    ) -> Option<PrimitiveWitness> {
        let mut filter = ccd::Filter::new(frame.param.line_search_max_t);
        let mut witness = match self {
            Self::MovingPoint(p, face) => {
                ccd::collision::point_triangle(
                    frame,
                    statics,
                    &mut filter,
                    p,
                    face,
                    (p, face[0]),
                    offset,
                    ghat,
                );
                PrimitiveWitness::from_sweep(Sweep::PointFace(p, face), 0.0).tag_static(false)
            }
            Self::StaticPoint(p, face) => {
                ccd::collision::static_point_triangle(
                    frame,
                    statics,
                    &mut filter,
                    p,
                    face,
                    (face[0], p),
                    offset,
                    ghat,
                );
                PrimitiveWitness::from_sweep(Sweep::PointFace(p, face), 0.0).tag_static(true)
            }
            Self::Edges(a, b) => {
                ccd::collision::edge_edge(
                    frame,
                    statics,
                    &mut filter,
                    a,
                    b,
                    (a[0], b[0]),
                    offset,
                    ghat,
                );
                PrimitiveWitness::from_sweep(Sweep::EdgeEdge(a, b), 0.0).tag_static(false)
            }
        };
        witness.toi = filter.time_of_impact();
        (witness.toi < frame.param.line_search_max_t).then_some(witness)
    }
}

impl PrimitiveWitness {
    fn tag_static(mut self, first: bool) -> Self {
        let ids = if first {
            &mut self.a[..self.na]
        } else {
            &mut self.b[..self.nb]
        };
        for v in ids {
            *v |= START_LINK_COLLISION_VERTEX;
        }
        self
    }
}

fn admitted(dynamic: Side, mut collider: Side, links: &Links) -> Option<bool> {
    if !super::masks_admit(
        dynamic.anchor.collision_filter,
        collider.anchor.collision_filter,
    ) || intersection::tolerated(
        dynamic.anchor.object_index,
        dynamic.anchor.group_index,
        dynamic.anchor.intersect_policy,
        NO_OBJECT_INDEX,
        NO_GROUP_INDEX,
        0,
        dynamic.allows,
        false,
    ) {
        return Some(false);
    }
    for id in &mut collider.ids[..collider.len] {
        *id |= START_LINK_COLLISION_VERTEX;
    }
    links.linked(dynamic, collider).map(|linked| !linked)
}

fn has_free_mass(side: Side, props: &[VertexProp]) -> bool {
    !side.fixed
        && side.vertices().iter().any(|&id| {
            let prop = &props[id as usize];
            prop.fix_index == 0 && prop.mass > 0.0
        })
}

struct StaticReplay<'a> {
    frame: &'a ccd::SweepFrame<'a>,
    static_frame: ccd::SweepFrame<'a>,
    statics: ccd::collision::StaticSide<'a>,
    links: &'a Links,
    hits: Vec<PrimitiveWitness>,
}

impl StaticReplay<'_> {
    fn offer(&mut self, dynamic: Side, collider: Side, sweep: StaticSweep) -> Option<()> {
        let max_t = self.frame.param.line_search_max_t;
        if admitted(dynamic, collider, self.links)?
            && SweptBox::new(dynamic, self.frame, max_t).overlaps(SweptBox::new(
                collider,
                &self.static_frame,
                0.0,
            ))
        {
            let offset = dynamic.offset + collider.offset;
            let ghat = 0.5 * (dynamic.ghat + collider.ghat);
            if let Some(hit) = sweep.replay(self.frame, &self.statics, offset, ghat) {
                self.hits.push(hit);
            }
        }
        Some(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn replay(
    device: &mut impl Device,
    data: &DataSet,
    frame: &ccd::SweepFrame<'_>,
    mesh: MeshRefs,
    windows: Windows,
    query: (&str, usize),
    vp: &[VertexProp],
    links: &Links,
) -> Option<Vec<PrimitiveWitness>> {
    let collider = &data.constraint.mesh;
    let vertices: Vec<_> = slice(&collider.vertex)
        .iter()
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    let sp = slice(&collider.prop.vertex);
    if vertices.len() != sp.len()
        || vertices.len() >= START_LINK_COLLISION_VERTEX as usize
        || !vertices.iter().flatten().all(|p| p.is_finite())
    {
        return None;
    }
    let statics = ccd::collision::StaticSide { vertex: &vertices };
    let static_frame = ccd::SweepFrame {
        x0: &vertices,
        x1: &vertices,
        param: frame.param,
    };
    let mut replay = StaticReplay {
        frame,
        static_frame,
        statics,
        links,
        hits: Vec::new(),
    };
    let (kind, slot) = query;
    if kind == "edge-space" {
        if collider.edge.size == 0 {
            return Some(replay.hits);
        }
        let mask = read::<u32>(device, windows.edge.unwrap_or(Handle::NONE))?;
        if !active(&mask, slot) {
            return Some(replay.hits);
        }
        let topology = read::<u32>(device, mesh.edge)?;
        let ep = read::<EdgeProp>(device, mesh.edge_prop)?;
        let em = read::<EdgeParam>(device, mesh.edge_param)?;
        let p = ep.get(slot)?;
        let m = em.get(p.param_index as usize)?;
        let a: [u32; 2] = topology.get(2 * slot..2 * slot + 2)?.try_into().ok()?;
        let dynamic = Side::new(&a, vp, p.fixed, p.pin_allow_intersection, m.offset, m.ghat)?;
        if !has_free_mass(dynamic, vp) {
            return Some(replay.hits);
        }
        let topology = slice(&collider.edge);
        let ep = slice(&collider.prop.edge);
        let em = slice(&collider.param_arrays.edge);
        if ep.len() != topology.len() {
            return None;
        }
        for (edge, p) in topology.iter().zip(ep) {
            let b = [edge[0], edge[1]];
            let m = em.get(p.param_index as usize)?;
            let stat = Side::new(&b, sp, true, false, m.offset, m.ghat)?;
            replay.offer(dynamic, stat, StaticSweep::Edges(a, b))?;
        }
        return Some(replay.hits);
    }

    // The vertex slot can have been written by either directional PF route.
    // Replay both, with a mask only on the dynamic tree or dynamic query.
    let id = u32::try_from(slot).ok()?;
    if slot < data.surface_vert_count as usize && collider.face.size != 0 {
        let p = vp.get(slot)?;
        let mask = read::<u32>(device, windows.vertex.unwrap_or(Handle::NONE))?;
        if active(&mask, slot) && p.fix_index == 0 && p.mass != 0.0 {
            let vm = read::<VertexParam>(device, mesh.vertex_param)?;
            let m = vm.get(p.param_index as usize)?;
            let dynamic = Side::new(&[id], vp, false, p.pin_allow_intersection, m.offset, m.ghat)?;
            let topology = slice(&collider.face);
            let fp = slice(&collider.prop.face);
            let fm = slice(&collider.param_arrays.face);
            if fp.len() != topology.len() {
                return None;
            }
            for (face, p) in topology.iter().zip(fp) {
                let f = [face[0], face[1], face[2]];
                let m = fm.get(p.param_index as usize)?;
                let stat = Side::new(&f, sp, true, false, m.offset, m.ghat)?;
                replay.offer(dynamic, stat, StaticSweep::MovingPoint(id, f))?;
            }
        }
    }

    if let Some(p) = sp.get(slot) {
        let vm = slice(&collider.param_arrays.vertex);
        let m = vm.get(p.param_index as usize)?;
        let stat = Side::new(&[id], sp, true, false, m.offset, m.ghat)?;
        let topology = read::<u32>(device, mesh.face)?;
        let fp = read::<FaceProp>(device, mesh.face_prop)?;
        let fm = read::<FaceParam>(device, mesh.face_param)?;
        let mask = read::<u32>(device, windows.face.unwrap_or(Handle::NONE))?;
        if topology.len() != 3 * fp.len() {
            return None;
        }
        for (i, p) in fp.iter().enumerate() {
            if !active(&mask, i) {
                continue;
            }
            let f = [topology[3 * i], topology[3 * i + 1], topology[3 * i + 2]];
            let m = fm.get(p.param_index as usize)?;
            let dynamic = Side::new(&f, vp, p.fixed, p.pin_allow_intersection, m.offset, m.ghat)?;
            if has_free_mass(dynamic, vp) {
                replay.offer(dynamic, stat, StaticSweep::StaticPoint(id, f))?;
            }
        }
    }
    Some(replay.hits)
}


// The native CcdOverlapRecord has six words. These kind codes are separate
// from both initial-overlap records and rigid body-only cut records.
const NATIVE_PP: u32 = 0x5050_4701;
const NATIVE_PF: u32 = 0x5050_4702;
const NATIVE_EE: u32 = 0x5050_4703;
const NATIVE_PF_AS_PE: u32 = 0x5050_4704;
const NATIVE_EE_LEFT_AS_PE: u32 = 0x5050_4705;
const NATIVE_PE: u32 = 0x5050_4706;
const NATIVE_EE_RIGHT_AS_PE: u32 = 0x5050_4707;
const NATIVE_POINT_STATIC_FACE: u32 = 0x5050_4708;
const NATIVE_STATIC_POINT_FACE: u32 = 0x5050_4709;
const NATIVE_EDGE_STATIC_EDGE: u32 = 0x5050_470a;

struct PoolTopology<'a> {
    points: u32,
    edges: &'a [crate::data::Vec2u],
    faces: &'a [crate::data::Vec3u],
    tag: u32,
}

impl PoolTopology<'_> {
    fn point(&self, index: u32) -> Option<u32> {
        (index < self.points && index < START_LINK_COLLISION_VERTEX)
            .then_some(index | self.tag)
    }

    fn edge(&self, index: u32) -> Option<[u32; 2]> {
        let edge = self.edges.get(index as usize)?;
        let a = self.point(edge[0])?;
        let b = self.point(edge[1])?;
        (a != b).then_some([a, b])
    }

    fn face(&self, index: u32) -> Option<[u32; 3]> {
        let face = self.faces.get(index as usize)?;
        let a = self.point(face[0])?;
        let b = self.point(face[1])?;
        let c = self.point(face[2])?;
        (a != b && a != c && b != c).then_some([a, b, c])
    }
}

fn edge_as_point_edge(a: [u32; 2], b: [u32; 2]) -> Option<Sweep> {
    let mut free = a.into_iter().filter(|v| !b.contains(v));
    let point = free.next()?;
    // The original edges must share exactly one endpoint.
    free.next().is_none().then_some(Sweep::PointEdge(point, b))
}

fn native_sweep(
    slot: [u32; 6],
    query: (&str, usize),
    gpu_toi: f32,
    max_t: f32,
    dynamic: &PoolTopology<'_>,
    statics: &PoolTopology<'_>,
) -> Option<Sweep> {
    let [flagged, kind, a, b, toi, offset] = slot;
    if flagged != 0 || offset != 0
        || !gpu_toi.is_finite()
        || !max_t.is_finite()
        || gpu_toi < 0.0
        || gpu_toi >= max_t
        || toi != gpu_toi.to_bits()
    {
        return None;
    }
    let space = match kind {
        NATIVE_EE | NATIVE_EE_LEFT_AS_PE | NATIVE_EE_RIGHT_AS_PE | NATIVE_EDGE_STATIC_EDGE => {
            "edge-space"
        }
        NATIVE_PP | NATIVE_PF | NATIVE_PF_AS_PE | NATIVE_PE
        | NATIVE_POINT_STATIC_FACE | NATIVE_STATIC_POINT_FACE => "vertex-space",
        // Unknown and ambiguous records are not geometric evidence.
        _ => return None,
    };
    if query != (space, a as usize) {
        return None;
    }
    Some(match kind {
        NATIVE_PP => {
            let point = dynamic.point(a)?;
            let other = dynamic.point(b)?;
            if point == other {
                return None;
            }
            Sweep::PointPoint(point, other)
        }
        NATIVE_PF | NATIVE_PF_AS_PE => {
            let point = dynamic.point(a)?;
            let face = dynamic.face(b)?;
            let shared = face.iter().position(|&v| v == point);
            match (kind, shared) {
                (NATIVE_PF, None) => Sweep::PointFace(point, face),
                (NATIVE_PF_AS_PE, Some(i)) => {
                    Sweep::PointEdge(point, [face[(i + 1) % 3], face[(i + 2) % 3]])
                }
                _ => return None,
            }
        }
        NATIVE_EE | NATIVE_EE_LEFT_AS_PE | NATIVE_EE_RIGHT_AS_PE => {
            let left = dynamic.edge(a)?;
            let right = dynamic.edge(b)?;
            match kind {
                NATIVE_EE if !left.iter().any(|v| right.contains(v)) => {
                    Sweep::EdgeEdge(left, right)
                }
                NATIVE_EE_LEFT_AS_PE => edge_as_point_edge(left, right)?,
                NATIVE_EE_RIGHT_AS_PE => edge_as_point_edge(right, left)?,
                _ => return None,
            }
        }
        NATIVE_PE => {
            let point = dynamic.point(a)?;
            let edge = dynamic.edge(b)?;
            if edge.contains(&point) {
                return None;
            }
            Sweep::PointEdge(point, edge)
        }
        NATIVE_POINT_STATIC_FACE => Sweep::PointFace(dynamic.point(a)?, statics.face(b)?),
        NATIVE_STATIC_POINT_FACE => Sweep::PointFace(statics.point(a)?, dynamic.face(b)?),
        NATIVE_EDGE_STATIC_EDGE => Sweep::EdgeEdge(dynamic.edge(a)?, statics.edge(b)?),
        _ => return None,
    })
}

fn mean_native_displacement(
    vertices: &[u32],
    displacement: &mut impl FnMut(u32) -> Option<[f32; 3]>,
) -> Option<[f32; 3]> {
    let mut sum = [0.0_f64; 3];
    for &v in vertices {
        if v & START_LINK_COLLISION_VERTEX != 0 {
            continue;
        }
        let d = displacement(v)?;
        for axis in 0..3 {
            sum[axis] += f64::from(d[axis]);
        }
    }
    let mean = sum.map(|v| (v / vertices.len() as f64) as f32);
    mean.iter().all(|v| v.is_finite()).then_some(mean)
}

/// Decodes the recorded winner from the same CCD call, after the device's
/// windows, pair filters and TOI reduction. The caller supplies displacement
/// from that chord. The local policy still decides whether the witness is
/// eligible in the authored escape scope.
pub(super) fn decode_native(
    data: &DataSet,
    slot: [u32; 6],
    query: (&str, usize),
    gpu_toi: f32,
    max_t: f32,
    mut displacement: impl FnMut(u32) -> Option<[f32; 3]>,
) -> Option<PrimitiveWitness> {
    let dynamic = PoolTopology {
        points: data.surface_vert_count,
        edges: data.mesh.mesh.edge.as_slice(),
        faces: data.mesh.mesh.face.as_slice(),
        tag: 0,
    };
    let statics = PoolTopology {
        points: data.constraint.mesh.vertex.size,
        edges: data.constraint.mesh.edge.as_slice(),
        faces: data.constraint.mesh.face.as_slice(),
        tag: START_LINK_COLLISION_VERTEX,
    };
    let sweep = native_sweep(slot, query, gpu_toi, max_t, &dynamic, &statics)?;
    let mut witness = PrimitiveWitness::from_sweep(sweep, gpu_toi);
    witness.da = mean_native_displacement(&witness.a[..witness.na], &mut displacement)?;
    witness.db = mean_native_displacement(&witness.b[..witness.nb], &mut displacement)?;
    Some(witness)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Vec2u, Vec3u};

    fn slot(kind: u32, a: u32, b: u32) -> [u32; 6] {
        [0, kind, a, b, 0.25_f32.to_bits(), 0]
    }

    #[test]
    fn native_cut_expands_original_topology_and_reductions() {
        let edges = [Vec2u::new(1, 2), Vec2u::new(2, 3), Vec2u::new(4, 5)];
        let faces = [Vec3u::new(1, 3, 2)];
        let dynamic = PoolTopology { points: 6, edges: &edges, faces: &faces, tag: 0 };
        let decode = |kind, a, b, space| {
            let word = slot(kind, a, b);
            let sweep = native_sweep(word, (space, a as usize), 0.25, 1.0, &dynamic, &dynamic)?;
            let w = PrimitiveWitness::from_sweep(sweep, 0.25);
            Some((w.a, w.na, w.b, w.nb))
        };
        assert_eq!(decode(NATIVE_PP, 3, 1, "vertex-space"), Some(([3, 0, 0], 1, [1, 0, 0], 1)));
        assert_eq!(decode(NATIVE_PF, 4, 0, "vertex-space"), Some(([4, 0, 0], 1, [1, 3, 2], 3)));
        assert_eq!(decode(NATIVE_PF_AS_PE, 3, 0, "vertex-space"), Some(([3, 0, 0], 1, [2, 1, 0], 2)));
        assert_eq!(decode(NATIVE_PE, 4, 1, "vertex-space"), Some(([4, 0, 0], 1, [2, 3, 0], 2)));
        assert_eq!(decode(NATIVE_EE_LEFT_AS_PE, 0, 1, "edge-space"), Some(([1, 0, 0], 1, [2, 3, 0], 2)));
        assert_eq!(decode(NATIVE_EE_RIGHT_AS_PE, 0, 1, "edge-space"), Some(([3, 0, 0], 1, [1, 2, 0], 2)));
        assert_eq!(decode(NATIVE_EE, 0, 2, "edge-space"), Some(([1, 2, 0], 2, [4, 5, 0], 2)));
        assert_eq!(decode(NATIVE_EE, 0, 1, "edge-space"), None);
        assert_eq!(decode(NATIVE_EE_LEFT_AS_PE, 0, 2, "edge-space"), None);
        assert_eq!(decode(NATIVE_PF, 3, 0, "vertex-space"), None);
        assert_eq!(decode(NATIVE_EE, 0, 3, "edge-space"), None);
    }

    #[test]
    fn native_static_ids_are_tagged_without_changing_query_slot() {
        let edges = [Vec2u::new(0, 1)];
        let faces = [Vec3u::new(0, 1, 2)];
        let dynamic = PoolTopology { points: 3, edges: &edges, faces: &faces, tag: 0 };
        let tag = START_LINK_COLLISION_VERTEX;
        let statics = PoolTopology { tag, ..dynamic };
        let decode = |kind, space| {
            let sweep = native_sweep(slot(kind, 0, 0), (space, 0), 0.25, 1.0, &dynamic, &statics).unwrap();
            PrimitiveWitness::from_sweep(sweep, 0.25)
        };
        assert_eq!(decode(NATIVE_POINT_STATIC_FACE, "vertex-space").b, [tag, tag | 1, tag | 2]);
        assert_eq!(decode(NATIVE_STATIC_POINT_FACE, "vertex-space").a[0], tag);
        let edge = decode(NATIVE_EDGE_STATIC_EDGE, "edge-space");
        assert_eq!(edge.a, [0, 1, 0]);
        assert_eq!(edge.b, [tag, tag | 1, 0]);
        assert_eq!(mean_native_displacement(&edge.b[..edge.nb], &mut |_| None), Some([0.0; 3]));
    }

    #[test]
    fn native_stale_or_ambiguous_slots_cannot_supply_a_witness() {
        let topology = PoolTopology { points: 2, edges: &[], faces: &[], tag: 0 };
        let decode = |record, query, toi, cap| {
            native_sweep(record, query, toi, cap, &topology, &topology).is_some()
        };
        let record = slot(NATIVE_PP, 1, 0);
        assert!(decode(record, ("vertex-space", 1), 0.25, 1.0));
        assert!(!decode(record, ("edge-space", 1), 0.25, 1.0));
        assert!(!decode(record, ("vertex-space", 0), 0.25, 1.0));
        assert!(!decode(record, ("vertex-space", 1), 0.125, 1.0));
        assert!(!decode(record, ("vertex-space", 1), 0.25, 0.25));
        assert!(!decode(record, ("vertex-space", 1), f32::NAN, 1.0));
        let mut overlap = record;
        overlap[0] = 1;
        assert!(!decode(overlap, ("vertex-space", 1), 0.25, 1.0));
        assert!(!decode(slot(0x5050_47ff, 1, 0), ("vertex-space", 1), 0.25, 1.0));
    }
}
