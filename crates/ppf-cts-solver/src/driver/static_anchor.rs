//! Exact shared Static/PDRD points. The 6-DOF projector, retraction, clock
//! and rollback stay in ObjectMotion. This contains only the geometry seal
//! and the extra enclosure for the other prescribed points of the plate.
use super::{failure, point, sampled_frame, FatalResult, NativePose, ObjectMotionBody, V3};
use crate::data::VertexProp;
use std::collections::{HashMap, HashSet};

pub(super) struct Binding {
    pub(super) length: f64,
    anchors: Vec<(usize, V3)>,
    followers: Vec<(usize, V3)>,
}

// Rank of a point set, not its size. Three collinear constraints still
// admit one twist. Configurations below the f32 resolution are refused.
fn required_mask(x: &[V3], axis: V3, tolerance: f64) -> Result<[bool; 3], &'static str> {
    let Some(&pivot) = x.first() else { return Err("empty anchor set") };
    if x.len() == 1 {
        return Ok([false; 3]);
    }
    let line = x.iter().map(|v| v-pivot)
        .max_by(|a,b| a.norm_squared().total_cmp(&b.norm_squared())).unwrap();
    if line.norm() <= 8.0*tolerance {
        return Err("coincident or unresolved anchors");
    }
    let distance = x.iter().map(|v|(v-pivot).cross(&line.normalize()).norm()).fold(0.,f64::max);
    if distance > 8.0*tolerance {
        return Ok([true; 3]);
    }
    if distance > tolerance {
        return Err("ambiguous near-collinear anchor geometry");
    }
    if x.iter().any(|p|(p-pivot).cross(&axis).norm() > tolerance) {
        return Err("hinge axis does not pass through every anchor");
    }
    Ok([false,true,true])
}

impl Binding {
    pub(super) fn bind(
        b: &ObjectMotionBody, first: NativePose, positions: &[f32],
        props: &[VertexProp], body_radius: f64,
    ) -> FatalResult<Self> {
        let spec = b.mixed_static_anchors.as_ref().ok_or_else(|| failure("missing anchor data"))?;
        if b.euler_order != "XYZ" || b.location_mask != [true; 3]
            || b.keys.len()!=1 || b.keys[0].time_s!=0. || b.keys[0].location_m!=[0.;3] || b.keys[0].euler_rad!=[0.;3]
            || b.reference_frames.first().is_none_or(|k|k.time_s!=0.) || b.reference_body_index.is_some()
            || b.reference_fem_body_uuid.is_some()
        {
            return Err(failure("invalid Static anchor chart"));
        }
        let mut seen=HashSet::new();
        let mut read = |v: u32, body: bool| -> FatalResult<(usize,V3)> {
            let i=v as usize;
            let p=props.get(i).ok_or_else(||failure("anchor outside mesh"))?;
            if !seen.insert(v) || 3*i+2>=positions.len() || p.pull_index != 0 ||
                (body && (p.pdrd_body_index!=b.runtime_body_index+1 || p.fix_index!=0)) ||
                (!body && (p.pdrd_body_index!=0 || p.fix_index==0)) {
                return Err(failure("Static point ownership conflicts with a pin, pull or body"));
            }
            let pos=point(positions,i);
            if !pos.iter().all(|x|x.is_finite()) { return Err(failure("nonfinite Static rest point")); }
            Ok((i,pos))
        };
        let mut anchors=spec.vertex_ids.iter().map(|&v|read(v,true)).collect::<FatalResult<Vec<_>>>()?;
        let mut followers=spec.follower_ids.iter().map(|&v|read(v,false)).collect::<FatalResult<Vec<_>>>()?;
        let pivot=V3::from(b.reference_origin_world_m);
        let length=body_radius.max(pivot.abs().max()).max(f64::MIN_POSITIVE);
        let tolerance=16.*f64::from(f32::EPSILON)*length;
        if anchors.first().is_none_or(|(_,p)|(*p-pivot).norm()>tolerance) {
            return Err(failure("Static reference pivot is not the first shared vertex"));
        }
        let x=anchors.iter().map(|(_,p)|*p).collect::<Vec<_>>();
        if b.rotation_mask!=required_mask(&x,first.rotation*V3::x(),tolerance).map_err(failure)? {
            return Err(failure("Static anchor rank does not match its constrained channels"));
        }
        for (_,x) in anchors.iter_mut().chain(&mut followers) {
            *x=first.rotation.inverse()*(*x-first.center);
        }
        Ok(Self{length,anchors,followers})
    }

    /// At the accepted candidate's two actual times (never a rendered
    /// frame), prove that even redundant anchors and all co-driven pins
    /// reach the same rigid carrier. An unmet condition rejects the trial.
    pub(super) fn certify(&self, reference:&super::ReferenceTrack, t0:f64,t1:f64,
                          start:&[f32],end:&[f32]) -> Option<Vec<(usize,f64)>> {
        let a=sampled_frame(reference.sample(t0));
        let b=sampled_frame(reference.sample(t1));
        let turn=a.rotation.angle_to(&b.rotation);
        let residual = |&(i,r): &(usize,V3)| {
            let x=a.to_world_point(r);
            let y=b.to_world_point(r);
            let (da,db)=((point(start,i)-x).norm(),(point(end,i)-y).norm());
            if !da.is_finite() || !db.is_finite() { return None; }
            let e=da.max(db);
            let scale=self.length.max(r.norm()).max(x.abs().max()).max(y.abs().max());
            (e.is_finite() && e<=32.*f64::from(f32::EPSILON)*scale).then_some(e)
        };
        if self.anchors.iter().any(|p|residual(p).is_none()) { return None; }
        self.followers.iter().map(|p| {
            let e=residual(p)?;
            // Same conservative small-angle nlerp curvature factor as
            // FrameCurve::static_carrier. Linear translation needs no pad.
            let margin=e+1.1*p.1.norm()*turn*turn/8.;
            margin.is_finite().then_some((p.0,margin))
        }).collect()
    }
}

/// The original scalar seal has no body id. It is deliberately accepted
/// only for a single PDRD body, never guessed from a new scene's order.
#[derive(serde::Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Seal {
    Legacy {
        version: u32,
        rotation_mask: [bool; 3],
        vertex_ids: Vec<u32>,
        follower_ids: Vec<u32>,
    },
    Indexed {
        version: u32,
        bodies: Vec<SealedBody>,
    },
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SealedBody {
    runtime_body_index: u32,
    rotation_mask: [bool; 3],
    vertex_ids: Vec<u32>,
    follower_ids: Vec<u32>,
}

impl Seal {
    fn match_motions(self, count: usize, motions: &[ObjectMotionBody]) -> Result<(), String> {
        let rows = match self {
            Self::Legacy {
                version: 1, rotation_mask, vertex_ids, follower_ids,
            } if count == 1 => vec![SealedBody {
                runtime_body_index: 0, rotation_mask, vertex_ids, follower_ids,
            }],
            Self::Indexed { version: 2, bodies } if cfg!(feature = "cpu") => bodies,
            _ => return Err("invalid Static anchor seal version, layout or backend".into()),
        };
        let mut by_body = HashMap::new();
        let mut claimed = HashSet::new();
        if rows.is_empty() {
            return Err("empty Static anchor seal".into());
        }
        for row in rows {
            let id = row.runtime_body_index;
            if id as usize >= count || row.vertex_ids.is_empty()
                || !row.vertex_ids.iter().chain(&row.follower_ids).all(|&v| claimed.insert(v))
                || by_body.insert(id, row).is_some()
            {
                return Err(format!("invalid or duplicate Static anchor ownership for body {id}"));
            }
        }
        for motion in motions {
            let Some(spec) = &motion.mixed_static_anchors else { continue };
            let id = motion.runtime_body_index;
            let row = by_body.remove(&id)
                .ok_or_else(|| format!("missing Static anchor seal for body {id}"))?;
            if motion.rotation_mask != row.rotation_mask || spec.vertex_ids != row.vertex_ids
                || spec.follower_ids != row.follower_ids
            {
                return Err(format!("Static anchor wire and seal disagree for body {id}"));
            }
        }
        if !by_body.is_empty() {
            return Err("Static anchor seal contains an unbound body".into());
        }
        Ok(())
    }
}

/// Recheck the sealed ownership, geometry, and source Pin channels before
/// native setup. Each fit uses only its body's actual member span, never
/// the full scene radius or the position of its motion in the wire.
pub(crate) fn preflight_mixed_anchors(
    args: &crate::ProgramArgs, data: &crate::data::DataSet, scene: &crate::scene::Scene,
) -> Result<(), String> {
    let root = std::path::Path::new(&args.path);
    let path = root.join("mixed-static-anchors.json");
    let sealed = path.try_exists().map_err(|e| e.to_string())?;
    if !sealed && !args.require_pdrd_object_animation_v1 {
        return Ok(());
    }
    let count = data.prop.pdrd_body.size as usize;
    let (motions, _, _) = crate::object_motion_wire::load(
        root, args.require_pdrd_object_animation_v1, args.require_pdrd_object_force_v1,
        args.require_pdrd_object_spring_v1, count,
    )?;
    if !sealed && motions.iter().all(|motion| motion.mixed_static_anchors.is_none()) {
        return Ok(());
    }
    let file = std::fs::File::open(path).map_err(|e| format!("missing Static anchor seal: {e}"))?;
    let seal: Seal = serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| format!("invalid Static anchor seal: {e}"))?;
    seal.match_motions(count, &motions)?;
    let positions: Vec<_> = data.vertex.curr.as_slice().iter()
        .flat_map(|p| p.iter().copied()).collect();
    let props = data.prop.vertex.as_slice();
    let rest = super::rest_vectors(data.pdrd_rest_centered.as_slice());
    let members = data.pdrd_vert_list.as_slice();
    for motion in motions.iter().filter(|m| m.mixed_static_anchors.is_some()) {
        let id = motion.runtime_body_index;
        let p = &data.prop.pdrd_body.as_slice()[id as usize];
        let fit = super::fit_body(
            &positions, &rest, members, id, p.vertex_start, p.vertex_count, 1.0,
            |v| props.get(v as usize).map(|p| p.pdrd_body_index),
        ).map_err(|e| format!("invalid Static body {id}: {e}"))?;
        let start = p.vertex_start as usize;
        for &v in &members[start..start + p.vertex_count as usize] {
            let prop = &props[v as usize];
            if prop.fix_index != 0 || prop.pull_index != 0 {
                return Err(format!("Static anchor body {id} also has an ordinary pin or pull"));
            }
        }
        let track = super::ReferenceTrack::new(&motion.reference_frames)?
            .ok_or("missing Static carrier reference")?;
        let bound = Binding::bind(motion, sampled_frame(track.first()), &positions, props, fit.radius)
            .map_err(|e| format!("invalid Static body {id}: {}", e.detail))?;
        // Matching TRS channels alone does not protect a copied session
        // from swapped local Pin coordinates. Verify the actual initial
        // target after displacement and world scaling as well.
        for &(i, local) in &bound.followers {
            let index = props[i].fix_index as usize - 1; // non-zero, checked by bind
            let pin = data.constraint.fix.as_slice().get(index)
                .ok_or_else(|| format!("missing Static follower {i} for body {id}"))?;
            let x = point(&positions, i);
            let delta = (pin.position.map(f64::from) - x).norm();
            let scale = bound.length.max(local.norm()).max(x.abs().max());
            if pin.index as usize != i || !delta.is_finite()
                || delta > 32.0 * f64::from(f32::EPSILON) * scale
            {
                return Err(format!("inconsistent Static follower {i} for body {id}"));
            }
        }
    }
    scene.validate_mixed_static_followers(&motions)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_static_rank_is_affine_not_a_count_or_global_axis() {
        let p=V3::new(0.3,0.1,0.8);
        let dir=V3::new(0.4,0.7,0.5).normalize();
        let line=[p,p+dir,p-0.1*dir,p+2.*dir];
        assert_eq!(required_mask(&line[..1],dir,1e-6),Ok([false;3]));
        assert_eq!(required_mask(&line,dir,1e-6),Ok([false,true,true]));
        assert_eq!(required_mask(&[p,p+dir,p+V3::z()],dir,1e-6),Ok([true;3]));
        assert!(required_mask(&line,V3::x(),1e-6).is_err());
        assert!(required_mask(&[p,p],dir,1e-6).is_err());
        assert!(required_mask(&[p,p+dir,p+4e-6*V3::z()],dir,1e-6).is_err());
    }

    #[test]
    fn mixed_static_rejected_endpoint_is_not_a_reusable_carrier_sample() {
        use crate::object_motion_wire::ObjectReferenceKey;
        let reference=super::super::ReferenceTrack::new(&[0.,1.].map(|t|ObjectReferenceKey {
            time_s:t, origin_world_m:[0.,t,0.], rotation_world_wxyz:[1.,0.,0.,0.],
        })).unwrap().unwrap();
        let binding=Binding{length:1.,
            anchors:vec![(0,V3::zeros()),(1,V3::x())],
            followers:vec![(2,V3::z())]};
        let sample=|t:f32|[0.,t,0., 1.,t,0., 0.,t,1.];
        let a=sample(0.);
        let b=sample(0.25);
        let mut stale=b;
        stale[7]=0.5;
        assert!(binding.certify(&reference,0.,0.25,&a,&stale).is_none());
        assert!(binding.certify(&reference,0.,0.25,&a,&sample(0.5)).is_none());
        let mut bad=b;
        bad[0]=f32::NAN;
        assert!(binding.certify(&reference,0.,0.25,&a,&bad).is_none());
        assert_eq!(binding.certify(&reference,0.,0.25,&a,&b),Some(vec![(2,0.)]));
    }
}
