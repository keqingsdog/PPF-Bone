//! Analytic floor/sphere conflicts on prescribed Dirichlet vertices.
//! An exact pin has no displacement DOF and receives no analytic force.
//! The native kernel reports impossible prescribed crossings separately
//! from the swept fraction of all free vertices. Keep that fraction intact.
use super::scene::{Fatal, FatalResult};
use crate::data::{Floor, Sphere, VertexProp};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct PinnedCrossings {
    // Group only for budgeting. Membership stays per vertex.
    active: BTreeMap<u32, (f64, BTreeSet<u32>)>,
    pub opened: u32,
    pub restored: u32,
}
fn signed_gap(x: &[f32], floors: &[Floor], spheres: &[Sphere]) -> Option<f64> {
    let mut gap = f64::INFINITY;
    if x.len() != 3 || x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    for f in floors.iter().filter(|f| !f.kinematic) {
        let d = (0..3)
            .map(|j| (f64::from(x[j]) - f64::from(f.ground[j])) * f64::from(f.up[j]))
            .sum::<f64>();
        if !d.is_finite() {
            return None;
        }
        gap = gap.min(d);
    }
    for s in spheres.iter().filter(|s| !s.kinematic) {
        let r2 = (0..3)
            .map(|j| {
                let d = f64::from(x[j]) - f64::from(s.center[j]);
                if j == 1 && s.bowl && d > 0.0 {
                    0.0
                } else {
                    d * d
                }
            })
            .sum::<f64>();
        let d = r2.sqrt() - f64::from(s.radius);
        if !d.is_finite() {
            return None;
        }
        gap = gap.min(if s.reverse { -d } else { d });
    }
    Some(gap)
}
impl PinnedCrossings {
    pub fn count(&self) -> usize {
        self.active.len()
    }
    pub fn remaining(&self) -> Vec<Value> {
        self.active
            .keys()
            .map(|&o| json!({"analytic_pin_object":o}))
            .collect()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn accepted(
        &mut self,
        flagged: &BTreeSet<u32>,
        x: &[f32],
        props: &[VertexProp],
        floors: &[Floor],
        spheres: &[Sphere],
        start: f64,
        end: f64,
    ) -> FatalResult<Vec<Value>> {
        let mut next = BTreeMap::<u32, BTreeSet<u32>>::new();
        let mut contacts: BTreeSet<u32> = flagged.clone();
        for (_, ids) in self.active.values() {
            contacts.extend(ids.iter().copied());
        }
        for i in contacts {
            let k = i as usize;
            let p = props
                .get(k)
                .ok_or_else(|| Fatal::invariant("PPF_ESCAPE: lost forced analytic vertex"))?;
            let gap = x
                .get(3 * k..3 * k + 3)
                .and_then(|pt| signed_gap(pt, floors, spheres))
                .ok_or_else(|| Fatal::invariant("PPF_ESCAPE: invalid forced analytic gap"))?;
            if gap <= 0.0 {
                next.entry(p.object_index).or_default().insert(i);
            }
        }
        let mut events = Vec::new();
        for (&object, (since, _)) in &self.active {
            if !next.contains_key(&object) {
                self.restored += 1;
                events.push(json!({"event":"analytic_pin_restore","object":object,"time":end,"start":since}));
            }
        }
        self.active.retain(|o, _| next.contains_key(o));
        for (object, ids) in next {
            if let Some(v) = self.active.get_mut(&object) {
                v.1 = ids;
            } else {
                self.opened += 1;
                events.push(json!({"event":"analytic_pin_release","object":object,"time":end,"start":start,"count":ids.len(),"first_vertex":ids.first()}));
                self.active.insert(object, (start, ids));
            }
        }
        Ok(events)
    }
    pub fn expired(&self, end: f64, budget: f64) -> bool {
        self.active
            .values()
            .any(|(since, _)| end - *since >= budget)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_floor_and_bowl_ignore_kinematic_shapes() {
        let mut f = Floor::default();
        f.up[1] = 1.0;
        assert_eq!(signed_gap(&[0., -0.5, 0.], &[f], &[]), Some(-0.5));
        f.kinematic = true;
        let mut s = Sphere::default();
        s.radius = 1.0;
        assert_eq!(signed_gap(&[0., 2., 0.], &[f], &[s]), Some(1.0));
        s.bowl = true;
        assert_eq!(signed_gap(&[0., 2., 0.], &[f], &[s]), Some(-1.0));
        s.reverse = true;
        assert_eq!(signed_gap(&[0., 2., 0.], &[f], &[s]), Some(1.0));
        assert!(signed_gap(&[f32::NAN, 1., 1.], &[], &[]).is_none());
    }
}
