//! Unilateral, damped response for a temporarily excluded rigid pair.

use super::escape_geometry;
use nalgebra::Vector3;

type Vec3 = Vector3<f64>;

const OMEGA: f64 = 52.0;
const MAX_ACCELERATION: f64 = 4.5;
const MAX_STEP_SPEED_CHANGE: f64 = 0.20;
const MAX_RELATIVE_OPENING_SPEED: f64 = 0.45;
const MAX_SPRING_DEPTH: f64 = 0.04;

#[derive(Clone, Debug)]
pub(super) struct Guard {
    frame_ids: [usize; 3],
    anchor_count: usize,
    moving_count: usize,
    local_normal: Vec3,
    local_tangent: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Clearance {
    /// Distance from the anchor's forward support plane to the near support
    /// of the moving hull along the side recorded at activation.
    pub normal_gap: f64,
    /// Conservative separation between both projected hulls in the tangent
    /// plane. A positive value certifies clearance even around an edge.
    pub lateral_gap: f64,
}

struct Measurement {
    origin: Vec3,
    normal: Vec3,
    tangent: Vec3,
    bitangent: Vec3,
    normal_gap: f64,
}

impl Guard {
    pub(super) fn capture(anchor: &[[f32; 3]], moving: &[[f32; 3]]) -> Option<Self> {
        let initial = escape_geometry::measure(anchor, moving)?;
        let first = point(*anchor.first()?);
        let ia = farthest(anchor, first)?;
        let a = point(anchor[ia]);
        let ib = farthest(anchor, a)?;
        let axis = point(anchor[ib]) - a;
        let axis_unit = unit(axis)?;
        let ic = anchor
            .iter()
            .enumerate()
            .max_by(|(_, p), (_, q)| {
                let pq = |p: &[f32; 3]| (point(*p) - a).cross(&axis_unit).norm_squared();
                pq(p).total_cmp(&pq(q))
            })?
            .0;
        let frame_ids = [ia, ib, ic];
        let (_, basis) = frame(anchor, frame_ids)?;
        let scale = anchor
            .iter()
            .chain(moving)
            .map(|&p| (point(p) - a).norm())
            .fold(0.0, f64::max);
        // GJK reports a conservative gap. A numerically touching hull still
        // establishes a side, while a hull with a material overlap does not.
        if initial.gap < -128.0 * f64::EPSILON * scale {
            return None;
        }
        let normal = unit(Vec3::from(initial.axis))?;
        let local_normal = unit(Vec3::from(basis.map(|axis| axis.dot(&normal))))?;
        let least_aligned =
            (0..3).min_by(|&i, &j| local_normal[i].abs().total_cmp(&local_normal[j].abs()))?;
        let mut coordinate_axis = Vec3::zeros();
        coordinate_axis[least_aligned] = 1.0;
        let local_tangent = unit(local_normal.cross(&coordinate_axis))?;
        Some(Self {
            frame_ids,
            anchor_count: anchor.len(),
            moving_count: moving.len(),
            local_normal,
            local_tangent,
        })
    }

    pub(super) fn clearance(&self, anchor: &[[f32; 3]], moving: &[[f32; 3]]) -> Option<Clearance> {
        let measured = self.measure(anchor, moving)?;
        Some(Clearance {
            normal_gap: measured.normal_gap,
            lateral_gap: measured.lateral_gap(anchor, moving)?,
        })
    }

    /// Returns world acceleration for the moving hull and the signed original
    /// side gap in metres. The optional history is the previous accepted
    /// anchor and moving hull in the same vertex order and its physical dt.
    pub(super) fn evaluate(
        &self,
        anchor: &[[f32; 3]],
        moving: &[[f32; 3]],
        margin: f64,
        dt: f64,
        previous: Option<(&[[f32; 3]], &[[f32; 3]], f64)>,
    ) -> Option<([f32; 3], f64)> {
        if !margin.is_finite() || margin < 0.0 || !dt.is_finite() || dt <= 0.0 {
            return None;
        }
        let now = self.measure(anchor, moving)?;
        let gap = now.normal_gap;
        let band = (4.0 * margin).clamp(0.002, 0.020);
        let proximity = fade((gap - margin) / band);
        if proximity == 0.0 {
            return Some(([0.0; 3], gap));
        }
        let lateral = fade(now.lateral_gap(anchor, moving)? / band);
        if lateral == 0.0 {
            return Some(([0.0; 3], gap));
        }
        let normal_speed = match previous {
            Some((old_anchor, old_moving, h)) if h.is_finite() && h > 0.0 => {
                (gap - self.measure(old_anchor, old_moving)?.normal_gap) / h
            }
            _ => 0.0,
        };
        if !normal_speed.is_finite() {
            return None;
        }
        let depth = (margin - gap).clamp(0.0, MAX_SPRING_DEPTH);
        // A one-sided critically damped spring. Relative opening damps the
        // correction down to zero, so a retreating anchor cannot tow the hull
        // or keep adding energy once the gap recovers.
        let spring = OMEGA * OMEGA * depth;
        let damping = 2.0 * OMEGA * normal_speed;
        let impulse_limit =
            (MAX_RELATIVE_OPENING_SPEED - normal_speed).clamp(0.0, MAX_STEP_SPEED_CHANGE) / dt;
        let magnitude = ((spring - damping).max(0.0) * proximity * lateral)
            .min(MAX_ACCELERATION)
            .min(impulse_limit);
        let world = now.normal * magnitude;
        Some(([world[0] as f32, world[1] as f32, world[2] as f32], gap))
    }

    fn measure(&self, anchor: &[[f32; 3]], moving: &[[f32; 3]]) -> Option<Measurement> {
        if anchor.len() != self.anchor_count || moving.len() != self.moving_count {
            return None;
        }
        let (origin, basis) = frame(anchor, self.frame_ids)?;
        let world = |v: Vec3| basis[0] * v[0] + basis[1] * v[1] + basis[2] * v[2];
        let normal = unit(world(self.local_normal))?;
        let tangent = unit(world(self.local_tangent))?;
        let bitangent = unit(normal.cross(&tangent))?;
        let tangent = bitangent.cross(&normal);
        let (mut max_anchor, mut min_moving, mut extent) =
            (f64::NEG_INFINITY, f64::INFINITY, 0.0_f64);
        for (vertices, is_anchor) in [(anchor, true), (moving, false)] {
            for &p in vertices {
                let relative = point(p) - origin;
                let projection = relative.dot(&normal);
                if !projection.is_finite() {
                    return None;
                }
                extent = extent.max(relative.norm());
                if is_anchor {
                    max_anchor = max_anchor.max(projection);
                } else {
                    min_moving = min_moving.min(projection);
                }
            }
        }
        let normal_gap = min_moving - max_anchor - 64.0 * f64::EPSILON * extent;
        Some(Measurement {
            origin,
            normal,
            tangent,
            bitangent,
            normal_gap,
        })
    }
}

impl Measurement {
    fn lateral_gap(&self, a: &[[f32; 3]], b: &[[f32; 3]]) -> Option<f64> {
        let project = |vertices: &[[f32; 3]]| -> Option<(Vec<[f32; 3]>, f64)> {
            let mut projected = Vec::with_capacity(vertices.len());
            let mut error = 0.0_f64;
            for &p in vertices {
                let p = point(p) - self.origin;
                let x = p.dot(&self.tangent);
                let y = p.dot(&self.bitangent);
                let rounded = [x as f32, y as f32, 0.0];
                if !rounded[0].is_finite() || !rounded[1].is_finite() {
                    return None;
                }
                let roundoff = (x - f64::from(rounded[0])).hypot(y - f64::from(rounded[1]));
                error = error.max(roundoff + 64.0 * f64::EPSILON * p.norm());
                projected.push(rounded);
            }
            Some((projected, error))
        };
        let (a, error_a) = project(a)?;
        let (b, error_b) = project(b)?;
        let separate = escape_geometry::measure(&a, &b)?;
        Some(separate.gap - error_a - error_b)
    }
}

fn point(p: [f32; 3]) -> Vec3 {
    Vec3::from(p.map(f64::from))
}

fn unit(vector: Vec3) -> Option<Vec3> {
    let length = vector.norm();
    (length.is_finite() && length > 0.0).then(|| vector / length)
}

fn frame(points: &[[f32; 3]], [ia, ib, ic]: [usize; 3]) -> Option<(Vec3, [Vec3; 3])> {
    let a = point(*points.get(ia)?);
    let b = point(*points.get(ib)?) - a;
    let c = point(*points.get(ic)?) - a;
    let along = unit(b)?;
    let perpendicular = b.cross(&c);
    // Reject a frame whose twist cannot be determined from these vertices.
    if perpendicular.norm() <= 64.0 * f64::EPSILON * b.norm() * c.norm() {
        return None;
    }
    let up = unit(perpendicular)?;
    Some((a, [along, up.cross(&along), up]))
}

fn farthest(points: &[[f32; 3]], from: Vec3) -> Option<usize> {
    points
        .iter()
        .enumerate()
        .max_by(|(_, p), (_, q)| {
            (point(**p) - from)
                .norm_squared()
                .total_cmp(&(point(**q) - from).norm_squared())
        })
        .map(|(i, _)| i)
}

fn fade(t: f64) -> f64 {
    let s = t.clamp(0.0, 1.0);
    1.0 - s * s * (3.0 - 2.0 * s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(center: [f32; 3]) -> [[f32; 3]; 8] {
        std::array::from_fn(|i| {
            std::array::from_fn(|axis| {
                let half = [0.10, 0.18, 0.22][axis];
                center[axis] + if i & (1 << axis) == 0 { -half } else { half }
            })
        })
    }

    #[test]
    fn catches_the_wrong_side_and_tracks_anchor_rotation() {
        let anchor = block([0.0; 3]);
        let moving = block([0.21, 0.0, 0.0]);
        let guard = Guard::capture(&anchor, &moving).unwrap();
        let crossed = block([-0.27, 0.0, 0.0]);
        let bad = guard.clearance(&anchor, &crossed).unwrap();
        assert!(bad.normal_gap < -0.4 && bad.lateral_gap <= 0.0);

        let turn = |[x, y, z]: [f32; 3]| [-y, x, z];
        let rotated_anchor = anchor.map(turn);
        let rotated_moving = moving.map(turn);
        let clear = guard.clearance(&rotated_anchor, &rotated_moving).unwrap();
        assert!((clear.normal_gap - 0.01).abs() < 1.0e-6);

        let (force, _) = guard
            .evaluate(&rotated_anchor, &crossed.map(turn), 0.0, 0.01, None)
            .unwrap();
        assert!(force[1] > 0.0 && force[0].abs() < 1.0e-5);
    }

    #[test]
    fn allows_lateral_exit_and_stops_pushing_on_a_fast_retreat() {
        let anchor = block([0.0; 3]);
        let moving = block([0.21, 0.0, 0.0]);
        let guard = Guard::capture(&anchor, &moving).unwrap();
        let lateral = block([-0.11, 0.43, 0.0]);
        assert!(guard.clearance(&anchor, &lateral).unwrap().lateral_gap > 0.06);
        assert_eq!(
            guard
                .evaluate(&anchor, &lateral, 0.001, 0.01, None)
                .unwrap()
                .0,
            [0.0; 3]
        );

        let deep = block([0.08, 0.0, 0.0]);
        let older = block([0.07, 0.0, 0.0]);
        let (closing, _) = guard
            .evaluate(&anchor, &older, 0.001, 0.01, Some((&anchor, &deep, 0.01)))
            .unwrap();
        // Test both bounds independently: a normal substep is force-limited,
        // and a long substep is limited by the permitted change in speed.
        assert!((closing[0] - 4.5).abs() < 1e-4);
        let (long, _) = guard
            .evaluate(&anchor,&older,0.001,0.10,Some((&anchor,&deep,0.01))).unwrap();
        assert!((long[0] * 0.10 - 0.20).abs() < 1e-4);
        let (opening, _) = guard
            .evaluate(&anchor, &deep, 0.001, 0.01, Some((&anchor, &older, 0.01)))
            .unwrap();
        assert_eq!(opening, [0.0; 3]);
    }
}
