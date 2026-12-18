//! Rigid interpolation of published PDRD geometry between accepted states.
//!
//! This follows the frame-publication algorithm in ZOZO's Contact Solver.
//! Copyright and license follow the solver (Apache-2.0).

use crate::data::VertexProp;
use na::{Matrix3, Matrix3xX, Rotation3, Unit, UnitQuaternion, Vector3};
use std::collections::BTreeMap;

pub(super) struct RigidFrame<'a> {
    props: &'a [VertexProp],
    previous: &'a Matrix3xX<f32>,
    current: &'a Matrix3xX<f32>,
    fits: BTreeMap<u32, Fit>,
    alpha: f64,
    inv_world: f64,
}

struct Fit {
    base: usize,
    previous_center: Vector3<f64>,
    current_center: Vector3<f64>,
    base_shift: Vector3<f64>,
    full_rotation: Matrix3<f64>,
    frame_rotation: Matrix3<f64>,
    frame_pivot: Option<Vector3<f64>>,
}

fn relative(points: &Matrix3xX<f32>, vertex: usize, base: usize) -> Vector3<f64> {
    Vector3::from_fn(|k, _| f64::from(points[(k, vertex)]) - f64::from(points[(k, base)]))
}

impl Fit {
    fn from_members(
        previous: &Matrix3xX<f32>,
        current: &Matrix3xX<f32>,
        members: &[usize],
        alpha: f64,
    ) -> Option<Self> {
        if members.len() < 3 {
            return None;
        }
        let base = members[0];
        let n = members.len() as f64;
        let base_shift =
            Vector3::from_fn(|k, _| f64::from(current[(k, base)]) - f64::from(previous[(k, base)]));
        let previous_center = members
            .iter()
            .map(|&v| relative(previous, v, base))
            .sum::<Vector3<f64>>()
            / n;
        let current_center = members
            .iter()
            .map(|&v| relative(current, v, base) + base_shift)
            .sum::<Vector3<f64>>()
            / n;
        let mut covariance = Matrix3::zeros();
        for &v in members {
            let p = relative(previous, v, base) - previous_center;
            let c = relative(current, v, base) + base_shift - current_center;
            covariance += p * c.transpose();
        }
        let svd = covariance.svd(true, true);
        let u = svd.u?;
        let v = svd.v_t?.transpose();
        let mut handedness = Matrix3::identity();
        if (v * u.transpose()).determinant() < 0.0 {
            handedness[(2, 2)] = -1.0;
        }
        let mut rotation = UnitQuaternion::from_matrix(&(v * handedness * u.transpose()));
        if rotation.w < 0.0 {
            rotation = UnitQuaternion::new_unchecked(-rotation.into_inner());
        }
        let vector = rotation.imag();
        let sine = vector.norm();
        let frame_rotation = if sine > 0.0 {
            let angle = 2.0 * sine.atan2(rotation.w);
            Rotation3::from_axis_angle(&Unit::new_unchecked(vector / sine), alpha * angle)
                .into_inner()
        } else {
            Matrix3::identity()
        };
        Some(Self {
            base,
            previous_center,
            current_center,
            base_shift,
            full_rotation: rotation.to_rotation_matrix().into_inner(),
            frame_rotation,
            frame_pivot: None,
        })
    }
}

impl<'a> RigidFrame<'a> {
    pub(super) fn new(
        props: &'a [VertexProp],
        previous: &'a Matrix3xX<f32>,
        current: &'a Matrix3xX<f32>,
        alpha: f32,
        inv_world: f32,
    ) -> Option<Self> {
        if !(0.0 < alpha && alpha < 1.0) {
            return None;
        }
        // Properties and readbacks use the same solved vertex namespace. Fit
        // all the body's physical vertices, including any hidden at output.
        let mut members = BTreeMap::<u32, Vec<usize>>::new();
        for (vertex, prop) in props
            .iter()
            .take(previous.ncols().min(current.ncols()))
            .enumerate()
        {
            if prop.pdrd_body_index != 0 {
                members
                    .entry(prop.pdrd_body_index)
                    .or_default()
                    .push(vertex);
            }
        }
        let alpha = f64::from(alpha);
        let fits: BTreeMap<_, _> = members
            .into_iter()
            .filter_map(|(body, vertices)| {
                Fit::from_members(previous, current, &vertices, alpha).map(|fit| (body, fit))
            })
            .collect();
        (!fits.is_empty()).then_some(Self {
            props,
            previous,
            current,
            fits,
            alpha,
            inv_world: f64::from(inv_world),
        })
    }

    /// A centre-of-mass chord cuts inside the orbit of a body swinging
    /// about a prescribed pivot. Rebase the *whole* fit on its shared
    /// vertex. Interpolate the free rotation in the carrier's coordinates
    /// so a rotating hinge does not tilt off its prescribed axis. This
    /// affects frame publication only, never an accepted solve or a save.
    pub(super) fn follow_anchor(
        &mut self,
        anchor: &crate::driver::DisplayAnchor,
        [t0, t, t1]: [f64; 3],
    ) {
        let fit = self.fits.get_mut(&(anchor.body + 1)).expect("validated Static body");
        let v = anchor.pivot;
        let (o0, q0) = anchor.pose(t0);
        let (o, q) = anchor.pose(t);
        let (o1, q1) = anchor.pose(t1);
        let prev = self.previous.column(v).map(f64::from);
        let curr = self.current.column(v).map(f64::from);
        let a = q0.inverse_transform_vector(&(prev - o0));
        let b = q1.inverse_transform_vector(&(curr - o1));
        let base = self.previous.column(fit.base).map(f64::from);
        fit.previous_center = prev - base;
        fit.current_center = curr - base;
        fit.frame_pivot = Some((o - base) + q * a.lerp(&b, self.alpha));

        let delta = q1.inverse() * UnitQuaternion::from_matrix(&fit.full_rotation) * q0;
        let free = UnitQuaternion::from_scaled_axis(self.alpha * delta.scaled_axis());
        fit.frame_rotation = (q * free * q0.inverse()).to_rotation_matrix().into_inner();
    }

    /// Caller gives prescribed pins priority over this unpinned body pose.
    pub(super) fn position(&self, vertex: usize) -> Option<[f64; 3]> {
        let fit = self.fits.get(&self.props.get(vertex)?.pdrd_body_index)?;
        let p = relative(self.previous, vertex, fit.base) - fit.previous_center;
        let c = relative(self.current, vertex, fit.base) + fit.base_shift;
        // Retain the actual accepted endpoint's residual from the proper fit.
        // Frame zero and exact bracket endpoints bypass this helper entirely.
        let residual = c - (fit.current_center + fit.full_rotation * p);
        let center = fit.frame_pivot.unwrap_or_else(|| {
            fit.previous_center + self.alpha * (fit.current_center - fit.previous_center)
        });
        let at = center + fit.frame_rotation * p + self.alpha * residual;
        assert!(
            at.iter().all(|x| x.is_finite()),
            "the rigid interpolation of PDRD body vertex {vertex} is not finite"
        );
        Some(std::array::from_fn(|k| {
            (f64::from(self.previous[(k, fit.base)]) + at[k]) * self.inv_world
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn props(owners: &[u32]) -> Vec<VertexProp> {
        owners
            .iter()
            .map(|&pdrd_body_index| VertexProp {
                pdrd_body_index,
                ..VertexProp::default()
            })
            .collect()
    }

    fn positions(points: &[Vector3<f32>]) -> Matrix3xX<f32> {
        Matrix3xX::from_columns(points)
    }

    #[test]
    fn fits_interleaved_bodies_in_the_solver_namespace_and_keeps_size() {
        let rest = [
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 2.0, 0.0),
            Vector3::new(0.0, 0.0, 3.0),
            Vector3::new(0.0, 2.0, 0.0),
        ];
        let owners = props(&[1, 2, 1, 0, 2, 1, 2, 1, 2, 3]);
        let mut previous = Vec::new();
        let mut current = Vec::new();
        let mut half_rotation = Vec::new();
        let mut seen = [0; 4];
        let origin = Vector3::new(32_768.0, -32_768.0, 16_384.0);
        let shift = Vector3::new(4.0, -2.0, 6.0);
        for owner in &owners {
            let body = owner.pdrd_body_index as usize;
            let vertex = rest[seen[body]];
            seen[body] += 1;
            let turn = match body {
                1 => Vector3::z() * std::f32::consts::FRAC_PI_2,
                2 => Vector3::x() * -2.8,
                _ => Vector3::zeros(),
            };
            // Distinct bodies may have the same coordinates. Repeated
            // physical coordinates also need to keep each original index.
            previous.push(origin + vertex);
            current.push(origin + shift + UnitQuaternion::from_scaled_axis(turn) * vertex);
            half_rotation.push(UnitQuaternion::from_scaled_axis(turn.map(f64::from) * 0.5));
        }
        let previous = positions(&previous);
        let current = positions(&current);
        let frame = RigidFrame::new(&owners, &previous, &current, 0.5, 0.5).unwrap();
        for (vertex, owner) in owners.iter().enumerate() {
            if matches!(owner.pdrd_body_index, 1 | 2) {
                let center = |points: &Matrix3xX<f32>| {
                    (0..owners.len())
                        .filter(|&i| owners[i].pdrd_body_index == owner.pdrd_body_index)
                        .map(|i| points.column(i).map(f64::from))
                        .sum::<Vector3<f64>>()
                        / 4.0
                };
                let cp = center(&previous);
                let cc = center(&current);
                let wanted = (cp.lerp(&cc, 0.5)
                    + half_rotation[vertex] * (previous.column(vertex).map(f64::from) - cp))
                    * 0.5;
                let actual = Vector3::from(frame.position(vertex).unwrap());
                assert!(
                    (actual - wanted).norm() < 0.002,
                    "vertex {vertex}: {actual:?}"
                );
            } else {
                assert!(frame.position(vertex).is_none());
            }
        }
        assert_eq!(frame.position(2), frame.position(7));
        assert!(RigidFrame::new(&owners, &previous, &current, 0.0, 1.0).is_none());
        assert!(RigidFrame::new(&owners, &previous, &current, 1.0, 1.0).is_none());
    }

    #[test]
    fn translation_and_stretch_keep_the_accepted_residual() {
        let owners = props(&[1; 6]);
        let previous = positions(&[
            Vector3::x(),
            -Vector3::x(),
            Vector3::y(),
            -Vector3::y(),
            Vector3::z(),
            -Vector3::z(),
        ]);
        let translation = Vector3::new(2.0f32, 3.0, 4.0);
        let mut current = previous.clone();
        for mut point in current.column_iter_mut() {
            point[0] *= 1.25;
            point += translation;
        }
        let frame = RigidFrame::new(&owners, &previous, &current, 0.25, 1.0).unwrap();
        for vertex in 0..previous.ncols() {
            let actual = Vector3::from(frame.position(vertex).unwrap());
            let linear = previous.column(vertex).lerp(&current.column(vertex), 0.25);
            assert!((actual - linear.map(f64::from)).norm() < 1e-12);
        }
    }
}
