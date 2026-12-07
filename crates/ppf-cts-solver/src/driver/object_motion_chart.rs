//! Coordinate chart for independently prescribed PDRD object transform channels.
use nalgebra::{Matrix3, SMatrix, SVector, Unit, UnitQuaternion, Vector3};
use std::f64::consts::{PI, TAU};

type V3 = Vector3<f64>;
type V6 = SVector<f64, 6>;
type M6 = SMatrix<f64, 6, 6>;
type Orientation = UnitQuaternion<f64>;

/// The order lists the fixed axes in application order. XYZ means Rz Ry Rx.
#[derive(Clone, Copy, Debug)]
pub(super) struct EulerOrder([usize; 3]);

impl EulerOrder {
    pub fn parse(order: &str) -> Option<Self> {
        Some(Self(match order {
            "XYZ" => [0, 1, 2],
            "XZY" => [0, 2, 1],
            "YXZ" => [1, 0, 2],
            "YZX" => [1, 2, 0],
            "ZXY" => [2, 0, 1],
            "ZYX" => [2, 1, 0],
            _ => return None,
        }))
    }

    fn axis(i: usize) -> V3 {
        V3::ith(i, 1.0)
    }

    pub(super) fn rotation(self, angles: V3) -> Orientation {
        let [a, b, c] = self.0;
        let spin = |i| Orientation::from_axis_angle(&Unit::new_unchecked(Self::axis(i)), angles[i]);
        spin(c) * spin(b) * spin(a)
    }

    /// World-angular velocity per unit increase of each Euler coordinate,
    /// expressed in the author frame.
    pub(super) fn angular_basis(self, angles: V3) -> [V3; 3] {
        let [a, b, c] = self.0;
        let spin = |i| Orientation::from_axis_angle(&Unit::new_unchecked(Self::axis(i)), angles[i]);
        let mut cols = [V3::zeros(); 3];
        cols[c] = Self::axis(c);
        cols[b] = spin(c) * Self::axis(b);
        cols[a] = spin(c) * (spin(b) * Self::axis(a));
        cols
    }

    pub(super) fn decompose(self, q: Orientation, near: V3) -> Result<V3, &'static str> {
        let [a, b, c] = self.0;
        let parity = Self::axis(a).cross(&Self::axis(b)).dot(&Self::axis(c));
        let basis = Matrix3::from_columns(&[Self::axis(a), Self::axis(b), parity * Self::axis(c)]);
        let r = basis.transpose() * q.to_rotation_matrix().matrix() * basis;
        let cos_middle = r[(0, 0)].hypot(r[(1, 0)]);
        // Euler components cannot be independently identified at this
        // singularity. Refuse the trial instead of freezing a free component.
        if cos_middle <= 1.0e-7 {
            return Err("partial Euler animation crossed a singular orientation");
        }
        let first = r[(2, 1)].atan2(r[(2, 2)]);
        let middle = (-r[(2, 0)]).atan2(cos_middle);
        let last = r[(1, 0)].atan2(r[(0, 0)]);
        let unwrap = |x: f64, at: f64| x + TAU * ((at - x) / TAU).round();
        let branch = |x, y, z| {
            let mut angles = V3::zeros();
            angles[a] = unwrap(x, near[a]);
            angles[b] = unwrap(y, near[b]);
            angles[c] = unwrap(parity * z, near[c]);
            angles
        };
        let p = branch(first, middle, last);
        let q = branch(first + PI, PI - middle, last + PI);
        Ok(if (p - near).norm_squared() <= (q - near).norm_squared() {
            p
        } else {
            q
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ObjectPose {
    pub location: V3,
    pub euler: V3,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct NativePose {
    pub center: V3,
    pub rotation: Orientation,
}

impl NativePose {
    pub fn to_world_point(self, point: V3) -> V3 {
        self.center + self.rotation * point
    }

    pub fn relative_to(self, frame: Self) -> Self {
        let inverse = frame.rotation.inverse();
        Self {
            center: inverse * (self.center - frame.center),
            rotation: inverse * self.rotation,
        }
    }

    pub fn carried_by(self, frame: Self) -> Self {
        Self {
            center: frame.to_world_point(self.center),
            rotation: frame.rotation * self.rotation,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Chart {
    pub translation_mask: [bool; 3],
    pub rotation_mask: [bool; 3],
    order: EulerOrder,
    origin: V3,
    basis: Orientation,
    origin_to_center: V3,
    rest_to_object: Orientation,
}

impl Chart {
    pub fn bind(
        order: EulerOrder,
        translation_mask: [bool; 3],
        rotation_mask: [bool; 3],
        origin: V3,
        basis: Orientation,
        initial: ObjectPose,
        native: NativePose,
    ) -> Self {
        let object_rotation = basis * order.rotation(initial.euler);
        let object_origin = origin + basis * initial.location;
        Self {
            order,
            translation_mask,
            rotation_mask,
            origin,
            basis,
            origin_to_center: object_rotation.inverse() * (native.center - object_origin),
            rest_to_object: object_rotation.inverse() * native.rotation,
        }
    }

    pub fn native(&self, pose: ObjectPose) -> NativePose {
        let object_rotation = self.basis * self.order.rotation(pose.euler);
        NativePose {
            center: self.origin
                + self.basis * pose.location
                + object_rotation * self.origin_to_center,
            rotation: object_rotation * self.rest_to_object,
        }
    }

    /// Express this reference-local chart in the current native world frame.
    pub fn carried_by(&self, frame: NativePose) -> Self {
        Self {
            origin: frame.to_world_point(self.origin),
            basis: frame.rotation * self.basis,
            ..self.clone()
        }
    }

    pub fn location(&self, pose: NativePose) -> V3 {
        let rotation = pose.rotation * self.rest_to_object.inverse();
        self.basis.inverse() * (pose.center - self.origin - rotation * self.origin_to_center)
    }

    pub fn pivot(&self, pose: NativePose) -> V3 {
        self.origin + self.basis * self.location(pose)
    }

    pub fn angles(&self, pose: NativePose, near: V3) -> Result<V3, &'static str> {
        self.order.decompose(
            self.basis.inverse() * pose.rotation * self.rest_to_object.inverse(),
            near,
        )
    }

    pub fn point_radius(&self, rest: V3) -> f64 {
        (self.origin_to_center + self.rest_to_object * rest).norm()
    }

    pub fn curve_midpoint_scale(&self, rest: V3, a: V3, b: V3) -> f64 {
        let geometry = self.origin_to_center.norm() + rest.norm();
        // Account for cancellation of large lever arms, and for evaluating a
        // midpoint in an unwrapped Euler chart with large absolute angles.
        self.origin.norm() + geometry * (1.0 + a.abs().sum() + b.abs().sum())
    }

    pub fn curve_midpoint(&self, start: NativePose, end: NativePose, a: V3, b: V3) -> NativePose {
        let rotation = if self.rotation_mask == [false; 3] {
            let delta = (end.rotation * start.rotation.inverse()).scaled_axis();
            Orientation::from_scaled_axis(delta * 0.5) * start.rotation
        } else {
            self.basis * self.order.rotation(a.lerp(&b, 0.5)) * self.rest_to_object
        };
        let offset = |q: Orientation| (q * self.rest_to_object.inverse()) * self.origin_to_center;
        // The chart origin translates along a chord. The native center also
        // includes the rotated pivot offset, so its midpoint generally differs
        // from the average of the two native centers.
        let center = (start.center - offset(start.rotation))
            .lerp(&(end.center - offset(end.rotation)), 0.5)
            + offset(rotation);
        NativePose { center, rotation }
    }

    pub fn check_path(&self, start: V3, end: V3) -> Result<(), &'static str> {
        if self.rotation_mask == [true; 3] || self.rotation_mask == [false; 3] {
            return Ok(());
        }
        let i = self.order.0[1];
        let lo = start[i].min(end[i]);
        let hi = start[i].max(end[i]);
        let first_singularity = (((lo - PI / 2.0) / PI).ceil() + 0.5) * PI;
        if first_singularity <= hi {
            return Err("partial Euler animation crosses a singular orientation");
        }
        Ok(())
    }

    /// Recover the free physical coordinates from a Newton candidate, and
    /// replace only the constrained coordinates before the candidate sweep.
    pub fn retract(
        &self,
        physical: NativePose,
        reference_euler: V3,
        target: ObjectPose,
    ) -> Result<(NativePose, V3), &'static str> {
        let actual_object_rotation = physical.rotation * self.rest_to_object.inverse();
        let mut location = self.location(physical);
        let mut euler = if self.rotation_mask == [true; 3] {
            target.euler
        } else if self.rotation_mask == [false; 3] {
            // Translation-only animation has a globally valid orientation.
            for i in 0..3 {
                if self.translation_mask[i] {
                    location[i] = target.location[i];
                }
            }
            return Ok((
                NativePose {
                    center: self.origin
                        + self.basis * location
                        + actual_object_rotation * self.origin_to_center,
                    rotation: physical.rotation,
                },
                reference_euler,
            ));
        } else {
            self.order.decompose(
                self.basis.inverse() * actual_object_rotation,
                reference_euler,
            )?
        };
        for i in 0..3 {
            if self.translation_mask[i] {
                location[i] = target.location[i];
            }
            if self.rotation_mask[i] {
                euler[i] = target.euler[i];
            }
        }
        Ok((self.native(ObjectPose { location, euler }), euler))
    }

    /// Euclidean projector onto admissible COM/angular increments. Using an
    /// orthonormal basis of the free space preserves symmetry of Q A Q.
    pub fn projector(&self, native: NativePose, euler: V3) -> Result<M6, &'static str> {
        let object_rotation = native.rotation * self.rest_to_object.inverse();
        let lever = object_rotation * self.origin_to_center;
        let partial_rotation = self.rotation_mask != [true; 3] && self.rotation_mask != [false; 3];
        if partial_rotation && euler[self.order.0[1]].cos().abs() <= 1.0e-7 {
            return Err("partial Euler animation has a singular tangent");
        }
        let local_cols = self.order.angular_basis(euler);
        let cols = (0..3)
            .filter(|&i| !self.translation_mask[i])
            .map(|i| (self.basis * EulerOrder::axis(i), V3::zeros()))
            .chain((0..3).filter(|&i| !self.rotation_mask[i]).map(|i| {
                let axis = if partial_rotation {
                    self.basis * local_cols[i]
                } else {
                    EulerOrder::axis(i)
                };
                (axis.cross(&lever), axis)
            }));
        let mut orthogonal = Vec::<V6>::with_capacity(6);
        let mut projector = M6::zeros();
        for (translation, rotation) in cols {
            let mut v = V6::zeros();
            v.fixed_rows_mut::<3>(0).copy_from(&translation);
            v.fixed_rows_mut::<3>(3).copy_from(&rotation);
            let scale = v.norm();
            for _ in 0..2 {
                for axis in &orthogonal {
                    v -= axis * axis.dot(&v);
                }
            }
            let norm = v.norm();
            if !norm.is_finite() || norm <= 1.0e-11 * scale {
                return Err("transform animation free twist basis is ill-conditioned");
            }
            let axis = v / norm;
            projector += axis * axis.transpose();
            orthogonal.push(axis);
        }
        Ok(projector)
    }

    /// Native Newton directions are subtracted. Retraction restores the exact
    /// prescribed components after this linearized normal displacement.
    pub fn particular(&self, current: NativePose, endpoint: NativePose, q: &M6) -> V6 {
        let mut delta = V6::zeros();
        delta
            .fixed_rows_mut::<3>(0)
            .copy_from(&(current.center - endpoint.center));
        let rotation = (endpoint.rotation * current.rotation.inverse()).scaled_axis();
        delta.fixed_rows_mut::<3>(3).copy_from(&-rotation);
        delta - q * delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_midpoint_follows_the_euler_path_and_rotating_pivot() {
        let a = ObjectPose {
            location: V3::new(0.4, -0.2, 0.8),
            euler: V3::new(0.3, -0.4, 0.6),
        };
        let b = ObjectPose {
            location: V3::new(0.1, 0.7, 0.2),
            euler: V3::new(-0.4, 0.2, 0.6),
        };
        let expected = ObjectPose {
            location: a.location.lerp(&b.location, 0.5),
            euler: a.euler.lerp(&b.euler, 0.5),
        };
        for order in ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"] {
            let chart = Chart::bind(
                EulerOrder::parse(order).unwrap(),
                [false; 3],
                [false, false, true],
                V3::y(),
                Orientation::from_scaled_axis(V3::new(0.2, 0.1, -0.3)),
                a,
                NativePose {
                    center: V3::new(1.0, 2.0, 3.0),
                    rotation: Orientation::identity(),
                },
            );
            let start = chart.native(a);
            let end = chart.native(b);
            let mid = chart.curve_midpoint(start, end, a.euler, b.euler);
            let expected = chart.native(expected);
            assert!((mid.center - expected.center).norm() < 1.0e-12, "{order}");
            assert!(
                (mid.rotation * expected.rotation.inverse()).angle() < 1.0e-12,
                "{order}"
            );
            assert!((mid.center - start.center.lerp(&end.center, 0.5)).norm() > 1.0e-3);
        }
    }

    #[test]
    fn translation_only_midpoint_preserves_the_geodesic_pivot_path() {
        let a = ObjectPose {
            location: V3::zeros(),
            euler: V3::zeros(),
        };
        let chart = Chart::bind(
            EulerOrder::parse("XYZ").unwrap(),
            [true, false, false],
            [false; 3],
            V3::zeros(),
            Orientation::identity(),
            a,
            NativePose {
                center: V3::x(),
                rotation: Orientation::identity(),
            },
        );
        let start = chart.native(a);
        let end = chart.native(ObjectPose {
            location: V3::x(),
            euler: V3::z() * (PI / 2.0),
        });
        let mid = chart.curve_midpoint(start, end, V3::zeros(), V3::zeros());
        let r = std::f64::consts::FRAC_1_SQRT_2;
        assert!((mid.center - V3::new(0.5 + r, r, 0.0)).norm() < 1.0e-12);
        assert!((mid.rotation * V3::x() - V3::new(r, r, 0.0)).norm() < 1.0e-12);
    }

    #[test]
    fn all_orders_recover_unwrapped_angles_and_angular_columns() {
        let angles = V3::new(6.5, -6.75, 12.2);
        for order in ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"] {
            let order = EulerOrder::parse(order).unwrap();
            let rotation = order.rotation(angles);
            let recovered = order.decompose(rotation, angles).unwrap();
            assert!((recovered - angles).norm() < 1.0e-12);
            for i in 0..3 {
                let perturbation = order.rotation(angles + V3::ith(i, 1.0e-7));
                let diff = (perturbation * rotation.inverse()).scaled_axis() / 1.0e-7;
                assert!((diff - order.angular_basis(angles)[i]).norm() < 1.0e-7);
            }
        }
    }

    #[test]
    fn fixed_origin_axis_couples_rotation_and_center_without_freezing_either() {
        let order = EulerOrder::parse("XYZ").unwrap();
        let zero = ObjectPose {
            location: V3::zeros(),
            euler: V3::zeros(),
        };
        let start = NativePose {
            center: V3::x(),
            rotation: Orientation::identity(),
        };
        let chart = Chart::bind(
            order,
            [false, true, false],
            [false; 3],
            V3::zeros(),
            Orientation::identity(),
            zero,
            start,
        );
        let projector = chart.projector(start, V3::zeros()).unwrap();
        assert!((projector * projector - projector).norm() < 1.0e-12);
        assert!((projector.trace() - 5.0).abs() < 1.0e-12);
        let spinning = projector * V6::ith(5, 1.0);
        assert!((spinning[1] - spinning[5]).abs() < 1.0e-12);
        assert!(spinning[1] > 0.0);
        let candidate = NativePose {
            center: V3::new(2.0, 3.0, 5.0),
            rotation: order.rotation(V3::new(0.0, 0.0, PI / 2.0)),
        };
        let (pose, _) = chart.retract(candidate, zero.euler, zero).unwrap();
        assert!((pose.center - V3::new(2.0, 1.0, 5.0)).norm() < 1.0e-12);
        assert!((pose.rotation * candidate.rotation.inverse()).angle() < 1.0e-12);
    }

    #[test]
    fn mixed_channel_retraction_preserves_free_candidate_coordinates() {
        let order = EulerOrder::parse("YXZ").unwrap();
        let authored = ObjectPose {
            location: V3::new(9.0, 8.0, 7.0),
            euler: V3::new(0.4, 0.5, 0.6),
        };
        let physical = ObjectPose {
            location: V3::new(1.0, 2.0, 3.0),
            euler: V3::new(0.1, 0.2, 0.3),
        };
        let base = Orientation::from_scaled_axis(V3::new(0.6, 0.5, 0.4));
        let start = NativePose {
            center: V3::new(1.0, 1.0, 1.0),
            rotation: Orientation::identity(),
        };
        let chart = Chart::bind(
            order,
            [true, false, true],
            [false, true, false],
            V3::new(1.0, 2.0, 0.0),
            base,
            physical,
            start,
        );
        let (accept, euler) = chart.retract(start, physical.euler, authored).unwrap();
        let expected_euler = V3::new(0.1, 0.5, 0.3);
        let expected = chart.native(ObjectPose {
            location: V3::new(9.0, 2.0, 7.0),
            euler: expected_euler,
        });
        assert!((euler - expected_euler).norm() < 1.0e-12);
        assert!((accept.center - expected.center).norm() < 1.0e-12);
        assert!((accept.rotation * expected.rotation.inverse()).angle() < 1.0e-12);
        let tangent = chart.projector(start, physical.euler).unwrap();
        let force = V6::repeat(1.0);
        let p = chart.particular(start, accept, &tangent);
        assert!((tangent * p).norm() < 1.0e-12);
        assert!((tangent * force).norm() > 0.0);
    }

    #[test]
    fn coupled_euler_curve_stays_inside_its_pointwise_chord_bound() {
        let order = EulerOrder::parse("ZXY").unwrap();
        let start = ObjectPose {
            location: V3::new(1.0, 2.0, 3.0),
            euler: V3::new(-0.7, 0.3, 5.9),
        };
        let end = ObjectPose {
            location: V3::new(2.0, 0.0, 4.2),
            euler: V3::new(0.6, -0.4, 6.9),
        };
        let initial = NativePose {
            center: V3::new(1.5, 2.1, 4.0),
            rotation: Orientation::identity(),
        };
        let chart = Chart::bind(
            order,
            [true, false, false],
            [false, true, true],
            V3::zeros(),
            Orientation::identity(),
            start,
            initial,
        );
        let rest = V3::new(0.2, 0.4, -0.3);
        let point = |pose| {
            let native = chart.native(pose);
            native.center + native.rotation * rest
        };
        let bound = chart.point_radius(rest) * (end.euler - start.euler).abs().sum().powi(2) / 8.0;
        for i in 0..=100 {
            let t = f64::from(i) / 100.0;
            let time_pose = ObjectPose {
                location: start.location.lerp(&end.location, t),
                euler: start.euler.lerp(&end.euler, t),
            };
            assert!((point(time_pose) - point(start).lerp(&point(end), t)).norm() <= bound);
        }
        assert!(chart.check_path(start.euler, end.euler).is_ok());
        assert!(chart
            .check_path(start.euler, V3::new(1.7, 0.0, 6.9))
            .is_err());
    }
}
