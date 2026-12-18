use crate::object_motion_wire::ObjectReferenceKey;
use crate::soft_pose_output::{measure_native, native_gradient, MaterialBinding};
use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};

#[derive(Clone, Copy)]
pub(super) struct ReferencePose {
    pub origin: Vector3<f64>,
    pub rotation: UnitQuaternion<f64>,
}

/// Binds a validated material tetrahedron to the scene's sealed initial pose.
pub(super) struct MaterialReference {
    binding: MaterialBinding,
    initial: ReferencePose,
}

impl MaterialReference {
    pub fn bind(
        uuid: &str,
        bindings: &[MaterialBinding],
        initial_positions: &[f32],
    ) -> Result<Self, String> {
        let mut matches = bindings.iter().filter(|b| b.body_uuid == uuid);
        let binding = matches
            .next()
            .ok_or_else(|| format!("material reference {uuid} has no sealed binding"))?;
        if matches.next().is_some() {
            return Err(format!(
                "material reference {uuid} has ambiguous sealed bindings"
            ));
        }
        Ok(Self {
            binding: binding.clone(),
            initial: Self::pose(binding, initial_positions)?,
        })
    }

    pub fn first(&self) -> ReferencePose {
        self.initial
    }

    pub fn sample(&self, positions: &[f32]) -> Result<ReferencePose, String> {
        Self::pose(&self.binding, positions)
    }

    pub fn gradient(&self, positions: &[f32]) -> Result<Matrix3<f64>, String> {
        native_gradient(&self.binding, positions)
    }

    fn pose(binding: &MaterialBinding, positions: &[f32]) -> Result<ReferencePose, String> {
        let (origin, rotation) = measure_native(binding, positions)?;
        Ok(ReferencePose {
            origin,
            rotation: UnitQuaternion::from_matrix(&rotation),
        })
    }
}

/// Authored native-world poses on the immutable physical clock.
pub(super) struct ReferenceTrack {
    samples: Vec<(f64, ReferencePose)>,
    pin_interpolation: bool,
}

impl ReferenceTrack {
    pub fn new(keys: &[ObjectReferenceKey]) -> Result<Option<Self>, String> {
        if keys.is_empty() {
            return Ok(None);
        }
        if keys.windows(2).any(|w| {
            let dt = w[1].time_s - w[0].time_s;
            !dt.is_finite() || dt <= 0.0
        }) {
            return Err("reference sample times must increase strictly".into());
        }
        let mut samples = Vec::with_capacity(keys.len());
        for key in keys {
            let [w, x, y, z] = key.rotation_world_wxyz;
            let rotation = Quaternion::new(w, x, y, z);
            if !key.time_s.is_finite()
                || !key.origin_world_m.iter().all(|x| x.is_finite())
                || !rotation.coords.iter().all(|x| x.is_finite())
                || (rotation.norm() - 1.0).abs() > 1e-5
            {
                return Err("invalid reference pose sample".into());
            }
            samples.push((
                key.time_s,
                ReferencePose {
                    origin: key.origin_world_m.into(),
                    rotation: UnitQuaternion::new_normalize(rotation),
                },
            ));
        }
        Ok(Some(Self { samples, pin_interpolation: false }))
    }

    /// A Static plate and its attached PDRD anchor must share the
    /// TransformKeyframes quaternion path even at intermediate substeps.
    pub fn use_pin_interpolation(&mut self) {
        self.pin_interpolation = true;
    }

    pub fn first(&self) -> ReferencePose {
        self.samples[0].1
    }

    pub fn is_fixed(&self) -> bool {
        self.samples.len() == 1
    }

    pub fn next_key_after(&self, time_s: f64) -> Option<f64> {
        self.samples
            .get(self.samples.partition_point(|&(time, _)| time <= time_s))
            .map(|&(time, _)| time)
    }

    pub fn sample(&self, time_s: f64) -> ReferencePose {
        let next = self.samples.partition_point(|&(time, _)| time <= time_s);
        if next == 0 {
            return self.first();
        }
        let (left_time, left) = self.samples[next - 1];
        let Some(&(right_time, right)) = self.samples.get(next) else {
            return left;
        };
        if time_s == left_time {
            return left;
        }
        let u = (time_s - left_time) / (right_time - left_time);
        ReferencePose {
            origin: (1.0 - u) * left.origin + u * right.origin,
            rotation: if self.pin_interpolation {
                let xyzw = |p: ReferencePose| {
                    let q = p.rotation.quaternion();
                    [q.w, q.i, q.j, q.k]
                };
                let [w,x,y,z] = ppf_cts_core::datamodel::quat::slerp(xyzw(left),xyzw(right),u);
                UnitQuaternion::new_normalize(Quaternion::new(w,x,y,z))
            } else {
                left.rotation.slerp(&right.rotation, u)
            },
        }
    }
}

/// Output-only view of an already validated Static reference. Its motion
/// uses the same pin interpolation as the accepted constraint, not nlerp
/// over a frame or an independent clock.
pub(crate) struct DisplayAnchor {
    pub body: u32,
    pub pivot: usize,
    track: ReferenceTrack,
}

impl DisplayAnchor {
    pub(crate) fn bind(
        motion: &[crate::object_motion_wire::ObjectMotionBody],
    ) -> Result<Vec<Self>, String> {
        let mut anchors = Vec::new();
        for body in motion {
            let Some(spec) = &body.mixed_static_anchors else { continue };
            let pivot = *spec.vertex_ids.first().ok_or("missing Static pivot")? as usize;
            let mut track = ReferenceTrack::new(&body.reference_frames)?
                .ok_or("missing Static display reference")?;
            track.use_pin_interpolation();
            anchors.push(Self { body: body.runtime_body_index, pivot, track });
        }
        Ok(anchors)
    }

    pub(crate) fn pose(&self, time_s: f64) -> (Vector3<f64>, UnitQuaternion<f64>) {
        let pose = self.track.sample(time_s);
        (pose.origin, pose.rotation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(time_s: f64, x: f64, rotation_world_wxyz: [f64; 4]) -> ObjectReferenceKey {
        ObjectReferenceKey {
            time_s,
            origin_world_m: [x, 0.0, 0.0],
            rotation_world_wxyz,
        }
    }

    #[test]
    fn authored_reference_clamps_and_interpolates_on_the_shortest_arc() {
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let track = ReferenceTrack::new(&[
            key(1.0, 2.0, [1.0, 0.0, 0.0, 0.0]),
            key(3.0, 6.0, [-half, 0.0, 0.0, -half]),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(track.sample(0.0).origin.x, 2.0);
        assert_eq!(track.sample(5.0).origin.x, 6.0);
        assert_eq!(track.sample(2.0).origin.x, 4.0);
        assert!(
            (track.sample(2.0).rotation * Vector3::x() - Vector3::new(half, half, 0.0)).norm()
                < 1e-12
        );
        assert_eq!(track.next_key_after(1.0), Some(3.0));
        assert_eq!(track.next_key_after(3.0), None);
    }

    #[test]
    fn fixed_reference_and_invalid_samples() {
        let fixed = key(2.0, 1.0, [1.0, 0.0, 0.0, 0.0]);
        let track = ReferenceTrack::new(std::slice::from_ref(&fixed))
            .unwrap()
            .unwrap();
        assert!(track.is_fixed());
        assert_eq!(track.sample(-10.0).origin, track.sample(10.0).origin);
        assert!(ReferenceTrack::new(&[fixed.clone(), fixed]).is_err());
        assert!(ReferenceTrack::new(&[key(0.0, 1.0, [0.0; 4])]).is_err());
        assert!(ReferenceTrack::new(&[]).unwrap().is_none());
    }

    #[test]
    fn material_reference_reads_polar_rotation_and_center_from_native_tet() {
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let binding = MaterialBinding {
            body_uuid: "8d989a01-f016-4c4f-bcdd-8fbb06fb6f52".into(),
            tet_index: 0,
            vertex_indices: [1, 2, 3, 4],
            dm_inv_column_major: identity,
            center_bary: [0.25; 4],
            frame_rest_column_major: identity,
        };
        let points = [Vector3::zeros(), Vector3::x(), Vector3::y(), Vector3::z()];
        let packed = |map: &dyn Fn(Vector3<f64>) -> Vector3<f64>| {
            let mut values = vec![99.0_f32; 3];
            for point in points {
                values.extend(map(point).iter().map(|&v| v as f32));
            }
            values
        };
        let initial = packed(&|p| p);
        let bindings = std::slice::from_ref(&binding);
        let reference = MaterialReference::bind(&binding.body_uuid, bindings, &initial).unwrap();
        assert_eq!(reference.first().origin, Vector3::repeat(0.25));
        let rotation = UnitQuaternion::from_euler_angles(0.2, -0.1, 0.4);
        let stretch = Matrix3::from_diagonal(&Vector3::new(1.5, 0.5, 1.2));
        let translation = Vector3::new(2.0, -1.0, 3.0);
        let deformed = packed(&|p| rotation * (stretch * p) + translation);
        assert!(
            (reference.gradient(&deformed).unwrap()
                - rotation.to_rotation_matrix().matrix() * stretch)
                .norm()
                < 1e-6
        );
        let pose = reference.sample(&deformed).unwrap();
        assert!(
            (pose.origin - (rotation * (stretch * Vector3::repeat(0.25)) + translation)).norm()
                < 1e-6
        );
        assert!(pose.rotation.angle_to(&rotation) < 1e-6);
        assert!(reference.sample(&packed(&|_| Vector3::zeros())).is_err());
        assert!(MaterialReference::bind("missing", bindings, &initial).is_err());
    }
}
