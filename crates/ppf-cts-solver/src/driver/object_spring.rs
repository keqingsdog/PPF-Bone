//! Compliant PDRD drives evaluated against committed geometry and history.
use super::drive_reference::{MaterialReference, ReferencePose, ReferenceTrack};
use super::object_motion_chart::{EulerOrder, NativePose};
use super::roots::root_geometry::{BoundBody, GeometryPose, fit_body};
use super::scene::{Fatal, FatalResult};
use crate::data::{PdrdBodyProp, VertexProp};
use crate::object_motion_wire::{ObjectMotionKey, ObjectSpringBody};
use crate::soft_pose_output::MaterialBinding;
use nalgebra::{Matrix3, Quaternion, SMatrix, SVector, UnitQuaternion, Vector3};
use std::collections::HashMap;

type V3 = Vector3<f64>;
type V6 = SVector<f64, 6>;
type M6 = SMatrix<f64, 6, 6>;
type Rotation = UnitQuaternion<f64>;

fn fail(s: impl std::fmt::Display) -> Fatal {
    Fatal::invariant(format!("PDRD_OBJECT_SPRING: {s}"))
}

fn rotation([w, x, y, z]: [f64; 4]) -> Rotation {
    Rotation::new_normalize(Quaternion::new(w, x, y, z))
}

fn pose(fit: GeometryPose) -> NativePose {
    NativePose {
        center: fit.center.into(),
        rotation: rotation(fit.quaternion),
    }
}

#[derive(Clone, Copy)]
struct Sample {
    position: V3,
    angles: V3,
}

struct Geometry {
    body: BoundBody,
    initial: NativePose,
}

#[derive(Clone, Copy)]
struct Reference {
    delta: Rotation,
    axes: Rotation,
    anchor: V3,
}

struct MaterialCarrier {
    reference: MaterialReference,
    initial_axes: Rotation,
    history: Option<(ReferencePose, ReferencePose)>,
}

struct Track {
    runtime_body_index: u32,
    body: usize,
    reference: Option<(usize, Rotation)>,
    reference_frames: Option<ReferenceTrack>,
    material_carrier: Option<MaterialCarrier>,
    members: Vec<u32>,
    mass_per_vertex: f64,
    initial_object_rotation: Rotation,
    pivot_from_center: V3,
    initial_pivot: V3,
    local: bool,
    order: EulerOrder,
    keys: Vec<ObjectMotionKey>,
    location_mask: [bool; 3],
    rotation_mask: [bool; 3],
    stiffness: V6,
    damping: V6,
    accepted_angles: [V3; 2],
}

pub(crate) type SpringAngleRow = (u32, [f64; 3], [f64; 3]);

#[derive(Default)]
pub(super) struct Springs {
    tracks: Vec<Track>,
    geometry: Vec<Geometry>,
    history: Vec<(NativePose, NativePose)>,
    previous_angle_time: f64,
}

fn position(x: &[f32], v: u32) -> V3 {
    let v = 3 * v as usize;
    V3::new(x[v].into(), x[v + 1].into(), x[v + 2].into())
}

pub(super) fn accumulate_wrench(
    combined: &mut [f32],
    x: &[f32],
    members: &[u32],
    center: V3,
    linear: V3,
    alpha: V3,
) -> FatalResult<()> {
    for &v in members {
        let offset = 3 * v as usize;
        let acceleration = linear + alpha.cross(&(position(x, v) - center));
        for (a, delta) in combined[offset..offset + 3]
            .iter_mut()
            .zip(acceleration.iter())
        {
            let sum = f64::from(*a) + delta;
            if !sum.is_finite() || sum.abs() > f64::from(f32::MAX) {
                return Err(fail("acceleration overflow"));
            }
            *a = sum as f32;
        }
    }
    Ok(())
}

impl Springs {
    pub(super) fn bind(
        bodies: &[ObjectSpringBody],
        positions: &[f32],
        props: &[PdrdBodyProp],
        vertex_props: &[VertexProp],
        list: &[u32],
        rest: &[[f32; 3]],
        material_bindings: &[MaterialBinding],
    ) -> FatalResult<Self> {
        let mut springs = Self::default();
        let mut ids = HashMap::new();
        let mut bind = |body: u32| -> FatalResult<usize> {
            if let Some(&index) = ids.get(&body) {
                return Ok(index);
            }
            let prop = props
                .get(body as usize)
                .ok_or_else(|| fail("body outside scene"))?;
            let initial = pose(
                fit_body(
                    positions,
                    rest,
                    list,
                    body,
                    prop.vertex_start,
                    prop.vertex_count,
                    1.0,
                    |v| vertex_props.get(v as usize).map(|p| p.pdrd_body_index),
                )
                .map_err(fail)?,
            );
            let span = prop.vertex_start as usize..(prop.vertex_start + prop.vertex_count) as usize;
            let body_geometry = BoundBody::from_validated(
                positions.len(),
                list[span.clone()]
                    .iter()
                    .zip(&rest[span])
                    .map(|(&v, r)| (v as usize, V3::from(r.map(f64::from)))),
            );
            let index = springs.geometry.len();
            springs.geometry.push(Geometry {
                body: body_geometry,
                initial,
            });
            ids.insert(body, index);
            Ok(index)
        };
        let mut bound = Vec::with_capacity(bodies.len());
        for b in bodies {
            let body = bind(b.runtime_body_index)?;
            let reference = b
                .reference_body_index
                .map(|index| -> FatalResult<(usize, Rotation)> {
                    let initial_rotation = b
                        .reference_body_rotation_world_wxyz
                        .ok_or_else(|| fail("missing reference object axes"))?;
                    Ok((bind(index)?, rotation(initial_rotation)))
                })
                .transpose()?;
            bound.push((body, reference));
        }
        for (b, (body, reference)) in bodies.iter().zip(bound) {
            let prop = &props[b.runtime_body_index as usize];
            let order =
                EulerOrder::parse(&b.euler_order).ok_or_else(|| fail("invalid Euler order"))?;
            let first = b.keys.first().ok_or_else(|| fail("missing initial key"))?;
            let basis = rotation(b.reference_rotation_world_wxyz);
            let initial = springs.geometry[body].initial;
            let initial_pivot =
                V3::from(b.reference_origin_world_m) + basis * V3::from(first.location_m);
            let initial_object_rotation = basis * order.rotation(first.euler_rad.into());
            let members = list
                [prop.vertex_start as usize..(prop.vertex_start + prop.vertex_count) as usize]
                .to_vec();
            let mass_per_vertex = f64::from(prop.mass_per_vertex);
            if !mass_per_vertex.is_finite()
                || mass_per_vertex <= 0.0
                || members.iter().any(|&v| {
                    (f64::from(vertex_props[v as usize].mass) - mass_per_vertex).abs()
                        > 1e-5 * mass_per_vertex
                })
            {
                return Err(fail("invalid or inconsistent PDRD inertial mass"));
            }
            let gains = |linear, angular| {
                V6::from_fn(|i, _| {
                    if i < 3 && b.location_mask[i] {
                        linear
                    } else if i >= 3 && b.rotation_mask[i - 3] {
                        angular
                    } else {
                        0.0
                    }
                })
            };
            springs.tracks.push(Track {
                runtime_body_index: b.runtime_body_index,
                body,
                reference,
                reference_frames: ReferenceTrack::new(&b.reference_frames).map_err(fail)?,
                material_carrier: b
                    .reference_fem_body_uuid
                    .as_deref()
                    .map(|uuid| -> FatalResult<_> {
                        let axes = b
                            .reference_body_rotation_world_wxyz
                            .ok_or_else(|| fail("missing initial FEM reference object axes"))?;
                        Ok(MaterialCarrier {
                            reference: MaterialReference::bind(uuid, material_bindings, positions)
                                .map_err(fail)?,
                            initial_axes: rotation(axes),
                            history: None,
                        })
                    })
                    .transpose()?,
                members,
                mass_per_vertex,
                initial_object_rotation,
                initial_pivot,
                pivot_from_center: initial.rotation.inverse() * (initial_pivot - initial.center),
                local: b.axis_space == "LOCAL",
                order,
                keys: b.keys.clone(),
                location_mask: b.location_mask,
                rotation_mask: b.rotation_mask,
                stiffness: gains(b.linear_stiffness_n_m, b.angular_stiffness_nm_rad),
                damping: gains(b.linear_damping_ns_m, b.angular_damping_nms_rad),
                accepted_angles: [V3::zeros(); 2],
            });
        }
        Ok(springs)
    }

    pub(super) fn active(&self) -> bool {
        !self.tracks.is_empty()
    }

    /// A prescribed carrier or drive can change slope inside the step. It
    /// participates in the same scene clock as hard animation and pins.
    pub(super) fn next_key_after(&self, start: f64) -> Option<f64> {
        self.tracks.iter().flat_map(|track| {
            let key = track.keys.get(track.keys.partition_point(|k| k.time_s <= start));
            [key.map(|k| k.time_s), track.reference_frames.as_ref()
                .and_then(|t| t.next_key_after(start))]
        }).flatten().min_by(f64::total_cmp)
    }

    pub(super) fn angular_active(&self) -> bool {
        self.tracks.iter().any(Track::angular_active)
    }

    pub(super) fn snapshot_angles(&self) -> Option<(f64, Vec<SpringAngleRow>)> {
        self.angular_active().then(|| {
            (
                self.previous_angle_time,
                self.tracks
                    .iter()
                    .filter(|t| t.angular_active())
                    .map(|t| {
                        (
                            t.runtime_body_index,
                            t.accepted_angles[0].into(),
                            t.accepted_angles[1].into(),
                        )
                    })
                    .collect(),
            )
        })
    }

    pub(super) fn restore_angles(
        &mut self,
        rows: Option<&[SpringAngleRow]>,
        current: &[f32],
        previous: &[f32],
        time: f64,
        previous_time: f64,
    ) -> FatalResult<()> {
        let expected = self.snapshot_angles();
        match (expected, rows) {
            (None, None) => Ok(()),
            (Some((_, expected)), Some(rows))
                if previous_time.is_finite()
                    && time.is_finite()
                    && previous_time <= time
                    && expected.len() == rows.len()
                    && expected.iter().zip(rows).all(|(a, b)| {
                        a.0 == b.0 && b.1.iter().chain(&b.2).all(|v| v.is_finite())
                    }) =>
            {
                for (track, (_, now, before)) in
                    self.tracks.iter().filter(|t| t.angular_active()).zip(rows)
                {
                    for (x, at, angles) in [(current, time, now), (previous, previous_time, before)]
                    {
                        let angles = V3::from(*angles);
                        if (self.geometry_angles(track, x, at, angles)? - angles).norm() > 2e-5 {
                            return Err(fail(
                                "angular spring checkpoint does not represent its saved geometry",
                            ));
                        }
                    }
                }
                for (track, (_, current, previous)) in self
                    .tracks
                    .iter_mut()
                    .filter(|t| t.angular_active())
                    .zip(rows)
                {
                    track.accepted_angles = [(*current).into(), (*previous).into()];
                }
                self.previous_angle_time = previous_time;
                Ok(())
            }
            _ => Err(fail(
                "angular spring checkpoint history missing or does not match the active drives",
            )),
        }
    }

    pub(super) fn proposed_angles(&self, x: &[f32], time: f64) -> FatalResult<Vec<V3>> {
        self.tracks
            .iter()
            .filter(|track| track.angular_active())
            .map(|track| self.geometry_angles(track, x, time, track.accepted_angles[0]))
            .collect()
    }

    fn geometry_angles(&self, track: &Track, x: &[f32], time: f64, near: V3) -> FatalResult<V3> {
        let measure = |index: usize| self.geometry[index].body.measure(x).map(pose).map_err(fail);
        let reference = if let Some(frames) = &track.reference_frames {
            let first = frames.first();
            track.carry(first, frames.sample(time), first.rotation)
        } else if let Some(carrier) = &track.material_carrier {
            let frame = carrier.reference.sample(x).map_err(fail)?;
            track.carry(carrier.reference.first(), frame, carrier.initial_axes)
        } else if let Some((index, axes)) = track.reference {
            track.carry_native(self.geometry[index].initial, measure(index)?, axes)
        } else {
            track.world_reference()
        };
        let delta =
            measure(track.body)?.rotation * self.geometry[track.body].initial.rotation.inverse();
        track.actual_angles(delta, reference, near)
    }

    pub(super) fn commit_angles(&mut self, accepted: Vec<V3>, start: f64) {
        for (track, angles) in self
            .tracks
            .iter_mut()
            .filter(|t| t.angular_active())
            .zip(accepted)
        {
            track.accepted_angles = [angles, track.accepted_angles[0]];
        }
        self.previous_angle_time = start;
    }

    pub(super) fn prepare(&mut self, current: &[f32], previous: &[f32]) -> FatalResult<()> {
        self.history.clear();
        for geometry in &self.geometry {
            self.history.push((
                pose(geometry.body.measure(current).map_err(fail)?),
                pose(geometry.body.measure(previous).map_err(fail)?),
            ));
        }
        for track in &mut self.tracks {
            if let Some(carrier) = &mut track.material_carrier {
                carrier.history = Some((
                    carrier.reference.sample(current).map_err(fail)?,
                    carrier.reference.sample(previous).map_err(fail)?,
                ));
            }
        }
        Ok(())
    }

    // The f64 endpoint belongs to the common scene plan. Do not reconstruct
    // it from a rounded duration, especially at a moving reference key.
    pub(super) fn apply_through(
        &self,
        combined: &mut [f32],
        x: &[f32],
        time: f64,
        end_s: f64,
        dt: f64,
        previous_dt: f64,
    ) -> FatalResult<()> {
        for track in &self.tracks {
            let (body, previous) = self.history[track.body];
            let lever = body.rotation * track.pivot_from_center;
            let pivot = body.center + lever;
            let previous_pivot = previous.center + previous.rotation * track.pivot_from_center;
            let inverse_initial = self.geometry[track.body].initial.rotation.inverse();
            let delta = body.rotation * inverse_initial;
            let previous_delta = previous.rotation * inverse_initial;
            let (reference, previous_reference, prescribed_end) = if let Some(frames) =
                &track.reference_frames
            {
                let initial = frames.first();
                let start = track.carry(initial, frames.sample(time), initial.rotation);
                (
                    start,
                    start,
                    Some(track.carry(initial, frames.sample(end_s), initial.rotation)),
                )
            } else if let Some(carrier) = &track.material_carrier {
                let initial = carrier.reference.first();
                let (current, previous) = carrier
                    .history
                    .ok_or_else(|| fail("FEM reference history was not prepared"))?;
                let transported = |frame| track.carry(initial, frame, carrier.initial_axes);
                (transported(current), transported(previous), None)
            } else if let Some((index, initial_axes)) = track.reference {
                let (reference, previous_reference) = self.history[index];
                let transported =
                    |pose| track.carry_native(self.geometry[index].initial, pose, initial_axes);
                (
                    transported(reference),
                    transported(previous_reference),
                    None,
                )
            } else {
                let world = track.world_reference();
                (world, world, None)
            };
            let axes = track.axes(delta, reference);
            let into_axes = axes.inverse();
            let inverse_history_dt = if previous_dt > 0.0 {
                previous_dt.recip()
            } else {
                0.0
            };
            let displacement = into_axes * (pivot - reference.anchor);
            let (translation_rate, future_angular_pose) = if let Some(end) = prescribed_end {
                // Follow the exported carrier over this exact trial interval.
                // In particular a stopped/clamped track has zero target
                // velocity for any trial entirely beyond its final sample.
                let extrapolation = dt * inverse_history_dt;
                let future_pivot = pivot + (pivot - previous_pivot) * extrapolation;
                let future_delta = Rotation::from_scaled_axis(
                    (delta * previous_delta.inverse()).scaled_axis() * extrapolation,
                ) * delta;
                let future_axes = track.axes(future_delta, end);
                let future_displacement = future_axes.inverse() * (future_pivot - end.anchor);
                (
                    (future_displacement - displacement) / dt,
                    Some((future_delta, end)),
                )
            } else {
                let previous_axes = track.axes(previous_delta, previous_reference);
                let prior_displacement =
                    previous_axes.inverse() * (previous_pivot - previous_reference.anchor);
                (
                    (displacement - prior_displacement) * inverse_history_dt,
                    None,
                )
            };

            let start = track.sample(time);
            let end = track.sample(end_s);
            let (angle_error, angular_rate, world_to_euler) = if track.angular_active() {
                let current = track.actual_angles(delta, reference, track.accepted_angles[0])?;
                let previous = track.accepted_angles[1];
                let predicted = current + (current - previous) * (dt * inverse_history_dt);
                let predicted = if let Some((future_delta, future_reference)) = future_angular_pose
                {
                    track.actual_angles(future_delta, future_reference, predicted)?
                } else {
                    predicted
                };
                (
                    end.angles - predicted,
                    ((end.angles - start.angles) - (predicted - current)) / dt,
                    track.angular_inverse(current, reference)?,
                )
            } else {
                (V3::zeros(), V3::zeros(), Matrix3::identity())
            };
            let translation_error = end.position - displacement - translation_rate * dt;
            let linear_rate = (end.position - start.position) / dt - translation_rate;
            let rate = join(linear_rate, angular_rate);
            let error = join(translation_error, angle_error);

            let center = track.members.iter().map(|&v| position(x, v)).sum::<V3>()
                / track.members.len() as f64;
            let mass = track.mass_per_vertex * track.members.len() as f64;
            let inertia = track.members.iter().fold(Matrix3::zeros(), |sum, &v| {
                let r = position(x, v) - center;
                sum + track.mass_per_vertex
                    * (Matrix3::identity() * r.norm_squared() - r * r.transpose())
            });
            let inv_inertia = inertia
                .try_inverse()
                .ok_or_else(|| fail("singular inertia"))?;
            let lever = pivot - center;
            // Map each generalized load to a physical wrench, respond with
            // the native rigid body's mass and inertia, then map back to
            // the associated pivot and Euler-coordinate rates. The angular
            // torque mapping is dual to the rate mapping (equal virtual work).
            let mobility = M6::from_columns(&std::array::from_fn::<_, 6, _>(|col| {
                let axis = V3::ith(col % 3, 1.0);
                let (force, torque) = if col < 3 {
                    let axis = axes * axis;
                    (axis, lever.cross(&axis))
                } else {
                    (V3::zeros(), world_to_euler.transpose() * axis)
                };
                let alpha = inv_inertia * torque;
                join(
                    into_axes * (force / mass + alpha.cross(&lever)),
                    world_to_euler * alpha,
                )
            }));
            let wrench =
                implicit_wrench(track.stiffness, track.damping, error, rate, mobility, dt)?;
            let force = axes * wrench.fixed_rows::<3>(0).into_owned();
            let torque = world_to_euler.transpose() * wrench.fixed_rows::<3>(3).into_owned()
                + lever.cross(&force);
            accumulate_wrench(
                combined,
                x,
                &track.members,
                center,
                force / mass,
                inv_inertia * torque,
            )?;
        }
        Ok(())
    }
}

fn join(linear: V3, angular: V3) -> V6 {
    V6::new(
        linear.x, linear.y, linear.z, angular.x, angular.y, angular.z,
    )
}

impl Track {
    fn angular_active(&self) -> bool {
        self.stiffness
            .fixed_rows::<3>(3)
            .iter()
            .chain(self.damping.fixed_rows::<3>(3).iter())
            .any(|&gain| gain != 0.)
    }

    fn world_reference(&self) -> Reference {
        Reference {
            delta: Rotation::identity(),
            axes: Rotation::from_scaled_axis(V3::x() * -std::f64::consts::FRAC_PI_2),
            anchor: self.initial_pivot,
        }
    }

    fn carry_native(
        &self,
        initial: NativePose,
        frame: NativePose,
        initial_axes: Rotation,
    ) -> Reference {
        self.carry(
            ReferencePose {
                origin: initial.center,
                rotation: initial.rotation,
            },
            ReferencePose {
                origin: frame.center,
                rotation: frame.rotation,
            },
            initial_axes,
        )
    }

    fn angular_axes(&self, reference: Reference) -> Rotation {
        if self.local {
            reference.delta * self.initial_object_rotation
        } else {
            reference.axes
        }
    }

    fn actual_angles(&self, delta: Rotation, reference: Reference, near: V3) -> FatalResult<V3> {
        let axes = self.angular_axes(reference);
        let relative = axes.inverse() * delta * reference.delta.inverse() * axes;
        self.order
            .decompose(relative, near)
            .map_err(|_| fail("angular spring Euler channels are singular at the body pose"))
    }

    fn angular_inverse(&self, actual: V3, reference: Reference) -> FatalResult<Matrix3<f64>> {
        let axes = self.angular_axes(reference);
        let jacobian =
            Matrix3::from_columns(&self.order.angular_basis(actual).map(|axis| axes * axis));
        jacobian
            .try_inverse()
            .ok_or_else(|| fail("angular spring Euler rate Jacobian is singular"))
    }
    fn carry(
        &self,
        initial: ReferencePose,
        frame: ReferencePose,
        initial_axes: Rotation,
    ) -> Reference {
        let delta = frame.rotation * initial.rotation.inverse();
        Reference {
            delta,
            axes: delta * initial_axes,
            anchor: frame.origin + delta * (self.initial_pivot - initial.origin),
        }
    }

    fn axes(&self, body_delta: Rotation, reference: Reference) -> Rotation {
        if self.local {
            body_delta * self.initial_object_rotation
        } else {
            reference.axes
        }
    }

    fn sample(&self, at: f64) -> Sample {
        let first = &self.keys[0];
        let upper = self.keys.partition_point(|k| k.time_s <= at);
        let a = &self.keys[upper.saturating_sub(1)];
        let b = &self.keys[upper.min(self.keys.len() - 1)];
        let t = if a.time_s == b.time_s {
            0.0
        } else {
            (at - a.time_s) / (b.time_s - a.time_s)
        };
        let delta = |a, b, first, enabled| {
            if enabled {
                (a - first) * (1.0 - t) + (b - first) * t
            } else {
                0.0
            }
        };
        Sample {
            position: V3::from_fn(|i, _| {
                delta(
                    a.location_m[i],
                    b.location_m[i],
                    first.location_m[i],
                    self.location_mask[i],
                )
            }),
            angles: V3::from_fn(|i, _| {
                delta(
                    a.euler_rad[i],
                    b.euler_rad[i],
                    first.euler_rad[i],
                    self.rotation_mask[i],
                )
            }),
        }
    }
}

fn implicit_wrench(k: V6, c: V6, error: V6, rate: V6, mobility: M6, dt: f64) -> FatalResult<V6> {
    // Backward Euler in the active directions. Divide each row first by the
    // larger gain to avoid overflowing on finite authored SI coefficients.
    // Mobility is J M⁻¹ Jᵀ at the pivot, including translation/rotation coupling.
    let mut system = mobility;
    let mut rhs = V6::zeros();
    for i in 0..6 {
        let scale = k[i].max(c[i]);
        if scale == 0.0 {
            system.row_mut(i).fill(0.0);
            system[(i, i)] = 1.0;
            continue;
        }
        let stiffness = k[i] / scale;
        let damping = c[i] / scale;
        let response = dt * (damping + stiffness * dt);
        let inverse_scale = scale.recip();
        if inverse_scale >= response {
            system.row_mut(i).scale_mut(response / inverse_scale);
            system[(i, i)] += 1.0;
            rhs[i] = k[i] * error[i] + c[i] * rate[i];
        } else {
            system[(i, i)] += inverse_scale / response;
            rhs[i] = (stiffness * error[i] + damping * rate[i]) / response;
        }
    }
    system
        .lu()
        .solve(&rhs)
        .filter(|w| w.iter().all(|v| v.is_finite()))
        .ok_or_else(|| fail("implicit spring wrench is singular or nonfinite"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object_motion_wire::ObjectReferenceKey;
    use std::f64::consts::{FRAC_PI_2, TAU};

    #[test]
    fn blocked_whole_turn_preserves_positive_torque_and_shorter_trial_preserves_history() {
        let (props, vertices, list, rest) = fixture();
        let mut drive = drive();
        drive.reference_body_index = None;
        drive.reference_body_rotation_world_wxyz = None;
        drive.axis_space = "LOCAL".into();
        drive.location_mask = [false; 3];
        drive.rotation_mask = [false, false, true];
        drive.keys.push(ObjectMotionKey {
            time_s: 1.,
            location_m: [0.; 3],
            euler_rad: [0., 0., TAU],
        });
        let rest_pose = placement(&rest, V3::zeros(), V3::y() * 5., Rotation::identity());
        let mut springs =
            Springs::bind(&[drive], &rest_pose, &props, &vertices, &list, &rest, &[]).unwrap();
        springs.prepare(&rest_pose, &rest_pose).unwrap();
        let torque = |time, dt| {
            let mut field = [0.; 24];
            springs
                .apply_through(&mut field, &rest_pose, time, time + dt, dt, 0.02)
                .unwrap();
            (0..4)
                .map(|i| position(&rest_pose, i).cross(&position(&field, i)).z)
                .sum::<f64>()
        };
        let history = springs.snapshot_angles();
        let half_turn = torque(0.5, 0.04);
        assert!(half_turn > 0. && torque(0.75, 0.04) > half_turn);
        assert!(torque(1.5, 0.04) > torque(0.75, 0.04));
        assert_ne!(torque(1.5, 0.04), torque(1.5, 0.02));
        assert_eq!(springs.snapshot_angles(), history);
    }

    #[test]
    fn winding_checkpoint_rehydrates_current_and_previous_branch() {
        let (props, vertices, list, rest) = fixture();
        let mut drive = drive();
        drive.reference_body_index = None;
        drive.reference_body_rotation_world_wxyz = None;
        drive.axis_space = "LOCAL".into();
        drive.location_mask = [false; 3];
        drive.rotation_mask = [false, false, true];
        let coordinates = |angle| {
            placement(
                &rest,
                V3::zeros(),
                V3::y() * 5.,
                Rotation::from_scaled_axis(V3::z() * angle),
            )
        };
        let initial = coordinates(0.);
        let make = || {
            Springs::bind(
                &[drive.clone()],
                &initial,
                &props,
                &vertices,
                &list,
                &rest,
                &[],
            )
            .unwrap()
        };
        let mut springs = make();
        for i in 1..=5 {
            let endpoint = springs
                .proposed_angles(&coordinates(1.6 * f64::from(i)), f64::from(i))
                .unwrap();
            springs.commit_angles(endpoint, f64::from(i - 1));
        }
        let current = coordinates(8.);
        let previous = coordinates(6.4);
        let (time, angles) = springs.snapshot_angles().unwrap();
        assert!((angles[0].1[2] - 8.).abs() < 1e-6 && (angles[0].2[2] - 6.4).abs() < 1e-6);
        let mut restored = make();
        assert!(
            restored
                .restore_angles(Some(&angles), &previous, &current, 5., time)
                .is_err()
        );
        restored
            .restore_angles(Some(&angles), &current, &previous, 5., time)
            .unwrap();
        let mut applied = [[0.; 24]; 2];
        for (drive, field) in [&mut springs, &mut restored].into_iter().zip(&mut applied) {
            drive.prepare(&current, &previous).unwrap();
            drive.apply_through(field, &current, 5., 5.02, 0.02, 0.02).unwrap();
        }
        assert_eq!(applied[0], applied[1]);
    }

    #[test]
    fn angular_rate_and_torque_are_dual_and_singular_pose_does_not_commit() {
        let (props, vertices, list, rest) = fixture();
        let mut drive = drive();
        drive.reference_body_index = None;
        drive.reference_body_rotation_world_wxyz = None;
        drive.axis_space = "LOCAL".into();
        drive.rotation_mask = [false, false, true];
        let initial = placement(&rest, V3::zeros(), V3::y() * 5., Rotation::identity());
        let springs =
            Springs::bind(&[drive], &initial, &props, &vertices, &list, &rest, &[]).unwrap();
        let track = &springs.tracks[0];
        let angles = V3::new(0.6, 0.6, 0.);
        let jacobian = Matrix3::from_columns(&track.order.angular_basis(angles));
        let inv = track
            .angular_inverse(angles, track.world_reference())
            .unwrap();
        let rate = V3::new(1., -1., 2.);
        let generalized = V3::z() * 3.;
        let world_torque = inv.transpose() * generalized;
        assert!((world_torque.dot(&(jacobian * rate)) - generalized.dot(&rate)).abs() < 1e-12);

        let singular = placement(
            &rest,
            V3::zeros(),
            V3::y() * 5.,
            Rotation::from_scaled_axis(V3::y() * FRAC_PI_2),
        );
        let history = springs.snapshot_angles();
        assert!(springs.proposed_angles(&singular, 1.).is_err());
        assert_eq!(history, springs.snapshot_angles());
    }

    #[test]
    fn implicit_pd_brings_extreme_stiffness_to_a_finite_step() {
        let dt = 0.01;
        let mobility = 0.5 * M6::identity();
        let force = implicit_wrench(
            V6::ith(0, 1e300),
            V6::zeros(),
            V6::ith(0, 2.0),
            V6::zeros(),
            mobility,
            dt,
        )
        .unwrap();
        assert!((force[0] * mobility[(0, 0)] * dt * dt - 2.0).abs() < 1e-12);
        assert!(force.fixed_rows::<5>(1).norm() < 1e-12);
        let damping = implicit_wrench(
            V6::zeros(),
            V6::ith(0, 1e300),
            V6::zeros(),
            V6::ith(0, -3.0),
            mobility,
            dt,
        )
        .unwrap();
        assert!((damping[0] * mobility[(0, 0)] * dt + 3.0).abs() < 1e-12);
    }

    fn fixture() -> ([PdrdBodyProp; 2], [VertexProp; 8], [u32; 8], [[f32; 3]; 8]) {
        let props = std::array::from_fn(|i| PdrdBodyProp {
            mass_per_vertex: 1.0,
            vertex_start: (i * 4) as u32,
            vertex_count: 4,
            ..PdrdBodyProp::default()
        });
        let vertex = std::array::from_fn(|i| VertexProp {
            mass: 1.0,
            pdrd_body_index: (i / 4 + 1) as u32,
            ..VertexProp::default()
        });
        let list = std::array::from_fn(|i| i as u32);
        let base = [[1., 1., 1.], [-1., -1., 1.], [-1., 1., -1.], [1., -1., -1.]];
        let rest = std::array::from_fn(|i| base[i % 4]);
        (props, vertex, list, rest)
    }

    fn placement(rest: &[[f32; 3]; 8], first: V3, second: V3, spin: Rotation) -> Vec<f32> {
        rest.iter()
            .enumerate()
            .flat_map(|(i, y)| {
                let position =
                    spin * V3::from(y.map(f64::from)) + if i < 4 { first } else { second };
                [position.x as f32, position.y as f32, position.z as f32]
            })
            .collect()
    }

    fn drive() -> ObjectSpringBody {
        ObjectSpringBody {
            runtime_body_index: 0,
            axis_space: "WORLD".into(),
            euler_order: "XYZ".into(),
            reference_body_index: Some(1),
            reference_body_rotation_world_wxyz: Some([1., 0., 0., 0.]),
            reference_fem_body_uuid: None,
            reference_frames: Vec::new(),
            reference_origin_world_m: [0.; 3],
            reference_rotation_world_wxyz: [1., 0., 0., 0.],
            location_mask: [true, false, false],
            rotation_mask: [false, false, false],
            keys: vec![ObjectMotionKey {
                time_s: 0.,
                location_m: [0.; 3],
                euler_rad: [0.; 3],
            }],
            linear_stiffness_n_m: 30.,
            linear_damping_ns_m: 6.,
            angular_stiffness_nm_rad: 20.,
            angular_damping_nms_rad: 3.,
        }
    }

    #[test]
    fn moving_reference_transports_zero_position_and_receives_no_wrench() {
        let (props, vertices, list, rest) = fixture();
        let initial_ref = V3::y() * 5.;
        let initial = placement(&rest, V3::zeros(), initial_ref, Rotation::identity());
        let mut springs =
            Springs::bind(&[drive()], &initial, &props, &vertices, &list, &rest, &[]).unwrap();
        let spin = Rotation::from_scaled_axis(V3::z() * FRAC_PI_2);
        let offset = V3::y() * 3.;
        let moved_ref = spin * initial_ref + offset;
        let current = placement(&rest, offset, moved_ref, spin);
        let mut field = [0.; 24];
        springs.prepare(&current, &initial).unwrap();
        springs
            .apply_through(&mut field, &current, 1., 1.02, 0.02, 0.02)
            .unwrap();
        assert!(field.iter().all(|a| a.abs() < 1e-10));

        // The reference's X axis has rotated to +Y. Only the controlled
        // body's projected displacement should be restored.
        let current = placement(&rest, offset + V3::y(), moved_ref, spin);
        springs.prepare(&current, &current).unwrap();
        springs
            .apply_through(&mut field, &current, 1., 1.02, 0.02, 0.02)
            .unwrap();
        assert!(
            field[..12]
                .chunks_exact(3)
                .all(|a| a[0].abs() < 1e-10 && a[1] < 0. && a[2].abs() < 1e-10)
        );
        assert_eq!(field[12..], [0.; 12]);
    }

    #[test]
    fn unkeyed_rotation_does_not_generate_angular_restoring_force() {
        let (props, vertices, list, rest) = fixture();
        let mut drive = drive();
        drive.reference_body_index = None;
        drive.reference_body_rotation_world_wxyz = None;
        drive.axis_space = "LOCAL".into();
        drive.location_mask = [false; 3];
        drive.rotation_mask = [false, false, true];
        let initial = placement(&rest, V3::zeros(), V3::y() * 5., Rotation::identity());
        let mut springs =
            Springs::bind(&[drive], &initial, &props, &vertices, &list, &rest, &[]).unwrap();
        let spin = EulerOrder::parse("XYZ")
            .unwrap()
            .rotation(V3::new(0.6, 0.6, 0.));
        let current = placement(&rest, V3::zeros(), V3::y() * 5., spin);
        springs.prepare(&current, &initial).unwrap();
        let mut field = [0.; 24];
        springs
            .apply_through(&mut field, &current, 1., 1.02, 0.02, 0.02)
            .unwrap();
        assert!(field.iter().all(|a| a.abs() < 1e-6));
    }

    #[test]
    fn authored_offset_binds_without_preload_then_applies_force_at_the_pivot() {
        let (props, vertices, list, rest) = fixture();
        let mut drive = drive();
        drive.reference_body_index = None;
        drive.reference_body_rotation_world_wxyz = None;
        drive.linear_damping_ns_m = 0.;
        drive.keys[0].location_m = [0., 1., 0.];
        drive.keys.push(ObjectMotionKey {
            time_s: 1.,
            location_m: [0., 1., 0.],
            euler_rad: [0.; 3],
        });
        // Only X is keyed. The authored Y still locates the physical pivot.
        drive.keys.push(ObjectMotionKey {
            time_s: 2.,
            location_m: [1., 9., 0.],
            euler_rad: [3.; 3],
        });
        let initial = placement(&rest, V3::zeros(), V3::y() * 5., Rotation::identity());
        let mut springs =
            Springs::bind(&[drive], &initial, &props, &vertices, &list, &rest, &[]).unwrap();
        springs.prepare(&initial, &initial).unwrap();
        let mut field = [0.; 24];
        springs
            .apply_through(&mut field, &initial, 0., 0.1, 0.1, 0.1)
            .unwrap();
        assert!(field.iter().all(|a| a.abs() < 1e-10));

        springs
            .apply_through(&mut field, &initial, 1., 1.1, 0.1, 0.1)
            .unwrap();
        let a = |i| position(&field, i);
        let force = (0..4).map(a).sum::<V3>();
        let torque = (0..4)
            .map(|i| position(&initial, i).cross(&a(i)))
            .sum::<V3>();
        assert!(force.x > 0.);
        assert!((force - V3::x() * force.x).norm() < 1e-7);
        assert!((torque - V3::y().cross(&force)).norm() < 1e-6);
        assert_eq!(field[12..], [0.; 12]);
    }

    #[test]
    fn trial_duration_retry_does_not_advance_the_committed_history() {
        let (props, vertices, list, rest) = fixture();
        let mut drive = drive();
        drive.reference_body_index = None;
        drive.reference_body_rotation_world_wxyz = None;
        drive.keys.push(ObjectMotionKey {
            time_s: 1.,
            location_m: [1., 0., 0.],
            euler_rad: [0.; 3],
        });
        let initial = placement(&rest, V3::zeros(), V3::y() * 5., Rotation::identity());
        let current = placement(&rest, V3::x() * 0.0625, V3::y() * 5., Rotation::identity());
        let mut springs =
            Springs::bind(&[drive], &initial, &props, &vertices, &list, &rest, &[]).unwrap();
        springs.prepare(&current, &initial).unwrap();
        let evaluate = |dt| {
            let mut field = [0.; 24];
            springs
                .apply_through(&mut field, &current, 0.25, 0.25 + dt, dt, 0.15)
                .unwrap();
            field
        };
        let original = evaluate(0.125);
        assert_ne!(original, evaluate(0.0625));
        assert_eq!(original, evaluate(0.125));
    }

    #[test]
    fn prescribed_reference_damping_uses_trial_secant_and_clamps_at_stop() {
        let (props, vertices, list, rest) = fixture();
        let mut drive = drive();
        drive.reference_body_index = None;
        drive.reference_body_rotation_world_wxyz = None;
        drive.linear_stiffness_n_m = 0.;
        drive.reference_frames = vec![
            ObjectReferenceKey {
                time_s: 0.,
                origin_world_m: [3., 0., 0.],
                rotation_world_wxyz: [1., 0., 0., 0.],
            },
            ObjectReferenceKey {
                time_s: 1.,
                origin_world_m: [4., 0., 0.],
                rotation_world_wxyz: [1., 0., 0., 0.],
            },
        ];
        let initial = placement(&rest, V3::zeros(), V3::y() * 5., Rotation::identity());
        let mut springs =
            Springs::bind(&[drive], &initial, &props, &vertices, &list, &rest, &[]).unwrap();
        springs.prepare(&initial, &initial).unwrap();
        let acceleration = |time, clock_dt| {
            let native_dt = 0.2;
            let mut field = [0.; 24];
            springs
                .apply_through(&mut field, &initial, time, time + clock_dt, native_dt, 0.12)
                .unwrap();
            assert_eq!(field[12..], [0.; 12]);
            field[0]
        };
        let full_motion = acceleration(0., 0.4);
        assert!(full_motion > 0.);
        assert!((2. * acceleration(0.8, 0.4) - full_motion).abs() < 1e-6);
        assert_eq!(acceleration(1., 0.4), 0.);
    }

    #[test]
    fn fem_reference_transports_blender_bone_axes_from_accepted_material_frame() {
        let (props, mut vertices, list, rest) = fixture();
        vertices[4..].iter_mut().for_each(|v| v.pdrd_body_index = 0);
        let initial_ref = V3::y() * 5.;
        let initial = placement(&rest, V3::zeros(), initial_ref, Rotation::identity());
        let initial_tet = [4, 5, 6, 7].map(|v| position(&initial, v));
        let dm_inv = Matrix3::from_columns(&std::array::from_fn::<_, 3, _>(|i| {
            initial_tet[i + 1] - initial_tet[0]
        }))
        .try_inverse()
        .unwrap();
        let uuid = "00000000-0000-4000-8000-000000000001";
        let binding = MaterialBinding {
            body_uuid: uuid.into(),
            tet_index: 0,
            vertex_indices: [4, 5, 6, 7],
            dm_inv_column_major: dm_inv.as_slice().try_into().unwrap(),
            center_bary: [0.25; 4],
            frame_rest_column_major: Matrix3::identity().as_slice().try_into().unwrap(),
        };
        let mut drive = drive();
        drive.reference_body_index = None;
        drive.reference_fem_body_uuid = Some(uuid.into());
        let r = std::f64::consts::FRAC_1_SQRT_2;
        drive.reference_body_rotation_world_wxyz = Some([r, 0., 0., r]);
        let mut springs = Springs::bind(
            &[drive],
            &initial,
            &props[..1],
            &vertices,
            &list,
            &rest,
            &[binding],
        )
        .unwrap();

        let spin = Rotation::from_scaled_axis(V3::z() * FRAC_PI_2);
        let offset = V3::y() * 3.;
        let moved_ref = spin * initial_ref + offset;
        let carried = placement(&rest, offset, moved_ref, spin);
        springs.prepare(&carried, &initial).unwrap();
        let mut field = [0.; 24];
        springs
            .apply_through(&mut field, &carried, 1., 1.02, 0.02, 0.02)
            .unwrap();
        assert!(field.iter().all(|a| a.abs() < 1e-10));

        let off_axis = placement(&rest, offset + V3::x(), moved_ref, spin);
        springs.prepare(&off_axis, &off_axis).unwrap();
        springs
            .apply_through(&mut field, &off_axis, 1., 1.02, 0.02, 0.02)
            .unwrap();
        assert!(
            field[..12]
                .chunks_exact(3)
                .all(|a| a[0] < 0. && a[1].abs() < 1e-10 && a[2].abs() < 1e-10)
        );
        assert_eq!(field[12..], [0.; 12]);
    }
}
