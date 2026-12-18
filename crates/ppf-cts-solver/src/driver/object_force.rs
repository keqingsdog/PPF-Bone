//! Per-body PDRD force drives, evaluated from committed native geometry.
use super::drive_reference::{MaterialReference, ReferenceTrack};
use super::object_spring::Springs;
use super::roots::root_geometry::{fit_body, rest_vectors};
use super::scene::{slice, Fatal, FatalResult};
use super::state::SolverState;
use crate::data::DataSet;
use crate::object_motion_wire::{
    ObjectForceBody, ObjectSpringBody, ObjectWrenchCurves, ObjectWrenchSample,
};
use crate::soft_pose_output::MaterialBinding;
use nalgebra::{Matrix3, Vector3};
use ppf_cts_compute::{AllocLabel, Buffer, Device, Handle};

type V3 = Vector3<f64>;
enum ForceFrame {
    World,
    Authored(ReferenceTrack),
    Material(MaterialReference),
    Body {
        body: u32,
        start: u32,
        count: u32,
        initial_rotation: Matrix3<f64>,
    },
}
struct Track {
    body: u32,
    start: u32,
    count: u32,
    force: V3,
    torque: V3,
    frame: ForceFrame,
    begin: f64,
    end: f64,
    mass_per_vertex: f64,
    curves: Option<ObjectWrenchCurves>,
}
#[derive(Default)]
pub(super) struct ObjectForce {
    tracks: Vec<Track>,
    combined: Buffer<f32>,
    combined_host: Vec<f32>,
    pub(super) springs: Springs,
    prepared_duration: Option<(f64, f64)>,
}
fn fail(s: impl std::fmt::Display) -> Fatal {
    Fatal::invariant(format!("PDRD_OBJECT_FORCE: {s}"))
}

pub(super) unsafe fn install_native<D: Device>(
    device: &mut D,
    data: &DataSet,
    state: &mut SolverState,
    bodies: &[ObjectForceBody],
    spring_bodies: &[ObjectSpringBody],
    world_scaling: f32,
    sealed_initial: Option<&[f32]>,
    material_bindings: &[MaterialBinding],
) -> FatalResult<()> {
    if bodies.is_empty() && spring_bodies.is_empty() {
        state.object_force.tracks.clear();
        state.object_force.springs = Springs::default();
        return Ok(());
    }
    if !world_scaling.is_finite() || world_scaling <= 0.0 {
        return Err(fail("world scaling must be positive and finite"));
    }
    if sealed_initial.is_none() {
        state.positions.download(device)?;
    }
    let positions = sealed_initial.unwrap_or_else(|| state.positions.host());
    let props = slice(&data.prop.pdrd_body);
    let vprops = slice(&data.prop.vertex);
    let list = slice(&data.pdrd_vert_list);
    let rest = rest_vectors(slice(&data.pdrd_rest_centered));
    let springs = Springs::bind(
        spring_bodies,
        positions,
        props,
        vprops,
        list,
        &rest,
        material_bindings,
    )?;
    let mut tracks = Vec::new();
    for b in bodies {
        if tracks
            .iter()
            .any(|t: &Track| t.body == b.runtime_body_index)
        {
            return Err(fail("duplicate body"));
        }
        let p = props
            .get(b.runtime_body_index as usize)
            .ok_or_else(|| fail("body index outside scene"))?;
        let pose = fit_body(
            positions,
            &rest,
            list,
            b.runtime_body_index,
            p.vertex_start,
            p.vertex_count,
            1.0,
            |v| vprops.get(v as usize).map(|p| p.pdrd_body_index),
        )
        .map_err(fail)?;
        let authored = ReferenceTrack::new(&b.reference_frames).map_err(fail)?;
        let frame = match (
            b.space.as_str(),
            b.reference_body_index,
            b.reference_fem_body_uuid.as_deref(),
            authored,
        ) {
            ("LOCAL", None, None, None) => ForceFrame::Body {
                body: b.runtime_body_index,
                start: p.vertex_start,
                count: p.vertex_count,
                initial_rotation: Matrix3::from_column_slice(&pose.rotation),
            },
            ("WORLD", None, None, None) => ForceFrame::World,
            ("REFERENCE", None, None, Some(keys)) => ForceFrame::Authored(keys),
            ("REFERENCE", None, Some(uuid), None) => ForceFrame::Material(
                MaterialReference::bind(uuid, material_bindings, positions).map_err(fail)?,
            ),
            ("REFERENCE", Some(body), None, None) if body != b.runtime_body_index => {
                let reference = props
                    .get(body as usize)
                    .ok_or_else(|| fail("reference body index outside scene"))?;
                let pose = fit_body(
                    positions,
                    &rest,
                    list,
                    body,
                    reference.vertex_start,
                    reference.vertex_count,
                    1.0,
                    |v| vprops.get(v as usize).map(|p| p.pdrd_body_index),
                )
                .map_err(fail)?;
                ForceFrame::Body {
                    body,
                    start: reference.vertex_start,
                    count: reference.vertex_count,
                    initial_rotation: Matrix3::from_column_slice(&pose.rotation),
                }
            }
            _ => return Err(fail("invalid force space")),
        };
        if !b.start_time_s.is_finite()
            || !b.end_time_s.is_finite()
            || b.start_time_s >= b.end_time_s
            || !b
                .force_n
                .iter()
                .chain(b.torque_nm.iter())
                .all(|v| v.is_finite())
        {
            return Err(fail("invalid force or time window"));
        }
        let m = p.mass_per_vertex as f64;
        if !m.is_finite() || m <= 0.0 {
            return Err(fail("invalid PDRD mass"));
        }
        for &v in &list[p.vertex_start as usize..(p.vertex_start + p.vertex_count) as usize] {
            let actual = vprops[v as usize].mass as f64;
            if (actual - m).abs() > m * 1e-5 {
                return Err(fail("PDRD and vertex inertial masses differ"));
            }
        }
        tracks.push(Track {
            body: b.runtime_body_index,
            start: p.vertex_start,
            count: p.vertex_count,
            force: b.force_n.into(),
            torque: b.torque_nm.into(),
            frame,
            begin: b.start_time_s,
            end: b.end_time_s,
            mass_per_vertex: m,
            curves: b.wrench_curves.clone(),
        });
    }
    state.object_force.combined.size(
        device,
        state.sizes.vertices * 3,
        AllocLabel("object_force.combined"),
    )?;
    state.object_force.tracks = tracks;
    state.object_force.springs = springs;
    state
        .object_force
        .combined_host
        .resize(state.sizes.vertices * 3, 0.0);
    state.object_force.begin_trial();
    Ok(())
}

// Average the piecewise-linear force over this trial's active interval. A key's
// incoming value closes the preceding segment and its value opens the next one.
// Evaluating from absolute time makes rejection, subdivision, and resume stateless.
fn curve_average(samples: &[ObjectWrenchSample], start: f64, end: f64) -> f64 {
    let duration = end - start;
    let mut next = samples.partition_point(|sample| sample.time_s <= start);
    let mut a = start;
    let mut result = 0.0;
    while a < end {
        let b = samples
            .get(next)
            .map_or(end, |sample| end.min(sample.time_s));
        let portion = (b - a) / duration;
        let value = if next == 0 {
            samples[0].incoming()
        } else if next == samples.len() {
            samples[next - 1].value
        } else {
            let left = &samples[next - 1];
            let right = &samples[next];
            let width = right.time_s - left.time_s;
            let fraction = 0.5 * ((a - left.time_s) / width + (b - left.time_s) / width);
            (1.0 - fraction) * left.value + fraction * right.incoming()
        };
        result += value * portion;
        a = b;
        next += 1;
    }
    result
}

impl Track {
    fn wrench(&self, start: f64, end: f64) -> (V3, V3) {
        let Some(curves) = &self.curves else {
            return (self.force, self.torque);
        };
        let basis = Matrix3::from_fn(|i, j| curves.basis_to_native[i][j]);
        let evaluate = |axes: &[Option<Vec<ObjectWrenchSample>>; 3]| {
            V3::from_fn(|axis, _| {
                axes[axis]
                    .as_deref()
                    .map_or(0.0, |samples| curve_average(samples, start, end))
            })
        };
        (
            self.force + basis * evaluate(&curves.force_n),
            self.torque + basis * evaluate(&curves.torque_nm),
        )
    }

    fn spatial_wrench(&self, start: f64, end: f64, current: Option<Matrix3<f64>>) -> (V3, V3) {
        let (force, torque) = self.wrench(start, end);
        let rotation = match &self.frame {
            ForceFrame::World => Matrix3::identity(),
            ForceFrame::Authored(keys) if keys.is_fixed() => Matrix3::identity(),
            ForceFrame::Authored(keys) => {
                let time = start + 0.5 * (end - start);
                (keys.sample(time).rotation * keys.first().rotation.inverse())
                    .to_rotation_matrix()
                    .into_inner()
            }
            ForceFrame::Material(reference) => {
                current.expect("material force pose was evaluated")
                    * reference
                        .first()
                        .rotation
                        .to_rotation_matrix()
                        .matrix()
                        .transpose()
            }
            ForceFrame::Body {
                initial_rotation, ..
            } => current.expect("body force fit was evaluated") * initial_rotation.transpose(),
        };
        (rotation * force, rotation * torque)
    }
}

impl ObjectForce {
    pub(super) fn begin_trial(&mut self) {
        self.prepared_duration = None;
    }

    pub fn active(&self) -> bool {
        !self.tracks.is_empty() || self.springs.active()
    }
    pub unsafe fn evaluate<D: Device>(
        &mut self,
        device: &mut D,
        data: &DataSet,
        positions: &mut ppf_cts_compute::ReadbackBuffer<f32>,
        previous: &mut ppf_cts_compute::ReadbackBuffer<f32>,
        field: Handle,
        start: f64,
        end: f64,
        native_dt: f64,
        previous_dt: f64,
    ) -> FatalResult<Handle> {
        if !self.active() {
            return Ok(field);
        }
        let dt = end - start;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(fail("invalid trial duration"));
        }
        if self.prepared_duration == Some((native_dt, end)) {
            return Ok(self.combined.handle());
        }
        // CCD can hand out the accepted-position handle between the first
        // evaluation and a duration change in B3. Refresh its host mirror
        // before distributing wrenches, while retaining the accepted history
        // prepared at the beginning of this trial.
        positions.download(device)?;
        if self.prepared_duration.is_none() && self.springs.active() {
            previous.download(device)?;
            self.springs.prepare(positions.host(), previous.host())?;
        }
        let x = positions.host();
        let props = slice(&data.prop.vertex);
        let list = slice(&data.pdrd_vert_list);
        let mut rest = None;
        let combined = &mut self.combined_host;
        let bytes = std::slice::from_raw_parts_mut(
            combined.as_mut_ptr().cast::<u8>(),
            combined.len() * std::mem::size_of::<f32>(),
        );
        device.read(field, 0, bytes)?;
        for t in &self.tracks {
            let active_start = start.max(t.begin);
            let active_end = end.min(t.end);
            let weight = (active_end - active_start).max(0.0) / dt;
            if weight == 0.0 {
                continue;
            }
            let rest = rest.get_or_insert_with(|| rest_vectors(slice(&data.pdrd_rest_centered)));
            let fit_rotation = |body, start, count| {
                fit_body(x, rest, list, body, start, count, 1.0, |v| {
                    props.get(v as usize).map(|p| p.pdrd_body_index)
                })
                .map(|pose| Matrix3::from_column_slice(&pose.rotation))
                .map_err(fail)
            };
            let target_rotation = fit_rotation(t.body, t.start, t.count)?;
            let current = match &t.frame {
                ForceFrame::Body { body, .. } if *body == t.body => Some(target_rotation),
                ForceFrame::Body {
                    body, start, count, ..
                } => Some(fit_rotation(*body, *start, *count)?),
                ForceFrame::Material(reference) => Some(
                    reference
                        .sample(x)
                        .map_err(fail)?
                        .rotation
                        .to_rotation_matrix()
                        .into_inner(),
                ),
                ForceFrame::World | ForceFrame::Authored(_) => None,
            };
            let (force, torque) = t.spatial_wrench(active_start, active_end, current);
            let members = &list[t.start as usize..(t.start + t.count) as usize];
            let mut mass = 0.0;
            let mut center = V3::zeros();
            for &v in members {
                let i = v as usize;
                let m = t.mass_per_vertex;
                mass += m;
                center += V3::new(x[3 * i] as f64, x[3 * i + 1] as f64, x[3 * i + 2] as f64) * m;
            }
            center /= mass;
            let mut inertia = Matrix3::zeros();
            for &v in members {
                let i = v as usize;
                let y = V3::new(x[3 * i] as f64, x[3 * i + 1] as f64, x[3 * i + 2] as f64) - center;
                inertia += (Matrix3::identity() * y.norm_squared() - y * y.transpose())
                    * t.mass_per_vertex;
            }
            let alpha = inertia
                .try_inverse()
                .ok_or_else(|| fail("singular inertia"))?
                * torque;
            let linear = force / mass;
            for &v in members {
                let i = v as usize;
                let y = V3::new(x[3 * i] as f64, x[3 * i + 1] as f64, x[3 * i + 2] as f64) - center;
                let a = (linear + alpha.cross(&y)) * weight;
                for k in 0..3 {
                    let value = combined[3 * i + k] as f64 + a[k];
                    if !value.is_finite() || value.abs() > f32::MAX as f64 {
                        return Err(fail("acceleration overflow"));
                    }
                    combined[3 * i + k] = value as f32;
                }
            }
        }
        self.springs
            .apply_through(combined, x, start, end, native_dt, previous_dt)?;
        let bytes = std::slice::from_raw_parts(
            combined.as_ptr().cast::<u8>(),
            combined.len() * std::mem::size_of::<f32>(),
        );
        device.write(self.combined.handle(), 0, bytes)?;
        self.prepared_duration = Some((native_dt, end));
        Ok(self.combined.handle())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object_motion_wire::ObjectReferenceKey;
    use nalgebra::{Rotation3, UnitQuaternion};

    fn sample(time_s: f64, value: f64, left_limit: Option<f64>) -> ObjectWrenchSample {
        ObjectWrenchSample {
            time_s,
            value,
            left_limit,
        }
    }

    #[test]
    fn wrench_average_respects_jump_and_trial_partition() {
        let samples = [
            sample(-1.0, 2.0, None),
            sample(1.0, 10.0, Some(2.0)),
            sample(3.0, 14.0, None),
        ];
        assert_eq!(curve_average(&samples, -2.0, 1.0), 2.0);
        assert_eq!(curve_average(&samples, 1.0, 2.0), 11.0);
        assert_eq!(curve_average(&samples, 3.0, 5.0), 14.0);
        let whole = curve_average(&samples, 0.0, 2.0);
        assert_eq!(whole, 6.5);
        assert_eq!(
            whole,
            0.5 * (curve_average(&samples, 0.0, 1.0) + curve_average(&samples, 1.0, 2.0))
        );
        assert_eq!(curve_average(&samples, 0.0, 1.0), 2.0);
    }

    #[test]
    fn wrench_curves_share_initial_basis_with_unkeyed_force_and_torque() {
        let initial = Rotation3::from_euler_angles(0.24, 0.48, 0.62).into_inner();
        let delta = Rotation3::from_euler_angles(0.5, -0.2, 1.1).into_inner();
        let mut track = Track {
            body: 0,
            start: 0,
            count: 4,
            force: initial * V3::new(0.0, 3.0, 1.0),
            torque: initial * V3::new(1.0, 0.0, 5.0),
            frame: ForceFrame::Body {
                body: 0,
                start: 0,
                count: 4,
                initial_rotation: initial,
            },
            begin: 0.0,
            end: 2.0,
            mass_per_vertex: 1.0,
            curves: Some(ObjectWrenchCurves {
                basis_to_native: std::array::from_fn(|i| std::array::from_fn(|j| initial[(i, j)])),
                force_n: [
                    Some(vec![sample(0.0, 2.0, None), sample(2.0, 6.0, None)]),
                    None,
                    None,
                ],
                torque_nm: [None, Some(vec![sample(1.0, 8.0, Some(4.0))]), None],
            }),
        };
        let original_force = initial * V3::new(4.0, 3.0, 1.0);
        let original_torque = initial * V3::new(1.0, 6.0, 5.0);
        let (force, torque) = track.spatial_wrench(0.0, 2.0, Some(delta * initial));
        assert!((force - delta * original_force).norm() < 1e-12);
        assert!((torque - delta * original_torque).norm() < 1e-12);
        track.frame = ForceFrame::World;
        let (force, torque) = track.spatial_wrench(0.0, 2.0, None);
        assert!((force - original_force).norm() < 1e-12);
        assert!((torque - original_torque).norm() < 1e-12);
    }

    #[test]
    fn authored_reference_rotates_preoriented_wrench_at_active_midpoint() {
        let initial = UnitQuaternion::from_euler_angles(0.2, 0.5, -0.7);
        let delta = |angle| UnitQuaternion::from_axis_angle(&V3::z_axis(), angle);
        let sample = |time_s, origin_world_m, rotation: UnitQuaternion<f64>| {
            let q = rotation.quaternion();
            ObjectReferenceKey {
                time_s,
                origin_world_m,
                rotation_world_wxyz: [q.w, q.i, q.j, q.k],
            }
        };
        let frames = [
            sample(0.0, [1.0, 3.0, 5.0], initial),
            sample(2.0, [8.0, 9.0, 10.0], delta(1.0) * initial),
        ];
        let force = initial * V3::x();
        let torque = 2.0 * (initial * V3::y());
        let mut track = Track {
            body: 0,
            start: 0,
            count: 4,
            force,
            torque,
            begin: 0.0,
            end: 2.0,
            mass_per_vertex: 1.0,
            curves: None,
            frame: ForceFrame::Authored(ReferenceTrack::new(&frames).unwrap().unwrap()),
        };
        let (sampled_force, sampled_torque) = track.spatial_wrench(0.0, 2.0, None);
        assert!((sampled_force - delta(0.5) * force).norm() < 1e-12);
        assert!((sampled_torque - delta(0.5) * torque).norm() < 1e-12);
        let (shorter_force, _) = track.spatial_wrench(0.0, 1.0, None);
        assert!((shorter_force - delta(0.25) * force).norm() < 1e-12);
        track.frame = ForceFrame::Authored(ReferenceTrack::new(&frames[..1]).unwrap().unwrap());
        assert_eq!(track.spatial_wrench(1.0, 2.0, None), (force, torque));
    }
}
