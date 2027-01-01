//! Native rigid transform-channel constraints.
use nalgebra::{Matrix3, Quaternion, Rotation3, UnitQuaternion, Vector3};
use ppf_cts_compute::{
    AllocLabel, Buffer, Device, Encoder, EncoderExt, Fault, Handle, ReadbackBuffer,
};
use std::collections::{HashMap, VecDeque};
use std::ops::Range;

use super::drive_reference::{MaterialReference, ReferencePose, ReferenceTrack};
use super::kernels::{
    ObjectMotionAddParticularArgs, ObjectMotionProjectArgs, OBJECT_MOTION_ADD_PARTICULAR_NAME,
    OBJECT_MOTION_PROJECT_NAME,
};
use super::object_motion_chart::{Chart, EulerOrder, NativePose, ObjectPose};
use super::roots::root_geometry::{fit_body, rest_vectors, BoundBody};
use super::scene::{slice, Fatal, FatalResult};
use super::state::SolverState;
use crate::data::{DataSet, PdrdRigidState};
use crate::checkpoint_object_drive::Row as DriveRow;
use crate::joint_root_motion_state::RootState;
use crate::joint_root_motion_wire::RootPose;
use crate::object_motion_wire::{ObjectMotionBody, ObjectMotionKey};
use crate::soft_pose_output::MaterialBinding;

#[path = "static_anchor.rs"]
mod static_anchor;
pub(crate) use static_anchor::preflight_mixed_anchors;

type V3 = Vector3<f64>;

#[repr(C)]
#[derive(Clone, Copy)]
struct ConstraintGpu {
    body: u32,
    projector: [f32; 36],
    particular: [f32; 6],
}
const _: () = assert!(std::mem::size_of::<ConstraintGpu>() == 172);
unsafe impl ppf_cts_compute::Pod for ConstraintGpu {}

#[derive(Clone, Copy)]
pub(super) struct View {
    constraints: Handle,
    count: u32,
    pub(super) resident_bj: bool,
}

impl View {
    pub unsafe fn encode_project(
        self,
        encoder: &mut dyn Encoder,
        vector: Handle,
        base: u32,
        dim: u32,
    ) -> Result<(), Fault> {
        let args = ObjectMotionProjectArgs {
            constraints: self.constraints,
            vector,
            base,
            dim,
            count: self.count,
            seam_arena_count: 0,
        };
        encoder.elements(&args, self.count)
    }

    pub unsafe fn project<D: Device>(
        self,
        device: &mut D,
        vector: Handle,
        base: u32,
        dim: u32,
    ) -> Result<(), Fault> {
        let args = ObjectMotionProjectArgs {
            constraints: self.constraints,
            vector,
            base,
            dim,
            count: self.count,
            seam_arena_count: 0,
        };
        device
            .launch(OBJECT_MOTION_PROJECT_NAME, &args, self.count)
            .map(|_| ())
    }

    pub unsafe fn particular<D: Device>(
        self,
        device: &mut D,
        vector: Handle,
        base: u32,
        dim: u32,
    ) -> Result<(), Fault> {
        let args = ObjectMotionAddParticularArgs {
            constraints: self.constraints,
            vector,
            base,
            dim,
            count: self.count,
            seam_arena_count: 0,
        };
        device
            .launch(OBJECT_MOTION_ADD_PARTICULAR_NAME, &args, self.count)
            .map(|_| ())
    }
}

fn failure(detail: impl std::fmt::Display) -> Fatal {
    Fatal::invariant(format!("PDRD_OBJECT_ANIMATION: {detail}"))
}

fn sampled(keys: &[ObjectMotionKey], time: f64) -> ObjectPose {
    let upper = keys.partition_point(|k| k.time_s <= time);
    let from = &keys[upper.saturating_sub(1)];
    let to = &keys[upper.min(keys.len() - 1)];
    let t = if from.time_s == to.time_s {
        0.0
    } else {
        (time - from.time_s) / (to.time_s - from.time_s)
    };
    let interpolate = |a: [f64; 3], b: [f64; 3]| V3::from(a).lerp(&V3::from(b), t);
    ObjectPose {
        location: interpolate(from.location_m, to.location_m),
        euler: interpolate(from.euler_rad, to.euler_rad),
    }
}

struct Member {
    vertex: usize,
    rest: V3,
    radius: Option<f64>,
}

struct Track {
    body: u32,
    // Bound to the actual body, not to a position in the (topologically
    // ordered) animation list. Other tracks keep their own interpolation.
    static_anchor: Option<static_anchor::Binding>,
    span: (u32, u32),
    chart: Chart,
    reference: Option<usize>,
    material_reference: Option<usize>,
    authored_reference: Option<ReferenceTrack>,
    keys: Vec<ObjectMotionKey>,
    members: Vec<Member>,
    bound_geometry: Option<BoundBody>,
    committed_euler: V3,
}

struct Reference {
    body: u32,
    geometry: BoundBody,
    track: Option<usize>,
}

#[derive(Clone, Copy)]
struct FrameCurve {
    start: NativePose,
    end: NativePose,
    angular_speed: f64,
    rotation_acceleration: f64,
    center_acceleration: f64,
}

impl FrameCurve {
    fn free(start: NativePose, end: NativePose) -> Self {
        let angular_speed = (end.rotation * start.rotation.inverse()).angle();
        Self {
            start,
            end,
            angular_speed,
            rotation_acceleration: angular_speed.powi(2),
            center_acceleration: 0.0,
        }
    }

    // Native TRS normalizes the linear quaternion blend when dot>.9995.
    // On that small arc the peak speed is <1.001 times the average on
    // ANY subinterval and |omega'|/omega² <= tan(acos(.9995)/2)<.016.
    // Thus 1.1*turn² bounds ||R''||, including its angular acceleration.
    fn static_carrier(start: NativePose, end: NativePose) -> Self {
        let mut frame = Self::free(start, end);
        frame.angular_speed *= 1.01;
        frame.rotation_acceleration *= 1.1;
        frame
    }

    fn prescribed_root(roots: &RootState, body: u32, start: f64, end: f64) -> FatalResult<Self> {
        let (a, binding) = roots.curve_frame(body, start).map_err(failure)?;
        let (b, _) = roots.curve_frame(body, end).map_err(failure)?;
        let a = root_frame(a);
        let b = root_frame(b);
        let binding = root_frame(binding);
        // The root sampler uses normalized linear interpolation for
        // rotations below 2.9e-6 rad. The factor also bounds the small angular
        // acceleration of that branch within this key segment.
        let angular_speed = a.rotation.angle_to(&b.rotation) * 1.0001;
        Ok(Self {
            start: binding.carried_by(a),
            end: binding.carried_by(b),
            angular_speed,
            rotation_acceleration: angular_speed.powi(2),
            center_acceleration: binding.center.norm() * angular_speed.powi(2),
        })
    }
}

fn sampled_frame(pose: ReferencePose) -> NativePose {
    NativePose {
        center: pose.origin,
        rotation: pose.rotation,
    }
}

fn root_frame(pose: RootPose) -> NativePose {
    NativePose {
        center: pose.center_world_m.into(),
        rotation: quaternion(pose.rotation_world_wxyz),
    }
}

/// A local point is a linearly moving pivot plus a rotating lever arm.
/// Differentiating its composition with the reference frame adds the two
/// cross terms and the reference-center acceleration.
fn carried_acceleration(
    reference: FrameCurve,
    pivot_extent: f64,
    pivot_speed: f64,
    radius: f64,
    turn: f64,
) -> f64 {
    let spin = reference.angular_speed;
    reference.center_acceleration
        + reference.rotation_acceleration * (pivot_extent + radius)
        + 2.0 * spin * (pivot_speed + radius * turn)
        + radius * turn * turn
}

fn polar_curve_bounds(a: Matrix3<f64>, b: Matrix3<f64>) -> Option<(f64, f64)> {
    let middle = a * 0.5 + b * 0.5;
    let change = (b - a).norm();
    let max_gradient = a.norm().max(b.norm());
    let svd = nalgebra::linalg::SVD::try_new(middle, false, false, 5.0 * f64::EPSILON, 128)?;
    // Weyl's inequality applies to the whole affine vertex interval. The
    // Frobenius norm also bounds the operator norm of each perturbation.
    let sigma = svd.singular_values.min() - 0.5 * change - 128.0 * f64::EPSILON * max_gradient;
    if middle.determinant() <= 0.0 || sigma <= 0.0 || !sigma.is_finite() {
        return None;
    }
    // F = R S, W = R^T R'. Differentiating the polar equation gives
    // WS + SW = R^T F' - (R^T F')^T. The inverse Sylvester operator has norm
    // at most 1/(2 sigma). Differentiate once more and bound S' by
    // ||F'|| + ||W|| ||F||. All norms in the estimate are Frobenius bounds.
    let speed = change / sigma;
    let acceleration =
        speed * speed + (2.0 * speed * change + speed * speed * max_gradient) / sigma;
    (speed.is_finite() && acceleration.is_finite()).then_some((speed, acceleration))
}

pub(super) struct Certified {
    pub static_margins: Vec<(u32, Vec<(usize, f64)>)>,
    euler: Vec<V3>,
    pub margins: Vec<(u32, u32, u32, Vec<(usize, f64)>)>,
    paths: Vec<CurvePath>,
}

struct CurvePath {
    start: NativePose,
    end: NativePose,
    euler_start: V3,
    euler_end: V3,
    turn: f64,
}

pub(super) struct Subdivision {
    pub midpoint: Vec<f32>,
    pub margins: Vec<f64>,
}

fn reuse_curve_geometry() -> bool {
    static ENABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLE.get_or_init(|| {
        std::env::var_os("PPF_OBJECT_MOTION_REUSE_CURVE_GEOMETRY").is_some_and(|v| v == "1")
    })
}

fn point(xyz: &[f32], vertex: usize) -> V3 {
    V3::from(std::array::from_fn(|i| f64::from(xyz[3 * vertex + i])))
}

fn compact_proposal_window(vertices: &Range<usize>, components: usize) -> Option<Range<usize>> {
    if vertices.is_empty() {
        return None;
    }
    let first = vertices.start.checked_mul(3)?;
    let end = vertices.end.checked_mul(3)?;
    (end <= components && end - first < components).then_some(first..end)
}

#[derive(Default)]
pub(super) struct Motion {
    tracks: Vec<Track>,
    references: Vec<Reference>,
    material_references: Vec<MaterialReference>,
    constraints: Buffer<ConstraintGpu>,
    proposal_vertices: Range<usize>,
    proposal_scratch: Vec<f32>,
    start_s: f64,
    end_s: f64,
}

fn rotation_from_matrix(column_major: [f64; 9]) -> FatalResult<UnitQuaternion<f64>> {
    let matrix = Matrix3::from_column_slice(&column_major);
    if !matrix.iter().all(|v| v.is_finite())
        || (matrix.transpose() * matrix - Matrix3::identity()).norm() > 1e-4
        || matrix.determinant() <= 0.0
    {
        return Err(failure("candidate does not have a proper rotation"));
    }
    Ok(UnitQuaternion::from_rotation_matrix(
        &Rotation3::from_matrix_unchecked(matrix),
    ))
}

fn native_fit(fit: PdrdRigidState) -> FatalResult<NativePose> {
    Ok(NativePose {
        center: V3::from(fit.anchor.map(f64::from)) + V3::from(fit.x.map(f64::from)),
        rotation: rotation_from_matrix(fit.rotation.map(f64::from))?,
    })
}

fn quaternion([w, x, y, z]: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z))
}

fn read_fit<D: Device>(
    device: &mut D,
    states: &Buffer<PdrdRigidState>,
    body: u32,
) -> FatalResult<NativePose> {
    let mut fit = [PdrdRigidState::default()];
    states.read(device, body as usize, &mut fit)?;
    native_fit(fit[0])
}

fn measured_fit(geometry: &BoundBody, positions: &[f32]) -> FatalResult<NativePose> {
    let fit = geometry.measure(positions).map_err(failure)?;
    Ok(NativePose {
        center: fit.center.into(),
        rotation: rotation_from_matrix(fit.rotation)?,
    })
}

impl Motion {
    /// Include the next key even when it falls just beyond this nominal
    /// step. The scene planner distributes f32 clock residue before the key.
    pub(super) fn next_key_after(&self, start: f64) -> Option<f64> {
        self.tracks.iter().flat_map(|track| {
            let key = track.keys.get(track.keys.partition_point(|k| k.time_s <= start));
            [key.map(|k| k.time_s), track.authored_reference.as_ref()
                .and_then(|t| t.next_key_after(start))]
        }).flatten().min_by(f64::total_cmp)
    }

    pub fn active(&self) -> bool {
        !self.tracks.is_empty()
    }

    pub(super) fn tracked_bodies(&self) -> impl Iterator<Item = u32> + '_ {
        self.tracks.iter().map(|track| track.body)
    }

    pub fn step_bound(&self, start_s: f64, end_s: f64) -> FatalResult<Option<f64>> {
        let mut bound = end_s;
        for track in &self.tracks {
            if let Some(k) = track
                .keys
                .get(track.keys.partition_point(|k| k.time_s <= start_s))
            {
                bound = bound.min(k.time_s);
            }
            if let Some(key_s) = track
                .authored_reference
                .as_ref()
                .and_then(|reference| reference.next_key_after(start_s))
            {
                bound = bound.min(key_s);
            }
        }
        for track in &self.tracks {
            let a = sampled(&track.keys, start_s);
            let b = sampled(&track.keys, bound);
            let turn = (0..3)
                .filter(|&i| track.chart.rotation_mask[i])
                .map(|i| (b.euler[i] - a.euler[i]).abs())
                .sum::<f64>()
                + track.authored_reference.as_ref().map_or(0.0, |reference| {
                    reference
                        .sample(start_s)
                        .rotation
                        .angle_to(&reference.sample(bound).rotation)
                });
            if turn > 0.2 {
                bound = start_s + (bound - start_s) * (0.2 / turn);
            }
        }
        if self.active() && !(bound > start_s) {
            return Err(failure(
                "sample subdivision produced an empty physical step",
            ));
        }
        Ok((bound < end_s).then_some(bound))
    }

    pub fn set_interval(&mut self, start_s: f64, end_s: f64) {
        self.start_s = start_s;
        self.end_s = end_s;
    }

    pub(super) fn interval(&self) -> (f64, f64) {
        (self.start_s, self.end_s)
    }

    /// Read-only, opt-in numerical audit. Never used for replay.
    pub(super) fn accepted_euler(&self) -> Vec<[f64; 3]> {
        self.tracks.iter().map(|t| t.committed_euler.into()).collect()
    }

    pub(super) fn checkpoint_rows(&self) -> Vec<DriveRow> {
        self.tracks.iter().map(|t| (t.body, t.committed_euler.into())).collect()
    }

    pub(super) fn restore_committed(&mut self, rows: &[DriveRow], time: f64) -> FatalResult<()> {
        if rows.is_empty() || rows.len() != self.tracks.len() || !time.is_finite() || time < 0.0
            || self.tracks.iter().zip(rows).any(|(track, (body, angles))| {
                track.body != *body || angles.iter().any(|x| !x.is_finite())
            })
        {
            return Err(failure("drive history order, clock or angles differ"));
        }
        for (track, (_, angles)) in self.tracks.iter_mut().zip(rows) {
            track.committed_euler = (*angles).into();
        }
        self.set_interval(time, time);
        Ok(())
    }

    /// Read the actual outgoing geometry and bound every point's departure
    /// from its certified straight chord along the physical channel path.
    pub unsafe fn certify<D: Device>(
        &self,
        device: &mut D,
        data: &DataSet,
        positions: &mut ReadbackBuffer<f32>,
        candidate: &mut ReadbackBuffer<f32>,
        end_s: f64,
        roots: Option<&RootState>,
    ) -> FatalResult<Option<Certified>> {
        if !self.active() {
            return Ok(None);
        }
        if end_s != self.end_s {
            return Err(failure("candidate and animation clocks disagree"));
        }
        positions.download(device)?;
        candidate.download(device)?;
        self.certify_geometry(data, positions.host(), candidate.host(), roots)
    }

    /// Host-only geometry check, shared by the normal candidate gate and
    /// preflight of an immutable saved endpoint before any output is pruned.
    fn certify_geometry(
        &self, data: &DataSet, start: &[f32], end: &[f32], roots: Option<&RootState>,
    ) -> FatalResult<Option<Certified>> {
        let end_s = self.end_s;
        let vertex_props = data.prop.vertex.as_slice();
        let list = data.pdrd_vert_list.as_slice();
        let rest = (!reuse_curve_geometry()).then(|| rest_vectors(data.pdrd_rest_centered.as_slice()));
        let mut certified = Certified {
            static_margins: Vec::new(),
            euler: Vec::new(),
            margins: Vec::new(),
            paths: Vec::with_capacity(self.tracks.len()),
        };
        let mut frame_curves = Vec::with_capacity(self.tracks.len());
        let active_roots = roots
            .filter(|_| !self.references.is_empty())
            .map(RootState::active_indices)
            .unwrap_or_default();
        let measured_references = self
            .references
            .iter()
            .map(|reference| {
                Ok(FrameCurve::free(
                    measured_fit(&reference.geometry, start)?,
                    measured_fit(&reference.geometry, end)?,
                ))
            })
            .collect::<FatalResult<Vec<_>>>()?;
        let root_curves = self
            .references
            .iter()
            .map(|reference| {
                roots
                    .filter(|_| active_roots.contains(&reference.body))
                    .map(|roots| {
                        FrameCurve::prescribed_root(roots, reference.body, self.start_s, end_s)
                    })
                    .transpose()
            })
            .collect::<FatalResult<Vec<_>>>()?;
        let mut material_curves = Vec::with_capacity(self.material_references.len());
        for material in &self.material_references {
            let a = material.gradient(start).map_err(failure)?;
            let b = material.gradient(end).map_err(failure)?;
            let Some((angular_speed, rotation_acceleration)) = polar_curve_bounds(a, b) else {
                // A singular or insufficiently certified tetrahedron cannot
                // define a continuous proper polar carrier for this trial.
                return Ok(None);
            };
            material_curves.push(FrameCurve {
                start: sampled_frame(material.sample(start).map_err(failure)?),
                end: sampled_frame(material.sample(end).map_err(failure)?),
                angular_speed,
                rotation_acceleration,
                // The material origin is barycentric in the same four
                // simultaneously linearly swept solver vertices.
                center_acceleration: 0.0,
            });
        }
        for track in &self.tracks {
            let measure = |xyz: &[f32]| -> FatalResult<NativePose> {
                let fit = if let Some(geometry) = &track.bound_geometry {
                    geometry.measure(xyz)
                } else {
                    fit_body(
                        xyz,
                        rest.as_deref()
                            .expect("unbound geometry uses original rest"),
                        list,
                        track.body,
                        track.span.0,
                        track.span.1,
                        1.0,
                        |v| vertex_props.get(v as usize).map(|p| p.pdrd_body_index),
                    )
                }
                .map_err(failure)?;
                Ok(NativePose {
                    center: fit.center.into(),
                    rotation: rotation_from_matrix(fit.rotation)?,
                })
            };
            let mut measured_start = measure(start)?;
            let mut measured_end = measure(end)?;
            let authored = track.authored_reference.as_ref().map(|reference| {
                let a=sampled_frame(reference.sample(self.start_s));
                let b=sampled_frame(reference.sample(end_s));
                if track.static_anchor.is_some() { FrameCurve::static_carrier(a,b) }
                else { FrameCurve::free(a,b) }
            });
            let authored =
                authored.or_else(|| track.material_reference.map(|i| material_curves[i]));
            let actual_carrier = track.reference.map(|i| measured_references[i]).or(authored);
            if let Some(measured) = actual_carrier {
                measured_start = measured_start.relative_to(measured.start);
                measured_end = measured_end.relative_to(measured.end);
            }
            let carrier = track
                .reference
                .map(|i| {
                    self.references[i].track.map_or_else(
                        || root_curves[i].unwrap_or(measured_references[i]),
                        |track_index| frame_curves[track_index],
                    )
                })
                .or(authored);
            let authored_start = sampled(&track.keys, self.start_s);
            let authored_end = sampled(&track.keys, end_s);
            let (path_start, euler_start) = track
                .chart
                .retract(measured_start, track.committed_euler, authored_start)
                .map_err(failure)?;
            let (path_end, euler_end) = track
                .chart
                .retract(measured_end, euler_start, authored_end)
                .map_err(failure)?;
            track
                .chart
                .check_path(euler_start, euler_end)
                .map_err(failure)?;
            let turn = if track.chart.rotation_mask == [false; 3] {
                (path_end.rotation * path_start.rotation.inverse()).angle()
            } else {
                (euler_end - euler_start).abs().sum()
            };
            let (start_world, end_world) = carrier.map_or((path_start, path_end), |frame| {
                (
                    path_start.carried_by(frame.start),
                    path_end.carried_by(frame.end),
                )
            });
            let pivot_start = carrier.map(|_| track.chart.pivot(path_start));
            let pivot_end = carrier.map(|_| track.chart.pivot(path_end));
            let pivot_extent = pivot_start
                .zip(pivot_end)
                .map_or(0.0, |(a, b)| a.norm().max(b.norm()));
            let pivot_speed = pivot_start
                .zip(pivot_end)
                .map_or(0.0, |(a, b)| (b - a).norm());
            let mut margin = Vec::with_capacity(track.members.len());
            for member in &track.members {
                let a = start_world.to_world_point(member.rest);
                let b = end_world.to_world_point(member.rest);
                let endpoint_error = (a - point(start, member.vertex))
                    .norm()
                    .max((b - point(end, member.vertex)).norm());
                let constraint_error = actual_carrier.map_or(endpoint_error, |frame| {
                    let a = path_start
                        .carried_by(frame.start)
                        .to_world_point(member.rest);
                    let b = path_end.carried_by(frame.end).to_world_point(member.rest);
                    (a - point(start, member.vertex))
                        .norm()
                        .max((b - point(end, member.vertex)).norm())
                });
                let radius = member
                    .radius
                    .unwrap_or_else(|| track.chart.point_radius(member.rest));
                let extent = a
                    .abs()
                    .max()
                    .max(b.abs().max())
                    .max(radius)
                    .max(f64::MIN_POSITIVE);
                // A pivot at the origin has zero world coordinate and
                // arm, but its body fit still has body-scale f32 roundoff.
                let extent = track.static_anchor.as_ref().map_or(extent, |a| extent.max(a.length));
                let tolerance = 32.0 * f64::from(f32::EPSILON) * extent;
                if constraint_error > tolerance {
                    return Ok(None);
                }
                // For the product of three axis rotations with linear
                // angles, ||d²x/du²|| ≤ r (sum |d angle/du|)². The secant
                // interpolation error of a twice differentiable curve is at
                // most the acceleration bound / 8 on u in [0,1].
                let curvature = carrier.map_or_else(
                    || radius * turn * turn * 0.125,
                    |frame| {
                        carried_acceleration(frame, pivot_extent, pivot_speed, radius, turn) * 0.125
                    },
                );
                if !curvature.is_finite() {
                    return Ok(None);
                }
                margin.push((member.vertex, curvature + endpoint_error));
            }
            let center_radius = track.chart.point_radius(V3::zeros());
            frame_curves.push(FrameCurve {
                start: start_world,
                end: end_world,
                angular_speed: carrier.map_or(turn, |frame| frame.angular_speed + turn),
                rotation_acceleration: carrier.map_or_else(
                    || turn.powi(2),
                    |frame| {
                        frame.rotation_acceleration
                            + 2.0 * frame.angular_speed * turn
                            + turn.powi(2)
                    },
                ),
                center_acceleration: carrier.map_or_else(
                    || center_radius * turn * turn,
                    |frame| {
                        carried_acceleration(frame, pivot_extent, pivot_speed, center_radius, turn)
                    },
                ),
            });
            certified.euler.push(euler_end);
            certified.paths.push(CurvePath {
                start: path_start,
                end: path_end,
                euler_start,
                euler_end,
                turn,
            });
            certified
                .margins
                .push((track.body, track.span.0, track.span.1, margin));
            if let Some(seal) = &track.static_anchor {
                let reference = track.authored_reference.as_ref()
                    .ok_or_else(|| failure("unbound Static anchor reference"))?;
                let Some(pins) = seal.certify(reference, self.start_s, end_s, start, end) else {
                    // Reject the whole scene's candidate. Never commit a
                    // partial list of bodies or retry on a private clock.
                    return Ok(None);
                };
                certified.static_margins.push((track.body, pins));
            }
        }
        Ok(Some(certified))
    }

    /// Refine the same accepted path in CCD scratch. Interior geometry for
    /// every other vertex follows its original simultaneous chord.
    pub(super) fn subdivide(
        &self,
        certified: &Certified,
        start: &[f32],
        end: &[f32],
    ) -> Option<Subdivision> {
        // The optional two-chord optimization below only reconstructs a
        // static chart. Carried curves use the full envelope and normal
        // physical-step retry if that envelope cannot certify the sweep.
        if !self.references.is_empty()
            || !self.material_references.is_empty()
            || self
                .tracks
                .iter()
                .any(|track| track.authored_reference.is_some())
            || !certified.paths.iter().any(|path| path.turn > 0.0)
            || self.tracks.iter().any(|track| {
                track
                    .keys
                    .get(track.keys.partition_point(|key| key.time_s <= self.start_s))
                    .is_some_and(|key| key.time_s < self.end_s)
            })
        {
            return None;
        }
        let mut midpoint = Vec::with_capacity(start.len());
        let mut margins = Vec::with_capacity(start.len() / 3);
        for (a, b) in start.chunks_exact(3).zip(end.chunks_exact(3)) {
            let mut error = V3::zeros();
            for i in 0..3 {
                let a = f64::from(a[i]);
                let b = f64::from(b[i]);
                let sum = a + b;
                let part_b = sum - a;
                // TwoSum restores any low-order bits lost when the native
                // endpoints differ too much in magnitude for an exact sum.
                let remainder = (a - (sum - part_b)) + (b - part_b);
                let stored = (sum * 0.5) as f32;
                midpoint.push(stored);
                error[i] = (sum * 0.5 - f64::from(stored)).abs() + remainder.abs() * 0.5;
            }
            margins.push(error.norm());
        }
        let mut tightened = false;
        for ((track, path), (_, _, _, whole_margins)) in self
            .tracks
            .iter()
            .zip(&certified.paths)
            .zip(&certified.margins)
        {
            let mid =
                track
                    .chart
                    .curve_midpoint(path.start, path.end, path.euler_start, path.euler_end);
            for (member, &(_, whole_margin)) in track.members.iter().zip(whole_margins) {
                let v = member.vertex;
                let at = 3 * v;
                let p = mid.center + mid.rotation * member.rest;
                midpoint[at..at + 3].copy_from_slice(&[p.x as f32, p.y as f32, p.z as f32]);
                let mid_error = (p - point(&midpoint, v)).norm();
                let a = path.start.center + path.start.rotation * member.rest;
                let b = path.end.center + path.end.rotation * member.rest;
                let end_error = (a - point(start, v)).norm().max((b - point(end, v)).norm());
                // Reparameterizing to either half scales the acceleration
                // bound by one quarter. The original physical endpoints are
                // retained and the stored midpoint gets its own error bound.
                let radius = member
                    .radius
                    .unwrap_or_else(|| track.chart.point_radius(member.rest));
                let scale =
                    track
                        .chart
                        .curve_midpoint_scale(member.rest, path.euler_start, path.euler_end)
                        + path.start.center.norm()
                        + path.end.center.norm()
                        + p.norm();
                let rounding = 64.0 * f64::EPSILON * scale;
                let margin = radius * path.turn * path.turn * (0.125 * 0.25)
                    + mid_error.max(end_error)
                    + rounding;
                tightened |= margin < whole_margin;
                margins[v] = margin;
            }
        }
        if !tightened
            || midpoint.iter().any(|x| !x.is_finite())
            || margins.iter().any(|x| !x.is_finite())
        {
            return None;
        }
        Some(Subdivision { midpoint, margins })
    }

    pub fn commit(&mut self, certified: Certified) {
        for (track, angles) in self.tracks.iter_mut().zip(certified.euler) {
            track.committed_euler = angles;
        }
    }

    pub unsafe fn freeze<D: Device>(
        &mut self,
        device: &mut D,
        state: &Buffer<PdrdRigidState>,
        positions: &mut ReadbackBuffer<f32>,
    ) -> FatalResult<Option<View>> {
        if !self.active() {
            return Ok(None);
        }
        let references = self
            .references
            .iter()
            .map(|reference| read_fit(device, state, reference.body))
            .collect::<FatalResult<Vec<_>>>()?;
        let material_references = if self.material_references.is_empty() {
            Vec::new()
        } else {
            positions.download(device)?;
            self.material_references
                .iter()
                .map(|material| {
                    material
                        .sample(positions.host())
                        .map(sampled_frame)
                        .map_err(failure)
                })
                .collect::<FatalResult<Vec<_>>>()?
        };
        let mut rows = Vec::with_capacity(self.tracks.len());
        for track in &self.tracks {
            let current = read_fit(device, state, track.body)?;
            // Freeze the carrier only for this linearization. The projector
            // has rows for the follower alone, so the prescribed channel
            // contributes no transpose force to the carrier.
            let carried = track
                .reference
                .map(|i| references[i])
                .or_else(|| track.material_reference.map(|i| material_references[i]))
                .or_else(|| {
                    track
                        .authored_reference
                        .as_ref()
                        .map(|reference| sampled_frame(reference.sample(self.end_s)))
                })
                .map(|frame| track.chart.carried_by(frame));
            let chart = carried.as_ref().unwrap_or(&track.chart);
            let target = sampled(&track.keys, self.end_s);
            let (endpoint, _) = chart
                .retract(current, track.committed_euler, target)
                .map_err(failure)?;
            let angles = if track.chart.rotation_mask != [true; 3]
                && track.chart.rotation_mask != [false; 3]
            {
                chart
                    .angles(current, track.committed_euler)
                    .map_err(failure)?
            } else {
                target.euler
            };
            let q = chart.projector(current, angles).map_err(failure)?;
            let p = chart.particular(current, endpoint, &q);
            let row = ConstraintGpu {
                body: track.body,
                projector: std::array::from_fn(|i| q[(i / 6, i % 6)] as f32),
                particular: std::array::from_fn(|i| p[i] as f32),
            };
            if !row
                .projector
                .iter()
                .chain(&row.particular)
                .all(|v| v.is_finite())
            {
                return Err(failure("constraint direction exceeds native float range"));
            }
            rows.push(row);
        }
        self.constraints
            .size(device, rows.len(), AllocLabel("object_motion.constraints"))?;
        self.constraints.write(device, 0, &rows)?;
        Ok(Some(View {
            constraints: self.constraints.handle(),
            count: rows.len() as u32,
            resident_bj: false,
        }))
    }

    /// Retraction runs before each candidate sweep. A clipped Newton search
    /// continues with its certified interpolation, without applying the
    /// remaining animation motion in the rigidify pass.
    pub unsafe fn retract_proposal<D: Device>(
        &mut self,
        device: &mut D,
        data: &DataSet,
        pre_fit: &Buffer<PdrdRigidState>,
        direction: &Buffer<f32>,
        mut running: Option<&mut Buffer<f32>>,
        proposed: &mut ReadbackBuffer<f32>,
        fraction: f32,
    ) -> FatalResult<()> {
        if !self.active() || fraction < 1.0 {
            return Ok(());
        }
        static COMPACT_RETRACTION: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static COMPACT_RECEIPT: std::sync::Once = std::sync::Once::new();
        static TRANSFER_RECEIPTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let compact = cfg!(cuda_backend)
            && *COMPACT_RETRACTION.get_or_init(|| {
                std::env::var_os("PPF_OBJECT_MOTION_COMPACT_RETRACTION").is_some_and(|v| v == "1")
            });
        // References can lie outside the controlled spans. Use the full
        // candidate mirror so each fit sees every reference vertex, including
        // already retracted bodies earlier in topological order.
        let window = (compact && self.references.is_empty() && self.material_references.is_empty())
            .then(|| compact_proposal_window(&self.proposal_vertices, proposed.len()))
            .flatten();
        let used_compact = window.is_some();
        let first = window.as_ref().map_or(0, |span| span.start);
        let byte_offset = first * size_of::<f32>();
        let mut full;
        let positions = if let Some(window) = window {
            // CUDA has no mapped readback view here. Use the same synchronous
            // copies as full readback, with one contiguous range per direction.
            // Uncontrolled vertices inside the range round-trip as original bytes.
            let scratch = &mut self.proposal_scratch;
            scratch.resize(window.len(), 0.0);
            let bytes = std::slice::from_raw_parts_mut(
                scratch.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(scratch.as_slice()),
            );
            device.read(proposed.handle(), byte_offset, bytes)?;
            COMPACT_RECEIPT.call_once(|| {
                eprintln!(
                    "PPF_OBJECT_MOTION_COMPACT_RETRACTION active=true span_bytes={} full_bytes={}",
                    bytes.len(),
                    proposed.len() * size_of::<f32>()
                );
            });
            scratch.as_mut_slice()
        } else {
            proposed.download(device)?;
            full = proposed.host().to_vec();
            full.as_mut_slice()
        };
        let props = slice(&data.prop.vertex);
        for track in &self.tracks {
            let prev = read_fit(device, pre_fit, track.body)?;
            let mut theta = [0.0f32; 3];
            direction.read(device, 3 * track.body as usize, &mut theta)?;
            let rotation =
                UnitQuaternion::from_scaled_axis(-V3::from(theta.map(f64::from))) * prev.rotation;
            let mut mass = 0.0_f64;
            let mut centroid = V3::zeros();
            for member in &track.members {
                let at = 3 * member.vertex - first;
                let weight = f64::from(props[member.vertex].mass);
                centroid += weight
                    * V3::new(
                        f64::from(positions[at]),
                        f64::from(positions[at + 1]),
                        f64::from(positions[at + 2]),
                    );
                mass += weight;
            }
            if !mass.is_finite() || mass <= 0.0 {
                return Err(failure("invalid body mass"));
            }
            let desired = sampled(&track.keys, self.end_s);
            let authored_frame = track
                .authored_reference
                .as_ref()
                .map(|reference| sampled_frame(reference.sample(self.end_s)));
            let partial_rotation =
                track.chart.rotation_mask != [true; 3] && track.chart.rotation_mask != [false; 3];
            let previous_euler = if partial_rotation && track.material_reference.is_some() {
                track.committed_euler
            } else if partial_rotation {
                let previous_local = match track.reference {
                    Some(i) => {
                        prev.relative_to(read_fit(device, pre_fit, self.references[i].body)?)
                    }
                    None => authored_frame.map_or(prev, |frame| prev.relative_to(frame)),
                };
                track
                    .chart
                    .angles(previous_local, track.committed_euler)
                    .map_err(failure)?
            } else {
                desired.euler
            };
            let carried = track
                .reference
                .map(|i| measured_fit(&self.references[i].geometry, positions))
                .transpose()?
                .or(authored_frame)
                .or(track
                    .material_reference
                    .map(|i| {
                        self.material_references[i]
                            .sample(positions)
                            .map(sampled_frame)
                            .map_err(failure)
                    })
                    .transpose()?)
                .map(|frame| track.chart.carried_by(frame));
            let chart = carried.as_ref().unwrap_or(&track.chart);
            let (pose, _) = chart
                .retract(
                    NativePose {
                        center: centroid / mass,
                        rotation,
                    },
                    previous_euler,
                    desired,
                )
                .map_err(failure)?;
            let rotation = pose.rotation.to_rotation_matrix();
            let columns: [f32; 9] = std::array::from_fn(|i| rotation.matrix().as_slice()[i] as f32);
            if let Some(running) = running.as_deref_mut() {
                running.write(device, 9 * track.body as usize, &columns)?;
            }
            for member in &track.members {
                let point = pose.center + pose.rotation * member.rest;
                let point = [point.x as f32, point.y as f32, point.z as f32];
                if !point.iter().all(|v| v.is_finite()) {
                    return Err(failure("candidate coordinate exceeds native float range"));
                }
                let at = 3 * member.vertex - first;
                positions[at..at + 3].copy_from_slice(&point);
            }
        }
        let bytes = std::slice::from_raw_parts(
            positions.as_ptr().cast::<u8>(),
            positions.len() * size_of::<f32>(),
        );
        device.write(proposed.handle(), byte_offset, bytes)?;
        if cfg!(cuda_backend)
            && *TRANSFER_RECEIPTS.get_or_init(|| {
                std::env::var_os("PPF_OBJECT_MOTION_RETRACTION_TRANSFER_RECEIPT")
                    .is_some_and(|v| v == "1")
            })
        {
            eprintln!("PPF_OBJECT_MOTION_RETRACTION_TRANSFER compact={used_compact} d2h_calls=1 h2d_calls=1 bytes_each_direction={}", bytes.len());
        }
        Ok(())
    }
}

fn track_order(bodies: &[(u32, Option<u32>)]) -> FatalResult<Vec<usize>> {
    let by_body: HashMap<_, _> = bodies
        .iter()
        .enumerate()
        .map(|(index, &(body, _))| (body, index))
        .collect();
    if by_body.len() != bodies.len() {
        return Err(failure("duplicate animation body"));
    }
    let mut followers = vec![Vec::new(); bodies.len()];
    let mut ready = VecDeque::new();
    for (index, &(body, reference)) in bodies.iter().enumerate() {
        if reference == Some(body) {
            return Err(failure("animation body cannot reference itself"));
        }
        if let Some(parent) = reference.and_then(|reference| by_body.get(&reference)) {
            followers[*parent].push(index);
        } else {
            ready.push_back(index);
        }
    }
    let mut ordered = Vec::with_capacity(bodies.len());
    while let Some(index) = ready.pop_front() {
        ordered.push(index);
        ready.extend(followers[index].iter().copied());
    }
    if ordered.len() != bodies.len() {
        return Err(failure("animation reference dependency cycle"));
    }
    Ok(ordered)
}

pub(super) unsafe fn install_native<D: Device>(
    device: &mut D,
    data: &DataSet,
    state: &mut SolverState,
    bodies: &[ObjectMotionBody],
    sealed_initial: Option<&[f32]>,
    material_bindings: &[MaterialBinding],
) -> FatalResult<()> {
    if bodies.is_empty() {
        return Ok(());
    }
    if state.hard.active() || state.joints.twist_selection().is_some() {
        return Err(failure(
            "object animation cannot share a scene with hard joints or continuous-twist controllers",
        ));
    }
    let full_roots = state
        .roots
        .transaction
        .as_ref()
        .map(|t| t.effective_roots())
        .transpose()
        .map_err(failure)?
        .unwrap_or_default();
    state.positions.download(device)?;
    let positions = sealed_initial.unwrap_or_else(|| state.positions.host());
    for b in bodies {
        if full_roots
            .iter()
            .any(|r| r.runtime_body_index == b.runtime_body_index)
        {
            return Err(failure("body also belongs to a full kinematic root"));
        }
        let i = b.runtime_body_index as usize;
        let unlocked = super::rigid_map::RIGID_UNSET;
        if i >= state.rigid.n_bodies {
            return Err(failure("body index outside reduced layout"));
        }
        if state.rigid.tlock[i] != unlocked || state.rigid.rlock[i] != unlocked
        {
            return Err(failure(
                "animation body has a native hinge or aggregate lock",
            ));
        }
    }
    bind_tracks(&mut state.object_motion, data, positions, bodies, material_bindings, state.rigid.n_bodies)
}

/// Establish all charts against the original scene, never a deformed
/// checkpoint pose. Host validation and runtime installation share this path.
fn bind_tracks(
    motion: &mut Motion, data: &DataSet, positions: &[f32], bodies: &[ObjectMotionBody],
    material_bindings: &[MaterialBinding], body_count: usize,
) -> FatalResult<()> {
    let props = data.prop.pdrd_body.as_slice();
    let vprops = data.prop.vertex.as_slice();
    let list = data.pdrd_vert_list.as_slice();
    let rest = rest_vectors(data.pdrd_rest_centered.as_slice());
    let mut tracks = Vec::with_capacity(bodies.len());
    let dependencies: Vec<_> = bodies
        .iter()
        .map(|b| (b.runtime_body_index, b.reference_body_index))
        .collect();
    let track_order = track_order(&dependencies)?;
    let track_slot: HashMap<_, _> = track_order
        .iter()
        .enumerate()
        .map(|(slot, &index)| (bodies[index].runtime_body_index, slot))
        .collect();
    let mut references = Vec::new();
    let mut material_references = Vec::new();
    let mut initial_reference = Vec::new();
    let mut reference_slot = HashMap::new();
    let mut material_reference_slot = HashMap::new();
    for index in track_order {
        let b = &bodies[index];
        let order =
            EulerOrder::parse(&b.euler_order).ok_or_else(|| failure("unknown Euler order"))?;
        let mut keys = b.keys.clone();
        let mut initial = sampled(&keys, 0.0);
        let body = b.runtime_body_index;
        let p = props
            .get(body as usize)
            .ok_or_else(|| failure("body index outside native scene"))?;
        if p.joint_mode != 0 {
            return Err(failure("animation body has a native hinge or aggregate lock"));
        }
        let fit = fit_body(
            positions,
            &rest,
            list,
            body,
            p.vertex_start,
            p.vertex_count,
            1.0,
            |v| vprops.get(v as usize).map(|p| p.pdrd_body_index),
        )
        .map_err(failure)?;
        let start = p.vertex_start as usize;
        let end = start + p.vertex_count as usize;
        let mut members = Vec::with_capacity(p.vertex_count as usize);
        for (&v, &y) in list[start..end].iter().zip(&rest[start..end]) {
            let vertex = v as usize;
            if vprops[vertex].fix_index > 0 || vprops[vertex].pull_index > 0 {
                return Err(failure(
                    "native fix or pull constraint touches an animation body",
                ));
            }
            members.push(Member {
                vertex,
                rest: y.map(f64::from).into(),
                radius: None,
            });
        }
        let mut author_frame = NativePose {
            center: b.reference_origin_world_m.into(),
            rotation: quaternion(b.reference_rotation_world_wxyz),
        };
        let mut initial_native = NativePose {
            center: fit.center.into(),
            rotation: rotation_from_matrix(fit.rotation)?,
        };
        let mut authored_reference = ReferenceTrack::new(&b.reference_frames).map_err(failure)?;
        let static_anchor = if b.mixed_static_anchors.is_some() {
            let frame = authored_reference.as_mut().ok_or_else(|| failure("no Static carrier"))?;
            frame.use_pin_interpolation();
            Some(static_anchor::Binding::bind(
                b, sampled_frame(frame.first()), positions, vprops, fit.radius,
            )?)
        } else {
            None
        };
        let material_reference = if let Some(uuid) = b.reference_fem_body_uuid.as_deref() {
            let slot = if let Some(&slot) = material_reference_slot.get(uuid) {
                slot
            } else {
                let material =
                    MaterialReference::bind(uuid, material_bindings, positions).map_err(failure)?;
                let slot = material_references.len();
                material_references.push(material);
                material_reference_slot.insert(uuid, slot);
                slot
            };
            Some(slot)
        } else {
            None
        };
        let reference = if let Some(reference) = b.reference_body_index {
            let slot = if let Some(&slot) = reference_slot.get(&reference) {
                slot
            } else {
                let p = props
                    .get(reference as usize)
                    .filter(|_| (reference as usize) < body_count)
                    .ok_or_else(|| {
                        failure("animation reference is outside the native reduced layout")
                    })?;
                let fit = fit_body(
                    positions,
                    &rest,
                    list,
                    reference,
                    p.vertex_start,
                    p.vertex_count,
                    1.0,
                    |v| vprops.get(v as usize).map(|p| p.pdrd_body_index),
                )
                .map_err(failure)?;
                let start = p.vertex_start as usize;
                let end = start + p.vertex_count as usize;
                let geometry = BoundBody::from_validated(
                    positions.len(),
                    list[start..end]
                        .iter()
                        .zip(&rest[start..end])
                        .map(|(&vertex, &rest)| (vertex as usize, rest.map(f64::from).into())),
                );
                let slot = references.len();
                references.push(Reference {
                    body: reference,
                    geometry,
                    track: track_slot.get(&reference).copied(),
                });
                initial_reference.push(NativePose {
                    center: fit.center.into(),
                    rotation: rotation_from_matrix(fit.rotation)?,
                });
                reference_slot.insert(reference, slot);
                slot
            };
            Some(slot)
        } else {
            None
        };
        let carrier = match (reference, material_reference, authored_reference.as_ref()) {
            (Some(slot), None, None) => {
                let rotation = b
                    .reference_body_rotation_world_wxyz
                    .ok_or_else(|| failure("selected reference body has no initial world axes"))?;
                Some((initial_reference[slot], quaternion(rotation)))
            }
            (None, Some(slot), None) => {
                let rotation = b
                    .reference_body_rotation_world_wxyz
                    .ok_or_else(|| failure("selected FEM reference has no initial world axes"))?;
                Some((
                    sampled_frame(material_references[slot].first()),
                    quaternion(rotation),
                ))
            }
            (None, None, Some(reference)) => {
                let frame = sampled_frame(reference.first());
                Some((frame, frame.rotation))
            }
            (None, None, None) => None,
            _ => return Err(failure("animation has multiple reference sources")),
        };
        if let Some((carrier, axes)) = carrier {
            // Keep the original first-frame object pivot. The authored
            // changes then act along the selected reference axes, anchored
            // to the follower's sealed initial pose.
            author_frame = NativePose {
                center: author_frame.to_world_point(initial.location),
                rotation: axes,
            }
            .relative_to(carrier);
            initial_native = initial_native.relative_to(carrier);
            for key in &mut keys {
                key.location_m = (V3::from(key.location_m) - initial.location).into();
                key.euler_rad = (V3::from(key.euler_rad) - initial.euler).into();
                if !key
                    .location_m
                    .iter()
                    .chain(&key.euler_rad)
                    .all(|v| v.is_finite())
                {
                    return Err(failure(
                        "reference-relative key increment exceeds finite range",
                    ));
                }
            }
            initial = sampled(&keys, 0.0);
        }
        let chart = Chart::bind(
            order,
            b.location_mask,
            b.rotation_mask,
            author_frame.center,
            author_frame.rotation,
            initial,
            initial_native,
        );
        let bound_geometry = reuse_curve_geometry().then(|| {
            for member in &mut members {
                member.radius = Some(chart.point_radius(member.rest));
            }
            BoundBody::from_validated(
                positions.len(),
                members.iter().map(|member| (member.vertex, member.rest)),
            )
        });
        tracks.push(Track {
            body,
            static_anchor,
            span: (p.vertex_start, p.vertex_count),
            chart,
            reference,
            material_reference,
            authored_reference,
            keys,
            members,
            bound_geometry,
            committed_euler: initial.euler,
        });
    }
    let vertices = tracks
        .iter()
        .flat_map(|track| track.members.iter().map(|m| m.vertex));
    let first = vertices
        .clone()
        .min()
        .ok_or_else(|| failure("animation body has no vertices"))?;
    let end = vertices
        .max()
        .ok_or_else(|| failure("animation body has no vertices"))?
        + 1;
    motion.proposal_vertices = first..end;
    motion.tracks = tracks;
    motion.references = references;
    motion.material_references = material_references;
    Ok(())
}

pub(crate) fn preflight_object_drive_resume(
    data: &DataSet, initial: &[f32], bodies: &[ObjectMotionBody],
    material_bindings: &[MaterialBinding], rows: &[DriveRow], state: &crate::backend::State,
) -> Result<(), String> {
    let mut preview = Motion::default();
    bind_tracks(&mut preview, data, initial, bodies, material_bindings, data.prop.pdrd_body.size as usize)
        .map_err(|e| e.detail)?;
    preview.restore_committed(rows, state.time).map_err(|e| e.detail)?;
    let current = state.curr_vertex.as_slice();
    if current.len() != initial.len() {
        return Err("checkpoint vertex domain differs".into());
    }
    // A zero-span certification reprojects the committed endpoint, including
    // animated references and Static pins. Never replace the original lifted
    // angles by this reconstruction; the result only validates the history.
    let certified = preview.certify_geometry(data, current, current, None)
        .map_err(|e| e.detail)?.ok_or("checkpoint pose is not on the drive trajectory")?;
    if certified.euler.iter().zip(rows).any(|(measured, (_, saved))| {
        (*measured - V3::from(*saved)).norm() > 2.0e-5
    }) {
        return Err("checkpoint Euler lift disagrees with its actual pose".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_reference_tracks_and_refuses_cycles() {
        assert_eq!(
            track_order(&[(5, Some(9)), (2, None), (9, Some(7)), (7, Some(20))]).unwrap(),
            vec![1, 3, 2, 0]
        );
        assert!(track_order(&[(5, Some(5))]).is_err());
        assert!(track_order(&[(5, Some(9)), (9, Some(5))]).is_err());
    }

    #[test]
    fn carried_chart_uses_same_candidate_pose_and_preserves_free_coordinates() {
        let author = NativePose {
            center: V3::new(2.0, -1.0, 0.5),
            rotation: UnitQuaternion::from_scaled_axis(V3::new(0.05, 0.5, 0.2)),
        };
        let initial = NativePose {
            center: V3::new(-2.0, 1.0, 1.5),
            rotation: UnitQuaternion::from_scaled_axis(V3::new(0.6, -0.5, 0.2)),
        };
        let base = NativePose {
            center: V3::new(0.2, 0.3, 0.4),
            rotation: UnitQuaternion::from_scaled_axis(V3::new(-0.2, 0.1, 0.3)),
        };
        let zero = ObjectPose {
            location: V3::zeros(),
            euler: V3::zeros(),
        };
        let author = author.relative_to(base);
        let chart = Chart::bind(
            EulerOrder::parse("XYZ").unwrap(),
            [true, false, true],
            [false, true, false],
            author.center,
            author.rotation,
            zero,
            initial.relative_to(base),
        );
        let carrier = NativePose {
            center: V3::new(1.4, -0.8, 2.3),
            rotation: UnitQuaternion::from_scaled_axis(V3::new(0.7, 0.4, -0.3)),
        };
        let candidate = ObjectPose {
            location: V3::new(0.1, 0.2, 0.3),
            euler: V3::new(-0.1, 0.3, -0.4),
        };
        let target = ObjectPose {
            location: V3::new(0.7, 3.2, -0.9),
            euler: V3::new(0.2, 0.4, 0.1),
        };
        let carried_chart = chart.carried_by(carrier);
        let physical = chart.native(candidate).carried_by(carrier);
        let (result, angles) = carried_chart
            .retract(physical, V3::zeros(), target)
            .unwrap();
        let expected = chart
            .native(ObjectPose {
                location: V3::new(0.7, 0.2, -0.9),
                euler: V3::new(-0.1, 0.4, -0.4),
            })
            .carried_by(carrier);
        assert!((result.center - expected.center).norm() < 1e-12);
        assert!((result.rotation * expected.rotation.inverse()).angle() < 1e-12);
        assert!((angles - V3::new(-0.1, 0.4, -0.4)).norm() < 1e-12);
        assert!((chart.native(zero).carried_by(base).center - initial.center).norm() < 1e-12);
    }

    #[test]
    fn envelope_contains_rotating_carrier_and_moving_local_pivot() {
        let pivot0 = V3::new(3.0, 2.0, 0.5);
        let pivot1 = V3::new(1.0, 6.0, -0.9);
        let lever = V3::new(0.7, 0.2, -0.9);
        let spin = 0.68;
        let turn = 0.76;
        let pose_at = |u| NativePose {
            center: V3::new(0.3, 0.4, 0.1) * u,
            rotation: UnitQuaternion::from_scaled_axis(V3::z() * (spin * u)),
        };
        let frame = FrameCurve::free(pose_at(0.0), pose_at(1.0));
        let x_at = |u| {
            let local = pivot0.lerp(&pivot1, u)
                + UnitQuaternion::from_scaled_axis(V3::x() * (turn * u)) * lever;
            pose_at(u).to_world_point(local)
        };
        let bound = carried_acceleration(
            frame,
            pivot0.norm().max(pivot1.norm()),
            (pivot1 - pivot0).norm(),
            lever.norm(),
            turn,
        ) / 8.0;
        assert!(bound > 0.0);
        for sample in 0..=100 {
            let t = f64::from(sample) / 100.0;
            assert!((x_at(t) - x_at(0.0).lerp(&x_at(1.0), t)).norm() <= bound);
        }
    }

    #[test]
    fn polar_envelope_contains_actual_deforming_tet_frame_and_refuses_collapse() {
        let a = Matrix3::identity();
        let b = Matrix3::new(1.1, -0.13, 0.15, 0.19, 0.89, 0.03, -0.11, 0.04, 0.97);
        let (speed, acceleration) = polar_curve_bounds(a, b).unwrap();
        let arm = V3::new(2.0, 0.8, 0.4);
        let actual = |t: f64| {
            let svd = (a * (1.0 - t) + b * t).svd(true, true);
            (svd.u.unwrap() * svd.v_t.unwrap()) * arm + V3::new(0.3, -0.2, 0.1) * t
        };
        assert!(speed > 0.0);
        let bound = acceleration * arm.norm() / 8.0;
        for i in 0..=100 {
            let t = f64::from(i) / 100.0;
            assert!((actual(t) - actual(0.0).lerp(&actual(1.0), t)).norm() <= bound);
        }
        let inverted_midpoint = Matrix3::from_diagonal(&V3::new(-1.0, -1.0, 1.0));
        assert!(polar_curve_bounds(a, inverted_midpoint).is_none());
    }

    #[test]
    fn compact_proposal_window_preserves_uncontrolled_bytes_inside_and_outside() {
        let mut original = [0u32; 18];
        for (i, value) in original.iter_mut().enumerate() {
            *value = (i as f32).to_bits();
        }
        // Exercise two unowned gaps with noncanonical bit patterns. A transfer
        // must not perform floating-point arithmetic on those coordinates.
        original[6] = (-0.0_f32).to_bits();
        original[7] = 0x7fc0_0111;
        let window = compact_proposal_window(&(1..5), original.len()).unwrap();
        assert_eq!(window, 3..15);
        let mut full = original;
        let mut compact: Vec<f32> = original[window.clone()]
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        for (vertex, changed) in [(1, 0.75_f32), (4, -0.5_f32)] {
            full[3 * vertex] = changed.to_bits();
            compact[3 * vertex - window.start] = changed;
        }
        let mut partial = original;
        for (word, f32_value) in partial[window].iter_mut().zip(compact) {
            *word = f32_value.to_bits();
        }
        assert_eq!(partial, full);
        assert!(compact_proposal_window(&(0..6), 18).is_none());
        assert!(compact_proposal_window(&(4..7), 18).is_none());
        assert!(compact_proposal_window(&(4..4), 18).is_none());
    }

    #[test]
    fn subdivision_bounds_both_half_chords_and_refuses_an_interior_key() {
        let pose = |u: f64| ObjectPose {
            location: V3::new(u * 0.5, 0.0, 0.0),
            euler: V3::new(u * 0.3, -u * 0.5, 0.0),
        };
        let chart = Chart::bind(
            EulerOrder::parse("XYZ").unwrap(),
            [false; 3],
            [false, false, true],
            V3::zeros(),
            UnitQuaternion::identity(),
            pose(0.0),
            NativePose {
                center: V3::new(1.0, 0.3, -0.25),
                rotation: UnitQuaternion::identity(),
            },
        );
        let rest = V3::new(0.1, -0.2, 0.4);
        let start = chart.native(pose(0.0));
        let end = chart.native(pose(1.0));
        let mut motion = Motion {
            start_s: 0.0,
            end_s: 1.0,
            tracks: vec![Track {
                body: 0,
                static_anchor: None,
                span: (0, 1),
                chart,
                reference: None,
                material_reference: None,
                authored_reference: None,
                keys: Vec::new(),
                members: vec![Member {
                    vertex: 0,
                    rest,
                    radius: None,
                }],
                bound_geometry: None,
                committed_euler: V3::zeros(),
            }],
            ..Default::default()
        };
        let certified = Certified {
            static_margins: Vec::new(),
            euler: Vec::new(),
            margins: vec![(0, 0, 1, vec![(0, 0.15)])],
            paths: vec![CurvePath {
                start,
                end,
                euler_start: pose(0.0).euler,
                euler_end: pose(1.0).euler,
                turn: 0.8,
            }],
        };
        let xyz = |pose: NativePose, chord_x| {
            let p = pose.center + pose.rotation * rest;
            [p.x as f32, p.y as f32, p.z as f32, chord_x, 0.0, 0.0]
        };
        let a = xyz(start, 1.0);
        let b = xyz(end, f32::from_bits(1.0_f32.to_bits() + 1));
        let split = motion.subdivide(&certified, &a, &b).unwrap();
        assert_eq!(split.margins[1], f64::from(f32::EPSILON) * 0.5);
        assert!(split.margins[0] < certified.margins[0].3[0].1);
        for sample in 0..=100 {
            let t = f64::from(sample) / 100.0;
            let exact = motion.tracks[0].chart.native(pose(t));
            let exact = exact.center + exact.rotation * rest;
            let mid = point(&split.midpoint, 0);
            let line = if t <= 0.5 {
                point(&a, 0).lerp(&mid, 2.0 * t)
            } else {
                mid.lerp(&point(&b, 0), 2.0 * t - 1.0)
            };
            assert!((exact - line).norm() <= split.margins[0]);
        }
        motion.tracks[0].keys.push(ObjectMotionKey {
            time_s: 0.5,
            location_m: [0.0; 3],
            euler_rad: [0.0, 0.0, 0.1],
        });
        assert!(motion.subdivide(&certified, &a, &b).is_none());
    }
}
