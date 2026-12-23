//! Read-only measurement on the published vertex frame.
//! No writes to positions, rigid_state, running rotations, locks or joint refs.
use std::sync::Arc;
use ppf_cts_compute::{Buffer, ReadbackBuffer};
use rayon::prelude::*;
use crate::data::{PdrdBodyProp, PdrdRigidState};
use crate::pose_output::GeometryMeasurement;

/// Immutable build-time rigid membership snapshot safe to share with the
/// bounded background frame-output writer thread.
pub(crate) struct ImmutablePoseMeta {
    n_verts: usize,
    bodies: usize,
    body_props: Vec<PdrdBodyProp>,
    body_of_vertex: Vec<u32>,
    native_counts: Vec<u32>,
    geometry_rest: Vec<[f32; 3]>,
    vert_list: Vec<u32>,
}

impl ImmutablePoseMeta {
    pub(crate) fn measure(&self, frame_positions: &[f32], world_scaling: f32) -> Result<Vec<GeometryMeasurement>, String> {
        if !world_scaling.is_finite() || world_scaling <= 0.0 {
            return Err("pose measurement invalid world scaling".into());
        }
        if frame_positions.len() != self.n_verts.checked_mul(3).ok_or("vertex count overflow")? {
            return Err("pose measurement needs the full saved vertex namespace".into());
        }
        if !frame_positions.iter().all(|v| v.is_finite() && (*v * world_scaling).is_finite()) {
            return Err("pose measurement nonfinite input".into());
        }
        let scale = f64::from(world_scaling);
        let measure_one = |(i, body): (usize, &PdrdBodyProp)| -> Result<GeometryMeasurement, String> {
            let geometry = super::roots::root_geometry::fit_body_with_native_count(
                frame_positions,
                &self.geometry_rest,
                &self.vert_list,
                i as u32,
                body.vertex_start,
                body.vertex_count,
                self.native_counts[i],
                scale,
                |v| self.body_of_vertex.get(v as usize).copied(),
            )
            .map_err(|e| format!("actual published frame geometry: {e}"))?;
            Ok(GeometryMeasurement {
                center: geometry.center,
                rotation: geometry.rotation.map(|v| v as f32),
                count: geometry.count,
            })
        };
        if self.bodies >= 16 {
            self.body_props.par_iter().enumerate().map(measure_one).collect()
        } else {
            self.body_props.iter().enumerate().map(measure_one).collect()
        }
    }
}

#[derive(Default)]
pub struct Buffers {
    #[allow(dead_code)]
    positions: Buffer<f32>,
    #[allow(dead_code)]
    scratch: Buffer<f32>,
    #[allow(dead_code)]
    fit: ReadbackBuffer<PdrdRigidState>,
    #[allow(dead_code)]
    zero: Vec<f32>,
    meta: Option<Arc<ImmutablePoseMeta>>,
}

pub(crate) fn snapshot_meta() -> Result<Arc<ImmutablePoseMeta>, String> {
    let mut guard = super::SOLVER.lock().map_err(|_| "pose measurement poisoned solver".to_string())?;
    let state = guard.as_mut().ok_or("pose measurement before initialization")?;
    let n_verts = state.sizes.vertices;
    let bodies = state.rigid.n_bodies;
    if bodies == 0 {
        return Err("pose measurement without rigid bodies".into());
    }
    if let Some(meta) = state.pose_measurement.meta.as_ref() {
        if meta.n_verts == n_verts && meta.bodies == bodies {
            return Ok(Arc::clone(meta));
        }
    }
    let body_props = state.rigid_staged.body_prop.host().to_vec();
    if body_props.len() != bodies {
        return Err("pose measurement body metadata count differs".into());
    }
    let prop_vertices = state.prop_vertex.host();
    if prop_vertices.len() < n_verts {
        return Err("geometry native body membership absent".into());
    }
    let body_of_vertex: Vec<u32> = prop_vertices[..n_verts].iter().map(|p| p.pdrd_body_index).collect();
    let mut native_counts = vec![0_u32; bodies];
    for &member in &body_of_vertex {
        if member != 0 {
            let idx = (member - 1) as usize;
            if idx < bodies {
                native_counts[idx] = native_counts[idx].checked_add(1).ok_or("geometry member count overflow")?;
            }
        }
    }
    for (i, b) in body_props.iter().enumerate() {
        if native_counts[i] != b.vertex_count {
            return Err("pose fit vertex count differs from native body".into());
        }
    }
    let geometry_rest = super::roots::root_geometry::rest_flat(state.rigid_staged.rest_centered.host())?;
    let vert_list = state.rigid_staged.vert_list.host().to_vec();
    let meta = Arc::new(ImmutablePoseMeta {
        n_verts,
        bodies,
        body_props,
        body_of_vertex,
        native_counts,
        geometry_rest,
        vert_list,
    });
    state.pose_measurement.meta = Some(Arc::clone(&meta));
    Ok(meta)
}

pub(crate) fn measure_frame_positions(frame_positions: &[f32], world_scaling: f32) -> Result<Vec<GeometryMeasurement>, String> {
    let meta = snapshot_meta()?;
    meta.measure(frame_positions, world_scaling)
}
