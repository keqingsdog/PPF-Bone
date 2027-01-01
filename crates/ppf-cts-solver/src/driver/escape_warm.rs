//! Trial-local warm initial guess. Never changes accepted physical history.
use ppf_cts_compute::Device;
use super::scene::{Fatal, FatalResult};
use super::state::SolverState;

pub(super) struct Seed {
    start_bits: u64,
    end_bits: u64,
    dt_bits: u32,
    progress: f64,
    roots: Vec<u32>,
    position: Vec<f32>,
    rotation: Vec<f32>,
}

fn valid_shape(state: &SolverState, indices: &[u32]) -> bool {
    let vertices = state.sizes.vertices;
    let bodies = state.rigid.n_bodies;
    !indices.is_empty() && bodies > 0 && state.rigid.n_cloth == 0
        && state.rigid.nrow == vertices
        && vertices.checked_mul(3) == Some(state.eval_x.len())
        && bodies.checked_mul(9) == Some(state.rigid_running_rotation.len())
        && state.roots.transaction.as_ref().is_some_and(|tx| tx.active_indices() == indices)
        && indices.iter().all(|&index| (index as usize) < bodies)
}

fn valid_clock(start:f64,end:f64,dt:f32) -> bool {
    start.is_finite() && end.is_finite() && end>start && dt.is_finite() && dt>0.0
}

impl Seed {
    pub(super) fn capture<D:Device>(device:&mut D,state:&mut SolverState,
        start:f64,end:f64,dt:f32,progress:f64,indices:&[u32]) -> FatalResult<Option<Self>> {
        if !valid_clock(start,end,dt) || !progress.is_finite() || !(0.0..0.25).contains(&progress)
            || progress == 0.0 || !state.rigid_rotation_seeded || !valid_shape(state,indices) {
            return Ok(None);
        }
        state.eval_x.download(device)?;
        let position=state.eval_x.host().to_vec();
        let mut rotation=vec![0.0;state.rigid_running_rotation.len()];
        state.rigid_running_rotation.read(device,0,&mut rotation)?;
        if position.iter().chain(&rotation).any(|x|!x.is_finite()) {return Ok(None);}
        Ok(Some(Self {start_bits:start.to_bits(),end_bits:end.to_bits(),dt_bits:dt.to_bits(),
            progress,roots:indices.to_vec(),position,rotation}))
    }

    pub(super) fn applicable(&self,state:&SolverState,start:f64,end:f64,dt:f32,indices:&[u32])->bool {
        valid_clock(start,end,dt) && self.start_bits==start.to_bits() && self.end_bits==end.to_bits()
            && self.dt_bits==dt.to_bits() && self.roots==indices && valid_shape(state,indices)
            && self.position.len()==state.eval_x.len() && self.rotation.len()==state.rigid_running_rotation.len()
    }

    pub(super) fn restore<D:Device>(self,device:&mut D,state:&mut SolverState)->FatalResult<f64> {
        if self.position.len()!=state.eval_x.len() || self.rotation.len()!=state.rigid_running_rotation.len() {
            return Err(Fatal::invariant("escape warm seed extent changed"));
        }
        // A failed device write must never advertise a complete rotation seed.
        state.rigid_rotation_seeded=false;
        state.rigid_running_rotation.write(device,0,&self.rotation)?;
        state.eval_x.seed(device,&self.position)?;
        state.rigid_rotation_seeded=true;
        Ok(self.progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ppf_cts_compute::AllocLabel;
    use crate::driver::launch::host_device;
    use crate::joint_root_motion_state::RootState;
    use crate::joint_root_motion_wire::{NormalizedKey,RootMotionMode,RootPose,ValidatedRootMotion};

    #[test]
    fn escape_warm_capture_match_and_restore_only_trial_buffers() {
        let mut device=host_device();
        let mut state=SolverState::default();
        state.sizes.vertices=1;
        state.rigid.nrow=1;
        state.rigid.n_bodies=1;
        state.eval_x.size(&mut device,3,AllocLabel("test.escape_warm.position")).unwrap();
        state.rigid_running_rotation.size(&mut device,9,AllocLabel("test.escape_warm.rotation")).unwrap();
        let pose=RootPose{center_world_m:[0.0;3],rotation_world_wxyz:[1.0,0.0,0.0,0.0]};
        let root=ValidatedRootMotion { scene_uuid:"test".into(),body_uuid:"root".into(),runtime_body_index:0,
            mode:RootMotionMode::Static,keys:vec![NormalizedKey{time_s:0.0,pose}],control_events:vec![],reference_transform:None };
        state.roots.transaction=Some(RootState::new(1,vec![root]).unwrap());
        state.eval_x.seed(&mut device,&[1.0,2.0,3.0]).unwrap();
        let rotation=[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0];
        state.rigid_running_rotation.write(&mut device,0,&rotation).unwrap();
        state.rigid_rotation_seeded=true;
        let seed=Seed::capture(&mut device,&mut state,1.0,1.01,0.01,0.1,&[0]).unwrap().unwrap();
        assert!(seed.applicable(&state,1.0,1.01,0.01,&[0]));
        assert!(!seed.applicable(&state,1.0,1.02,0.01,&[0]));
        assert!(!seed.applicable(&state,1.0,1.01,0.02,&[0]));
        assert!(!seed.applicable(&state,1.0,1.01,0.01,&[]));
        state.eval_x.seed(&mut device,&[9.0;3]).unwrap();
        state.rigid_running_rotation.write(&mut device,0,&[0.0;9]).unwrap();
        assert_eq!(seed.restore(&mut device,&mut state).unwrap(),0.1);
        state.eval_x.download(&mut device).unwrap();
        assert_eq!(state.eval_x.host(),&[1.0,2.0,3.0]);
        let mut actual=[0.0;9];state.rigid_running_rotation.read(&mut device,0,&mut actual).unwrap();
        assert_eq!(actual,rotation);
        assert!(state.rigid_rotation_seeded);
        assert!(Seed::capture(&mut device,&mut state,1.0,1.01,0.01,0.25,&[0]).unwrap().is_none());
        assert!(Seed::capture(&mut device,&mut state,1.0,1.01,0.01,0.0,&[0]).unwrap().is_none());
    }
}
