// Independent pressure-only dispatch using the existing FP32 model and
// generic checked CSR scatter. No new physical face or device kernel ABI.
use super::{fixedcsr::{self,FixedCsr},kernels::{FacePressureEmbedArgs,FaceAtomicEmbedForceArgs},scene::{Fatal,FatalResult},state::{PushStaging,SolverState}};
use crate::{data::{DataSet,FaceProp,FaceParam},shell_pressure_caps::{Caps,OpenShellTopology}};
use ppf_cts_compute::{AllocLabel,Buffer,Device,EncoderExt};
#[derive(Default)]
pub(super) struct Runtime {
    caps:Option<Caps>,
    topology:Option<OpenShellTopology>,
    configured:bool,
    face:Buffer<u32>,
    active:Buffer<u32>,
    pressure:Buffer<f32>,
    gradient:Buffer<f32>,
    hessian:Buffer<f32>,
    push:PushStaging,
}
impl Runtime {
    // Validate prospective animation before writing any live tables. Build
    // the immutable topology only if caps or positive pressure exist.
    pub(super) fn validate_effective(&mut self,data:&DataSet,props:&[FaceProp],params:&[FaceParam])->FatalResult<Vec<f32>> {
        if !self.configured{return Ok(Vec::new());}
        if self.caps.is_some()||params.iter().any(|p|p.pressure>0.0){
            if self.topology.is_none(){self.topology=Some(OpenShellTopology::from_dataset(data).map_err(Fatal::invariant)?);}
            self.topology.as_ref().unwrap().check(self.caps.as_ref(),props,params).map_err(Fatal::invariant)?;
        }
        self.caps.as_ref().map(|c|c.pressures(props,params)).transpose().map(|p|p.unwrap_or_default()).map_err(Fatal::invariant)
    }
    pub(super) fn configure<D:Device>(&mut self,device:&mut D,caps:Option<&Caps>,data:&DataSet,props:&[FaceProp],params:&[FaceParam])->FatalResult<()> {
        self.configured=true;
        self.caps=caps.cloned();
        self.validate_effective(data,props,params)?;
        if let Some(caps)=caps{self.install(device,caps,data)?;}
        Ok(())
    }
    fn install<D:Device>(&mut self,device:&mut D,caps:&Caps,data:&DataSet)->FatalResult<()> {
        let pattern=unsafe{fixedcsr::borrow_pattern(&data.fixed_index_table,&data.transpose_table)}?;
        let count=caps.triangles().count();
        if count==0||count>u32::MAX as usize/81{return Err(Fatal::invariant("invalid pressure cap count"));}
        let mut indices=Vec::with_capacity(3*count);
        for t in caps.triangles(){
            for &i in t {
                if i>=pattern.rows as usize{return Err(Fatal::invariant("pressure cap vertex outside CSR"));}
                indices.push(i as u32);
                for &j in t{
                    if i<=j {
                        if j>=pattern.rows as usize{return Err(Fatal::invariant("pressure cap vertex outside CSR"));}
                        let begin=pattern.offset[i] as usize;let end=pattern.offset[i+1] as usize;
                        if pattern.index[begin..end].binary_search(&(j as u32)).is_err(){
                            return Err(Fatal::invariant("pressure cap pair missing in actual CSR"));
                        }
                    }
                }
            }
        }
        self.face.size(device,3*count,AllocLabel("pressure_caps.face"))?;
        self.face.write(device,0,&indices)?;
        self.active.size(device,count,AllocLabel("pressure_caps.active"))?;
        self.active.write(device,0,&(0..count as u32).collect::<Vec<_>>())?;
        self.pressure.size(device,count,AllocLabel("pressure_caps.pressure"))?;
        self.gradient.size(device,9*count,AllocLabel("pressure_caps.gradient"))?;
        self.hessian.size(device,81*count,AllocLabel("pressure_caps.hessian"))?;
        self.caps=Some(caps.clone());
        Ok(())
    }
}
pub(super) fn live_pressures(_data:&DataSet,state:&mut SolverState)->FatalResult<Vec<f32>>{
    // For ordinary closed/zero-pressure scenes the immutable coverage guard
    // already ran on initial configuration and each prospective animation.
    // Only declared caps need renewed per-Newton prop gates/pressure rows.
    if state.shell_pressure_caps.caps.is_none(){return Ok(Vec::new());}
    state.shell_pressure_caps.caps.as_ref().unwrap().pressures(state.prop_face.host(),state.param_face.host()).map_err(Fatal::invariant)
}
pub(super) unsafe fn assemble<D:Device>(device:&mut D,state:&mut SolverState,fixed:&mut FixedCsr<'_>,pressure:&[f32])->FatalResult<()> {
    let runtime=&mut state.shell_pressure_caps;
    // Params are live, deduplicated and may be animated or updated. Never
    // cache the original value in the sidecar or at device installation.
    if pressure.iter().all(|&p|p==0.0){return Ok(());}
    let count=pressure.len() as u32;
    runtime.pressure.write(device,0,pressure)?;
    device.fill_zero(runtime.gradient.handle(),runtime.gradient.len()*4)?;
    device.fill_zero(runtime.hessian.handle(),runtime.hessian.len()*4)?;
    let args=FacePressureEmbedArgs {
        vert:state.eval_x.handle(),face:runtime.face.handle(),vertex_count:state.sizes.vertices as u32,
        pressure:runtime.pressure.handle(),gradient:runtime.gradient.handle(),hessian:runtime.hessian.handle(),
        count,seam_arena_count:0,
    };
    device.launch("assemble.shell_pressure_caps.evaluate",&args,count)?;
    let args=FaceAtomicEmbedForceArgs {
        face:runtime.face.handle(),gradient:runtime.gradient.handle(),force:state.force.handle(),
        count,seam_arena_count:0,
    };
    device.launch("assemble.shell_pressure_caps.force",&args,count)?;
    fixed.push_element_blocks(device,&mut runtime.push,runtime.active.handle(),runtime.face.handle(),
        runtime.hessian.handle(),3,count,"shell pressure caps")
}
