// Append this fragment to driver/roots.rs. Kept in production as an include
// so the typed native path is compiled by the full-source check.
#[derive(Default)]
struct CurveStaging {
    vertex_prop:Buffer<crate::data::VertexProp>,face_prop:Buffer<crate::data::FaceProp>,edge_prop:Buffer<crate::data::EdgeProp>,
    vertex_param:Buffer<crate::data::VertexParam>,face_param:Buffer<crate::data::FaceParam>,edge_param:Buffer<crate::data::EdgeParam>,
    margin:Buffer<f32>,refused:ppf_cts_compute::ReadbackBuffer<u32>,
    bodies:Buffer<RootTargetGpu>,midpoint:Buffer<f32>,
    reject_probe: Option<Box<super::contact::Contact>>,
}
impl Roots {
    pub fn rotating(&self)->bool {self.transaction.as_ref().is_some_and(RootState::rotating)}
    pub fn has_control_events(&self)->bool {self.transaction.as_ref().is_some_and(RootState::has_control_events)}
    pub fn retry_request(&self)->Option<f32> {self.retry_dt}
    pub fn trial_dt(&self)->Option<f32> {self.trial_dt}
    pub fn request_curve_retry(&mut self,dt:f32) {self.retry_dt=Some(dt*0.5);self.curve_retry=true;}
    pub fn retry_step(&mut self,dt:Option<f32>) {self.retry_dt=dt;self.curve_retry=false;self.trial_dt=None;}
}
fn fitted_pose(state:crate::data::PdrdRigidState)->Result<RootPose,Fault> {
    let matrix=nalgebra::Matrix3::<f64>::from_column_slice(&state.rotation.map(f64::from));
    if !matrix.iter().all(|x|x.is_finite()) || (matrix.transpose()*matrix-nalgebra::Matrix3::identity()).norm()>1e-4 || matrix.determinant()<=0.0 {
        return Err(fault("ROOT_MOTION_INITIAL_POSE: invalid physical boundary fit"));
    }
    let q=nalgebra::UnitQuaternion::from_matrix(&matrix);
    let q=q.quaternion();
    Ok(RootPose{center_world_m:std::array::from_fn(|i|f64::from(state.anchor[i])+f64::from(state.x[i])),rotation_world_wxyz:[q.w,q.i,q.j,q.k]})
}
/// Evaluate authored controls on an accepted boundary, never after a failed
/// attempt. Physical curr/prev/prev_dt and output remain untouched.
#[cfg(test)]
pub(super) static PRIVATE_TEST_BOUNDARY_COUNT:std::sync::atomic::AtomicU32=std::sync::atomic::AtomicU32::new(0);
pub unsafe fn control_boundary<D:Device>(device:&mut D,data:&crate::data::DataSet,state:&mut super::state::SolverState,param:*const crate::data::ParamSet)->super::scene::FatalResult<()> {
    #[cfg(test)]
    PRIVATE_TEST_BOUNDARY_COUNT.fetch_add(1,std::sync::atomic::Ordering::SeqCst);
    let policies=state.roots.transaction.as_ref().map(RootState::due_control_policies).unwrap_or_default();
    let due=state.roots.transaction.as_ref().map(RootState::due_controls).unwrap_or_default();
    if due.is_empty(){return Ok(());}
    // Rare physical-boundary readback records real finite-difference velocity
    // and the untouched history bits for native release/takeover receipts.
    state.positions.download(device)?;state.positions_prev.download(device)?;
    let list=super::scene::slice(&data.pdrd_vert_list);
    let mut history=Vec::new();
    for &(body,mode) in &due {
        let (first,count)=state.roots.spans[body as usize];
        let mut velocity=[0.0_f64;3];let mut hash=0xcbf29ce484222325_u64;
        for at in first as usize..(first+count) as usize {
            let v=list[at] as usize;
            for a in 0..3 {
                let curr=state.positions.host()[3*v+a];let prev=state.positions_prev.host()[3*v+a];
                if (*param).prev_dt>0.0 {velocity[a]+=(f64::from(curr)-f64::from(prev))/f64::from((*param).prev_dt)/f64::from(count);}
                for word in [curr.to_bits(),prev.to_bits()] {hash=(hash^u64::from(word)).wrapping_mul(0x100000001b3);}
            }
        }
        history.push((body,mode,velocity,hash));
    }
    // Snapshot the downloaded accepted bytes before physical fit dispatches
    // invalidate the device buffer host mirror. Never read a target as actual.
    let accepted_positions=state.positions.host().to_vec();
    let super::state::SolverState{rigid,rigid_staged,rigid_state,rigid_fit_scratch,pcg_rigid,positions,prop_vertex,roots,..}=state;
    let mut reduction=super::pdrd::Reduction{map:rigid,staged:rigid_staged};
    reduction.fit(device,reduction.staged.vert_list.handle(),prop_vertex.handle(),reduction.staged.body_prop.handle(),reduction.staged.rest_centered.handle(),positions.handle(),rigid_fit_scratch.handle(),rigid_state.handle(),data.pdrd_vert_list.size,&pcg_rigid.zero)?;
    let mut actual=Vec::new();
    let rest=super::scene::slice(&data.pdrd_rest_centered);
    let vertex_props=super::scene::slice(&data.prop.vertex);
    let geometry_rest=root_geometry::rest_vectors(rest);
    let mut measured=Vec::new();
    for &(body,_) in &due {
        // Keep the existing finite/proper physical-fit refusal as well.
        fitted_pose(rigid_state.read_one(device,body as usize)?)?;
        let (start,count)=roots.spans[body as usize];
        let geometry=root_geometry::fit_body(&accepted_positions,&geometry_rest,list,body,start,count,1.0,
            |v|vertex_props.get(v as usize).map(|p|p.pdrd_body_index)).map_err(|e|fault(format!("ROOT_MOTION_INITIAL_POSE: {e}")))?;
        actual.push((body,RootPose{center_world_m:geometry.center,rotation_world_wxyz:geometry.quaternion}));
        measured.push(geometry);
    }
    // The same representational contract as the accepted readback gate, with
    // actual body/world scale rather than a user-supplied teleport tolerance.
    let rest=super::scene::slice(&data.pdrd_rest_centered);
    let mut scale=1.0_f64;
    for &(body,pose) in &actual {
        scale=scale.max(pose.center_world_m.iter().map(|x|x.abs()).fold(0.0,f64::max));
        let (start,count)=roots.spans[body as usize];
        for y in &rest[start as usize..(start+count) as usize] {scale=scale.max(y.iter().map(|x|f64::from(*x).powi(2)).sum::<f64>().sqrt());}
    }
    let representation_tolerance=32.0*f64::from(f32::EPSILON)*scale;
    if measured.iter().any(|g|g.max_component_residual>representation_tolerance) {
        return Err(fault("ROOT_MOTION_INITIAL_POSE: actual boundary geometry is not representable within native tolerance").into());
    }
    // Evidence writes are best-effort stderr, independent of logger filtering;
    // I/O errors are ignored and cannot affect the physical transaction.
    use std::io::Write;
    for &(body,mode,velocity,hash) in &history {
        let _=writeln!(std::io::stderr().lock(),"root-control-attempt-history: time={:.17} body={} mode={:?} prev_dt={:.9e} actual_center_velocity={:?} curr_prev_bits_fnv64={:016x}",(*param).time,body,mode,(*param).prev_dt,velocity,hash);
    }
    for &(body,pose) in &actual {
        let authored=roots.transaction.as_ref().unwrap().root_pose(body,(*param).time).map_err(fault)?;
        let _=writeln!(std::io::stderr().lock(),"root-control-pose: time={:.17} body={} actual={:?} authored={:?}",(*param).time,body,pose,authored);
    }
    for &(body,mode,policy) in &policies {
        let _=writeln!(std::io::stderr().lock(),"root-control-binding: time={:.17} body={} mode={:?} pose_binding={:?}",(*param).time,body,mode,policy);
    }
    roots.transaction.as_mut().unwrap().apply_controls(&actual,32.0*f64::from(f32::EPSILON)*scale,1e-4).map_err(fault)?;
    roots.clear_sticky_ceiling();
    for record in &mut roots.records {record.enabled=u32::from(roots.transaction.as_ref().unwrap().active_indices().contains(&record.body));}
    if !roots.records.is_empty(){roots.targets.write(device,0,&roots.records)?;}
    for (body,mode,velocity,hash) in history {
        let _=writeln!(std::io::stderr().lock(),"root-control-history: time={:.17} body={} mode={:?} prev_dt={:.9e} actual_center_velocity={:?} curr_prev_bits_fnv64={:016x}; control changed projection mask only",(*param).time,body,mode,(*param).prev_dt,velocity,hash);
    }
    let _=writeln!(std::io::stderr().lock(),"root-control: physical boundary {} accepted modes {:?}; native position/velocity history retained",roots.transaction.as_ref().unwrap().committed_time_s,due);
    Ok(())
}

/// Supplemental whole-physical-step curve CCD. The original Newton and final
/// intersection paths already ran. This uses ONLY local shadow prop/material
/// tables, the ORIGINAL BVH/ACCD neutral kernels and their original pair filter.
/// False asks the outer advance wrapper to restore uncommitted trial state and
/// solve a smaller freshly sampled physical step. Nothing is committed here.
pub unsafe fn curve_gate<D:Device>(device:&mut D,data:&crate::data::DataSet,state:&mut super::state::SolverState,
    attempt:Option<&Attempt>,animation:Option<&super::object_motion::Certified>,
    mesh:super::contact::MeshRefs,windows:super::contact::Windows,param:*const crate::data::ParamSet)->super::scene::FatalResult<bool> {
    use crate::joint_root_motion_curve::point_envelope;
    let mut moving=false;
    if let Some(attempt)=attempt {
        let tx=state.roots.transaction.as_ref().unwrap();
        for (&body,&end) in attempt.body_indices.iter().zip(&attempt.target) {
            if tx.root_pose(body,attempt.start_s).map_err(fault)?.rotation_world_wxyz!=end.rotation_world_wxyz {moving=true;}
        }
    }
    if !moving && animation.is_none() {return Ok(true);}
    if animation.is_some() && (state.floor.host().iter().any(|f|f.kinematic)
        || state.sphere.host().iter().any(|s|s.kinematic)) {
        return Err(super::scene::Fatal::invariant(
            "PDRD_OBJECT_ANIMATION: prescribed analytic colliders lack a shared swept curve certificate"));
    }
    if state.sphere.host().iter().any(|s|s.bowl && !s.kinematic) {
        return Err(super::scene::Fatal::invariant("ROOT_MOTION_NATIVE_CAPABILITY: rotating root clipped bowl curve CCD is not installed"));
    }
    if moving && animation.is_none() {
        state.positions.download(device)?;
        state.eval_x.download(device)?;
    }
    let start=state.positions.host();let end=state.eval_x.host();
    let vertices=state.sizes.vertices;
    let list=super::scene::slice(&data.pdrd_vert_list);let rest=super::scene::slice(&data.pdrd_rest_centered);
    let mut margin=vec![0.0_f64;vertices];let mut owner=vec![None;vertices];
    let mut bodies=if moving {state.roots.records.clone()} else {Vec::new()};
    if let Some(attempt)=attempt.filter(|_| moving) {
    let tx=state.roots.transaction.as_ref().unwrap();
    for &body in &attempt.body_indices {
        let (p0,d)=tx.curve_frame(body,attempt.start_s).map_err(fault)?;
        let (p1,_)=tx.curve_frame(body,attempt.end_s).map_err(fault)?;
        let (first,count)=state.roots.spans[body as usize];
        for at in first as usize..(first+count) as usize {
            let v=list[at] as usize;owner[v]=Some(body);
            let y:[f64;3]=std::array::from_fn(|a|f64::from(rest[at][a]));
            let x0=std::array::from_fn(|a|f64::from(start[3*v+a]));let x1=std::array::from_fn(|a|f64::from(end[3*v+a]));
            let qy=crate::joint_root_motion_wire::rotate_world(d.rotation_world_wxyz,y);
            let local=std::array::from_fn(|a|d.center_world_m[a]+qy[a]);
            margin[v]=point_envelope(p0,p1,local,x0,x1).map_err(fault)?;
        }
    }
    }
    if let Some(animation)=animation {
        for (body, first, count, margins) in &animation.margins {
            bodies.push(RootTargetGpu{body:*body,enabled:1,list_start:*first,list_count:*count,..Default::default()});
            for &(vertex,value) in margins {
                margin[vertex]=value;
                owner[vertex]=Some(*body);
            }
        }
    }
    let mut anchored = Vec::new();
    if let Some(animation) = animation.filter(|a| !a.static_margins.is_empty()) {
        anchored.resize(data.prop.pdrd_body.size as usize, false);
        for (body, followers) in &animation.static_margins {
            anchored[*body as usize] = true;
            // Prescribed non-rigid IDs receive the corresponding curved
            // envelope, never rigid ownership or a collision exemption.
            for &(v, pad) in followers { margin[v] = margin[v].max(pad); }
        }
    }
    let x0=state.positions.handle();
    let x1=state.eval_x.handle();
    if sweep_curve_chords(device,data,state,mesh,windows,param,&margin,&owner,&anchored,&bodies,&[(x0,x1)])? {
        return Ok(true);
    }
    static REFINE_OBJECT_CURVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*REFINE_OBJECT_CURVE.get_or_init(|| std::env::var_os("PPF_OBJECT_MOTION_CURVE_REFINEMENT").is_some_and(|v|v=="1")) {
        return Ok(false);
    }
    // A rejected full chord is inconclusive, since its curve envelope is
    // constant over the step. Certify two synchronized half chords before
    // requesting a new Newton solve. Full-root motion keeps its existing gate.
    let Some(animation)=animation.filter(|_| attempt.is_none_or(|a| a.body_indices.is_empty())) else {
        return Ok(false);
    };
    let began=std::time::Instant::now();
    // Exposing a ReadbackBuffer handle invalidates its host mirror, including
    // when a sweep passes it to a read-only kernel.
    state.positions.download(device)?;
    state.eval_x.download(device)?;
    let Some(split)=state.object_motion.subdivide(animation,state.positions.host(),state.eval_x.host()) else {
        return Ok(false);
    };
    let staging=&mut state.roots.curve.midpoint;
    staging.size(device,split.midpoint.len(),AllocLabel("roots.curve.midpoint"))?;
    staging.write(device,0,&split.midpoint)?;
    let xm=staging.handle();
    let clear=sweep_curve_chords(device,data,state,mesh,windows,param,&split.margins,&owner,&anchored,&bodies,&[(x0,xm),(xm,x1)])?;
    super::log::mark("advance","object_curve_subdivision",began.elapsed());
    if clear { super::log::message!("PDRD_OBJECT_ANIMATION_CURVE_REFINED start={:.17e}",(*param).time); }
    Ok(clear)
}

// A material point of a mixed triangle/edge has fixed nonnegative
// barycentric weights summing to one. The chord deviation is their weighted
// sum of nodal deviations, hence bounded by the largest incident envelope.
// Keep root-only scenes and other body owners on the original closed rule.
// Ownership is checked against the *actual* PDRD map, never a first corner.
fn mixed_curve_envelope(ids:&[u32],margin:&[f64],owner:&[Option<u32>],
    anchored:&[bool],vp:&[crate::data::VertexProp])->Option<f64> {
    let first=owner[ids[0] as usize];
    if ids.iter().any(|&v|owner[v as usize]!=first) {
        // This primitive may contain welded and ordinary vertices, but
        // never borrow a different carrier's proof. Multiple anchored
        // bodies in the scene do not legalize a cross-body primitive.
        let body = ids.iter().find_map(|&v| owner[v as usize])?;
        if !anchored.get(body as usize).copied().unwrap_or(false) { return None; }
        if !ids.iter().all(|&v| {
            let i=v as usize;
            match owner[i] {
                Some(b)=>b==body && vp[i].pdrd_body_index==body+1,
                None=>vp[i].pdrd_body_index==0,
            }
        }) {return None;}
    }
    Some(ids.iter().map(|&v|margin[v as usize]).fold(0.0,f64::max))
}

unsafe fn sweep_curve_chords<D:Device>(device:&mut D,data:&crate::data::DataSet,state:&mut super::state::SolverState,
    mesh:super::contact::MeshRefs,windows:super::contact::Windows,param:*const crate::data::ParamSet,
    margin:&[f64],owner:&[Option<u32>],anchored:&[bool],bodies:&[RootTargetGpu],chords:&[(Handle,Handle)])->super::scene::FatalResult<bool> {
    use crate::joint_root_motion_curve::{inflated_offset,upward_f32};
    let mut vp=state.prop_vertex.host().to_vec();let mut fp=state.prop_face.host().to_vec();let mut ep=state.prop_edge.host().to_vec();
    let original_v=state.param_vertex.host();let original_f=state.param_face.host();let original_e=state.param_edge.host();
    let max_offset=original_v.iter().map(|p|f64::from(p.offset)).chain(original_f.iter().map(|p|f64::from(p.offset))).chain(original_e.iter().map(|p|f64::from(p.offset)))
        .chain(super::scene::slice(&data.constraint.mesh.param_arrays.vertex).iter().map(|p|f64::from(p.offset)))
        .chain(super::scene::slice(&data.constraint.mesh.param_arrays.face).iter().map(|p|f64::from(p.offset)))
        .chain(super::scene::slice(&data.constraint.mesh.param_arrays.edge).iter().map(|p|f64::from(p.offset))).fold(0.0,f64::max);
    let mut vparams=Vec::new();let mut fparams=Vec::new();let mut eparams=Vec::new();
    for (v,p) in vp.iter_mut().enumerate() {
        let mut material=*original_v.get(p.param_index as usize).ok_or_else(||fault("ROOT_MOTION_BODY_BINDING: vertex material index"))?;
        material.offset=inflated_offset(material.offset,margin[v],max_offset).map_err(fault)?;p.param_index=v as u32;vparams.push(material);
    }
    let faces=state.mesh_face.host();let edges=state.mesh_edge.host();
    for (i,p) in fp.iter_mut().enumerate() {
        let ids=&faces[3*i..3*i+3];
        let envelope=mixed_curve_envelope(ids,margin,owner,anchored,&vp)
            .ok_or_else(||super::scene::Fatal::invariant("ROOT_MOTION_BODY_BINDING: root triangle membership must be closed"))?;
        let mut material=*original_f.get(p.param_index as usize).ok_or_else(||fault("ROOT_MOTION_BODY_BINDING: face material index"))?;
        material.offset=inflated_offset(material.offset,envelope,max_offset).map_err(fault)?;p.param_index=i as u32;fparams.push(material);
    }
    for (i,p) in ep.iter_mut().enumerate() {
        let ids=&edges[2*i..2*i+2];
        let envelope=mixed_curve_envelope(ids,margin,owner,anchored,&vp)
            .ok_or_else(||super::scene::Fatal::invariant("ROOT_MOTION_BODY_BINDING: root edge membership must be closed"))?;
        let mut material=*original_e.get(p.param_index as usize).ok_or_else(||fault("ROOT_MOTION_BODY_BINDING: edge material index"))?;
        material.offset=inflated_offset(material.offset,envelope,max_offset).map_err(fault)?;p.param_index=i as u32;eparams.push(material);
    }
    fn upload<D:Device,T:ppf_cts_compute::Pod>(device:&mut D,buffer:&mut Buffer<T>,rows:&[T],label:&'static str)->Result<(),Fault> {
        buffer.size(device,rows.len(),AllocLabel(label))?;if !rows.is_empty(){buffer.write(device,0,rows)?;}Ok(())
    }
    let curve=&mut state.roots.curve;
    upload(device,&mut curve.bodies,bodies,"roots.curve.bodies")?;
    upload(device,&mut curve.vertex_prop,&vp,"roots.curve.vertex.prop")?;upload(device,&mut curve.face_prop,&fp,"roots.curve.face.prop")?;upload(device,&mut curve.edge_prop,&ep,"roots.curve.edge.prop")?;
    upload(device,&mut curve.vertex_param,&vparams,"roots.curve.vertex.param")?;upload(device,&mut curve.face_param,&fparams,"roots.curve.face.param")?;upload(device,&mut curve.edge_param,&eparams,"roots.curve.edge.param")?;
    let margins=margin.iter().copied().map(upward_f32).collect::<crate::joint_root_motion_wire::RootResult<Vec<_>>>().map_err(fault)?;
    upload(device,&mut curve.margin,&margins,"roots.curve.margin")?;
    let mut shadow=mesh;shadow.vertex_prop=curve.vertex_prop.handle();shadow.face_prop=curve.face_prop.handle();shadow.edge_prop=curve.edge_prop.handle();
    shadow.vertex_param=curve.vertex_param.handle();shadow.face_param=curve.face_param.handle();shadow.edge_param=curve.edge_param.handle();
    // Keep the incoming topology certificate. Shadow materials change the
    // query bounds, but a standalone visitor excludes certified face-adjacent
    // edges before consulting either primitive's property or material.
    // The line search still checks the exact trees, CSR extent and backend entry.
    let mut curve_param=std::ptr::read(param);curve_param.line_search_max_t=1.0;
    let count=data.pdrd_vert_list.size;
    curve.refused.size(device,count as usize,AllocLabel("roots.curve.analytic.refused"))?;
    for (chord, &(x0,x1)) in chords.iter().enumerate() {
        if !(*param).disable_contact {
            let contact=state.contact.as_mut().ok_or_else(||super::scene::Fatal::invariant("ROOT_MOTION_NATIVE_CAPABILITY: curve contact layer absent"))?;
            contact.refresh_leaves(device,data,shadow,x0,x1,1.0,windows)?;
            let capture = state.escape.cut_capture(
                state.rigid.n_cloth, data.constraint.mesh.vertex.size != 0,
            );
            let filter=contact.line_search_with_cuts(device,data,shadow,&curve_param,x0,x1,windows,capture)?;
            if filter.overlapping_start().is_some() || filter.time_of_impact()<1.0 {
                if state.escape.local.enabled && filter.overlapping_start().is_none() {
                    if let Some(query)=contact.curve_reject_query(device,filter.time_of_impact())? {
                        state.escape.local.curve_witness=super::escape_witness::primitive(
                            device,contact,capture,data,&curve_param,x0,x1,shadow,windows,query,filter.time_of_impact())?;
                    }
                }
                if state.escape.rigid_enabled() && (data.constraint.mesh.vertex.size==0
                    || (capture==super::contact::CutCapture::Primitive && filter.overlapping_start().is_none())) {
                    state.escape.candidate=None;
                    // Standalone point-edge sweeps store an edge slot in the
                    // second field. Only decode vertex/vertex records here.
                    if let Some(hit)=filter.overlapping_start().filter(|hit|
                        matches!(hit.kind,"point-triangle"|"point-point"|"edge-edge")) {
                        if let (Some(a),Some(b))=(vp.get(hit.elements.0 as usize),vp.get(hit.elements.1 as usize)) {
                            if let (Some(a),Some(b))=(a.pdrd_body_index.checked_sub(1),b.pdrd_body_index.checked_sub(1)) {
                                state.escape.observe((a,b),"curve_overlap",filter.time_of_impact());
                            }
                        }
                    } else if let Some(pair)=super::escape_witness::rigid_limit(
                        device,contact,data,&curve_param,x0,x1,shadow,windows,
                        filter.time_of_impact(),capture,&vp)? {
                        let cause=if capture!=super::contact::CutCapture::Disabled {"curve_native"} else {"curve_replay"};
                        state.escape.observe(pair,cause,filter.time_of_impact());
                    }
                }
                if curve_reject_probe_enabled() {
                    let overlap = filter.overlapping_start();
                    // A collider sweep reuses these record types with a separate
                    // index space, so its pair cannot be mapped by these props.
                    let body_pair = overlap.filter(|_| data.constraint.mesh.vertex.size == 0)
                        .and_then(|hit| Some((
                            vp.get(hit.elements.0 as usize)?.pdrd_body_index,
                            vp.get(hit.elements.1 as usize)?.pdrd_body_index,
                        )));
                    let query = contact.curve_reject_query(device, filter.time_of_impact());
                    let query_owner = query.as_ref().ok().and_then(|entry| {
                        let (kind, slot) = (*entry)?;
                        let vertex = match kind {
                            "vertex-space" if data.constraint.mesh.vertex.size == 0 => slot,
                            "edge-space" => *edges.get(2 * slot)? as usize,
                            _ => return None,
                        };
                        Some((vp.get(vertex)?.pdrd_body_index, *owner.get(vertex)?))
                    });
                    let straight = curve_straight_contact_probe(
                        &mut curve.reject_probe, device, data, mesh, windows, &curve_param, x0, x1,
                    );
                    super::log::message!(
                        "PPF_CURVE_REJECT_PROBE start={:.17e} dt={:.9e} chord={}/{} branch=mesh toi={:.9e} overlap={:?} pdrd_bodies_1based={:?} query={:?} query_owner_1based_and_curve_body_0based={:?} straight_mesh={:?}",
                        curve_param.time, curve_param.dt, chord + 1, chords.len(), filter.time_of_impact(),
                        overlap, body_pair, query, query_owner, straight,
                    );
                }
                return Ok(false);
            }
        }
        let args=super::kernels::RootCurveAnalyticArgs {targets:curve.bodies.handle(),list:state.rigid_staged.vert_list.handle(),x0,x1,margin:curve.margin.handle(),
            spheres:state.sphere.handle(),sphere_count:state.sphere.len() as u32,floors:state.floor.handle(),floor_count:state.floor.len() as u32,
            refused:curve.refused.handle(),roots:bodies.len() as u32,vertices:state.sizes.vertices as u32,count,seam_arena_count:0};
        device.launch("roots.curve.analytic",&args,count)?;
        curve.refused.download(device)?;
        if let Some(index) = curve.refused.host().iter().position(|&r| r != 0) {
            if curve_reject_probe_enabled() {
                let vertex = super::scene::slice(&data.pdrd_vert_list)[index] as usize;
                super::log::message!(
                    "PPF_CURVE_REJECT_PROBE start={:.17e} dt={:.9e} chord={}/{} branch=analytic vertex={} pdrd_body_1based={:?} margin={:?} active_floor_count={} active_sphere_count={}",
                    curve_param.time, curve_param.dt, chord + 1, chords.len(), vertex,
                    vp.get(vertex).map(|p| p.pdrd_body_index), margin.get(vertex),
                    state.floor.host().iter().filter(|f| !f.kinematic).count(),
                    state.sphere.host().iter().filter(|s| !s.kinematic).count(),
                );
            }
            return Ok(false);
        }
    }
    Ok(true)
}

fn curve_reject_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PPF_OBJECT_MOTION_CURVE_REJECT_PROBE")
        .is_some_and(|value| value == "1"))
}

/// Reuse the solved endpoints and original mesh materials in a separate
/// contact instance. The probe owns its BVHs, reduction, and overlap scratch.
/// Its result only enters the diagnostic log.
unsafe fn curve_straight_contact_probe<D: Device>(
    scratch: &mut Option<Box<super::contact::Contact>>,
    device: &mut D,
    data: &crate::data::DataSet,
    mesh: super::contact::MeshRefs,
    windows: super::contact::Windows,
    param: &crate::data::ParamSet,
    x0: Handle,
    x1: Handle,
) -> super::scene::FatalResult<super::ccd::Filter> {
    if scratch.is_none() {
        let mut contact = Box::new(super::contact::Contact::allocate(device, data)?);
        contact.rebuild_trees(device, data, mesh, x0, windows)?;
        *scratch = Some(contact);
    }
    let contact = scratch.as_mut().unwrap();
    contact.refresh_leaves(device, data, mesh, x0, x1, 1.0, windows)?;
    contact.line_search(device, data, mesh, param, x0, x1, windows)
}

impl Roots {
    pub unsafe fn controlled_retract<D:Device>(&self,device:&mut D,state:Handle,dtheta:Handle,running:Handle,fraction:f32)->Result<(),Fault> {
        if self.records.is_empty(){return Ok(());}
        let args=super::kernels::RootControlledRetractArgs{targets:self.targets.handle(),state,dtheta,running,bodies:self.spans.len() as u32,fraction,count:self.records.len() as u32,seam_arena_count:0};
        device.launch("roots.controlled_retract",&args,self.records.len() as u32)?;Ok(())
    }

    /// Build a rigidify target equal to `eval_x` on every non-root vertex and
    /// `anchor + c + R_running * rest_centered` on every enabled controlled root
    /// body, matching `pdrd_rigidify_centroid_row` + `pdrd_rigidify_write_row`.
    /// Returns the saved `(body, R_running)` pairs for all enabled roots.
    pub(super) unsafe fn build_controlled_rigid_target<D: Device>(
        &self,
        device: &mut D,
        data: &crate::data::DataSet,
        eval_x: &mut ppf_cts_compute::ReadbackBuffer<f32>,
        running_rotation: &Buffer<f32>,
        rigid_target: &mut ppf_cts_compute::ReadbackBuffer<f32>,
    ) -> Result<Vec<(u32, [f32; 9])>, Fault> {
        let mut saved = Vec::new();
        let active_roots: Vec<u32> = self
            .records
            .iter()
            .filter(|r| r.enabled == 1)
            .map(|r| r.body)
            .collect();
        if active_roots.is_empty() {
            return Ok(saved);
        }
        eval_x.download(device)?;
        let mut out = eval_x.host().to_vec();
        let list = super::scene::slice(&data.pdrd_vert_list);
        let rest = super::scene::slice(&data.pdrd_rest_centered);
        for body in active_roots {
            let mut rot = [0.0f32; 9];
            running_rotation.read(device, 9 * body as usize, &mut rot)?;
            saved.push((body, rot));
            let (start, count) = self.spans[body as usize];
            if count == 0 {
                continue;
            }
            let s = start as usize;
            let e = s + count as usize;
            let v0 = list[s] as usize;
            let anchor = [out[3 * v0], out[3 * v0 + 1], out[3 * v0 + 2]];
            let mut sum = [0.0f32; 3];
            for j in s..e {
                let v = list[j] as usize;
                sum[0] += out[3 * v] - anchor[0];
                sum[1] += out[3 * v + 1] - anchor[1];
                sum[2] += out[3 * v + 2] - anchor[2];
            }
            let inv = 1.0f32 / (count as f32);
            let c = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            for j in s..e {
                let v = list[j] as usize;
                let y = rest[j];
                let ry0 = rot[0] * y[0] + rot[3] * y[1] + rot[6] * y[2];
                let ry1 = rot[1] * y[0] + rot[4] * y[1] + rot[7] * y[2];
                let ry2 = rot[2] * y[0] + rot[5] * y[1] + rot[8] * y[2];
                out[3 * v] = anchor[0] + (c[0] + ry0);
                out[3 * v + 1] = anchor[1] + (c[1] + ry1);
                out[3 * v + 2] = anchor[2] + (c[2] + ry2);
            }
        }
        rigid_target.seed(device, &out)?;
        Ok(saved)
    }

    /// On `final_step`, build a rigidify target equal to `eval_x` on every
    /// non-root vertex and equal to the exact authored `attempt.target` pose
    /// `center + R_target * rest_centered` on every active controlled root.
    /// Returns `(prior_rotations, target_rotations)` for all enabled roots.
    pub(super) unsafe fn build_controlled_endpoint_target<D: Device>(
        &self,
        device: &mut D,
        data: &crate::data::DataSet,
        attempt: &Attempt,
        eval_x: &mut ppf_cts_compute::ReadbackBuffer<f32>,
        running_rotation: &Buffer<f32>,
        rigid_target: &mut ppf_cts_compute::ReadbackBuffer<f32>,
    ) -> Result<(Vec<(u32, [f32; 9])>, Vec<(u32, [f32; 9])>), Fault> {
        let mut prior = Vec::new();
        let mut target_rots = Vec::new();
        if attempt.body_indices.is_empty() || attempt.body_indices.len() != attempt.target.len() {
            return Ok((prior, target_rots));
        }
        eval_x.download(device)?;
        let mut out = eval_x.host().to_vec();
        let list = super::scene::slice(&data.pdrd_vert_list);
        let rest = super::scene::slice(&data.pdrd_rest_centered);
        for (&body, &pose) in attempt.body_indices.iter().zip(&attempt.target) {
            let Some(rec) = self.records.iter().find(|r| r.body == body && r.enabled == 1) else {
                continue;
            };
            let mut prev_rot = [0.0f32; 9];
            running_rotation.read(device, 9 * body as usize, &mut prev_rot)?;
            prior.push((body, prev_rot));
            target_rots.push((body, rec.rotation));
            let (start, count) = self.spans[body as usize];
            if count == 0 {
                continue;
            }
            let s = start as usize;
            let e = s + count as usize;
            for j in s..e {
                let v = list[j] as usize;
                let rotated = crate::joint_root_motion_wire::rotate_world(
                    pose.rotation_world_wxyz,
                    std::array::from_fn(|a| f64::from(rest[j][a])),
                );
                for a in 0..3 {
                    out[3 * v + a] = (pose.center_world_m[a] + rotated[a]) as f32;
                }
            }
        }
        if !prior.is_empty() {
            rigid_target.seed(device, &out)?;
        }
        Ok((prior, target_rots))
    }

    /// Build a rigidify target equal to `eval_x` everywhere except for one
    /// active controlled root body moved to its exact authored `pose`.
    pub(super) unsafe fn build_single_controlled_endpoint_target<D: Device>(
        &self,
        device: &mut D,
        data: &crate::data::DataSet,
        body: u32,
        pose: RootPose,
        eval_x: &mut ppf_cts_compute::ReadbackBuffer<f32>,
        rigid_target: &mut ppf_cts_compute::ReadbackBuffer<f32>,
    ) -> Result<Option<[f32; 9]>, Fault> {
        let Some(rec) = self.records.iter().find(|r| r.body == body && r.enabled == 1) else {
            return Ok(None);
        };
        let (start, count) = self.spans[body as usize];
        if count == 0 {
            return Ok(None);
        }
        eval_x.download(device)?;
        let mut out = eval_x.host().to_vec();
        let list = super::scene::slice(&data.pdrd_vert_list);
        let rest = super::scene::slice(&data.pdrd_rest_centered);
        let s = start as usize;
        let e = s + count as usize;
        let mut moved = false;
        for j in s..e {
            let v = list[j] as usize;
            let rotated = crate::joint_root_motion_wire::rotate_world(
                pose.rotation_world_wxyz,
                std::array::from_fn(|a| f64::from(rest[j][a])),
            );
            for a in 0..3 {
                let target_val = (pose.center_world_m[a] + rotated[a]) as f32;
                if out[3 * v + a].to_bits() != target_val.to_bits() {
                    out[3 * v + a] = target_val;
                    moved = true;
                }
            }
        }
        if !moved {
            return Ok(None);
        }
        rigid_target.seed(device, &out)?;
        Ok(Some(rec.rotation))
    }

    /// Build a full-scene candidate equal to `eval_x` everywhere except on one
    /// blocked controlled root and its spatially nearby free PDRD bodies
    /// (AABB within `pad_m`), advancing both together along the remaining
    /// coupled Newton step `-(1 - toi) * toi_recale * dx` so a distant fast
    /// body cannot clip their coupled step below 0.5 f32 ULP.
    pub(super) unsafe fn build_local_coupled_root_target<D: Device>(
        &self,
        device: &mut D,
        data: &crate::data::DataSet,
        blocked_body: u32,
        dx_host: &[f32],
        remaining_scale: f32,
        pad_m: f32,
        eval_x: &mut ppf_cts_compute::ReadbackBuffer<f32>,
        rigid_target: &mut ppf_cts_compute::ReadbackBuffer<f32>,
    ) -> Result<bool, Fault> {
        if !remaining_scale.is_finite() || remaining_scale <= 0.0 {
            return Ok(false);
        }
        let (r_start, r_count) = match self.spans.get(blocked_body as usize).copied() {
            Some(span) if span.1 > 0 => span,
            _ => return Ok(false),
        };
        eval_x.download(device)?;
        let cur = eval_x.host();
        if dx_host.len() != cur.len() {
            return Ok(false);
        }
        let list = super::scene::slice(&data.pdrd_vert_list);
        let body_props = super::scene::slice(&data.prop.pdrd_body);
        let vertex_props = super::scene::slice(&data.prop.vertex);
        let rs = r_start as usize;
        let re = rs + r_count as usize;
        let mut r_lo = [f32::INFINITY; 3];
        let mut r_hi = [f32::NEG_INFINITY; 3];
        for j in rs..re {
            let v = list[j] as usize;
            for a in 0..3 {
                let p = cur[3 * v + a];
                r_lo[a] = r_lo[a].min(p);
                r_hi[a] = r_hi[a].max(p);
            }
        }
        for a in 0..3 {
            r_lo[a] -= pad_m;
            r_hi[a] += pad_m;
        }
        let mut out = cur.to_vec();
        let mut moved = false;
        let mut apply_body = |b: u32| {
            let (s, c) = self.spans[b as usize];
            if c == 0 {
                return;
            }
            let s = s as usize;
            let e = s + c as usize;
            for j in s..e {
                let v = list[j] as usize;
                for a in 0..3 {
                    let d = dx_host[3 * v + a];
                    if !d.is_finite() {
                        continue;
                    }
                    let next = cur[3 * v + a] - remaining_scale * d;
                    if next.is_finite() && next.to_bits() != out[3 * v + a].to_bits() {
                        out[3 * v + a] = next;
                        moved = true;
                    }
                }
            }
        };
        apply_body(blocked_body);
        for (b_idx, &(s, c)) in self.spans.iter().enumerate() {
            let b = b_idx as u32;
            if c == 0 || b == blocked_body {
                continue;
            }
            if self.records.iter().any(|r| r.body == b && r.enabled == 1) {
                continue;
            }
            if !body_props.get(b_idx).is_some_and(|p| p.joint_mode == 0) {
                continue;
            }
            let s = s as usize;
            let e = s + c as usize;
            let mut b_lo = [f32::INFINITY; 3];
            let mut b_hi = [f32::NEG_INFINITY; 3];
            let mut has_pin = false;
            for j in s..e {
                let v = list[j] as usize;
                if vertex_props.get(v).is_some_and(|vp| vp.fix_index > 0 || vp.pull_index > 0) {
                    has_pin = true;
                    break;
                }
                for a in 0..3 {
                    let p = cur[3 * v + a];
                    b_lo[a] = b_lo[a].min(p);
                    b_hi[a] = b_hi[a].max(p);
                }
            }
            if has_pin {
                continue;
            }
            if b_lo[0] <= r_hi[0] && r_lo[0] <= b_hi[0]
                && b_lo[1] <= r_hi[1] && r_lo[1] <= b_hi[1]
                && b_lo[2] <= r_hi[2] && r_lo[2] <= b_hi[2]
            {
                apply_body(b);
            }
        }
        if !moved {
            return Ok(false);
        }
        rigid_target.seed(device, &out)?;
        Ok(true)
    }

    /// Build a full-scene candidate that moves one blocked controlled root to
    /// its exact authored `pose` and rigidly co-moves a tight BFS cluster of
    /// immediately adjacent free PDRD bodies by the root's exact rigid delta
    /// `(R_delta, c_tgt - R_delta * c_cur)` plus an optional micro gap-opening
    /// translation along the root's local displacement direction so f32
    /// rounding cannot close a sub-ULP contact gap. Every candidate is still
    /// gated by full-scene CCD and certified rounded acceptance.
    pub(super) unsafe fn build_local_carry_root_target<D: Device>(
        &self,
        device: &mut D,
        data: &crate::data::DataSet,
        blocked_body: u32,
        pose: RootPose,
        pad_m: f32,
        max_hops: usize,
        open_ulps: f64,
        eval_x: &mut ppf_cts_compute::ReadbackBuffer<f32>,
        rigid_target: &mut ppf_cts_compute::ReadbackBuffer<f32>,
    ) -> Result<Option<[f32; 9]>, Fault> {
        const MAX_CARRY_DISP_M: f64 = 0.01;
        const MAX_CARRY_BODIES: usize = 16;
        let Some(rec) = self.records.iter().find(|r| r.body == blocked_body && r.enabled == 1) else {
            return Ok(None);
        };
        let (r_start, r_count) = match self.spans.get(blocked_body as usize).copied() {
            Some(span) if span.1 > 0 => span,
            _ => return Ok(None),
        };
        if !pad_m.is_finite() || pad_m < 0.0 || max_hops == 0 {
            return Ok(None);
        }
        eval_x.download(device)?;
        let cur = eval_x.host();
        let list = super::scene::slice(&data.pdrd_vert_list);
        let rest = super::scene::slice(&data.pdrd_rest_centered);
        let body_props = super::scene::slice(&data.prop.pdrd_body);
        let vertex_props = super::scene::slice(&data.prop.vertex);
        let geometry_rest = root_geometry::rest_vectors(rest);
        let Ok(geometry) = root_geometry::fit_body(
            cur,
            &geometry_rest,
            list,
            blocked_body,
            r_start,
            r_count,
            1.0,
            |v| vertex_props.get(v as usize).map(|p| p.pdrd_body_index),
        ) else {
            return Ok(None);
        };
        let c_cur = nalgebra::Vector3::from(geometry.center);
        let c_tgt = nalgebra::Vector3::from(pose.center_world_m);
        if !c_cur.iter().all(|v| v.is_finite()) || !c_tgt.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let q_cur_raw = nalgebra::Quaternion::new(
            geometry.quaternion[0],
            geometry.quaternion[1],
            geometry.quaternion[2],
            geometry.quaternion[3],
        );
        let q_tgt_raw = nalgebra::Quaternion::new(
            pose.rotation_world_wxyz[0],
            pose.rotation_world_wxyz[1],
            pose.rotation_world_wxyz[2],
            pose.rotation_world_wxyz[3],
        );
        let Some(q_cur) = nalgebra::UnitQuaternion::try_new(q_cur_raw, 1e-12) else {
            return Ok(None);
        };
        let Some(q_tgt) = nalgebra::UnitQuaternion::try_new(q_tgt_raw, 1e-12) else {
            return Ok(None);
        };
        let r_delta = (q_tgt * q_cur.inverse()).to_rotation_matrix().into_inner();
        if !r_delta.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }

        let rs = r_start as usize;
        let re = rs + r_count as usize;
        let mut r_lo = [f32::INFINITY; 3];
        let mut r_hi = [f32::NEG_INFINITY; 3];
        let mut delta_max = 0.0_f64;
        let mut world_scale = 1.0_f64;
        let mut mean_disp = nalgebra::Vector3::zeros();
        let mut max_disp_vec = nalgebra::Vector3::zeros();
        let mut out = cur.to_vec();
        let mut root_moved = false;
        for j in rs..re {
            let v = list[j] as usize;
            let rotated = crate::joint_root_motion_wire::rotate_world(
                pose.rotation_world_wxyz,
                std::array::from_fn(|a| f64::from(rest[j][a])),
            );
            let mut disp = nalgebra::Vector3::zeros();
            for a in 0..3 {
                let p_cur = f64::from(cur[3 * v + a]);
                let p_tgt = pose.center_world_m[a] + rotated[a];
                if !p_cur.is_finite() || !p_tgt.is_finite() {
                    return Ok(None);
                }
                disp[a] = p_tgt - p_cur;
                world_scale = world_scale.max(p_cur.abs()).max(p_tgt.abs());
                let p_tgt_f32 = p_tgt as f32;
                if p_tgt_f32.to_bits() != out[3 * v + a].to_bits() {
                    out[3 * v + a] = p_tgt_f32;
                    root_moved = true;
                }
                r_lo[a] = r_lo[a].min(cur[3 * v + a]).min(p_tgt_f32);
                r_hi[a] = r_hi[a].max(cur[3 * v + a]).max(p_tgt_f32);
            }
            let dnorm = disp.norm();
            if dnorm > delta_max {
                delta_max = dnorm;
                max_disp_vec = disp;
            }
            mean_disp += disp;
        }
        if !root_moved || !delta_max.is_finite() || delta_max <= 0.0 || delta_max > MAX_CARRY_DISP_M {
            return Ok(None);
        }
        mean_disp /= f64::from(r_count);

        // Precompute AABBs of eligible pure-free, unpinned PDRD bodies.
        let mut candidates: Vec<(u32, [f32; 3], [f32; 3])> = Vec::new();
        for (b_idx, &(s, c)) in self.spans.iter().enumerate() {
            let b = b_idx as u32;
            if c == 0 || b == blocked_body {
                continue;
            }
            if self.records.iter().any(|r| r.body == b && r.enabled == 1) {
                continue;
            }
            if !body_props.get(b_idx).is_some_and(|p| p.joint_mode == 0) {
                continue;
            }
            let s = s as usize;
            let e = s + c as usize;
            let mut b_lo = [f32::INFINITY; 3];
            let mut b_hi = [f32::NEG_INFINITY; 3];
            let mut has_pin = false;
            for j in s..e {
                let v = list[j] as usize;
                if vertex_props.get(v).is_some_and(|vp| vp.fix_index > 0 || vp.pull_index > 0) {
                    has_pin = true;
                    break;
                }
                for a in 0..3 {
                    let p = cur[3 * v + a];
                    b_lo[a] = b_lo[a].min(p);
                    b_hi[a] = b_hi[a].max(p);
                }
            }
            if !has_pin {
                candidates.push((b, b_lo, b_hi));
            }
        }

        let overlaps_padded = |a_lo: [f32; 3], a_hi: [f32; 3], b_lo: [f32; 3], b_hi: [f32; 3]| {
            b_lo[0] <= a_hi[0] + pad_m && a_lo[0] - pad_m <= b_hi[0]
                && b_lo[1] <= a_hi[1] + pad_m && a_lo[1] - pad_m <= b_hi[1]
                && b_lo[2] <= a_hi[2] + pad_m && a_lo[2] - pad_m <= b_hi[2]
        };

        let mut visited = vec![false; candidates.len()];
        let mut carried: Vec<u32> = Vec::new();
        let mut frontier: Vec<([f32; 3], [f32; 3])> = vec![(r_lo, r_hi)];
        for _hop in 0..max_hops {
            let mut next_frontier = Vec::new();
            for (idx, &(b, b_lo, b_hi)) in candidates.iter().enumerate() {
                if visited[idx] {
                    continue;
                }
                if frontier.iter().any(|&(f_lo, f_hi)| overlaps_padded(f_lo, f_hi, b_lo, b_hi)) {
                    visited[idx] = true;
                    carried.push(b);
                    next_frontier.push((b_lo, b_hi));
                    if carried.len() >= MAX_CARRY_BODIES {
                        break;
                    }
                }
            }
            if next_frontier.is_empty() || carried.len() >= MAX_CARRY_BODIES {
                break;
            }
            frontier = next_frontier;
        }
        if carried.is_empty() {
            return Ok(None);
        }

        let nudge = compute_carry_gap_nudge(mean_disp, max_disp_vec, delta_max, world_scale, open_ulps);
        for b in carried {
            let (s, c) = self.spans[b as usize];
            let s = s as usize;
            let e = s + c as usize;
            for j in s..e {
                let v = list[j] as usize;
                let p = nalgebra::Vector3::new(
                    f64::from(cur[3 * v]),
                    f64::from(cur[3 * v + 1]),
                    f64::from(cur[3 * v + 2]),
                );
                let p_new = c_tgt + r_delta * (p - c_cur) + nudge;
                if !p_new.iter().all(|x| x.is_finite()) {
                    return Ok(None);
                }
                for a in 0..3 {
                    out[3 * v + a] = p_new[a] as f32;
                }
            }
        }
        rigid_target.seed(device, &out)?;
        Ok(Some(rec.rotation))
    }

    pub(super) unsafe fn restore_running_rotations<D: Device>(
        device: &mut D,
        running_rotation: &mut Buffer<f32>,
        saved: &[(u32, [f32; 9])],
    ) -> Result<(), Fault> {
        for &(body, rot) in saved {
            running_rotation.write(device, 9 * body as usize, &rot)?;
        }
        Ok(())
    }
}

fn compute_carry_gap_nudge(
    mean_disp: nalgebra::Vector3<f64>,
    max_disp_vec: nalgebra::Vector3<f64>,
    delta_max: f64,
    world_scale: f64,
    open_ulps: f64,
) -> nalgebra::Vector3<f64> {
    if !open_ulps.is_finite() || open_ulps <= 0.0 || !world_scale.is_finite() || world_scale <= 0.0 {
        return nalgebra::Vector3::zeros();
    }
    let dir_src = if mean_disp.norm() >= 0.25 * delta_max {
        mean_disp
    } else {
        max_disp_vec
    };
    let nrm = dir_src.norm();
    if !nrm.is_finite() || nrm <= 1e-12 {
        return nalgebra::Vector3::zeros();
    }
    dir_src * (open_ulps * f64::from(f32::EPSILON) * world_scale / nrm)
}

#[cfg(test)]
#[test]
fn carry_gap_nudge_opens_along_motion_and_respects_zero() {
    let mean = nalgebra::Vector3::new(0.0, -2.5e-5, 0.0);
    let maxv = nalgebra::Vector3::new(-1.0e-5, -2.5e-5, 0.0);
    let zero = compute_carry_gap_nudge(mean, maxv, 2.7e-5, 10.6, 0.0);
    assert_eq!(zero, nalgebra::Vector3::zeros());
    let nudge = compute_carry_gap_nudge(mean, maxv, 2.7e-5, 10.6, 4.0);
    assert!(nudge.y < 0.0);
    assert!((nudge.norm() - 4.0 * f64::from(f32::EPSILON) * 10.6).abs() < 1e-12);
    // Pure rotation (zero mean displacement) falls back to max vertex displacement direction.
    let rot_nudge = compute_carry_gap_nudge(
        nalgebra::Vector3::zeros(),
        nalgebra::Vector3::new(3.0e-5, 4.0e-5, 0.0),
        5.0e-5,
        10.0,
        4.0,
    );
    assert!(rot_nudge.x > 0.0 && rot_nudge.y > 0.0);
    assert!((rot_nudge.norm() - 4.0 * f64::from(f32::EPSILON) * 10.0).abs() < 1e-12);
}

#[cfg(test)]
#[test]
fn mixed_static_curve_envelope_needs_proven_owners_and_is_permutation_invariant() {
    use crate::data::VertexProp;
    let mut vertices=[VertexProp::default();3];
    vertices[0].pdrd_body_index=1;
    vertices[2].pdrd_body_index=1;
    let owner=[Some(0),None,Some(0)];
    let pads=[0.0003,0.0008,0.0001];
    for f in [[0,1,2],[1,2,0],[2,0,1],[2,1,0]] {
        assert_eq!(mixed_curve_envelope(&f,&pads,&owner,&[true],&vertices),Some(0.0008));
        assert_eq!(mixed_curve_envelope(&f,&pads,&owner,&[],&vertices),None);
        assert_eq!(mixed_curve_envelope(&f,&pads,&owner,&[false,true],&vertices),None);
    }
    assert_eq!(mixed_curve_envelope(&[1,0],&pads,&owner,&[true],&vertices),Some(0.0008));
    assert_eq!(mixed_curve_envelope(&[2,0],&pads,&owner,&[],&vertices),Some(0.0003));
    vertices[1].pdrd_body_index=2;
    assert_eq!(mixed_curve_envelope(&[0,1,2],&pads,&owner,&[true],&vertices),None);
    assert_eq!(mixed_curve_envelope(&[0,1],&pads,&[Some(0),Some(1)],&[true,true],&vertices),None);
    // A second independently anchored rigid plate is valid, in any corner
    // order. The first carrier must not authorize the second by accident.
    vertices[0].pdrd_body_index=2;
    vertices[1].pdrd_body_index=0;
    vertices[2].pdrd_body_index=2;
    let owner=[Some(1),None,Some(1)];
    for f in [[0,1,2],[1,2,0],[2,0,1],[2,1,0]] {
        assert_eq!(mixed_curve_envelope(&f,&pads,&owner,&[false,true],&vertices),Some(0.0008));
        assert_eq!(mixed_curve_envelope(&f,&pads,&owner,&[true,true],&vertices),Some(0.0008));
        assert_eq!(mixed_curve_envelope(&f,&pads,&owner,&[true,false],&vertices),None);
    }
    vertices[2].pdrd_body_index=1;
    assert_eq!(mixed_curve_envelope(&[0,1,2],&pads,&[Some(1),None,Some(0)],&[true,true],&vertices),None);
}
