// Fork modification: changed from the upstream baseline.
// File: crates/ppf-cts-solver/src/driver/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
//! The CPU backend: a Rust implementation of the 19-symbol backend surface.
//!
//! This module is selected by the `cpu` cargo feature, which makes `build.rs`
//! compile no C++ library at all. It supplies the same `extern "C"` symbols the
//! CUDA library exports, with `#[no_mangle]`, so the unconditional `extern "C"`
//! blocks in `backend.rs`, `main.rs` and `status_writer.rs` resolve here instead
//! and not one of their call sites moves. That property is the reason the
//! backend seam is worth keeping exactly where it is.
//!
//! # What this backend currently does
//!
//! It steps solids (tets), the SHELL MEMBRANE and SHELL BENDING, the ROD
//! STRETCH and ROD BENDING, STRAIN LIMITING on both shell faces and rods, and
//! SELF-CONTACT between meshes, under implicit Euler with projected Newton and
//! a block-Jacobi PCG, with exact Dirichlet pins, soft pull pins, the air
//! damper and the isotropic drag. All four shell material models are
//! assembled; the shell hinge carries its directional stiffness and both
//! bending terms carry their lagged Rayleigh damping; both strain limiters
//! carry their barrier AND the time of impact that truncates a step, which is
//! what makes an authored limit a bound rather than a discouragement. Every
//! other scene class is refused BY NAME AND BY COUNT at `initialize()`, and an
//! element class is several capabilities rather than one: a shell face's
//! inflate pressure keeps an entry of its own.
//!
//! The refusal is not a placeholder that will be forgotten: plan Decision 3
//! makes a named refusal the second of the two conditions that define
//! completeness, and the reason it is written first is that a backend which
//! quietly ran a scene it cannot solve would write a full run of plausible
//! frames with nothing in the output to say so. Each subsystem deletes exactly
//! the refusal it implements, in the commit that implements it.
//!
//! CONTACT IS LIVE, AND IT LANDED AS THREE PIECES AT ONCE. Non-penetration is
//! enforced structurally by the ACCD CCD-filtered line search plus
//! `check_intersection`, NOT by the barrier, which is a cubic energy finite at
//! the surface. A build carrying the barrier and only one of the other two
//! would COMPLETE and exit 0 while surfaces passed through each other, which is
//! the one outcome worse than a blanket refusal, so the refusal came off only
//! when all three were live together. `super::contact` holds them.
//!
//! Geometry that is not part of the solved namespace has the same shape and the
//! same rule. `super::collider` holds the analytic sphere and floor, which need
//! no hierarchy and so are assembled outside the `disable-contact` gate;
//! `super::contact` holds the rest-pose static collision mesh, whose three pair
//! types are assembled, swept and scanned beside the self-contact ones.
//!
//! `super::assemble::stitch` holds the cross-stitch, whose six-slot
//! barycentric spring lands in the fixed matrix between the elastic layers and
//! the `tmp_fixed` snapshot.
//!
//! What contact still refuses is refused BY ITS OWN NAME rather than by one
//! blanket entry: the SAND grain angular degree of freedom keeps a refusal.
//!
//! # Two gates, one function
//!
//! `refusal::scene_refusals` is called at `initialize()` AND again at the top of
//! every `advance()`. The second call is not redundancy for its own sake: the
//! host rebuilds the pin constraint from the schedule every step, so a scene can
//! gain a torque group at t = 2 that a gate running only at t = 0 never saw.
//! Sharing one function is what makes it impossible for the gate and the driver
//! to disagree about which scenes are steppable.
//!
//! `refusal::material_defects` is a THIRD gate and runs only at `initialize()`,
//! which is not an oversight: it reads the scene's material table, and a
//! material is fixed when the scene is built, so a second call would ask a
//! question whose answer cannot have changed. It is reported apart from the
//! refusals because it names a defect in the scene rather than a capability
//! this backend lacks.
//!
//! # The surface is honest even where the solver is absent
//!
//! A refusal covers the SOLVE. It does not cover the entry points the host
//! calls around a solve, and those are the dangerous ones, because an empty
//! body there returns success: a pin that never moves, a keyframe that is
//! dropped, a position gather that hands back zeros, a collision window that
//! never closes. Each of those produces a full run of plausible frames with
//! nothing in the output to say so, which is the one failure mode this backend
//! exists to make impossible. They are therefore implemented here whether or
//! not the driver that would consume them exists yet.
//!
//! # The fatal vocabulary this backend uses
//!
//! `crates/ppf-cts-formats/src/status/mod.rs` defines the codes; a run that
//! stamps the same one for everything tells a reader nothing. What each means
//! here, and where it can come from:
//!
//! | code | meaning here | live today |
//! |---|---|---|
//! | 1 `INIT_INTERSECTION` | an intersection found at `initialize()` | yes: the scan over the previous and the current positions, and no other path may borrow this code |
//! | 2 `OOM` | an allocation this backend could not make | yes: the collision-window table, and every driver buffer, which is sized at `initialize()` through `try_reserve` so a scene too large for the machine is a named refusal rather than a process abort |
//! | 3 `CUDA_DRIVER` | never applies: there is no driver | no, and never |
//! | 4 `SOLVER_INVARIANT` | a host-side contract violated before any kernel ran | yes |
//! | 5 `DEVICE_ASSERT` | an index a kernel range was about to dereference | yes: a constraint's vertex index, a tet's vertex or material index, and the vertex-face adjacency, all checked before the range that would read them |
//! | 6 `WATCHDOG_TIMEOUT`, 7 `ARCH_UNSUPPORTED` | GPU-only conditions | no |
//!
//! Code 1 having no site is stated rather than filled: taking it for a nearby
//! failure would make the one code that means "this scene starts already
//! penetrating" mean something else, and that is the code the penetration gate
//! reports through.

use std::ffi::{c_char, CStr};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Mutex;

use crate::data::{
    Constraint, DataSet, IntersectionRecord, MaterialParamUpdate, ParamSet, RestShapeUpdate,
    StepResult,
};

mod assemble;
#[cfg(feature = "cuda")]
mod cuda_shell_order;
mod shell_pressure_caps;
pub(crate) mod phase;
// EVERY `rust` ENTRY RENDERING, COMPILED. `kernels` includes the ones this
// driver dispatches; this module includes all of them, so a rendering nothing
// dispatches is still read by rustc. Nothing here is dispatchable and nothing
// constructs a record; read its own comment for what that buys and what it
// deliberately does not.
mod generated_entries;
mod collider;
pub(crate) mod friction_memory;
mod collision_window;
pub(crate) mod fluid_sim;
pub(crate) mod force_field;
#[cfg(feature = "cpu")]
mod ordered_geom_cache;
pub mod contact;
#[cfg(feature = "cpu")]
mod rigid_query_cull;
mod constraint;
mod dirichlet;
mod dump_linsys;
/// The aggregate lock's projector: the dispatches that build the feasible
/// correction for a locked group and remove the constraint-space component from
/// a search direction.
mod lock;
/// The aggregate lock's host arithmetic: the per-group 3x3 and 4x4 reductions,
/// computed on the host in double precision.
mod lock_math;
mod plasticity;
mod refusal;
/// The PDRD reduced six-DOF solve's host orchestration.
mod pdrd;
mod pdrd_shape;
mod anchored_flight;
mod joints;
mod mesh_amm_precond;
mod mixed_schur_precond;
mod restoring;
pub(crate) mod checkpoint;

/// Parsed runtime rolling policy bound to the grain checkpoint.
pub(crate) fn sand_checkpoint_policy()->[u32;3] {
    [step::sand_spin_couple().to_bits(),step::sand_roll_resist().to_bits(),u32::from(step::sand_no_roll())]
}
fn sand_checkpoint_ready(state:&state::SolverState)->FatalResult<()> {
    if state.adaptive_retry_token!=0 || state.host_retry_pending.is_some() || state.adaptive_seed_prev.len()!=0 || state.fem_roots.attempt.is_some() {
        return Err(Fatal::invariant("CHECKPOINT_SAND_INVALID: pending trial"));
    }
    if let Some(root)=state.roots.transaction.as_ref() {
        root.export_checkpoint().map_err(|e|Fatal::invariant(e.to_string()))?;
    }
    Ok(())
}
pub(crate) fn export_sand_checkpoint(n:usize)->FatalResult<Vec<f32>> {
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("sand checkpoint solver lock"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("sand checkpoint before initialization"))?;
    sand_checkpoint_ready(state)?;
    if state.grain_omega_prev.len()!=n {return Err(Fatal::invariant("CHECKPOINT_SAND_INVALID: device shape"));}
    let mut out=vec![0.;n];with_device(|d|{state.grain_omega_prev.read(d,0,&mut out)?;Ok(())})?;Ok(out)
}
pub(crate) fn import_sand_checkpoint(omega:&[f32])->FatalResult<()> {
    use ppf_cts_compute::{Buffer,AllocLabel};
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("sand checkpoint solver lock"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("sand checkpoint before initialization"))?;
    sand_checkpoint_ready(state)?;
    if state.grain_omega_prev.len()!=omega.len() || state.grain_omega.len()!=omega.len() {
        return Err(Fatal::invariant("CHECKPOINT_SAND_INVALID: device shape"));
    }
    with_device(|d|{
        let mut prev=Buffer::default();let mut current=Buffer::default();
        let operation=(||->FatalResult<()>{
            let mut readback=vec![0.;omega.len()];
            for target in [&mut prev,&mut current] {
                target.size(d,omega.len(),AllocLabel("checkpoint.sand.omega"))?;
                target.write(d,0,omega)?;target.read(d,0,&mut readback)?;
                if !omega.iter().zip(&readback).all(|(a,b)|a.to_bits()==b.to_bits()) {
                    return Err(Fatal::invariant("CHECKPOINT_SAND_INVALID: device readback mismatch"));
                }
            }
            std::mem::swap(&mut prev,&mut state.grain_omega_prev);
            std::mem::swap(&mut current,&mut state.grain_omega);
            Ok(())
        })();
        let a=prev.free(d);let b=current.free(d);
        let mut failure=operation.err();
        for (label,cleanup) in [("previous buffer",a),("current buffer",b)] {
            if let Err(error)=cleanup {
                if let Some(primary)=failure.as_mut() {primary.detail.push_str(&format!("; {label} cleanup failed: {error:?}"));}
                else {failure=Some(Fatal::invariant(format!("CHECKPOINT_SAND_INVALID: {label} cleanup failed: {error:?}")));}
            }
        }
        if let Some(error)=failure {Err(error)} else {Ok(())}
    })
}

pub(crate) fn export_checkpoint(time:f64)->FatalResult<checkpoint::Snapshot>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("checkpoint poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("checkpoint before initialization"))?;
    with_device(|device|checkpoint::export(device,state,time))
}
pub(crate) fn import_checkpoint(snapshot:&checkpoint::Snapshot,time:f64)->FatalResult<()>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("checkpoint poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("checkpoint before initialization"))?;
    with_device(|device|checkpoint::import(device,state,snapshot,time))
}
/// Samples restored committed positions through private fit buffers; does not
/// replace the current iterate or the running rigid state.
pub(crate) fn sample_committed_twist(selected:&[bool])->FatalResult<Vec<[f64;10]>>{
    let scene=require_scene("continuous twist checkpoint sample");
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("continuous twist poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("continuous twist before initialization"))?;
    with_device(|device|unsafe{joints::capture_twist_pose(device,scene.data(),state,selected,1.0,joints::TwistPoseSource::Committed,None).map(|s|s.rows)})
}
pub(crate) fn export_accepted_twist()->FatalResult<Option<crate::continuous_twist::AcceptedTwist>>{
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("continuous twist poisoned solver"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("continuous twist before initialization"))?;
    Ok(state.joints.accepted_twist().cloned())
}
pub(crate) fn sample_committed_material_spin(selected:&[bool])->FatalResult<Vec<[f64;4]>>{
    let scene=require_scene("material spin checkpoint sample");
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("material spin poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("material spin before initialization"))?;
    with_device(|device|unsafe{joints::capture_material_spin_pose(device,scene.data(),state,selected)})
}
pub(crate) fn export_accepted_material_spin()->FatalResult<Option<crate::material_spin_history::AcceptedMaterialSpin>>{
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("material spin poisoned solver"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("material spin before initialization"))?;
    Ok(state.joints.accepted_material_spin().cloned())
}
pub(crate) fn sample_committed_fem_material_spin(selected:&[bool])->FatalResult<Vec<crate::material_spin_history::MaterialSpinRow>>{
    let scene=require_scene("FEM material spin checkpoint sample");
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("FEM material spin poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("FEM material spin before initialization"))?;
    with_device(|device|unsafe{joints::capture_fem_material_spin_pose(device,scene.data(),state,selected)})
}
pub(crate) fn export_accepted_fem_material_spin()->FatalResult<Option<crate::material_spin_history::AcceptedMaterialSpin>>{
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("FEM material spin poisoned solver"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("FEM material spin before initialization"))?;
    Ok(state.joints.soft.accepted_material_spin().cloned())
}
pub(crate) fn activate_fem_material_spin(history:crate::material_spin_history::AcceptedMaterialSpin,scene:&str,joints:&[String],time:f64,selected:Vec<bool>)->FatalResult<()>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("FEM material spin poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("FEM material spin before initialization"))?;
    let lanes=selected.len().max(state.joints.joint_record_count());
    with_device(|device|{state.joints.curves.enable_empty_transport(device,lanes).map_err(Fatal::from)?;state.joints.soft.activate_material_spin(history,scene,joints,time,selected).map_err(Fatal::from)?;state.joints.soft.upload_material_spin_context(device).map_err(Fatal::from)})
}
pub(crate) fn activate_material_spin(history:crate::material_spin_history::AcceptedMaterialSpin,scene:&str,joints:&[String],time:f64,selected:Vec<bool>)->FatalResult<()>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("material spin poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("material spin before initialization"))?;
    with_device(|device|{state.joints.curves.enable_empty_transport(device,selected.len()).map_err(Fatal::from)?;
        state.joints.activate_material_spin(history,scene,joints,time,selected).map_err(Fatal::from)?;
        state.joints.upload_material_spin_context(device).map_err(Fatal::from)})
}
pub(crate) fn import_accepted_twist(history:crate::continuous_twist::AcceptedTwist,scene:&str,joints:&[String],time:f64)->FatalResult<()>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("continuous twist poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("continuous twist before initialization"))?;
    state.joints.restore_accepted_twist(history,scene,joints,time).map_err(Fatal::from)
}
pub(crate) fn activate_twist_selection(selected:Vec<bool>)->FatalResult<()>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("continuous twist poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("continuous twist before initialization"))?;
    state.joints.activate_twist_selection(selected).map_err(Fatal::from)
}
/// Install the trusted body-level fit policy before the first pose sampling.
/// Compute the complete mask before modifying the live staged state.
pub(crate) fn prepare_twist_fit_selection(selected:Vec<bool>)->FatalResult<()>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("continuous twist poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("continuous twist before initialization"))?;
    let mask=state.joints.twist_body_selection(&selected,state.rigid.n_bodies).map_err(Fatal::from)?;
    if !selected.iter().any(|v|*v) || !mask.iter().any(|v|*v) {return Err(Fatal::invariant("continuous twist empty fit selection"));}
    state.rigid_staged.continuous_fit_mask=mask;
    Ok(())
}
pub(crate) fn prepare_material_fit_selections(twist:Option<&[bool]>,rigid:Option<&[bool]>,fem:Option<&[bool]>)->FatalResult<()>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("material fit poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("material fit before initialization"))?;
    let mut union=vec![false;state.rigid.n_bodies];
    for selected in [twist,rigid].into_iter().flatten(){
        let mask=state.joints.twist_body_selection(selected,state.rigid.n_bodies).map_err(Fatal::from)?;
        if !selected.iter().any(|v|*v)||!mask.iter().any(|v|*v){return Err(Fatal::invariant("material fit empty rigid selection"));}
        for (out,on) in union.iter_mut().zip(mask){*out|=on;}
    }
    if let Some(selected)=fem {let mask=state.joints.soft.material_spin_body_selection(selected,state.rigid.n_bodies).map_err(Fatal::from)?;for (out,on) in union.iter_mut().zip(mask){*out|=on;}}
    state.rigid_staged.continuous_fit_mask=union;
    Ok(())
}
pub(crate) mod restoring_receipt;
pub(crate) mod pose_output;
mod hard;
mod hard_snapshot;
mod roots;
pub(crate) mod escape;
mod escape_accel;
mod escape_analytic;
mod escape_local;
mod escape_rigid_soft;
mod escape_shell_geometry;
mod escape_geometry;
mod escape_pressure;
mod escape_warm;
#[cfg(feature = "cuda")]
mod cuda_pinch;
mod escape_witness;
mod object_motion;
pub(crate) use object_motion::{preflight_mixed_anchors, preflight_object_drive_resume};
mod control_plan;
#[cfg(all(test, feature="cpu"))]
pub(crate) mod controlled_retry_test;
mod drive_reference;
pub(crate) use drive_reference::DisplayAnchor;
mod object_force;
mod object_spring;
mod object_motion_chart;
mod rest_shape;
/// The PDRD reduction's topology: which vertices a rigid body carries, and
/// where every free vertex sits in the reduced vector.
mod rigid_map;
mod devsort;
mod scan;
mod schwarz;
mod scene;
mod seed;
mod state;
#[cfg(all(test, feature="cpu"))]
pub(crate) mod test_device_fault;
pub(crate) mod adaptive_retry;
pub(crate) mod adaptive_controller;
mod step;
#[cfg(test)]
mod test_scene;
pub mod bvh;
pub mod csr;
// The backend surface is `ppf-cts-compute`, and a driver module names that
// crate directly rather than reaching a local alias for it. Nothing about a
// device is declared here any more; what stayed behind is the one item on that
// seam which decides a value rather than a mechanism.
pub mod cadence;
// The launch table: one compiled entry point per kernel id. The device that
// consumes it is the compute crate's.
mod launch;
pub mod kernels;
pub mod fixedcsr;
mod fixed_flags;
mod fem_roots;
pub mod log;
pub mod ccd;
pub mod dyncsr;
pub mod intersection;
mod reverse_pin_contacts;
mod reverse_pin_fe;
pub mod lbvh;
pub mod pair_cache;
pub mod operator;
mod body_tree_factor;
mod body_factor_pack;
mod body_factor_device;
mod shadow_tree;
mod body_block_projection;
mod body_block_capture;
mod reduced_operator_projection;
mod reduced_operator_capture;
mod reduced_operator_pack;
mod reduced_operator_device;
pub(crate) mod body_inverse_pack;
pub(crate) mod body_inverse_device;
pub mod pcg;
#[cfg(any(test, all(target_os = "windows", feature = "cuda", not(feature = "cpu"))))]
mod prefer_performance_core;
pub mod reduce;
pub mod sort;
pub mod spmv;

pub use refusal::scene_refusals;

/// Borrow the collision-window table for one step.
///
/// The driver holds this for the whole step rather than asking per pass: the
/// masks are read by every broad-phase query and by the intersection scan, and
/// a table installed between two of those reads would give one step two
/// different answers about which geometry collides.
pub(crate) fn lock_collision_windows(
) -> Option<std::sync::MutexGuard<'static, CollisionWindows>> {
    COLLISION_WINDOWS.lock().ok()
}

use collision_window::CollisionWindows;
use scene::{Fatal, FatalResult, SceneView};
pub(crate) use scene::Fatal as HostFatal;

/// Fatal reason for the current process, mirroring `g_ppf_fatal_code` in
/// `src/kernels/main/fatal.hpp`. Read through `fatal_code()` by
/// `status_writer::atexit_fatal_hook`.
static FATAL_CODE: AtomicU8 = AtomicU8::new(0);

/// First-writer-wins latch for the fatal detail.
///
/// Several rayon workers can trip the same invariant in the same step, and the
/// first one to arrive is the one that describes the failure; a later writer
/// would overwrite a precise report with a consequence of it. The C++ backend
/// gets this property from being single-threaded on the host side, so it is one
/// of the few places the Rust backend needs a mechanism where CUDA needed none.
static FATAL_LATCHED: AtomicBool = AtomicBool::new(false);

/// Process-lived storage for the detail string.
///
/// `fatal_detail()` hands out a `*const c_char` that the caller reads after
/// the run, so the buffer must outlive every borrow of it; a `String` returned
/// by value could not satisfy that through a C signature.
static FATAL_DETAIL: Mutex<Option<std::ffi::CString>> = Mutex::new(None);

/// The live scene, set by `initialize()`.
///
/// The pointers inside `DataSet` are owned by the Rust caller in `backend.rs`
/// and outlive the run, so this stores the pointer rather than the struct.
static SCENE: Mutex<Option<Scene>> = Mutex::new(None);

/// The scene's collision-window table, installed once at `initialize()`.
static COLLISION_WINDOWS: Mutex<CollisionWindows> = Mutex::new(CollisionWindows::new());

/// The Newton driver's buffers and this step's pin copy.
///
/// One per process, as the scene is: `initialize()` sizes it and every step
/// reuses it, so a Newton iteration allocates nothing. See `state::SolverState`
/// for why the pins are COPIED here rather than borrowed.
static SOLVER: Mutex<Option<state::SolverState>> = Mutex::new(None);

/// The backend, and the only way the driver reaches one.
///
/// Held beside the solver state rather than inside it, because the two are the
/// two halves this seam separates: the state is the DRIVER's (the Newton
/// iterate, the matrices, the trees), and this is the BACKEND's (allocation, the
/// ranged launch, the diagnostic transport). A driver written against
/// `Device` is what the CUDA and Metal backends will be handed unchanged; see
/// `ppf_cts_compute`.
///
/// `Option` because `launch::host_device` is not a `const fn`, not because a run can
/// proceed without one.
static DEVICE: Mutex<Option<launch::Backend>> = Mutex::new(None);

/// Take the backend for the duration of one host entry point.
///
/// # Panics
/// Never: a poisoned lock is reported through the caller's own fatal path
/// rather than unwrapped here.
fn with_device<T>(
    body: impl FnOnce(&mut launch::Backend) -> FatalResult<T>,
) -> FatalResult<T> {
    let mut guard = DEVICE.lock().map_err(|_| {
        Fatal::invariant(
            "solver driver: the backend lock is poisoned, so an earlier failure went unreported",
        )
    })?;
    let device = guard.get_or_insert_with(launch::backend);
    body(device)
}

/// Open this build's device the way a run does and say what it is called.
///
/// For `ppf-contact-solver --probe`. The device is opened afresh and dropped at
/// the end of this call, never stored in [`DEVICE`], because a probe runs no
/// step and the process exits right after.
pub(crate) fn probe_device() -> Result<String, String> {
    use ppf_cts_compute::Device as _;
    launch::try_backend().map(|device| device.info().device_name.clone())
}

/// Probe only for a request that needs the optional restoring contract.
pub(crate) fn probe_restoring_device(precision: crate::args::PcgPrecision) -> Result<String, String> {
    use ppf_cts_compute::Device as _;
    let device = launch::try_backend_with_requirements(ppf_cts_compute::abi::OpenRequirements::RestoringV1)?;
    if precision != crate::args::PcgPrecision::Fp32 {
        require_mixed_pcg_entries(&device, precision).map_err(|fault| fault.detail)?;
    }
    Ok(device.info().device_name.clone())
}

fn require_mixed_pcg_entries(
    device: &impl ppf_cts_compute::Device,
    precision: crate::args::PcgPrecision,
) -> FatalResult<()> {
    use crate::args::PcgPrecision;
    use kernels::id::{MIXED_HALF_PACK_BLOCK, MIXED_HALF_PDRD_APPLY, MIXED_HALF_PDRD_ARITHMETIC};
    let apply = match precision {
        PcgPrecision::Fp32 => return Ok(()),
        PcgPrecision::MixedFp16Nodal => MIXED_HALF_PDRD_APPLY,
        PcgPrecision::MixedFp16Arithmetic => MIXED_HALF_PDRD_ARITHMETIC,
    };
    if device.missing().contains(&MIXED_HALF_PACK_BLOCK) || device.missing().contains(&apply) {
        return Err(Fatal::invariant("PCG_PRECISION_UNSUPPORTED: loaded backend lacks the requested mixed PCG entries"));
    }
    Ok(())
}

struct Scene {
    dataset: *const DataSet,
    /// MUTABLE, because the step writes back through it.
    ///
    /// `advance()` commits `prev_dt` and advances `time` on the host's own
    /// record, which is what the CUDA backend does through its `ParamSet *`
    /// and what the next step's velocity reconstruction and `backend.rs`'s
    /// checkpoint both read. `backend.rs` declares the entry point as
    /// `*const ParamSet` for every backend, so the write side of that contract
    /// is recovered here, once, rather than at each site.
    param: *mut ParamSet,
}

impl Scene {
    /// True when both records are still addressable.
    ///
    /// The check exists so `advance()` can tell "no scene was initialized" from
    /// "a scene was initialized and this backend cannot step it", which are
    /// different defects and would otherwise produce the same message.
    fn is_live(&self) -> bool {
        !self.dataset.is_null() && !self.param.is_null()
    }
}

// The scene record is reachable from the FFI entry points, which the host may
// call from any thread. Both pointers address memory owned by `backend.rs` for
// the whole run and neither is written through here.
unsafe impl Send for Scene {}

/// Stamp a fatal reason, first writer wins.
pub(crate) fn set_fatal(code: u8, detail: impl Into<String>) {
    if FATAL_LATCHED.swap(true, Ordering::SeqCst) {
        return;
    }
    FATAL_CODE.store(code, Ordering::SeqCst);
    let text = detail.into();
    // A NUL inside the message would truncate it at the C boundary, so it is
    // replaced rather than allowed to silently shorten the report.
    let text = text.replace('\0', "?");
    if let Ok(mut slot) = FATAL_DETAIL.lock() {
        *slot = std::ffi::CString::new(text).ok();
    }
}

/// Stop the run where the invariant broke, the way the C++ backends do.
///
/// `exit`, not `abort` or a panic: the host's terminal crash record is written
/// by a `libc::atexit` hook (`crate::status_writer`), which `abort()` does not
/// run and which an unwind out of an `extern "C"` function would not reach
/// either. Both channels carry the message, because `initialize()` can fail
/// before the frontend has a logger attached and stderr is what a terminal
/// sees.
fn fatal_exit(fatal: Fatal) -> ! {
    // NO BACKEND NAME. This driver is shared by all three, so naming one here
    // is wrong on two of them: a CUDA run and a Metal run both reported
    // "### cpu: FATAL" until this was corrected, which sends whoever reads the
    // failure to the wrong backend. Every other `###` line in this driver names
    // the CONDITION and not the machine.
    ::log::error!("### FATAL: {}", fatal.detail);
    eprintln!("### FATAL: {}", fatal.detail);
    // Rust process::exit does not run the C++ atexit reporter on every
    // runtime combination. Publish the precise terminal cause before exit.
    let kind = ppf_cts_formats::status::crash_kind_from_error_code(fatal.code)
        .unwrap_or(ppf_cts_formats::status::CrashKind::UnknownAbrupt);
    crate::frame_output::barrier_best_effort();
    crate::status_writer::terminal_crash(kind, fatal.detail.clone());
    set_fatal(fatal.code, fatal.detail);
    std::process::exit(1);
}

/// The live scene, or a fatal naming the entry point that arrived too early.
///
/// The host's step loop calls `initialize()` first and stops the run when it
/// returns false, so reaching one of these entry points before that is a defect
/// in the caller rather than a mode this backend supports. Without the check it
/// would be a null dereference, or worse a quiet return that looks like a
/// keyframe with nothing in it.
enum PrepareError {
    LockPoisoned { resource: &'static str },
    SceneMissing,
    SceneNotLive,
    StateMissing,
    NotInstalled,
    Native(Fatal),
}
impl From<Fatal> for PrepareError { fn from(fatal: Fatal) -> Self { Self::Native(fatal) } }
impl PrepareError {
    fn into_fatal(self, who: &str) -> Fatal {
        match self {
            Self::Native(fatal) => fatal,
            Self::LockPoisoned { resource } => Fatal::invariant(format!("solver driver: {who}: {resource} lock poisoned")),
            Self::SceneMissing | Self::SceneNotLive => Fatal::invariant(format!("solver driver: {who} was called before initialize() succeeded")),
            Self::StateMissing => Fatal::invariant(format!("solver driver: {who} was called before initialize() sized the state")),
            Self::NotInstalled => Fatal::invariant(format!("solver driver: {who}: collision windows not installed")),
        }
    }
}
fn require_scene(who: &str) -> SceneView {
    require_scene_result().unwrap_or_else(|error| fatal_exit(error.into_fatal(who)))
}
fn require_scene_result() -> Result<SceneView, PrepareError> {
    let slot = SCENE.lock().map_err(|_| PrepareError::LockPoisoned { resource: "scene" })?;
    let scene = slot.as_ref().ok_or(PrepareError::SceneMissing)?;
    if !scene.is_live() { return Err(PrepareError::SceneNotLive); }
    // The caller owns the dataset for the live scene's lifetime.
    Ok(unsafe { SceneView::new(scene.dataset) })
}
fn prepare_solver() -> Result<std::sync::MutexGuard<'static, Option<state::SolverState>>, PrepareError> {
    let guard = SOLVER.lock().map_err(|_| PrepareError::LockPoisoned { resource: "solver" })?;
    if guard.is_none() { return Err(PrepareError::StateMissing); }
    Ok(guard)
}
fn validate_host_prepare_context() -> Result<(), PrepareError> {
    let _ = require_scene_result()?;
    let guard = prepare_solver()?;
    drop(guard);
    Ok(())
}
fn prepare_c_result(result: Result<(), PrepareError>, who: &str, ignore_missing_solver: bool, ignore_not_installed: bool) {
    if let Err(error) = result {
        match error {
            PrepareError::LockPoisoned { resource: "solver" } | PrepareError::StateMissing if ignore_missing_solver => {},
            PrepareError::NotInstalled | PrepareError::LockPoisoned { resource: "collision windows preflight" } if ignore_not_installed => {},
            other => fatal_exit(other.into_fatal(who)),
        }
    }
}

// ---------------------------------------------------------------------------
// The 19-symbol surface.
//
// Every one is present from the first commit, including the three that are easy
// to miss because they are declared outside `backend.rs`: `set_log_path` lives
// in `main.rs`, and `fatal_code` / `fatal_detail` in `status_writer.rs`.
// A missing symbol is a link failure rather than a silent gap, which is why the
// stubs are written before any physics.
// ---------------------------------------------------------------------------

/// # Safety
/// `data_dir` must be a valid NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn set_log_path(data_dir: *const c_char) {
    if data_dir.is_null() {
        return;
    }
    // KEEP THE PATH. Creating the directory and then dropping it would leave no
    // per-step indicator stream writable: `advance.iter.out`,
    // `advance.SL_toi.out` and `advance.max_sigma.out` are how a lost PCG
    // residual denominator is diagnosed, and their absence reads as a run that
    // produced no indicators rather than as a backend with no channel.
    //
    // THE LINE BELOW IS `debug!` AND NOT `info!`, because a default run already
    // announces the directory: `log::set_path` prints
    // `* data_directory_path path = ...` bare through `message`, in the same
    // mark-shaped vocabulary as the rest of the streamed transcript. A second
    // line saying the same thing in this driver's own words would put two
    // spellings of one fact in the default stream.
    match CStr::from_ptr(data_dir).to_str() {
        Ok(path) => {
            if log::set_path(std::path::Path::new(path)) {
                ::log::debug!("solver driver: log path {path}");
            }
        }
        Err(error) => {
            // Reported rather than swallowed: a path this backend cannot read
            // is a path whose streams silently go nowhere.
            ::log::warn!("solver driver: the log path is not valid UTF-8 ({error})");
        }
    }
}

#[no_mangle]
pub extern "C" fn fatal_code() -> u8 {
    FATAL_CODE.load(Ordering::SeqCst)
}

#[no_mangle]
pub extern "C" fn fatal_detail() -> *const c_char {
    // The guard keeps the pointer valid for the caller: the CString stays owned
    // by the static, and only its interior pointer is handed out.
    static EMPTY: &[u8] = b"\0";
    match FATAL_DETAIL.lock() {
        Ok(slot) => match slot.as_ref() {
            Some(text) => text.as_ptr(),
            None => EMPTY.as_ptr() as *const c_char,
        },
        Err(_) => EMPTY.as_ptr() as *const c_char,
    }
}

/// Refuse a CPU that cannot run the instructions the kernels were built for.
///
/// `build.rs` compiles the shared bodies at an ISA baseline carrying FMA
/// (`x86-64-v3` by default), because a contraction POLICY alone cannot fuse into
/// an instruction the target lacks and the resulting non-contracting oracle
/// disagrees with CUDA and Metal by a wrong tolerance rather than a wrong answer.
/// The cost of that baseline is that an older CPU meets an unknown opcode.
///
/// Without this check that arrives as `SIGILL` from inside a shared body, which
/// names neither the cause nor the fix. With it, the run stops at `initialize()`
/// saying which feature is missing and which environment variable rebuilds for
/// this machine.
///
/// The detection itself is safe to run here: `is_x86_feature_detected!` expands
/// to a CPUID query in the RUST crate, which is not built at the raised
/// baseline, so nothing in this function can be the illegal instruction it is
/// looking for.
fn check_host_baseline() -> Result<(), String> {
    let built = env!("PPF_HOST_BASELINE_BUILT");
    #[cfg(target_arch = "x86_64")]
    {
        // Only the default baseline is decomposed into features. A caller who
        // overrode PPF_HOST_BASELINE chose the target and owns the consequence.
        if built == "x86-64-v3" {
            let missing: Vec<&str> = [
                ("avx", is_x86_feature_detected!("avx")),
                ("avx2", is_x86_feature_detected!("avx2")),
                ("fma", is_x86_feature_detected!("fma")),
                ("bmi1", is_x86_feature_detected!("bmi1")),
                ("bmi2", is_x86_feature_detected!("bmi2")),
            ]
            .iter()
            .filter(|(_, present)| !present)
            .map(|(name, _)| *name)
            .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "solver driver: the shared kernel bodies were compiled for the \
                     {built} baseline, and this CPU is missing {}. Running them \
                     would trap on an unknown instruction inside a kernel. \
                     Rebuild with PPF_HOST_BASELINE set to a baseline this machine \
                     carries (for example x86-64-v2), accepting that a baseline \
                     without FMA makes this backend a non-contracting oracle that \
                     disagrees with CUDA and Metal.",
                    missing.join(", ")
                ));
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // THE AARCH64 BASELINE IS A TUNING MODEL, NOT A FEATURE SET, WHICH IS
        // WHY THIS BRANCH VERIFIES LESS THAN THE x86 ONE ABOVE AND SAYS SO.
        //
        // On macOS, `-mcpu=apple-m1` asks clang to SCHEDULE for that core. It
        // does not require an instruction a later Apple part lacks, because every
        // Apple Silicon Mac is an M1 or newer, so the floor cannot be missed by a
        // machine capable of running this binary at all. On every other aarch64
        // target no core is requested and the recorded baseline is "none": the
        // bodies are built for the ARMv8 baseline, which every such machine
        // carries and which already includes FMA. Either way there is no CPUID
        // decomposition to do and nothing that would trap.
        //
        // What WOULD trap is an override: a caller who set PPF_HOST_BASELINE to
        // a core newer than the running machine gets instructions it may not
        // have. `std::arch::is_aarch64_feature_detected!` cannot answer "is this
        // an M2", so that case is not detectable here and is the caller's own,
        // exactly as an x86 override is. Named rather than silently skipped.
        let _ = built;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        // No baseline is requested on any other architecture, so there is
        // nothing to verify. Named rather than silently skipped.
        let _ = built;
    }
    Ok(())
}

/// # Safety
/// `data` and `param` must point at live `DataSet` / `ParamSet` records that
/// outlive the run, as `backend.rs` guarantees.
#[no_mangle]
pub unsafe extern "C" fn initialize(data: *const DataSet, param: *const ParamSet) -> bool {
    // Name: Initialization Time
    // Format: list[(time, ms)]
    // Description:
    // Total wall-clock time in milliseconds spent inside the one-time
    // solver initialization (buffer allocation, contact setup, initial
    // LBVH build, initial intersection check). Only a single record is
    // expected, written when the initialize scope exits. The leading
    // time column is the simulation time at the moment of recording,
    // which is 0 for initialization.
    let _section = log::Section::new("initialize");
    // The block above DECLARES the channel, and it sits immediately above the
    // call because `parsers.rs` registers a channel only when a `Name:` field
    // precedes it and treats every comment line after `Description:` as the
    // text. A note of ours inside that run would become part of what the addon
    // shows, so this one is below.
    //
    // DECLARED FIRST SO IT DROPS LAST, which matters more here than in a step:
    // this function has a dozen early `return false` paths and every one of
    // them is a setup failure a reader wants the footer for.
    // The host-phase tally's exit hook, installed here so a run that ends
    // without unwinding still prints it. No-op unless PPF_PHASE_STATS is set.
    phase::register();
    if data.is_null() || param.is_null() {
        set_fatal(
            ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
            "solver driver: initialize() received a null DataSet or ParamSet",
        );
        return false;
    }

    if let Err(message) = check_host_baseline() {
        ::log::error!("{message}");
        set_fatal(
            ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
            message,
        );
        return false;
    }

    if let Ok(mut slot) = SCENE.lock() {
        *slot = Some(Scene {
            dataset: data,
            param: param as *mut ParamSet,
        });
    }

    // THE MATERIAL GATE RUNS FIRST, and it is a different question from the
    // capability gate below. An element naming a model its own element kind has
    // no form of is a defect in the SCENE, which the CUDA backend answers with a
    // live device assert inside the assembly, so reporting it before the
    // refusals keeps a user from being sent to a host that fails the same way.
    // The elastic assembly's own dispatch returns the same verdict per element;
    // see `refusal::material_defects` for why the answer is knowable here and
    // what asking the device for it instead would cost.
    let defects = refusal::material_defects(&*data);
    if !defects.is_empty() {
        let mut message = String::from(
            "this scene names an elastic model on an element kind that has no form of it, which \
             no backend can assemble:",
        );
        for defect in &defects {
            message.push_str("\n  - ");
            message.push_str(&defect.describe());
        }
        message.push_str(
            "\nCorrect the material on those elements. A CUDA host answers the same scene with a \
             live device assert inside the elastic assembly.",
        );
        ::log::error!("{message}");
        set_fatal(
            ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
            message,
        );
        return false;
    }

    // The capability gate. Every scene class this backend cannot solve is named
    // here with the count that was found, before a frame is written.
    let refusals = scene_refusals(&*data, &*param);
    if !refusals.is_empty() {
        let mut message = String::from(
            "the CPU backend cannot solve this scene yet, and refuses it rather \
             than writing frames computed for a different problem:",
        );
        for refusal in &refusals {
            message.push_str("\n  - ");
            message.push_str(&refusal.describe());
        }
        message.push_str(
            "\nRun this scene on a CUDA host. Each entry is removed in the change \
             that implements it.",
        );
        ::log::error!("{message}");
        set_fatal(
            ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
            message,
        );
        return false;
    }

    // The scene is accepted, so size the driver's buffers now: an allocation
    // inside a Newton iteration has no good answer, while one here can be
    // reported before a frame is written.
    // Release cached device buffers before allocating the replacement state.
    // Preserve the SOLVER -> DEVICE lock order used by advance.
    {
        let mut slot = match SOLVER.lock() {
            Ok(slot) => slot,
            Err(_) => {
                set_fatal(ppf_cts_formats::status::error_code::SOLVER_INVARIANT,
                          "solver state lock poisoned during reinitialization");
                return false;
            }
        };
        if let Some(previous) = slot.as_mut() {
            if let Err(fatal) = with_device(|device| {
                previous.pcg_rigid.release_factor_cache(device).map_err(Fatal::from)
            }) {
                ::log::error!("{}", fatal.detail);
                set_fatal(fatal.code, fatal.detail);
                return false;
            }
        }
    }
    let mut allocated = state::SolverState::default();
    if let Err(fatal) = with_device(|device| allocated.allocate(device, &*data)) {
        ::log::error!("{}", fatal.detail);
        set_fatal(fatal.code, fatal.detail);
        return false;
    }
    // THE TRANSLATION-LOCK INVARIANT, ON THE SEEDED POSE. A scene whose
    // authored pose already violates its own lock is reported here rather than
    // after a step has moved it, so the verdict names the scene instead of the
    // solve.
    {
        let groups = (*data).translation_lock.size as usize;
        if groups > 0 {
            // Safety: the scene is live and holds `groups` lock records.
            let locks: &[crate::data::TranslationLock] =
                std::slice::from_raw_parts((*data).translation_lock.data, groups);
            let rows = lock::RowInputs {
                lock_index: allocated.translation_lock_index.handle(),
                locks: allocated.translation_lock.handle(),
                prop: allocated.prop_vertex.handle(),
                positions: allocated.positions.handle(),
                dof_mask: allocated.dof_mask.handle(),
                initial: allocated.translation_lock_initial.handle(),
            };
            let seeded = allocated.positions.handle();
            let vertices = allocated.sizes.vertices;
            let state::SolverState {
                lock_drift,
                lock_max_displacement,
                ..
            } = &mut allocated;
            if let Err(fatal) = with_device(|device| {
                lock::check_invariant(
                    device,
                    rows,
                    seeded,
                    locks,
                    lock_drift,
                    lock_max_displacement,
                    vertices,
                    "initial state",
                )
            }) {
                ::log::error!("{}", fatal.detail);
                set_fatal(fatal.code, fatal.detail);
                return false;
            }
        }
    }

    // THE ANALYTIC COLLIDER LAYER, allocated on every scene: a sphere and a
    // floor are assembled outside the `disable-contact` gate, so a scene that
    // set it still needs this.
    match with_device(|device| collider::Analytic::allocate(device, &*data)) {
        Ok(analytic) => allocated.analytic = Some(analytic),
        Err(fatal) => {
            ::log::error!("{}", fatal.detail);
            set_fatal(fatal.code, fatal.detail);
            return false;
        }
    }
    // THE CONTACT SUBSYSTEM AND THE INITIAL PENETRATION CHECK. A scene that
    // starts already tangled cannot be fixed by any step, so it is reported
    // here, before a frame is written, under the one error code that means
    // exactly that.
    if !(*param).disable_contact {
        let mut live = match with_device(|device| contact::Contact::allocate(device, &*data)) {
            Ok(live) => live,
            Err(fatal) => {
                ::log::error!("{}", fatal.detail);
                set_fatal(fatal.code, fatal.detail);
                return false;
            }
        };
        // The masks are not applied here: the collision window table may not
        // have been installed yet, and a scene that starts intersecting is
        // intersecting whether or not the pair is scheduled to collide later.
        let windows = contact::Windows::default();
        // The seeded device copies, which `allocate` above filled from the
        // scene. The build-time pose is the same on both sides here.
        let prev = allocated.positions_prev.handle();
        let curr = allocated.positions.handle();
        // Safety: both `CVec`s hold `vertices` position triples, and the device
        // copies above were seeded from exactly these arrays, so the mirror and
        // the host array agree here without a download.
        let (prev_host, curr_host) = unsafe {
            (
                std::slice::from_raw_parts((*data).vertex.prev.data as *const f32, 3 * allocated.sizes.vertices),
                std::slice::from_raw_parts((*data).vertex.curr.data as *const f32, 3 * allocated.sizes.vertices),
            )
        };
        let mesh_refs = allocated.refs();
        // THE TREES ARE BUILT ONCE, OVER `curr`, AND BOTH POSES ARE SCANNED
        // AGAINST THEM: `rebuild_trees` below fits every BVH to `vertex.curr`,
        // and the loop after it runs `check_intersection` on `prev` and then on
        // `curr` with no rebuild between them.
        //
        // REBUILDING PER POSE IS NOT THE SAFER READING OF THE SAME CHECK, it is
        // a different one. Boxes fitted to `prev` bound that pose tightly, so a
        // per-pose rebuild finds pairs the `curr`-fitted boxes do not, and this
        // gate REFUSES a scene: tightening it here declines scenes that are
        // legal, which costs a user a run rather than costing a guarantee. At
        // `initialize()` the two poses are the authored one on a fresh scene
        // and one step apart on a resume, so the boxes bound both.
        let initial_lbvh = std::time::Instant::now();
        if let Err(fatal) =
            with_device(|device| live.rebuild_trees(device, &*data, mesh_refs, curr, windows))
        {
            ::log::error!("{}", fatal.detail);
            set_fatal(fatal.code, fatal.detail);
            return false;
        }
        // Name: Initial LBVH Build Time
        // Format: list[(time, ms)]
        // Map: initial_lbvh_build
        // Description:
        // Wall-clock time in milliseconds to build the initial LBVH (Linear
        // Bounding Volume Hierarchy) over faces, edges, and vertices at the
        // start of the simulation, including the collision-mesh BVH. Only a
        // single record is expected.
        log::mark("initialize", "lbvh_build", initial_lbvh.elapsed());
        // THE SCAN'S OWN TIMER, one scope spanning BOTH poses. It is marked on
        // the failure path as well as the clean one (see the `log::mark` beside
        // the `return false` below), so a scene refused for starting tangled
        // still reports what the scan cost.
        let initial_scan = std::time::Instant::now();
        for (pose, pose_host, which) in [
            (prev, prev_host, "previous"),
            (curr, curr_host, "current"),
        ] {
            let scan = with_device(|device| {
                live.check_intersection(device, &*data, mesh_refs, pose, pose, pose_host, allocated.prop_vertex.host(), windows, false)
            });
            let report = match scan {
                Ok(report) => report,
                Err(fatal) => {
                    ::log::error!("{}", fatal.detail);
                    set_fatal(fatal.code, fatal.detail);
                    return false;
                }
            };
            publish_intersection_records(&report);
            // THE CLEAN PATH SAYS SO, and that is not noise. This scan is the
            // gate that refuses a scene which starts already tangled, and a
            // gate nothing can observe is not a gate: a fixture asserting it
            // ran, and a reader asking whether it did, both have nothing to
            // read when it passes silently. The same work is timed as the
            // `check_intersection` channel below, published as
            // `initial_check_intersection`.
            //
            // INSIDE THE BRANCH, not before it. Logged unconditionally this
            // line asserts the scan found nothing and then the next one says
            // what it found, which is a log contradicting itself one line
            // later.
            if report.is_clean() {
                ::log::info!(
                    "check intersection: the scene's {which} positions carry \
                     no intersecting pair"
                );
            } else {
                let mut message = format!(
                    "### intersection detected: the scene's {which} positions carry {} \
                     intersecting pair(s). A run cannot start from a tangled state: no step \
                     can separate geometry that already crosses, so the solver would either \
                     stall or report the same pairs every frame. Separate the geometry, or \
                     mark the pairs with an intersection allowance if the tangle is authored",
                    report.found
                );
                // ALLOW EXISTING INTERSECTIONS DOES NOT REACH THIS PAIR, and
                // the solver will not extend it. The links are exactly what the
                // scene-build check found, and that check measures the start pose
                // in double precision on float positions while this scan measures
                // it in the solver's own arithmetic, so a pair at the edge of
                // crossing can read clean to one and crossing to the other. Adding the pair
                // here would give the allowance a second source the host gate
                // never saw, so the run stops and names it instead.
                if (*data).start_link.size > 0 {
                    let named: Vec<String> = report
                        .records
                        .iter()
                        .take(4)
                        .map(intersection::describe_record)
                        .collect();
                    message.push_str(&format!(
                        ". This scene uses Allow Existing Intersections, which exempts only \
                         the pairs the scene-build check found; these are not among them \
                         (first: {}). The build check and this scan measure the start pose \
                         at different precision, so a pair at the edge of crossing can pass \
                         one and fail the other. Move the pair clear of each other or further \
                         into each other, so both checks agree",
                        named.join(", ")
                    ));
                }
                ::log::error!("{message}");
                set_fatal(
                    ppf_cts_formats::status::error_code::INIT_INTERSECTION,
                    message,
                );
                log::mark("initialize", "check_intersection", initial_scan.elapsed());
                return false;
            }
        }
        // Name: Initial Intersection Check Time
        // Format: list[(time, ms)]
        // Map: initial_check_intersection
        // Description:
        // Wall-clock time in milliseconds spent scanning the previous and
        // current vertex positions for self-intersections at the start of
        // the simulation. Only a single record is expected. Useful for
        // diagnosing geometry that begins the simulation already tangled.
        log::mark("initialize", "check_intersection", initial_scan.elapsed());
        allocated.contact = Some(live);
    }

    if let Ok(mut slot) = SOLVER.lock() {
        *slot = Some(allocated);
    }

    true
}

/// # Safety
/// `result` must point at a writable `StepResult`.
#[no_mangle]
pub unsafe extern "C" fn advance(result: *mut StepResult) {
    let _ = advance_entry(result, None, step::StandardRetryRoute::Normal, None);
}

/// Opt-in step entry. `continuation` is zero for a new physical start and the
/// returned nonzero token for a retry of that same start. The legacy ABI above
/// remains the exact path when the experiment is disabled.
#[no_mangle]
pub unsafe extern "C" fn advance_retry(
    result: *mut StepResult,
    continuation: u64,
    rejection_budget: u32,
) -> u64 {
    advance_entry(result, Some((continuation, rejection_budget)), step::StandardRetryRoute::Normal, None)
}

pub(crate) unsafe fn advance_static_inputs(
    result: &mut StepResult, retry: Option<(u64,u32)>,
) -> u64 {
    advance_entry(result, retry, step::StandardRetryRoute::LegacyStaticContact, None)
}

pub(crate) unsafe fn advance_with_soft_pulls(
    result: &mut StepResult, retry: Option<(u64, u32)>, ordinary: bool, static_inputs: bool,
    soft_pull: &crate::scene::SoftPullSampler<'_>,
) -> u64 {
    let route = if ordinary { step::StandardRetryRoute::Ordinary }
        else if static_inputs { step::StandardRetryRoute::LegacyStaticContact }
        else { step::StandardRetryRoute::Normal };
    advance_entry(result, retry, route, Some(soft_pull))
}

/// This is separate from the shared nominal-dt lifecycle. Only the native
/// CPU and a currently audited rollback state can produce a new fallback
/// token; all other target/scene routes retain their existing behavior.
fn ordinary_retry_state_supported(
    state: &state::SolverState, playback: f32, fix_xz: f32, has_translation_locks: bool,
) -> bool {
    !state.object_motion.active() && !state.object_force.active()
        && cpu_retry_state_supported(state, playback, fix_xz, has_translation_locks)
}

fn cpu_retry_state_supported(
    state: &state::SolverState,
    playback: f32,
    fix_xz: f32,
    has_translation_locks: bool,
) -> bool {
    env!("PPF_BACKEND") == "cpu"
        && playback == 1.0 && fix_xz == 0.0 && !has_translation_locks
        && !state.hard.active()
        && state.roots.transaction.is_none() && state.fem_roots.runtime.is_none()
        && !state.joints.active() && !state.joints.has_control()
        && !state.joints.curves.active() && !state.joints.soft.active()
        && !state.plastic.any() && state.plane_friction.is_none() && state.sizes.grains == 0
        && !state.factor_tet.uses_assembled()
        && !ordinary_retry_has_experimental_solver_state()
        && matches!(state.pcg.residual_policy,
            crate::args::MeshResidualPolicy::Strict | crate::args::MeshResidualPolicy::Native)
}

fn ordinary_retry_has_experimental_solver_state() -> bool {
    static CONFIGURED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CONFIGURED.get_or_init(|| {
        // Ordinary rollback rebuilds cold PCG work and contact assembly. Do
        // not rely on that guarantee for optional search/product reuse lanes.
        std::env::var_os("PPF_PCG_WARM_START").is_some_and(|v| v == "1" || v == "2")
            || ["PPF_BODY_FULL_NATIVE", "PPF_PCG_COALESCE_MIXED", "PPF_CPU_KRYLOV_TET_FORCE_ONLY"]
                .iter().any(|key| std::env::var_os(key).is_some_and(|v| v == "1"))
    })
}

fn ordinary_retry_audit_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PPF_ORDINARY_RETRY_AUDIT").is_some_and(|v| v == "1"))
}

/// Opt-in private numerical witness. Never touches trial data and never
/// performs normal-run readbacks. Capture actual device bytes, not mirrors.
#[derive(PartialEq, Eq)]
struct OrdinaryBoundary {
    current: String,
    previous: String,
    rigid: String,
    rotation: String,
    friction: String,
    fixed: String,
    controlled_history: String,
    grain_omega: String,
}

impl OrdinaryBoundary {
    fn capture(device: &mut impl ppf_cts_compute::Device, state: &mut state::SolverState)
        -> FatalResult<Self>
    {
        use sha2::{Digest, Sha256};
        fn digest(bytes: &[u8]) -> String { format!("{:x}", Sha256::digest(bytes)) }
        fn read<T>(
            device: &mut impl ppf_cts_compute::Device, buffer: ppf_cts_compute::Handle, count: usize,
        ) -> FatalResult<String> {
            let length = count.checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| Fatal::invariant("ORDINARY_RETRY_AUDIT: read size overflow"))?;
            let mut bytes = vec![0; length];
            if length != 0 { device.read(buffer, 0, &mut bytes)?; }
            Ok(digest(&bytes))
        }
        fn position_bits(values: &[f32]) -> String {
            let mut hash = Sha256::new();
            for value in values { hash.update(value.to_bits().to_le_bytes()); }
            format!("{:x}", hash.finalize())
        }
        // Download (or synchronize a host mapping), then read. Asking for a
        // writable handle on a ReadbackBuffer would falsely stale its mirror.
        state.positions.download(device)?;
        state.positions_prev.download(device)?;
        // FixPair ends in two bools. Hash every device field, not the
        // trailing C padding (uninitialized at independent host uploads).
        use crate::data::FixPair;
        let stride = std::mem::size_of::<FixPair>();
        let payload = std::mem::offset_of!(FixPair, allow_intersection) + std::mem::size_of::<bool>();
        let mut rows = vec![0; state.fix.len().checked_mul(stride)
            .ok_or_else(|| Fatal::invariant("ORDINARY_RETRY_AUDIT: fix size overflow"))?];
        if !rows.is_empty() { device.read(state.fix.handle(), 0, &mut rows)?; }
        for row in rows.chunks_exact_mut(stride) { row[payload..].fill(0); }
        let friction = state.mesh_friction.as_ref().filter(|memory| memory.has_accepted_slip())
            .map(|memory| memory.snapshot(device)).transpose()?;
        let friction = bincode::serialize(&friction)
            .map_err(|e| Fatal::invariant(format!("ORDINARY_RETRY_AUDIT: {e}")))?;
        // Root history excludes the monotonically increasing attempt
        // nonce but includes its committed clock, handoff epoch and cursor.
        let root_history = state.roots.transaction.as_ref()
            .map(|tx| tx.accepted_boundary_history()).transpose()
            .map_err(|e| Fatal::invariant(format!("ORDINARY_RETRY_AUDIT: {e}")))?;
        let controlled_history = bincode::serialize(&(
            root_history, state.fem_roots.accepted_steps,
            state.mesh_friction.as_ref().and_then(|memory| memory.record_schedule()),
            state.object_motion.accepted_euler(),
            state.object_force.springs.snapshot_angles(),
            state.plane_friction.as_ref().map(|memory| &memory.accepted),
            state.restoring_commit_count, state.restoring_commit_time,
        )).map_err(|e| Fatal::invariant(format!("ORDINARY_RETRY_AUDIT: {e}")))?;
        Ok(Self {
            controlled_history: digest(&controlled_history),
            grain_omega: read::<f32>(device, state.grain_omega.handle(), state.grain_omega.len())?,
            current: position_bits(state.positions.host()),
            previous: position_bits(state.positions_prev.host()),
            rigid: read::<crate::data::PdrdRigidState>(device, state.rigid_state.handle(), state.rigid_state.len())?,
            rotation: if state.rigid_rotation_seeded {
                read::<f32>(device, state.rigid_running_rotation.handle(), state.rigid_running_rotation.len())?
            } else {
                "unseeded".to_owned()
            },
            friction: digest(&friction),
            fixed: digest(&rows),
        })
    }

    fn emit(&self, verdict: &str, start_bits: u64, requested: f32, clock: (u64, u32, u32)) {
        ::log::info!("ORDINARY_RETRY_AUDIT: verdict={verdict} start_bits={start_bits:016x} requested={requested:.9e} end_bits={:016x} time_f32_bits={:08x} prev_dt_bits={:08x} current={} previous={} rigid={} rotation={} friction={} fixed={} controlled_history={} grain_omega={}",
            clock.0, clock.1, clock.2, self.current, self.previous, self.rigid,
            self.rotation, self.friction, self.fixed, self.controlled_history, self.grain_omega);
    }
}

/// Check the live native program, not just the CLI sidecar flag. Driven
/// retries need a prepared plan even when the scene has no animated pins.
pub(crate) fn controlled_retry_scope(
    playback: f32, fix_xz: f32, has_translation_locks: bool,
) -> FatalResult<Option<bool>> {
    let guard = SOLVER.lock().map_err(|_| Fatal::invariant("CONTROL_PLAN: solver lock poisoned"))?;
    let state = guard.as_ref().ok_or_else(|| Fatal::invariant("CONTROL_PLAN: no live state"))?;
    if !control_plan::driven(state) { return Ok(None); }
    if state.object_motion.active() && (playback != 1.0 || fix_xz != 0.0) {
        return Err(Fatal::invariant("PDRD_OBJECT_ANIMATION: playback or fix-xz conflicts with channel animation"));
    }
    Ok(Some(cpu_retry_state_supported(state, playback, fix_xz, has_translation_locks)))
}

pub(crate) fn ordinary_retry_scope(
    playback: f32,
    fix_xz: f32,
    has_translation_locks: bool,
) -> Result<bool, Fatal> {
    if env!("PPF_BACKEND") != "cpu" {
        return Ok(false);
    }
    let guard = SOLVER.lock().map_err(|_| Fatal::invariant("ORDINARY_RETRY: solver lock poisoned"))?;
    let state = guard.as_ref().ok_or_else(|| Fatal::invariant("ORDINARY_RETRY: no live state"))?;
    Ok(ordinary_retry_state_supported(state, playback, fix_xz, has_translation_locks))
}

pub(crate) unsafe fn advance_ordinary_inputs(
    result: &mut StepResult, continuation: u64, rejection_budget: u32,
) -> u64 {
    advance_entry(result, Some((continuation, rejection_budget)), step::StandardRetryRoute::Ordinary, None)
}

/// Capture the exact pre-override previous-position seed. Angular velocity
/// seeds accumulate, so every candidate must restore these bytes before its
/// h-specific overrides are applied.
#[no_mangle]
pub unsafe extern "C" fn adaptive_retry_capture_seed() {
    let Ok(mut guard) = SOLVER.lock() else { fatal_exit(Fatal::invariant("CG_RETRY_SEED: solver lock poisoned")); };
    let Some(state) = guard.as_mut() else { fatal_exit(Fatal::invariant("CG_RETRY_SEED: solver not initialized")); };
    if state.adaptive_seed_prev.len() != 0 {
        drop(guard);
        fatal_exit(Fatal::invariant("CG_RETRY_SEED: device snapshot was not discarded before capture"));
    }
    if state.positions_prev.len() == 0 {
        drop(guard);
        fatal_exit(Fatal::invariant("CG_RETRY_SEED: cannot capture an empty previous-position buffer"));
    }
    if let Err(fatal) = with_device(|device| {
        if let Err(error) = state.adaptive_seed_prev.size(device, state.positions_prev.len(), ppf_cts_compute::AllocLabel("adaptive.retry.seed_prev")) {
            let original = Fatal::from(error);
            if let Err(cleanup) = state.adaptive_seed_prev.free(device) {
                ::log::error!("CG_RETRY_SEED: allocation failed and device snapshot cleanup also failed: {:?}", cleanup);
            }
            return Err(original);
        }
        if let Err(error) = ppf_cts_compute::Device::copy(device, state.adaptive_seed_prev.handle(), 0, state.positions_prev.handle(), 0, state.positions_prev.len() * std::mem::size_of::<f32>()) {
            let original = Fatal::from(error);
            if let Err(cleanup) = state.adaptive_seed_prev.free(device) {
                ::log::error!("CG_RETRY_SEED: capture copy failed and device snapshot cleanup also failed: {:?}", cleanup);
            }
            return Err(original);
        }
        Ok(())
    }) { drop(guard); fatal_exit(fatal); }
}

#[no_mangle]
pub unsafe extern "C" fn adaptive_retry_restore_seed() {
    let Ok(mut guard) = SOLVER.lock() else { fatal_exit(Fatal::invariant("CG_RETRY_SEED: solver lock poisoned")); };
    let Some(state) = guard.as_mut() else { fatal_exit(Fatal::invariant("CG_RETRY_SEED: solver not initialized")); };
    if state.adaptive_seed_prev.len() == 0 || state.adaptive_seed_prev.len() != state.positions_prev.len() {
        drop(guard);
        fatal_exit(Fatal::invariant("CG_RETRY_SEED: no matching pre-override seed snapshot"));
    }
    if let Err(fatal) = with_device(|device| ppf_cts_compute::Device::copy(device, state.positions_prev.handle(), 0, state.adaptive_seed_prev.handle(), 0, state.positions_prev.len() * std::mem::size_of::<f32>()).map_err(Fatal::from)) {
        drop(guard); fatal_exit(fatal);
    }
}

#[no_mangle]
pub unsafe extern "C" fn adaptive_retry_discard_seed() {
    let Ok(mut guard) = SOLVER.lock() else { fatal_exit(Fatal::invariant("CG_RETRY_SEED: solver lock poisoned during discard")); };
    let Some(state) = guard.as_mut() else { fatal_exit(Fatal::invariant("CG_RETRY_SEED: solver not initialized during discard")); };
    if state.adaptive_seed_prev.len() == 0 { return; }
    if let Err(fatal) = with_device(|device| state.adaptive_seed_prev.free(device).map_err(Fatal::from)) {
        drop(guard); fatal_exit(fatal);
    }
}

#[no_mangle]
pub unsafe extern "C" fn adaptive_retry_cancel(continuation: u64) {
    let Ok(mut guard) = SOLVER.lock() else { fatal_exit(Fatal::invariant("CG_RETRY_TOKEN_STALE: solver lock poisoned during cancellation")); };
    let Some(state) = guard.as_mut() else { fatal_exit(Fatal::invariant("CG_RETRY_TOKEN_STALE: solver not initialized during cancellation")); };
    if continuation == 0 || state.adaptive_retry_token != continuation {
        drop(guard);
        fatal_exit(Fatal::invariant("CG_RETRY_TOKEN_STALE: cancellation token does not match the open retry transaction"));
    }
    state.adaptive_retry_token = 0;
    state.adaptive_retry_start_time = 0.0;
}

static NEXT_ADAPTIVE_RETRY_TOKEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

#[derive(Debug)]
pub(super) struct HostRetryPending { token:u64, dataset:usize, start_bits:u64, failed_h_bits:u32, requires_prepared:bool, kinematics_route:bool, swing_route:bool, newton_root_route:bool, root_generation:Option<u64>, material_generation:Option<(Option<u64>,Option<u64>)> }
#[derive(Clone,Copy)]
pub(crate) struct HostPreparedPlan {dataset:usize,start_bits:u64,continuation:u64,requested_bits:u32,newton_root:bool,controlled:bool,scene_event:Option<f64>,plan:crate::joint_root_motion_state::NativeStep}
impl HostPreparedPlan {pub fn end_s(&self)->f64{self.plan.end_s} pub fn integration_h(&self)->f32{self.plan.integration_dt_s}}
pub(crate) enum HostAdvanceOutcome {
    KinematicsShortened{actual_h:f32,continuation:u64,source:&'static str},
    Accepted(StepResult),
    Refused(StepResult),
    PcgCap{result:StepResult,continuation:u64,failed_dt:f32},
    OrdinaryRetry{result:StepResult,continuation:u64,failed_dt:f32},
    PrescribedRejected{refusal:step::PrescribedRefusal,continuation:u64},
    FemMaterialRejected{refusal:step::FemHostRefusal,continuation:u64},
    SwingSampleRejected{refusal:step::SwingHostRefusal,continuation:u64},
    ChartPathRejected{refusal:step::ChartHostRefusal,continuation:u64},
    MaterialSpinRejected{refusal:step::MaterialSpinHostRefusal,continuation:u64},
    NewtonCapRejected{refusal:step::NewtonCapHostRefusal,continuation:u64},
    SaveRequested{continuation:u64},
}
fn swing_host_scope(state:&state::SolverState,playback:f32)->bool {
    playback==1.0 && !state.hard.active() && state.roots.transaction.is_none() &&
        state.fem_roots.runtime.is_none() && state.joints.swing_retry_scope_supported()
}
fn newton_root_scope(state:&state::SolverState,playback:f32)->bool {
    playback==1.0 && !state.hard.active() && state.fem_roots.runtime.is_none()
        && state.roots.transaction.as_ref().is_some_and(|r|r.single_kinematic_retry_root())
        && state.joints.material_root_retry_scope_supported()
        && state.joints.accepted_material_spin().is_some()
}
pub(crate) fn host_newton_root_scope(playback:f32)->Result<bool,Fatal> {
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_NEWTON_SCOPE: solver lock poisoned"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("HOST_NEWTON_SCOPE: no live state"))?;
    Ok(newton_root_scope(state,playback))
}
/// Read the live installed contract after physical-time parameter sampling.
/// Unknown or unsupported scopes remain on the original C entry path.
pub(crate) fn host_swing_retry_scope(playback:f32)->Result<bool,Fatal>{
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_SWING_SCOPE: solver lock poisoned"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("HOST_SWING_SCOPE: no live state"))?;
    Ok(swing_host_scope(state,playback))
}
pub(crate) fn report_host_fatal(fatal:Fatal)->! {fatal_exit(fatal)}
/// Independent test readback of actual device fields; no scene/time mutation.
#[cfg(all(test,feature="cpu"))]
pub(crate) fn private_sample_prepare_device()->Result<(Vec<u32>,Vec<u32>,Vec<(u32,u32)>,Vec<u32>),Fatal>{
    use ppf_cts_compute::Device as _;
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("private sample solver poisoned"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("private sample solver missing"))?;
    with_device(|device|{
        state.inv_rest2x2.download(device)?;state.inv_rest3x3.download(device)?;state.positions_prev.download(device)?;
        let rest2=state.inv_rest2x2.host().iter().map(|v|v.to_bits()).collect();
        let rest3=state.inv_rest3x3.host().iter().map(|v|v.to_bits()).collect();
        let prev=state.positions_prev.host().iter().map(|v|v.to_bits()).collect();
        let mut face=vec![crate::data::FaceParam::default();state.param_face.len()];
        let bytes=unsafe{std::slice::from_raw_parts_mut(face.as_mut_ptr().cast::<u8>(),face.len()*std::mem::size_of::<crate::data::FaceParam>())};
        device.read(state.param_face.handle(),0,bytes)?;
        let face=face.iter().map(|p|(p.mu.to_bits(),p.lambda.to_bits())).collect();
        Ok((rest2,rest3,face,prev))
    })
}

#[cfg(all(test, feature="cpu"))]
pub(crate) fn private_write_trial_prev(vertex:u32,value:f32)->Result<f32,Fatal>{
    use ppf_cts_compute::Device;
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("private prev: solver lock poisoned"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("private prev: no live state"))?;
    let index=(vertex as usize).checked_mul(3).ok_or_else(||Fatal::invariant("private prev: index overflow"))?;
    if !value.is_finite() || state.adaptive_seed_prev.len()==0 || state.adaptive_seed_prev.len()!=state.positions_prev.len() || index>=state.positions_prev.len() {
        return Err(Fatal::invariant("private prev: invalid seed or index"));
    }
    with_device(|device|{
        let handle=state.positions_prev.handle();let offset=index*std::mem::size_of::<f32>();
        device.write(handle,offset,&value.to_ne_bytes())?;
        let mut bytes=[0u8;4];device.read(handle,offset,&mut bytes)?;Ok(f32::from_ne_bytes(bytes))
    })
}

pub(crate) fn host_seed_capture()->Result<(),Fatal>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_RETRY_SEED: solver lock poisoned"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("HOST_RETRY_SEED: no live state"))?;
    if state.adaptive_seed_prev.len()!=0 || state.positions_prev.len()==0 {return Err(Fatal::invariant("HOST_RETRY_SEED: invalid capture state"));}
    with_device(|device|{
        let operation=(||->Result<(),Fatal>{state.adaptive_seed_prev.size(device,state.positions_prev.len(),ppf_cts_compute::AllocLabel("host.retry.seed_prev"))?;
            #[cfg(all(test, feature="cpu"))] test_device_fault::check(test_device_fault::Point::SeedCaptureCopy)?;
            ppf_cts_compute::Device::copy(device,state.adaptive_seed_prev.handle(),0,state.positions_prev.handle(),0,state.positions_prev.len()*std::mem::size_of::<f32>())?;Ok(())})();
        if let Err(mut original)=operation {
            let cleanup=(|| -> Result<(),ppf_cts_compute::Fault> {
                #[cfg(all(test, feature="cpu"))] test_device_fault::check(test_device_fault::Point::SeedCaptureCleanupFree)?;
                state.adaptive_seed_prev.free(device)
            })();
            if let Err(cleanup)=cleanup {original.detail.push_str(&format!("; seed cleanup failed: {cleanup:?}"));}return Err(original);
        }Ok(())
    })
}
pub(crate) fn host_seed_restore()->Result<(),Fatal>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_RETRY_SEED: solver lock poisoned"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("HOST_RETRY_SEED: no live state"))?;
    if state.adaptive_seed_prev.len()==0 || state.adaptive_seed_prev.len()!=state.positions_prev.len(){return Err(Fatal::invariant("HOST_RETRY_SEED: no matching seed"));}
    with_device(|device|{
        #[cfg(all(test, feature="cpu"))] test_device_fault::check(test_device_fault::Point::SeedRestoreCopy)?;
        ppf_cts_compute::Device::copy(device,state.positions_prev.handle(),0,state.adaptive_seed_prev.handle(),0,state.positions_prev.len()*std::mem::size_of::<f32>()).map_err(Fatal::from)
    })
}
pub(crate) fn host_seed_discard()->Result<(),Fatal>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_RETRY_SEED: solver lock poisoned"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("HOST_RETRY_SEED: no live state"))?;
    if state.adaptive_seed_prev.len()==0{return Ok(());}
    with_device(|device|{
        #[cfg(all(test, feature="cpu"))] test_device_fault::check(test_device_fault::Point::SeedDiscardFree)?;
        state.adaptive_seed_prev.free(device).map_err(Fatal::from)
    })
}
pub(crate) fn cancel_host_retry(token:u64)->Result<(),Fatal>{
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_RETRY_CANCEL: solver lock poisoned"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("HOST_RETRY_CANCEL: no live state"))?;
    if token==0 || state.host_retry_pending.as_ref().is_none_or(|p|p.token!=token) {return Err(Fatal::invariant("HOST_RETRY_CANCEL: continuation mismatch"));}
    state.host_retry_pending=None;Ok(())
}
/// Host-only typed route. C entry points never expose or consume a FEM token.
pub(crate) unsafe fn prepare_initial_newton_root_plan(requested_h:f32)->Result<HostPreparedPlan,Fatal>{
    let live=SCENE.lock().ok().and_then(|slot|slot.as_ref().map(|s|(s.is_live(),s.dataset,s.param)));
    let Some((true,dataset,param))=live else{return Err(Fatal::invariant("HOST_NEWTON_PLAN: no live scene"));};
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_NEWTON_PLAN: solver lock poisoned"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("HOST_NEWTON_PLAN: no live state"))?;
    let start=(*param).time;
    if state.host_retry_pending.is_some() || !newton_root_scope(state,(*param).playback)
        || requested_h.to_bits()!=(*param).dt.to_bits() || !requested_h.is_finite() || requested_h<=0.
        || state.roots.retry_request().is_some() {return Err(Fatal::invariant("HOST_NEWTON_PLAN: invalid initial scope"));}
    let root=state.roots.plan_step(start,requested_h)?;
    let plan=state.fem_roots.plan(start,requested_h,root)?;
    if plan.start_s.to_bits()!=start.to_bits() || !plan.end_s.is_finite() || plan.end_s<=start
        || !plan.integration_dt_s.is_finite() || plan.integration_dt_s<=0. {return Err(Fatal::invariant("HOST_NEWTON_PLAN: invalid endpoint"));}
    Ok(HostPreparedPlan{dataset:dataset as usize,start_bits:start.to_bits(),continuation:0,requested_bits:requested_h.to_bits(),newton_root:true,controlled:false,scene_event:None,plan})
}
pub(crate) unsafe fn prepare_host_plan(continuation:u64,requested_h:f32)->Result<HostPreparedPlan,Fatal>{
    let live=SCENE.lock().ok().and_then(|slot|slot.as_ref().map(|s|(s.is_live(),s.dataset,s.param)));
    let Some((true,dataset,param))=live else{return Err(Fatal::invariant("HOST_RETRY_PLAN: no live scene"));};
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_RETRY_PLAN: solver lock poisoned"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("HOST_RETRY_PLAN: no live state"))?;
    let pending=state.host_retry_pending.as_ref().ok_or_else(||Fatal::invariant("HOST_RETRY_PLAN: missing continuation"))?;
    let start=(*param).time;
    if continuation==0 || pending.token!=continuation || pending.dataset!=dataset as usize || pending.start_bits!=start.to_bits() ||
        requested_h.to_bits()!=(*param).dt.to_bits() || !requested_h.is_finite() || requested_h<=0. ||
        requested_h>=f32::from_bits(pending.failed_h_bits) || (*param).playback!=1. || state.roots.retry_request().is_some() ||
        (pending.material_generation.is_none() && (state.roots.has_control_events() || state.fem_roots.runtime.is_some())) || (pending.swing_route && !swing_host_scope(state,(*param).playback)) || (pending.newton_root_route && (!newton_root_scope(state,(*param).playback) || pending.root_generation!=state.roots.transaction.as_ref().map(|r|r.hard_epoch().0))) ||
        pending.material_generation.is_some_and(|g|g!=(state.joints.accepted_material_spin().map(|x|x.generation),state.joints.soft.accepted_material_spin().map(|x|x.generation))) {
        return Err(Fatal::invariant("HOST_RETRY_PLAN: continuation, scope, clock or h mismatch"));
    }
    let root=state.roots.plan_step(start,requested_h)?;
    let plan=state.fem_roots.plan(start,requested_h,root)?;
    if !plan.start_s.is_finite() || plan.start_s.to_bits()!=start.to_bits() || !plan.end_s.is_finite() || plan.end_s<=start ||
        !plan.integration_dt_s.is_finite() || plan.integration_dt_s<=0. {
        return Err(Fatal::invariant("HOST_RETRY_PLAN: invalid planned endpoint"));
    }
    Ok(HostPreparedPlan{dataset:dataset as usize,start_bits:start.to_bits(),continuation,requested_bits:requested_h.to_bits(),newton_root:pending.newton_root_route,controlled:false,scene_event:None,plan})
}
pub(crate) unsafe fn advance_host(continuation:u64,budget:u32,allow_cg:bool,allow_fem:bool,prepared:Option<HostPreparedPlan>)->Result<HostAdvanceOutcome,Fatal>{
    advance_host_impl(continuation,budget,allow_cg,allow_fem,false,prepared,false,None,None)
}
pub(crate) unsafe fn advance_host_swing(continuation:u64,budget:u32,allow_cg:bool,prepared:Option<HostPreparedPlan>)->Result<HostAdvanceOutcome,Fatal>{
    advance_host_impl(continuation,budget,allow_cg,false,true,prepared,false,None,None)
}
pub(crate) fn host_kinematics_retry_scope(playback:f32)->Result<bool,Fatal> {
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("KINEMATICS_SCOPE: solver lock poisoned"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("KINEMATICS_SCOPE: no live state"))?;
    Ok(playback.is_finite() && playback > 0.0 && !state.hard.active()
        && state.roots.transaction.is_none() && state.fem_roots.runtime.is_none())
}

pub(crate) unsafe fn prepare_kinematics_plan(
    continuation: u64, requested_h: f32, next_event: Option<f64>,
) -> Result<HostPreparedPlan, Fatal> {
    let live = SCENE.lock().ok().and_then(|slot| slot.as_ref().map(|s| (s.is_live(), s.dataset, s.param)));
    let Some((true, dataset, param)) = live else {return Err(Fatal::invariant("KINEMATICS_PLAN: no live scene"));};
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("KINEMATICS_PLAN: solver lock poisoned"))?;
    let state = guard.as_mut().ok_or_else(|| Fatal::invariant("KINEMATICS_PLAN: no live state"))?;
    let controlled = control_plan::driven(state);
    let start = (*param).time;
    if !(*param).playback.is_finite() || (*param).playback <= 0.0 || state.hard.active()
        || (!controlled && (state.roots.transaction.is_some() || state.fem_roots.runtime.is_some()))
        || requested_h.to_bits() != (*param).dt.to_bits() || !requested_h.is_finite() || requested_h <= 0.0
        || state.roots.retry_request().is_some() || state.adaptive_retry_token != 0
    {
        return Err(Fatal::invariant("KINEMATICS_PLAN: incompatible controller, stale duration or invalid playback"));
    }
    // Validate before touching the seed or emitting new host input.
    match (&state.host_retry_pending, continuation) {
        (None, 0) => {
            if controlled {
                // A release/takeover at this accepted start can change the
                // next root boundary. Apply it once, before ANY sampling.
                with_device(|device| roots::control_boundary(device, &*dataset, state, param))?;
            }
        }
        (Some(p), token) if token != 0 && p.token == token && p.dataset == dataset as usize
            && p.start_bits == start.to_bits() && requested_h < f32::from_bits(p.failed_h_bits)
            && (!controlled || p.root_generation == state.roots.transaction.as_ref().map(|r| r.hard_epoch().0))
            && p.material_generation.is_none_or(|g| g == (
                state.joints.accepted_material_spin().map(|x| x.generation),
                state.joints.soft.accepted_material_spin().map(|x| x.generation),
            )) => {}
        _ => return Err(Fatal::invariant("KINEMATICS_PLAN: continuation, scope, clock or h mismatch")),
    }
    let plan = control_plan::plan(state, start, requested_h, (*param).playback, next_event)?;
    Ok(HostPreparedPlan {dataset:dataset as usize, start_bits:start.to_bits(), continuation,
        requested_bits:requested_h.to_bits(), newton_root:false, controlled, scene_event:next_event, plan})
}

pub(crate) unsafe fn advance_host_kinematics(
    continuation: u64, budget: u32, allow_cg: bool, prepared: Option<HostPreparedPlan>,
    affine_pins: Option<&crate::scene::AffinePinPrefix<'_>>,
) -> Result<HostAdvanceOutcome, Fatal> {
    advance_host_impl(continuation,budget,allow_cg,false,false,prepared,true,affine_pins,None)
}
pub(crate) unsafe fn advance_host_impl(continuation:u64,budget:u32,allow_cg:bool,allow_fem:bool,allow_swing:bool,prepared:Option<HostPreparedPlan>,allow_kinematics:bool,
    affine_pins:Option<&crate::scene::AffinePinPrefix<'_>>,soft_pull:Option<&crate::scene::SoftPullSampler<'_>>)->Result<HostAdvanceOutcome,Fatal>{
    let live=SCENE.lock().ok().and_then(|slot|slot.as_ref().map(|s|(s.is_live(),s.dataset,s.param)));
    let Some((true,dataset,param))=live else{return Err(Fatal::invariant("HOST_RETRY: no live scene"));};
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("HOST_RETRY: solver lock poisoned"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("HOST_RETRY: no live state"))?;
    if allow_fem && allow_swing || (allow_swing && !swing_host_scope(state,(*param).playback)) {
        return Err(Fatal::invariant("HOST_RETRY: incompatible swing or FEM scope"));
    }
    if state.adaptive_retry_token!=0 {return Err(Fatal::invariant("HOST_RETRY: C continuation active"));}
    let start=(*param).time;let h=(*param).dt;
    if continuation==0 {
        if state.host_retry_pending.is_some(){return Err(Fatal::invariant("HOST_RETRY: stale open continuation"));}
    }else{
        let pending=state.host_retry_pending.as_ref().ok_or_else(||Fatal::invariant("HOST_RETRY: missing continuation"))?;
        if pending.token!=continuation || pending.dataset!=dataset as usize || pending.start_bits!=start.to_bits() ||
            !h.is_finite() || h<=0. || h>=f32::from_bits(pending.failed_h_bits) || pending.kinematics_route!=allow_kinematics || pending.swing_route!=allow_swing || (pending.newton_root_route && (!newton_root_scope(state,(*param).playback) || pending.root_generation!=state.roots.transaction.as_ref().map(|r|r.hard_epoch().0) || pending.material_generation!=Some((state.joints.accepted_material_spin().map(|x|x.generation),state.joints.soft.accepted_material_spin().map(|x|x.generation))))) || (pending.requires_prepared && prepared.is_none()) {
            return Err(Fatal::invariant("HOST_RETRY: continuation, scene, clock or h mismatch"));
        }
    }
    if let Some(plan)=prepared {
        if plan.dataset!=dataset as usize || plan.start_bits!=start.to_bits() || plan.continuation!=continuation || plan.requested_bits!=h.to_bits(){return Err(Fatal::invariant("HOST_RETRY_PLAN: prepared identity mismatch"));}
    }
    let controlled = control_plan::driven(state);
    if controlled {
        let sample = prepared.filter(|p| p.controlled)
            .ok_or_else(|| Fatal::invariant("CONTROL_PLAN: driven host step requires a prepared endpoint"))?;
        let expected = control_plan::plan(state, start, h, (*param).playback, sample.scene_event)?;
        if expected != sample.plan {
            return Err(Fatal::invariant("CONTROL_PLAN: endpoint changed after host sampling"));
        }
    }
    let newton_enabled=prepared.is_some_and(|p|p.newton_root);
    let accepted_clock = || (
        (*param).time.to_bits(), (*param).time_f32.to_bits(), (*param).prev_dt.to_bits(),
    );
    let before_clock = accepted_clock();
    let (result,domain,pcg_failed_dt) = with_device(|device| {
        let before = (controlled && ordinary_retry_audit_enabled())
            .then(|| OrdinaryBoundary::capture(device, state)).transpose()?;
        let outcome = step::advance_host(device, &*dataset, param, state,
            controlled || continuation != 0, budget, allow_cg, allow_fem, allow_swing,
            newton_enabled, prepared.map(|p|p.plan), allow_kinematics, affine_pins, soft_pull)?;
        if controlled && !outcome.0.success() && accepted_clock() != before_clock {
            return Err(Fatal::invariant("CONTROL_RETRY: refusal changed the accepted clock"));
        }
        if let Some(before) = before {
            let after = OrdinaryBoundary::capture(device, state)?;
            let verdict = if outcome.0.success() {
                "accepted"
            } else if before == after {
                "rollback_identical"
            } else {
                return Err(Fatal::invariant("CONTROL_RETRY_AUDIT: refused trial changed accepted state"));
            };
            after.emit(verdict, before_clock.0, h, accepted_clock());
            #[cfg(all(test, feature="cpu"))]
            controlled_retry_test::observe(state, &after, verdict, before_clock.0, h,
                prepared.expect("controlled audit requires a plan").plan, accepted_clock());
        }
        Ok(outcome)
    })?;
    let prev_material_generation = state.host_retry_pending.as_ref().and_then(|p| p.material_generation);
    state.host_retry_pending=None;
    let actual_pcg_dt=if (newton_enabled || controlled || allow_kinematics) && result.retry_reason==crate::data::RETRY_REASON_PCG_MAX_ITERATIONS {
        pcg_failed_dt.filter(|v|v.is_finite() && *v>0.).ok_or_else(||Fatal::invariant("HOST_RETRY_PCG: invalid actual trial dt"))?
    } else {h};
    let (failed_h,can_continue)=match domain.as_ref() {
        Some(step::HostDomainRefusal::Kinematics(refusal))=>(h,refusal.native_rejections<budget),
        Some(step::HostDomainRefusal::Prescribed(r)) => (r.failed_dt, r.native_rejections < budget),
        Some(step::HostDomainRefusal::Fem(refusal))=>(f32::from_bits(refusal.token.dt_bits),refusal.native_rejections<budget),
        Some(step::HostDomainRefusal::Swing(refusal))=>(f32::from_bits(refusal.token.dt_bits),refusal.native_rejections<budget),
        Some(step::HostDomainRefusal::Chart(refusal))=>(f32::from_bits(refusal.token.dt_bits),refusal.native_rejections<budget),
        Some(step::HostDomainRefusal::MaterialSpin(refusal))=>(refusal.failed_dt,refusal.native_rejections<budget),
        Some(step::HostDomainRefusal::NewtonCap(refusal))=>(refusal.failed_dt,refusal.native_rejections<budget),
        None=>(actual_pcg_dt,allow_cg && adaptive_retry::may_continue(result.retry_reason,result.retry_rejections,budget)),
    };
    let token=if can_continue {
        let token=NEXT_ADAPTIVE_RETRY_TOKEN.fetch_update(std::sync::atomic::Ordering::Relaxed,std::sync::atomic::Ordering::Relaxed,|n|n.checked_add(1))
            .map_err(|_|Fatal::invariant("HOST_RETRY: continuation exhausted"))?;
        let newton_root_route=newton_enabled && newton_root_scope(state,(*param).playback);
        let material_generation=(newton_root_route || matches!(domain.as_ref(),Some(step::HostDomainRefusal::MaterialSpin(_)))).then(||(state.joints.accepted_material_spin().map(|x|x.generation),state.joints.soft.accepted_material_spin().map(|x|x.generation))).or_else(|| if prepared.is_some() { prev_material_generation } else { None });
        let root_generation=if newton_root_route || controlled {state.roots.transaction.as_ref().map(|r|r.hard_epoch().0)} else {None};
        state.host_retry_pending=Some(HostRetryPending{token,dataset:dataset as usize,start_bits:start.to_bits(),failed_h_bits:failed_h.to_bits(),requires_prepared:(domain.is_some() && !matches!(domain.as_ref(),Some(step::HostDomainRefusal::Kinematics(_))))||prepared.is_some(),kinematics_route:allow_kinematics,swing_route:allow_swing,newton_root_route,root_generation,material_generation});token
    }else{0};
    if let Some(refusal)=domain {match refusal {
        step::HostDomainRefusal::Kinematics(refusal)=>{ let playback=(*param).playback; let actual_h=refusal.actual_dt/playback; if !actual_h.is_finite() || actual_h<=0.0 || actual_h>=h {return Err(Fatal::invariant("KINEMATICS_RETRY: invalid scene duration"));} Ok(HostAdvanceOutcome::KinematicsShortened{actual_h,continuation:token,source:refusal.source}) },
        step::HostDomainRefusal::Prescribed(refusal) => Ok(HostAdvanceOutcome::PrescribedRejected {refusal, continuation:token}),
        step::HostDomainRefusal::Fem(refusal)=>Ok(HostAdvanceOutcome::FemMaterialRejected{refusal,continuation:token}),
        step::HostDomainRefusal::Swing(refusal)=>Ok(HostAdvanceOutcome::SwingSampleRejected{refusal,continuation:token}),
        step::HostDomainRefusal::Chart(refusal)=>Ok(HostAdvanceOutcome::ChartPathRejected{refusal,continuation:token}),
        step::HostDomainRefusal::MaterialSpin(refusal)=>Ok(HostAdvanceOutcome::MaterialSpinRejected{refusal,continuation:token}),
        step::HostDomainRefusal::NewtonCap(refusal)=>Ok(HostAdvanceOutcome::NewtonCapRejected{refusal,continuation:token}),
    }} else if result.success(){Ok(HostAdvanceOutcome::Accepted(result))}
    else if result.retry_reason==crate::data::RETRY_REASON_PCG_MAX_ITERATIONS {Ok(HostAdvanceOutcome::PcgCap{result,continuation:token,failed_dt:actual_pcg_dt})}
    else {Ok(HostAdvanceOutcome::Refused(result))}
}

unsafe fn advance_entry(
    result: *mut StepResult, retry: Option<(u64, u32)>, route: step::StandardRetryRoute,
    soft_pull: Option<&crate::scene::SoftPullSampler<'_>>,
) -> u64 {
    if result.is_null() {
        return 0;
    }
    // Opened pessimistic: every field is overwritten by a successful step, and
    // a failure before the driver runs leaves a record that says no progress
    // was made rather than one that says a clean step was taken.
    (*result).time = 0.0;
    (*result).ccd_success = true;
    (*result).pcg_success = true;
    (*result).intersection_free = true;
    (*result).newton_progress = false;
    (*result).pin_feasible = true;
    (*result).contact_separated = true;
    (*result).retry_reason = crate::data::RETRY_REASON_NONE;
    (*result).retry_iterations = 0;
    (*result).retry_residual = 0.0;
    (*result).retry_rejections = 0;

    let live = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| (scene.is_live(), scene.dataset, scene.param)));
    let Some((true, dataset, param)) = live else {
        fatal_exit(Fatal::invariant(
            "solver driver: advance() was called before initialize() succeeded",
        ));
    };
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        fatal_exit(Fatal::invariant(
            "solver driver: initialize() accepted this scene without sizing the solver state",
        ));
    };
    let ordinary = route == step::StandardRetryRoute::Ordinary;
    if ordinary && (retry.is_none_or(|(_, budget)| budget > adaptive_retry::ORDINARY_MAX_REJECTIONS)
        || !ordinary_retry_state_supported(
        state, (*param).playback, (*param).fix_xz, (*dataset).translation_lock.size != 0,
    )) {
        drop(guard);
        fatal_exit(Fatal::invariant("ORDINARY_RETRY: live native state is outside the rollback scope"));
    }
    // Use the accepted clock from before any candidate work. A typed failure
    // alone is not permission to continue if accepted history has advanced.
    let accepted_clock = || (
        (*param).time.to_bits(), (*param).time_f32.to_bits(), (*param).prev_dt.to_bits(),
    );
    let start_clock = ordinary.then(|| accepted_clock());
    let (skip_boundary, budget) = retry.map(|(token, budget)| {
        if token == 0 {
            if state.adaptive_retry_token != 0 {
                fatal_exit(Fatal::invariant("CG_RETRY_TOKEN_STALE: a new physical step arrived while a retry transaction remained open"));
            }
            (false, budget)
        } else {
            if !adaptive_retry::continuation_matches(
                state.adaptive_retry_token, token,
                state.adaptive_retry_start_time, (*param).time,
            ) {
                fatal_exit(Fatal::invariant("CG_RETRY_TOKEN_STALE: continuation token does not match the accepted start time"));
            }
            (true, budget)
        }
    }).unwrap_or((false, 0));
    // Safety: `backend.rs` owns both records for the whole run, and the host's
    // step loop calls one backend entry point at a time, so no other reference
    // to the scene's buffers is alive here.
    let outcome = match with_device(|device| {
        let audit = ordinary && ordinary_retry_audit_enabled();
        let before = audit.then(|| OrdinaryBoundary::capture(device, state)).transpose()?;
        let requested = (*param).dt;
        let outcome = step::advance_standard(device, &*dataset, param, state,
            retry.map(|_|(skip_boundary,budget)), route, soft_pull)?;
        if let Some(before) = before {
            let after = OrdinaryBoundary::capture(device, state)?;
            let before_clock = start_clock.expect("ordinary audit clock");
            let after_clock = accepted_clock();
            if adaptive_retry::ordinary_retryable(&outcome) {
                if before != after || before_clock != after_clock {
                    return Err(Fatal::invariant("ORDINARY_RETRY_AUDIT: refused trial changed accepted device state"));
                }
                after.emit("rollback_identical", before_clock.0, requested, after_clock);
            } else if outcome.success() {
                after.emit("accepted", before_clock.0, requested, after_clock);
            }
        }
        Ok(outcome)
    }) {
        Ok(outcome) => outcome,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    };
    let returned_token = if let Some((continuation, budget)) = retry {
        let can_retry = if ordinary {
            let typed = adaptive_retry::ordinary_retryable(&outcome);
            if typed && start_clock != Some(accepted_clock()) {
                drop(guard);
                fatal_exit(Fatal::invariant("ORDINARY_RETRY: failed trial changed the accepted clock"));
            }
            typed && outcome.retry_rejections < budget
        } else {
            adaptive_retry::may_continue(outcome.retry_reason, outcome.retry_rejections, budget)
        };
        if can_retry {
            let token = if continuation == 0 {
                match NEXT_ADAPTIVE_RETRY_TOKEN.fetch_update(
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                    |n| n.checked_add(1),
                ) {
                    Ok(token) => token,
                    Err(_) => {
                        state.adaptive_retry_token = 0;
                        fatal_exit(Fatal::invariant("CG_RETRY_TOKEN_EXHAUSTED: continuation IDs exhausted"));
                    }
                }
            } else {
                continuation
            };
            state.adaptive_retry_token = token;
            state.adaptive_retry_start_time = (*param).time;
            token
        } else {
            state.adaptive_retry_token = 0;
            state.adaptive_retry_start_time = 0.0;
            0
        }
    } else {
        state.adaptive_retry_token = 0;
        state.adaptive_retry_start_time = 0.0;
        0
    };
    *result = outcome;
    returned_token
}

/// Copy the committed positions into the arrays `backend.rs` reads.
///
/// `fetch()` copies `vertex.curr` and `vertex.prev` device-to-host. The solve
/// runs over device allocations (`SolverState::positions`), so the host `CVec`s
/// inside `DataSet` still hold the pose the step began from until this function
/// writes them.
///
/// AN EMPTY OR SILENTLY-FAILING `fetch()` IS THE FROZEN-ANIMATION DEFECT, and it
/// is a measured one: every frame writes the build-time pose, the run completes,
/// and nothing in the output says the solve was discarded. So every path out of
/// this function either copies or is fatal, and none returns quietly.
#[no_mangle]
pub extern "C" fn fetch() {
    let Some(dataset) = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| scene.dataset))
    else {
        fatal_exit(Fatal::invariant(
            "solver driver: fetch() was called with no live scene, so the frame would carry the \
             build-time pose with nothing in the output saying so",
        ));
    };
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        fatal_exit(Fatal::invariant(
            "solver driver: fetch() was called before initialize() sized the solver state",
        ));
    };
    let vertices = state.sizes.vertices;
    if vertices == 0 {
        return;
    }
    let downloaded = with_device(|device| {
        state
            .positions
            .download(device)
            .and_then(|()| state.positions_prev.download(device))
            // THE STATISTICS COUNTER RIDES THE SAME READBACK: it is per-frame
            // telemetry, so it is read once at the frame boundary rather than
            // per Newton iteration, and it carries the count the LAST
            // iteration's assembly deposited.
            .and_then(|()| state.statistics_contact_count.download(device))
            .map_err(|fault| {
                Fatal::invariant(&format!(
                    "solver driver: the committed positions could not be read back ({fault:?}), \
                     so this frame would carry the previous pose with nothing in the output \
                     saying so"
                ))
            })
    });
    if let Err(fatal) = downloaded {
        drop(guard);
        fatal_exit(fatal);
    }
    // Safety: `backend.rs` owns the dataset for the whole run and calls one
    // backend entry point at a time, and both `CVec`s hold `vertices` position
    // triples, which is what `allocate` sized the device buffers to.
    unsafe {
        std::ptr::copy_nonoverlapping(
            state.positions.host().as_ptr(),
            (*dataset).vertex.curr.data as *mut f32,
            3 * vertices,
        );
        std::ptr::copy_nonoverlapping(
            state.positions_prev.host().as_ptr(),
            (*dataset).vertex.prev.data as *mut f32,
            3 * vertices,
        );
        let objects = state.statistics_contact_count.len();
        if objects > 0 {
            std::ptr::copy_nonoverlapping(
                state.statistics_contact_count.host().as_ptr(),
                (*dataset).statistics_contact_count.data,
                objects,
            );
        }
    }
}

/// Copy the crept inverse rest matrices into the arrays `save_state` serializes.
///
/// NOT EMPTY ANY MORE, and its old comment is why: it read "`inv_rest2x2` and
/// `inv_rest3x3` are the host's own arrays, and the plasticity creep, when it
/// lands, writes them in place", which stopped being true when they became
/// staged buffers. That is the THIRD comment in this file to describe a live
/// defect the moment the model under it changed; see [`fetch`] and
/// [`fetch_rest_angles`].
///
/// A DOWNLOAD IS NEEDED, as in [`fetch`], and this is the FOURTH comment in
/// this file to have described a live defect the moment the model under it
/// changed. It read "NO DOWNLOAD IS NEEDED ... these are `StagedBuffer`s and
/// every writer is a host writer, so the mirror is the authority", which stopped
/// being true when the plastic commit became a kernel: the device is the
/// authority now and the mirror is stale from the commit until this reads it.
#[no_mangle]
pub extern "C" fn fetch_inv_rest() {
    let Some(dataset) = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| scene.dataset))
    else {
        return;
    };
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        return;
    };
    // Safety: `backend.rs` owns the dataset for the whole run, and each staged
    // buffer was sized from its own array at `allocate`.
    let read = with_device(|device| {
        state
            .inv_rest2x2
            .download(device)
            .and_then(|()| state.inv_rest3x3.download(device))
            .map_err(|fault| {
                Fatal::invariant(&format!(
                    "solver driver: the crept rest matrices could not be read back \
                     ({fault:?}), so a checkpoint would carry the build-time rest shape \
                     with nothing in the output saying so"
                ))
            })
    });
    if let Err(fatal) = read {
        drop(guard);
        fatal_exit(fatal);
    }
    unsafe {
        let n2 = state.inv_rest2x2.len();
        if n2 > 0 {
            std::ptr::copy_nonoverlapping(
                state.inv_rest2x2.host().as_ptr(),
                (*dataset).inv_rest2x2.data as *mut f32,
                n2,
            );
        }
        let n3 = state.inv_rest3x3.len();
        if n3 > 0 {
            std::ptr::copy_nonoverlapping(
                state.inv_rest3x3.host().as_ptr(),
                (*dataset).inv_rest3x3.data as *mut f32,
                n3,
            );
        }
    }
}

/// Copy the crept vertex properties back into the array `save_state` serializes.
///
/// THIS IS NOT EMPTY, and residency is why. `VertexProp::rest_bend_angle`
/// creeps in `SolverState::prop_vertex`, which is device-resident, so without
/// this copy a checkpoint holds the BUILD-TIME rest angles and the run
/// completes with nothing saying so.
///
/// `HingeProp::rest_angle` is NOT here: hinge props are host-resident, so this
/// backend mutates them in place and a crept rest angle is already in the array
/// `save_state` serializes.
#[no_mangle]
pub extern "C" fn fetch_rest_angles() {
    let Some(dataset) = SCENE
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|scene| scene.dataset))
    else {
        return;
    };
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        return;
    };
    let count = state.prop_vertex.len();
    if count == 0 {
        return;
    }
    // Safety: `backend.rs` owns the dataset for the whole run and calls one
    // backend entry point at a time, and the staged buffer was sized from this
    // very array at `allocate`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            state.prop_vertex.host().as_ptr(),
            (*dataset).prop.vertex.data,
            count.min((*dataset).prop.vertex.size as usize),
        );
    }
}

/// The empty dynamic-CSR contract: a backend with no assembled contact matrix
/// reports no values and no rows, which is what the checkpoint writer expects.
///
/// # Safety
/// Both out-parameters must be writable.
#[no_mangle]
pub unsafe extern "C" fn fetch_dyn_counts(n_value: *mut u32, n_offset: *mut u32) {
    if !n_value.is_null() {
        *n_value = 0;
    }
    if !n_offset.is_null() {
        *n_offset = 0;
    }
}

/// # Safety
/// Pointers are unused while the dynamic matrix is empty.
#[no_mangle]
pub unsafe extern "C" fn fetch_dyn(_index: *mut u32, _value: *mut f32, _offset: *mut u32) {}

/// # Safety
/// Pointers are unused while the dynamic matrix is empty.
#[no_mangle]
pub unsafe extern "C" fn update_dyn(_index: *const u32, _offset: *const u32) {}

/// Rebuild the pin indices and the per-element `fixed` flags for this step.
///
/// See `constraint::rebuild` for what this owes and what it deliberately does
/// not do (it must not write a pin's position into `vertex.curr`).
///
/// # Safety
/// `constraint` must point at a live `Constraint`.
#[no_mangle]
pub unsafe extern "C" fn update_constraint(constraint: *const Constraint) {
    prepare_c_result(update_constraint_core(constraint), "update_constraint", true, false);
}

unsafe fn update_constraint_core(constraint: *const Constraint) -> Result<(), PrepareError> {
    if constraint.is_null() {
        return Err(Fatal::invariant(
            "solver driver: update_constraint received a null Constraint",
        ).into());
    }
    let view = require_scene_result()?;
    let mut guard = prepare_solver()?;
    let state = guard.as_mut().unwrap();
    if let Err(fatal) = constraint::rebuild(&view, &*constraint) {
        return Err(fatal.into());
    }
    // COPY THE PINS, do not keep the handles. `backend.rs` drops the previous
    // `Constraint` and frees its buffers as it assigns the new one, so a
    // pointer kept from here to `advance()` would address freed memory. The
    // CUDA backend does not have the problem because its own `update_constraint`
    // uploads the arrays to the device, which is this copy.
    //
    // `DataSet::constraint` is NOT a substitute: `backend.rs` never assigns it,
    // so it holds whatever scene build left there, and a step reading it would
    // honor last week's pins with nothing in the output to say so.
            let fix = scene::slice(&(*constraint).fix);
            let pull = scene::slice(&(*constraint).pull);
            if let Err(fatal) = with_device(|device| state.stash_pins(device, fix, pull)) {
                drop(guard);
                return Err(fatal.into());
            }
            // THE PER-VERTEX PIN INDICES MUST REACH THE DEVICE TOO, and this is
            // the only place that does it. `constraint::rebuild` has just
            // rewritten `fix_index` and `pull_index` in the host `DataSet` from
            // the new pin set, and nothing else carries those two fields
            // across. Without the restage below the staged buffer keeps what
            // `allocate()` put there, so the momentum row's
            // `prop[i].fix_index > 0` gate and the Dirichlet `dof_mask` both
            // read the BUILD-TIME pin set: a pin reaching its `unpin_time` is
            // released on the host and still prescribed on the device, and the
            // vertex assembles no row at all while `compute_target` has already
            // stopped driving it. A scene with a static pin set is unaffected,
            // which is why this is invisible to the sweep.
            //
            // ONLY THE TWO INDICES ARE COPIED. A wholesale copy from the
            // `DataSet` would be wrong in this direction: the staged buffer is
            // the AUTHORITY for `rest_bend_angle`, which `plasticity.rs` creeps
            // through `at()` every step and pushes back to the `DataSet` only at
            // checkpoint time, so copying the whole record would reset every
            // crept rod rest angle to its build-time value. The mirror image of
            // that hazard, a host write clobbering the device's crept values, is
            // guarded in `plasticity.rs`, which downloads them before it writes
            // the host array.
            if let Err(fatal) = with_device(|device| {
                state.restage_pin_indices(device, view.vertex_props_mut())?;
                // THE PER-ELEMENT `fixed` FLAGS TOO, which `constraint::rebuild`
                // has just recomputed as the AND over each element's vertices
                // and which the CONTACT kernels read through `MeshRefs`. Same
                // defect, different consumer.
                state.restage_element_fixed(device, view.face_props_mut(), view.edge_props_mut(), view.tet_props_mut(), view.hinge_props_mut())
            }) {
                drop(guard);
                return Err(fatal.into());
            }
            let sphere = scene::slice(&(*constraint).sphere);
            let floor = scene::slice(&(*constraint).floor);
            if let Err(fatal) =
                with_device(|device| state.stash_colliders(device, sphere, floor))
            {
                drop(guard);
                return Err(fatal.into());
            }
            let torque_groups = scene::slice(&(*constraint).torque_groups);
            let torque_vertices = scene::slice(&(*constraint).torque_vertices);
            if let Err(fatal) = with_device(|device| {
                state.stash_torque(device, torque_groups, torque_vertices)
            }) {
                drop(guard);
                return Err(fatal.into());
            }
            let stitch = scene::slice(&(*constraint).stitch);
            // SOLVER THEN DEVICE, the order `advance` already takes, so the
            // added lock introduces no new pair to order.
            if let Err(fatal) = with_device(|device| state.stash_stitches(device, stitch)) {
                drop(guard);
                return Err(fatal.into());
            }
    // NOTHING IN THIS RECORD IS REFUSED PER STEP ANY MORE. The torque groups
    // were the last entry on that list and are stashed and assembled above, as
    // the analytic colliders and the cross-stitches already were. The list
    // existed because a scene can gain a constraint between steps,
    // `make_constraint` being rebuilt from the schedule every step, so a
    // constraint that switches on at t = 2 is invisible to a gate that only ran
    // at t = 0. That hazard has not gone away: a constraint kind added here
    // that the assembly does not carry owes its check back.

    Ok(())
}

/// Replace this frame's inverse rest matrices and per-element exclusion mask.
///
/// # Safety
/// `update` must point at a live `RestShapeUpdate`.
#[no_mangle]
pub unsafe extern "C" fn update_rest_shape(update: *const RestShapeUpdate) {
    prepare_c_result(update_rest_shape_core(update), "update_rest_shape", true, false);
}

unsafe fn update_rest_shape_core(update: *const RestShapeUpdate) -> Result<(), PrepareError> {
    if update.is_null() {
        return Err(Fatal::invariant(
            "solver driver: update_rest_shape received a null RestShapeUpdate",
        ).into());
    }
    let view = require_scene_result()?;
    let mut guard = prepare_solver()?;
    let state = guard.as_mut().unwrap();
    if state.roots.active() { return Err(Fatal::invariant("ROOT_MOTION_NATIVE_CAPABILITY: explicit input override while roots are active").into()); }
    if let Err(fatal) = rest_shape::apply(&view, &*update) {
        return Err(fatal.into());
    }
    // AND THE STREAMED MATRICES MUST REACH THE DEVICE. `rest_shape::apply` has
    // written the live `DataSet`, but every elastic and strain-limit dispatch
    // reads a STAGED device buffer, seeded once at `allocate()`. Without the
    // restage below a scene carrying rest-shape keyframes simulates against the
    // BUILD-TIME rest pose for the whole run, silently.
    //
    // SOLVER THEN DEVICE, the order `advance` and `update_constraint` already
    // take, so this adds no new pair to order.
            if let Err(fatal) =
                with_device(|device| {
                    state.restage_rest_shape(
                        device,
                        view.inv_rest2x2_mut(),
                        view.inv_rest3x3_mut(),
                    )?;
                    // AND THE `rest_excluded` MASK THIS PATH JUST WROTE.
                    // `rest_shape::apply` sets it on the HOST face props and
                    // the membrane's gate reads it off the DEVICE record
                    // (`kernels/energy/face_force.kernel.cpp:342`), and the
                    // only other uploader of those props is
                    // `update_constraint`, which owns `fixed` and runs on its
                    // own schedule. Without this the mask reaches the device
                    // one frame late: on the frame a face is newly flagged
                    // near-singular the membrane assembles it anyway, against
                    // the freshly restaged near-singular `inv_rest2x2` above,
                    // which is exactly the pairing the exclusion exists to
                    // prevent.
                    //
                    // COPYING `face_prop` INSIDE THIS ENTRY POINT IS WHAT
                    // CLOSES THAT WINDOW: it leaves no stale device state and
                    // no ordering dependence on `update_constraint`, which
                    // touches only `fixed`.
                    //
                    // Only the streamed rest exclusion fields are owned here.
                    state.restage_rest_excluded(device,view.face_props_mut(),view.tet_props_mut())
                })
            {
                drop(guard);
                return Err(fatal.into());
            }

    Ok(())
}

/// Replace this frame's material tables with the streamed ones.
///
/// The animated-parameter path calls this once per step, right after the pin
/// constraint and the streamed rest shape and for the same reason: the energy
/// kernels re-read the material every Newton iteration, so overwriting the
/// tables here drives the material through the step.
///
/// The original DataSet is not a material-update authority. The update
/// validates prospective pressure coverage before touching live buffers,
/// then writes the StagedBuffer host mirror and uploads that same record.
/// Physical shell active/CPU-pressure gates and virtual pressure caps read
/// the current host mirror, while kernels read its device copy. No duplicate
/// material state is maintained in the original DataSet.
///
/// # Safety
/// `update` must point at a live `MaterialParamUpdate` whose four `CVec`s
/// address their stated lengths.
#[no_mangle]
pub unsafe extern "C" fn update_material_params(update: *const MaterialParamUpdate) {
    prepare_c_result(update_material_params_core(update), "update_material_params", true, false);
}

unsafe fn update_material_params_core(update: *const MaterialParamUpdate) -> Result<(), PrepareError> {
    if update.is_null() {
        return Err(Fatal::invariant(
            "solver driver: update_material_params received a null MaterialParamUpdate",
        ).into());
    }
    let update = &*update;
    // The scene must be live for the same reason the other per-step entry
    // points require it: a table streamed before `initialize()` has no staged
    // buffer to land in and would be dropped without a word.
    let scene_handle = require_scene_result()?;
    let mut guard = prepare_solver()?;
    let state = guard.as_mut().unwrap();
    let faces = scene::slice(&update.face);
    let vertices = scene::slice(&update.vertex);
    let edges = scene::slice(&update.edge);
    let hinges = scene::slice(&update.hinge);
    // Reject unregistered zero-to-positive and mixed pressure updates BEFORE
    // any live material table/device buffer is altered. The real Scene
    // topology is immutable; the prospective face params are authoritative.
    if !faces.is_empty() && faces.len()!=state.param_face.len() {
        return Err(Fatal::invariant("effective pressure material update table length mismatch").into());
    }
    let live_faces=if faces.is_empty(){state.param_face.host()}else{faces};
    let data=scene_handle.data();
    state.shell_pressure_caps.validate_effective(data,state.prop_face.host(),live_faces)?;
            if let Err(fatal) = with_device(|device| {
                state.restage_material_params(device, faces, vertices, edges, hinges)
            }) {
                drop(guard);
                return Err(fatal.into());
            }

    Ok(())
}

/// Seed the implicit predictor with a commanded linear velocity.
///
/// # Safety
/// `indices` must address `count` elements.
#[no_mangle]
pub unsafe extern "C" fn override_velocity(
    indices: *const u32,
    count: u32,
    vx: f32,
    vy: f32,
    vz: f32,
    dt: f32,
) {
    prepare_c_result(override_velocity_core(indices, count, vx, vy, vz, dt), "override_velocity", count == 0, false);
}

unsafe fn override_velocity_core(indices: *const u32, count: u32, vx: f32, vy: f32, vz: f32, dt: f32) -> Result<(), PrepareError> {
    let mut guard = prepare_solver()?;
    let state = guard.as_mut().unwrap();
    if state.roots.active() { return Err(Fatal::invariant("ROOT_MOTION_NATIVE_CAPABILITY: explicit input override while roots are active").into()); }
    let Some(indices) = borrow_indices("override_velocity", indices, count)? else {
        return Ok(());
    };
    let view = require_scene_result()?;
    let state::SolverState { positions, positions_prev, seed_indices, .. } = state;
    if let Err(fatal) = with_device(|device| {
        seed::override_velocity(
            device, &view, positions, positions_prev, seed_indices, indices, vx, vy, vz, dt,
        )
    }) {
        drop(guard);
        return Err(fatal.into());
    }

    Ok(())
}

/// Pack the live world position of each listed vertex into `out`.
///
/// # Safety
/// `indices` must address `count` elements and `out` `3 * count` floats.
#[no_mangle]
pub unsafe extern "C" fn gather_current_positions(indices: *const u32, count: u32, out: *mut f32) {
    prepare_c_result(gather_current_positions_core(indices, count, out), "gather_current_positions", count == 0 || out.is_null(), false);
}

unsafe fn gather_current_positions_core(indices: *const u32, count: u32, out: *mut f32) -> Result<(), PrepareError> {
    if out.is_null() {
        return Ok(());
    }
    let mut guard = prepare_solver()?;
    let state = guard.as_mut().unwrap();
    let Some(indices) = borrow_indices("gather_current_positions", indices, count)? else {
        return Ok(());
    };
    let view = require_scene_result()?;
    let out = std::slice::from_raw_parts_mut(out, 3 * count as usize);
    let state::SolverState { positions, seed_indices, seed_out, .. } = state;
    if let Err(fatal) = with_device(|device| {
        seed::gather_current_positions(
            device, &view, positions, seed_indices, seed_out, indices, out,
        )
    }) {
        drop(guard);
        return Err(fatal.into());
    }

    Ok(())
}

/// Add a rigid spin field on top of whatever the linear seed already wrote.
///
/// # Safety
/// `indices` must address `count` elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn override_angular_velocity(
    indices: *const u32,
    count: u32,
    wx: f32,
    wy: f32,
    wz: f32,
    cx: f32,
    cy: f32,
    cz: f32,
    dt: f32,
) {
    prepare_c_result(override_angular_velocity_core(indices, count, wx, wy, wz, cx, cy, cz, dt), "override_angular_velocity", count == 0, false);
}

unsafe fn override_angular_velocity_core(indices: *const u32, count: u32, wx: f32, wy: f32, wz: f32, cx: f32, cy: f32, cz: f32, dt: f32) -> Result<(), PrepareError> {
    let mut guard = prepare_solver()?;
    let state = guard.as_mut().unwrap();
    if state.roots.active() { return Err(Fatal::invariant("ROOT_MOTION_NATIVE_CAPABILITY: explicit input override while roots are active").into()); }
    let Some(indices) = borrow_indices("override_angular_velocity", indices, count)? else {
        return Ok(());
    };
    let view = require_scene_result()?;
    let state::SolverState { positions, positions_prev, seed_indices, .. } = state;
    if let Err(fatal) = with_device(|device| {
        seed::override_angular_velocity(
            device,
            &view,
            positions,
            positions_prev,
            seed_indices,
            indices,
            wx,
            wy,
            wz,
            cx,
            cy,
            cz,
            dt,
        )
    }) {
        drop(guard);
        return Err(fatal.into());
    }

    Ok(())
}

/// Install a verified external force field on the device.
///
/// Called once after `initialize()`, and again by a held run whose caller
/// updated the field between frames. SOLVER THEN DEVICE, the order `advance`
/// and `update_rest_shape` already take.
pub(crate) fn install_force_field(field: &crate::force_field::ForceFieldData, world_scaling: f32) {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: install_force_field was called before initialize()",
        ));
    };
    if let Err(fatal) = with_device(|device| state.field.install(device, field, world_scaling)) {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// Install the session's fluid sims, once, after `initialize()`: `rest` holds
/// the scene's vertices as it places them. A resumed run hands the air its
/// checkpoint kept, and goes on with it.
pub(crate) fn install_fluid_sims(
    scene: &crate::data::DataSet,
    rest: &nalgebra::Matrix3xX<f32>,
    data: &crate::fluid_sim::FluidSimData,
    world_scaling: f32,
    saved: Option<&fluid_sim::run::SavedSims>,
) {
    let rest: Vec<[f32; 3]> = rest.column_iter().map(|p| [p[0], p[1], p[2]]).collect();
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: install_fluid_sims was called before initialize()",
        ));
    };
    let result = with_device(|device| {
        // Safety: the caller holds the scene for the whole run.
        unsafe { state.air.install(device, scene, &rest, data, world_scaling) }?;
        saved.map_or(Ok(()), |saved| state.air.restore(device, saved))
    });
    if let Err(fatal) = result {
        drop(guard);
        fatal_exit(fatal);
    }
}

/// The air of the scene's fluid sims for a frame's file, `None` without any.
pub(crate) fn fluid_sim_frames() -> Option<Vec<crate::fluid_sim_frame::SimFrame>> {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: fluid_sim_frames was called before initialize()",
        ));
    };
    let result = with_device(|device| {
        (!state.air.is_empty()).then(|| state.air.frames(device)).transpose()
    });
    match result {
        Ok(frames) => frames,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// The air of the scene's fluid sims for a checkpoint, `None` without any.
pub(crate) fn fluid_sims_snapshot() -> Option<fluid_sim::run::SavedSims> {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let Some(state) = guard.as_mut() else {
        drop(guard);
        fatal_exit(Fatal::invariant(
            "solver driver: fluid_sims_snapshot was called before initialize()",
        ));
    };
    let result = with_device(|device| {
        (!state.air.is_empty()).then(|| state.air.save(device)).transpose()
    });
    match result {
        Ok(saved) => saved,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// How many free vertices the last step found outside every force-field grid,
/// or `None` when the scene carries no grid.
pub(crate) fn force_field_outside_count() -> Option<usize> {
    let Ok(mut guard) = SOLVER.lock() else {
        fatal_exit(Fatal::invariant(
            "solver driver: the solver state is poisoned, so an earlier failure went unreported",
        ));
    };
    let state = guard.as_mut()?;
    match with_device(|device| state.field.outside_count(device)) {
        Ok(count) => count,
        Err(fatal) => {
            drop(guard);
            fatal_exit(fatal);
        }
    }
}

/// Install the scene's collision-window table.
///
/// # Safety
/// The window tables must address the counts they declare:
/// `vert_dmap` holds `vert_count` entries, `windows` holds
/// `n_groups * MAX_COLLISION_WINDOWS * 2` floats, and `window_counts` holds
/// `n_groups` entries.
#[no_mangle]
pub unsafe extern "C" fn init_collision_windows(
    vert_dmap: *const u32,
    vert_count: u32,
    windows: *const f32,
    window_counts: *const u32,
    n_groups: u32,
) {
    use ppf_cts_core::datamodel::object::MAX_COLLISION_WINDOWS;

    let view = require_scene("init_collision_windows");
    // The interval table and its counts are always required; the per-vertex
    // group list is required only when it has entries, which is Metal's rule and
    // is what lets a scene with no vertices through to the length check rather
    // than stopping on a pointer that has nothing to point at. The distinction
    // is load-bearing in Rust even though it is not in C++: `from_raw_parts` is
    // undefined on a null pointer at any length, zero included.
    if windows.is_null() || window_counts.is_null() || (vert_count > 0 && vert_dmap.is_null()) {
        fatal_exit(Fatal::invariant(
            "solver driver: init_collision_windows received a null table pointer",
        ));
    }
    let vertex_group = if vert_count == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(vert_dmap, vert_count as usize)
    };
    let interval_bounds =
        std::slice::from_raw_parts(windows, n_groups as usize * MAX_COLLISION_WINDOWS * 2);
    let counts = std::slice::from_raw_parts(window_counts, n_groups as usize);

    // DEVICE FIRST, THEN THE TABLE, which is the order `advance` already takes:
    // `step::advance` runs inside `with_device` and takes the window lock from
    // there, so acquiring them the other way round here would be an inversion
    // rather than a new pair to order.
    let outcome = with_device(|device| {
        let Ok(mut table) = COLLISION_WINDOWS.lock() else {
            return Err(Fatal::invariant(
                "solver driver: the collision-window table is poisoned, so an earlier \
                 failure went unreported",
            ));
        };
        table.initialize(device, &view, vertex_group, interval_bounds, counts, n_groups)
    });
    if let Err(fatal) = outcome {
        fatal_exit(fatal);
    }
}

/// Recompute which vertices, faces and edges are collidable at `time`.
///
/// Called every step whether or not the scene authored any window; with none
/// installed it does nothing, because there is nothing to evaluate and every
/// element is collidable.
#[no_mangle]
pub extern "C" fn refresh_collision_active(time: f32) {
    prepare_c_result(refresh_collision_active_core(time), "refresh_collision_active", false, true);
}

fn refresh_collision_active_core(time: f32) -> Result<(), PrepareError> {
    let installed = COLLISION_WINDOWS.lock().map_err(|_| PrepareError::LockPoisoned { resource: "collision windows preflight" })?.is_initialized();
    if !installed { return Err(PrepareError::NotInstalled); }
    let view = require_scene_result()?;
    // DEVICE FIRST, THEN THE TABLE, which is the order `advance` already takes:
    // `step::advance` runs inside `with_device` and takes the window lock from
    // there, so acquiring them the other way round here would be an inversion
    // rather than a new pair to order.
    let mut table_poisoned = false;
    let outcome = with_device(|device| {
        let Ok(mut table) = COLLISION_WINDOWS.lock() else {
            table_poisoned = true;
            return Err(Fatal::invariant(
                "solver driver: the collision-window table is poisoned, so an earlier \
                 failure went unreported",
            ).into());
        };
        // Safety: `require_scene` returned a view onto the live `DataSet`, and
        // no other reference to its mesh arrays is alive here.
        unsafe { table.refresh(device, &view, time) }
    });
    if table_poisoned { return Err(PrepareError::LockPoisoned { resource: "collision windows" }); }
    if let Err(fatal) = outcome {
        return Err(fatal.into());
    }

    Ok(())
}

// Rust host entry points share the exact C implementation but return errors.
pub(crate) unsafe fn host_update_constraint(value: &Constraint) -> Result<(), Fatal> { update_constraint_core(value).map_err(|error| error.into_fatal("update_constraint")) }
pub(crate) unsafe fn host_update_rest_shape(value: &RestShapeUpdate) -> Result<(), Fatal> { update_rest_shape_core(value).map_err(|error| error.into_fatal("update_rest_shape")) }
pub(crate) unsafe fn host_update_material_params(value: &MaterialParamUpdate) -> Result<(), Fatal> { update_material_params_core(value).map_err(|error| error.into_fatal("update_material_params")) }
fn host_index_count(indices: &[u32]) -> Result<u32, Fatal> {
    u32::try_from(indices.len()).map_err(|_| Fatal::invariant("solver driver: host index count exceeds u32"))
}
pub(crate) unsafe fn host_override_velocity(indices: &[u32], vx: f32, vy: f32, vz: f32, dt: f32) -> Result<(), Fatal> {
    validate_host_prepare_context().map_err(|error| error.into_fatal("override_velocity"))?;
    override_velocity_core(indices.as_ptr(), host_index_count(indices)?, vx, vy, vz, dt).map_err(|error| error.into_fatal("override_velocity"))
}
pub(crate) unsafe fn host_gather_current_positions(indices: &[u32], out: &mut [f32]) -> Result<(), Fatal> {
    validate_host_prepare_context().map_err(|error| error.into_fatal("gather_current_positions"))?;
    let count = host_index_count(indices)?;
    let required = indices.len().checked_mul(3).ok_or_else(|| Fatal::invariant("solver driver: host gather output size overflow"))?;
    if out.len() < required { return Err(Fatal::invariant("solver driver: host gather output is too short")); }
    gather_current_positions_core(indices.as_ptr(), count, out.as_mut_ptr()).map_err(|error| error.into_fatal("gather_current_positions"))
}
pub(crate) unsafe fn host_override_angular_velocity(indices: &[u32], wx: f32, wy: f32, wz: f32, cx: f32, cy: f32, cz: f32, dt: f32) -> Result<(), Fatal> {
    validate_host_prepare_context().map_err(|error| error.into_fatal("override_angular_velocity"))?;
    override_angular_velocity_core(indices.as_ptr(), host_index_count(indices)?, wx, wy, wz, cx, cy, cz, dt).map_err(|error| error.into_fatal("override_angular_velocity"))
}
pub(crate) fn host_refresh_collision_active(time: f32) -> Result<(), Fatal> {
    validate_host_prepare_context().map_err(|error| error.into_fatal("refresh_collision_active"))?;
    refresh_collision_active_core(time).map_err(|error| error.into_fatal("refresh_collision_active"))
}

/// Borrow an FFI index list, or `None` when there is nothing to do.
///
/// A null pointer with a non-zero count is a caller defect and stops the run;
/// a zero count is an empty keyframe and is not.
///
/// # Safety
/// `indices` must address `count` elements when both are non-trivial.
unsafe fn borrow_indices<'a>(who: &str, indices: *const u32, count: u32) -> Result<Option<&'a [u32]>, PrepareError> {
    if count == 0 {
        return Ok(None);
    }
    if indices.is_null() {
        return Err(Fatal::invariant(format!(
            "solver driver: {who} was given {count} vertices through a null index list"
        )).into());
    }
    Ok(Some(std::slice::from_raw_parts(indices, count as usize)))
}

/// The records the last intersection scan produced.
///
/// The host reads them through `fetch_intersection_records` after a step that
/// reported `intersection_free = false`, so they outlive the scan that found
/// them and are replaced whole by the next.
static INTERSECTION_RECORDS: Mutex<Vec<IntersectionRecord>> = Mutex::new(Vec::new());

/// Hand one scan's records to the host-facing buffer.
///
/// Called on EVERY scan, including a clean one: leaving the previous scan's
/// records in place would let a later failure report an earlier pose's pairs.
pub(crate) fn publish_intersection_records(report: &intersection::Report) {
    if let Ok(mut slot) = INTERSECTION_RECORDS.lock() {
        slot.clear();
        slot.extend_from_slice(&report.records);
    }
}

/// # Safety
/// `out` must address `max_count` records.
#[no_mangle]
pub unsafe extern "C" fn fetch_intersection_records(
    out: *mut IntersectionRecord,
    max_count: u32,
) -> u32 {
    if out.is_null() || max_count == 0 {
        return 0;
    }
    let Ok(records) = INTERSECTION_RECORDS.lock() else {
        return 0;
    };
    let count = records.len().min(max_count as usize);
    std::ptr::copy_nonoverlapping(records.as_ptr(), out, count);
    count as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fatal_latch_keeps_the_first_writer() {
        // A fresh process would be cleaner, but the latch is process-global by
        // design, so the test asserts the property that matters: the second
        // writer does not overwrite the first.
        set_fatal(4, "first");
        set_fatal(5, "second");
        assert_eq!(fatal_code(), 4);
        let detail = unsafe { CStr::from_ptr(fatal_detail()) }
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(detail, "first");
    }

    #[test]
    fn empty_dyn_counts_are_reported_as_zero() {
        let mut n_value = 7u32;
        let mut n_offset = 9u32;
        unsafe { fetch_dyn_counts(&mut n_value, &mut n_offset) };
        assert_eq!((n_value, n_offset), (0, 0));
    }

    /// The shared bodies must be compiled for an ISA that HAS an FMA instruction.
    ///
    /// This guards a defect that was live and invisible: `build.rs` set
    /// `-ffp-contract=fast` and no `-march`, and baseline `x86-64` carries no FMA,
    /// so the contraction policy was honored and fused nothing. The bodies
    /// compiled as a non-contracting oracle while nvcc (`--fmad=true`) and the
    /// Metal shader compiler both contract, which shows up as a wrong TOLERANCE
    /// rather than a wrong answer and so survives every correctness test.
    ///
    /// Asserting the recorded baseline is the cheap half. The expensive half, and
    /// the one that actually proves fusion happened, is reading the built archive:
    /// `objdump -d $(find target/release/build -name libppf_kernels.a) | grep -c vfmadd`
    /// which measures 0 without an FMA-carrying baseline and thousands with one.
    /// Read it as zero against non-zero: the count scales with the body set, so
    /// a fixed number would go stale the next time a body is wired.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn the_shared_bodies_are_built_for_an_fma_baseline() {
        let built = env!("PPF_HOST_BASELINE_BUILT");
        assert_ne!(
            built, "none",
            "no ISA baseline was passed to the shared bodies on x86_64, so \
             -ffp-contract=fast has no FMA instruction to fuse into and this \
             backend is silently a non-contracting oracle"
        );
        // x86-64-v3 and later carry FMA; v1 and v2 do not. An explicit override
        // may legitimately name something else, so only the DEFAULT is asserted
        // to be FMA-carrying, and an override is allowed through on the operator's
        // judgement (build.rs documents what it costs).
        if std::env::var("PPF_HOST_BASELINE").is_err() {
            assert_eq!(
                built, "x86-64-v3",
                "the default baseline moved; if that was deliberate, confirm the \
                 new one carries FMA before changing this test"
            );
        }
    }
}

/// Install validated records after initialization. The solve remains the neutral driver.
pub(crate) fn install_joints(owned:&crate::joint::OwnedJointScene) {
    install_joints_from_rest(owned,None)
}
pub(crate) fn install_joints_from_rest(owned:&crate::joint::OwnedJointScene,sealed_initial:Option<&[f32]>) {
    let mut guard=SOLVER.lock().expect("solver state poisoned");
    let state=guard.as_mut().expect("joint install before initialization");
    let view=require_scene("install_joints");
    state.pcg_rigid.invalidate_full_body_binding();
    if let Err(fatal)=with_device(|device| {
        state.joints.install(device,owned,state.rigid.n_bodies)?;
        unsafe { roots::install_native(device,view.data(),state,owned,sealed_initial) }
    }) {
        drop(guard); fatal_exit(fatal);
    }
}
pub(crate) fn install_object_drives(
    motion: &[crate::object_motion_wire::ObjectMotionBody],
    forces: &[crate::object_motion_wire::ObjectForceBody],
    springs: &[crate::object_motion_wire::ObjectSpringBody],
    world_scaling: f32, initial: Option<&[f32]>,
    material_bindings: &[crate::soft_pose_output::MaterialBinding],
    restored: Option<(&crate::checkpoint_object_drive::Accepted, f64)>,
) -> FatalResult<()> {
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("object drive: poisoned solver"))?;
    let state = guard.as_mut().ok_or_else(|| Fatal::invariant("object drive before initialization"))?;
    let view = require_scene("install_object_drives");
    with_device(|device| unsafe {
        object_motion::install_native(device, view.data(), state, motion, initial, material_bindings)?;
        if let Some((saved, time)) = restored {
            if saved.fitted.len() != state.rigid_state.len() {
                return Err(Fatal::invariant("drive checkpoint: rigid buffer extent differs"));
            }
            state.object_motion.restore_committed(&saved.rows, time)?;
            state.rigid_state.write(device, 0, &saved.fitted)?;
            if let Some(contact) = state.contact.as_mut() {
                contact.matrix.restore_pattern(device, &saved.pattern)?;
            } else {
                saved.pattern.validate(0).map_err(Fatal::invariant)?;
            }
            if let Some(schedule) = saved.schedule {
                // Slip may already be gone even though the accepted record
                // capacity is still live. Do not require or synthesize slip.
                if state.mesh_friction.is_none() {
                    state.mesh_friction = Some(friction_memory::allocate_for_scene(
                        device, view.data(), state.sizes.vertices,
                    )?);
                }
                if let Some(memory) = state.mesh_friction.as_mut() {
                    memory.restore_record_schedule(device, schedule)?;
                }
            }
        }
        object_force::install_native(device, view.data(), state, forces, springs, world_scaling, initial, material_bindings)
    })
}

pub(crate) fn export_object_drive() -> FatalResult<crate::checkpoint_object_drive::Accepted> {
    let guard = SOLVER.lock().map_err(|_| Fatal::invariant("object drive: poisoned solver"))?;
    let state = guard.as_ref().ok_or_else(|| Fatal::invariant("drive checkpoint before initialization"))?;
    if state.adaptive_retry_token != 0 || state.fem_roots.attempt.is_some() {
        return Err(Fatal::invariant("drive checkpoint requires an accepted boundary"));
    }
    let mut fitted = vec![crate::data::PdrdRigidState::default(); state.rigid_state.len()];
    let pattern = with_device(|device| {
        state.rigid_state.read(device, 0, &mut fitted)?;
        match state.contact.as_ref() {
            Some(contact) => contact.matrix.checkpoint_pattern(device),
            None => Ok(Default::default()),
        }
    })?;
    Ok(crate::checkpoint_object_drive::Accepted {
        rows: state.object_motion.checkpoint_rows(), fitted, pattern,
        schedule: state.mesh_friction.as_ref().and_then(|memory| memory.record_schedule()),
    })
}

pub(crate) use object_spring::SpringAngleRow;

pub(crate) fn export_object_spring_angles() -> FatalResult<Option<(f64, Vec<SpringAngleRow>)>> {
    let guard = SOLVER.lock().map_err(|_| Fatal::invariant("object drive: poisoned solver"))?;
    let state = guard.as_ref().ok_or_else(|| Fatal::invariant("object drive checkpoint before initialization"))?;
    Ok(state.object_force.springs.snapshot_angles())
}

pub(crate) fn import_object_spring_angles(
    rows: Option<&[SpringAngleRow]>, time: f64, previous_time: f64,
) -> FatalResult<()> {
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("object drive: poisoned solver"))?;
    let state = guard.as_mut().ok_or_else(|| Fatal::invariant("object drive restore before initialization"))?;
    with_device(|device| {
        if rows.is_some() && state.object_force.springs.angular_active() {
            state.positions.download(device)?;
            state.positions_prev.download(device)?;
            state.object_force.springs.restore_angles(rows, state.positions.host(), state.positions_prev.host(), time, previous_time)
        } else {
            state.object_force.springs.restore_angles(rows, &[], &[], time, previous_time)
        }
    })
}

pub(crate) fn enable_mixed_pcg(precision: crate::args::PcgPrecision) -> FatalResult<()> {
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("mixed PCG install: poisoned solver"))?;
    let state = guard.as_mut().ok_or_else(|| Fatal::invariant("mixed PCG install before initialization"))?;
    if state.rigid.n_bodies == 0 || state.rigid.n_cloth == 0 {
        return Err(Fatal::invariant("PCG_PRECISION_UNSUPPORTED: reduced system has no mixed rigid and nodal partition"));
    }
    with_device(|device| require_mixed_pcg_entries(device, precision))?;
    state.rigid_staged.pcg_precision = precision;
    Ok(())
}

pub(crate) fn install_shell_pressure_caps(caps:Option<&crate::shell_pressure_caps::Caps>,data:&crate::data::DataSet)->FatalResult<()> {
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("cap install: poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("cap install before initialization"))?;
    with_device(|device|state.shell_pressure_caps.configure(device,caps,data,state.prop_face.host(),state.param_face.host()))
}

pub(crate) fn install_restoring(curves:&crate::restoring_native::Installed,stitches:usize)->FatalResult<()> {
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("restoring install: poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("restoring install before initialization"))?;
    state.pcg_rigid.invalidate_full_body_binding();
    let reference=state.joints.reference_handle();
    let view=state.joints.view(reference,&state.rigid,1.);
    let lanes=(view.count as usize).max(view.control_count as usize).max(view.soft.map_or(0,|s|s.count as usize)).max(stitches);
    with_device(|device|Ok(state.joints.curves.install(device,&curves.tables,&curves.bindings,lanes)?))
}
pub(crate) fn restoring_runtime_receipt()->FatalResult<serde_json::Value> {
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("restoring receipt: poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("restoring receipt without initialized scene"))?;
    with_device(|device| {
        state.joints.curves.check(device,"terminal restoring receipt")?;
        let receipt=restoring_receipt::final_receipt(&state.joints.curves)?;
        if state.joints.curves.active() && (receipt["accepted_steps"].as_u64()!=Some(state.restoring_commit_count)
            || receipt["last_accepted_time"].as_f64()!=state.restoring_commit_time) {
            return Err(Fatal::invariant("restoring observations differ from real driver clock commits"));
        }
        Ok(receipt)
    })
}
pub(crate) fn restoring_loaded_gate()->FatalResult<serde_json::Value> {
    with_device(|device|crate::restoring_native::loaded_gate(device).map_err(|e|Fatal::invariant(e)))
}

/// Only strictly validated/bound V5/V7 records may call this entry. The parser
/// Roots must be installed and sealed first. Only the single-D6 source-root
/// union reaches the separate principal affine branch.
pub(crate) fn install_hard_joints(records:&[crate::joint_hard_gpu::HardJointGpu],
    angular_hinges:bool, known_root_count:usize, locked_groups:usize) -> FatalResult<()> {
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("hard install: poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("hard install before initialization"))?;
    let family=if angular_hinges {hard::Family::AngularHinges} else {hard::Family::SingleD6};
    let context=state.roots.hard_context()?;
    if let Some(root)=context{
        if angular_hinges||known_root_count!=1||records.len()!=1||records[0].body_a!=root.body{
            return Err(Fatal::invariant("ROOT_HARD_SOURCE: installed root differs from sealed single-D6 source"));
        }
    }
    let known_root_count=known_root_count.max(usize::from(context.is_some()));
    with_device(|device|state.hard.install(device,records,family,&state.rigid,
        known_root_count,locked_groups))
}

mod root_hard_device;

mod soft_joints;
mod reduced_schwarz;
mod joint_patch;
mod legacy_schwarz;
mod reduced_model;
mod reduced_model_backend;
mod factor_tet;
mod plane_friction;
pub(crate) use plane_friction::{plane_friction_scope, PlaneFrictionHistory};

/// Static part of the ordinary assembled FEM domain, available before resume
/// trimming. Authored joints and bindings are validated separately.
pub(crate) fn mesh_recursive_acceptance_scope(data: &DataSet) -> bool {
    let vertices = data.vertex.curr.size as usize;
    if !matches!(env!("PPF_BACKEND"), "cpu" | "cuda")
        || vertices == 0 || data.rod_count != 0
        || data.pdrd_vert_list.size != 0 || data.prop.pdrd_body.size != 0
        || data.translation_lock.size != 0 || data.constraint.stitch.size != 0
        || data.constraint.torque_groups.size != 0
        || (data.shell_face_count == 0 && data.mesh.mesh.tet.size == 0)
        || data.shell_face_count > data.mesh.mesh.face.size
    {
        return false;
    }

    let faces = unsafe { scene::slice(&data.mesh.mesh.face) };
    let tets = unsafe { scene::slice(&data.mesh.mesh.tet) };
    let inertia = unsafe { scene::slice(&data.grain_inv_inertia) };
    if inertia.iter().any(|&value| value != 0.0) {
        return false;
    }
    // Particles can have no rolling inertia; require actual FEM membership.
    let mut covered = vec![false; vertices];
    let shell_faces = &faces[..data.shell_face_count as usize];
    let indices = shell_faces.iter().flat_map(|face| face.iter())
        .chain(tets.iter().flat_map(|tet| tet.iter()));
    for &i in indices {
        let Some(member) = covered.get_mut(i as usize) else { return false };
        *member = true;
    }
    !covered.contains(&false)
}

pub(super) fn mesh_residual_runtime_scope(state: &state::SolverState) -> bool {
    !state.joints.active() && state.joints.joint_record_count() == 0
        && !state.joints.has_control() && !state.joints.curves.active() && !state.hard.active()
        && state.roots.transaction.is_none() && state.fem_roots.runtime.is_none()
        && state.fem_roots.bindings.is_empty() && state.sizes.grains == 0
}

pub(crate) fn configure_mesh_residual_policy(policy: crate::args::MeshResidualPolicy) -> FatalResult<()> {
    use crate::args::MeshResidualPolicy;
    let scene = require_scene("mesh residual policy configure");
    let data = unsafe { scene.data() };
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("mesh residual policy: poisoned solver"))?;
    let state = guard.as_mut().ok_or_else(|| Fatal::invariant("mesh residual policy before initialization"))?;
    if matches!(policy, MeshResidualPolicy::UpstreamRecursive)
        && (!mesh_recursive_acceptance_scope(data) || !mesh_residual_runtime_scope(state))
    {
        return Err(Fatal::invariant("upstream-recursive residual policy requires an ordinary CPU/CUDA FEM mesh scene"));
    }
    state.pcg.residual_policy = policy;
    ::log::info!("PPF_PCG_MESH_POLICY policy={policy:?}");
    Ok(())
}

pub(crate) fn configure_plane_friction(enable: bool) -> FatalResult<()> {
    let scene = require_scene("plane friction configure");
    let data = unsafe { scene.data() };
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("plane friction: poisoned solver"))?;
    let state = guard.as_mut().ok_or_else(|| Fatal::invariant("plane friction before initialization"))?;
    if !enable {
        state.plane_friction = None;
        if let Some(analytic) = &mut state.analytic { analytic.normal_only_floor = false; }
        return Ok(());
    }
    if !plane_friction_scope(data) || state.joints.active() || state.joints.curves.active()
        || state.hard.active() || state.fem_roots.runtime.is_some() || state.sizes.grains != 0 {
        return Err(Fatal::invariant("plane friction: unsupported scene scope"));
    }
    // The staged collider list is refreshed with host inputs before the
    // first advance. Initialization and resume use the validated input floor.
    let [floor] = (unsafe { scene::slice(&data.constraint.floor) }) else { return Err(Fatal::invariant("plane friction: floor state absent")); };
    let analytic = state.analytic.as_mut().ok_or_else(|| Fatal::invariant("plane friction: analytic driver absent"))?;
    state.plane_friction = Some(with_device(|device| plane_friction::PlaneFriction::new(device, *floor, data.surface_vert_count as usize))?);
    analytic.normal_only_floor = true;
    eprintln!("PPF_PLANE_FRICTION backend=cpu surface_vertices={}", data.surface_vert_count);
    Ok(())
}

pub(crate) fn export_mesh_friction_history() -> FatalResult<Option<friction_memory::FrictionMemoryState>> {
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("mesh friction: poisoned solver"))?;
    let Some(state) = guard.as_mut() else { return Ok(None); };
    state.mesh_friction.as_ref().filter(|memory| memory.has_accepted_slip())
        .map(|memory| with_device(|device| memory.snapshot(device))).transpose()
}

pub(crate) fn import_mesh_friction_history(
    data: &crate::data::DataSet,
    history: &friction_memory::FrictionMemoryState,
) -> FatalResult<()> {
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("mesh friction: poisoned solver"))?;
    let state = guard.as_mut().ok_or_else(|| Fatal::invariant("mesh friction restore before initialization"))?;
    if state.contact.is_none() || state.sizes.grains != 0 || state.plane_friction.is_some() {
        return Err(Fatal::invariant("mesh friction history incompatible with active contact model"));
    }
    let vertices = state.sizes.vertices;
    with_device(|device| {
        let mut memory = friction_memory::allocate_for_scene(device, data, vertices)?;
        memory.restore(device, history)?;
        state.mesh_friction = Some(memory);
        Ok(())
    })
}

pub(crate) fn export_plane_friction_history() -> FatalResult<Option<PlaneFrictionHistory>> {
    let guard = SOLVER.lock().map_err(|_| Fatal::invariant("plane friction: poisoned solver"))?;
    let state = guard.as_ref().ok_or_else(|| Fatal::invariant("plane friction export before initialization"))?;
    Ok(state.plane_friction.as_ref().map(|memory| memory.accepted.clone()))
}

pub(crate) fn import_plane_friction_history(history: PlaneFrictionHistory) -> FatalResult<()> {
    let scene = require_scene("plane friction restore");
    let data = unsafe { scene.data() };
    let mut guard = SOLVER.lock().map_err(|_| Fatal::invariant("plane friction: poisoned solver"))?;
    let state = guard.as_mut().ok_or_else(|| Fatal::invariant("plane friction restore before initialization"))?;
    let [floor] = (unsafe { scene::slice(&data.constraint.floor) }) else { return Err(Fatal::invariant("plane friction: floor state absent")); };
    history.validate(data, floor.up.into()).map_err(Fatal::invariant)?;
    let memory = state.plane_friction.as_mut().ok_or_else(|| Fatal::invariant("plane friction history requires configured model"))?;
    let count = history.rows.iter().filter(|row| row.normal_load > 0.0).count();
    memory.accepted = history;
    eprintln!("PPF_PLANE_FRICTION_RESTORE contact_rows={count}");
    Ok(())
}
mod reduced_coarse;
mod reduced_coarse_backend;
mod coarse_assembly_plan;
// Main registers `mod soft_joint_gpu;` in main.rs and `mod soft_joints;`
// alongside driver/joints.rs. Native strict wire ingest calls this only AFTER
// the ordinary solver initialized the original free vertex / real PDRD map.
pub(crate) fn install_soft_joints(owned:&crate::soft_joint::OwnedSoftScene)->FatalResult<()> {
    install_soft_joints_from_rest(owned,false)
}
pub(crate) fn install_soft_joints_from_rest(owned:&crate::soft_joint::OwnedSoftScene,resuming:bool)->FatalResult<()> {
    let records=&owned.records;
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("soft install: poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("soft install before initialization"))?;
    state.pcg_rigid.invalidate_full_body_binding();
    let scene=require_scene("install_soft_joints");
    let data=unsafe {scene.data()};
    if !records.is_empty() && data.translation_lock.size!=0 {
        return Err(Fatal::invariant("FEM_JOINT_LOCK_COMPOSITION: aggregate lock must project the total mixed operator"));
    }
    with_device(|device| {
        state.joints.soft.install(device,records,&state.rigid,&owned.controlled_vertices)?;
        state.joints.soft.set_rigid_cross_source(soft_joints::pure_rigid_cross_rows(owned));
        if let Some(program)=&owned.control_events {
            if !resuming {state.positions.download(device)?;}
            let positions:Vec<[f64;3]>=if resuming {program.positions.clone()}else{state.positions.host().chunks_exact(3).map(|p|[p[0] as f64,p[1] as f64,p[2] as f64]).collect()};
            if positions.len()!=program.positions.len()||positions.iter().zip(&program.positions).any(|(a,b)|(0..3).any(|i|a[i]!=b[i])) {return Err(Fatal::invariant("FEM event initialized position namespace differs from sealed solver rest"));}
            let launch=crate::status_writer::launch_id().ok_or_else(||Fatal::invariant("FEM event actual launch identity absent"))?;
            state.fem_roots.runtime=Some(crate::fem_control_events::Runtime::new(program.bodies.clone(),&positions,launch).map_err(Fatal::invariant)?);
            state.fem_roots.bindings=program.material_bindings.clone();state.fem_roots.program_sha256=program.program_sha256.clone();
        }
        if let Some(extensions)=&owned.extensions {state.joints.soft.install_extensions(device,extensions)?;}
        if !records.is_empty() && state.rigid.n_bodies==0 {
            // Identity reduction over original 3N nodal unknowns. No body is
            // introduced, no material/inertial data or topology is rewritten.
            state.pcg_rigid.allocate(device,state.rigid.dim,state.rigid.nrow,0)?;
        }
        Ok(())
    })
}

/// Plan exact FEM endpoint before the host constructs scheduled constraints.
/// Ordinary scenes retain their original endpoint and arrays byte-for-byte.
pub(crate) fn prepare_fem_control_constraint(constraint:&mut Constraint,time:f64,dt:f32,playback:f32,prepared:Option<HostPreparedPlan>)->FatalResult<Option<f64>> {
    let mut guard=SOLVER.lock().map_err(|_|Fatal::invariant("FEM prepare poisoned solver"))?;
    let state=guard.as_mut().ok_or_else(||Fatal::invariant("FEM prepare before initialization"))?;
    if state.fem_roots.runtime.is_none(){return Ok(None);}
    if playback!=1. {return Err(Fatal::invariant("FEM event physical clock requires unit playback"));}
    let plan=if let Some(sample) = prepared.filter(|p| p.controlled) {
        sample.plan
    } else {
        state.fem_roots.plan(time,dt,state.roots.plan_step(time,dt)?)?
    };
    let rt=state.fem_roots.runtime.as_ref().unwrap();
    let mut fix=unsafe{scene::slice(&constraint.fix)}.to_vec();fix.extend(fem_roots::pins(rt,time,plan.end_s)?);
    constraint.fix=crate::cvec::CVec::from(fix.as_slice());
    state.fem_roots.prepared_end=Some(plan.end_s);
    Ok(Some(plan.end_s))
}

pub(crate) fn fem_control_endpoint(time:f64,dt:f32,playback:f32)->FatalResult<Option<f64>> {
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("FEM endpoint poisoned solver"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("FEM endpoint before initialization"))?;
    if state.fem_roots.runtime.is_none(){return Ok(None);}
    if playback!=1. {return Err(Fatal::invariant("FEM event physical clock requires unit playback"));}
    Ok(Some(state.fem_roots.plan(time,dt,state.roots.plan_step(time,dt)?)?.end_s))
}

pub(crate) fn fem_control_output(time:f64,start:f64,end:f64)->FatalResult<Option<crate::fem_control_events::OutputEvidence>> {
    let guard=SOLVER.lock().map_err(|_|Fatal::invariant("FEM output poisoned solver"))?;
    let state=guard.as_ref().ok_or_else(||Fatal::invariant("FEM output before initialization"))?;
    state.fem_roots.runtime.as_ref().map(|rt|rt.output(time,start,end,state.fem_roots.program_sha256.clone()).map_err(Fatal::invariant)).transpose()
}

mod frozen_projection_check;
mod legacy_action1_equivalence;

mod csr_coalesce;

pub(super) mod constraint_space;




#[cfg(all(test, feature = "cpu"))]
mod host_plan_identity_test;
#[cfg(all(test, feature = "cpu"))]
mod fem_transaction_test;
#[cfg(all(test, feature = "cpu"))]
mod fem_bank_negative_test;
#[cfg(all(test, feature = "cpu"))]
mod fem_polar_dispatch_test;

#[cfg(test)]
mod continuous_twist_dispatch_test;
#[cfg(test)]
mod continuous_twist_oracle_test;
#[cfg(test)]
mod continuous_twist_transaction_test;

#[cfg(test)]
mod running_rotation_dispatch_test;

#[cfg(all(test, feature = "cpu"))]
mod swing_trial_retry_test;

#[cfg(all(test, feature = "cpu"))]
mod affine_pin_prefix_test;

#[cfg(all(test, feature = "cpu"))]
mod newton_root_transaction_test;

mod start_link_staging;

mod start_link_transaction;

mod escape_filter;

mod restrict_gather_proof;


mod pcg_inertial_seed;

mod pcg_motion_stop;
