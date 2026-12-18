//! Native, process-isolated fault injection for tools/controlled_retry_fixture.py.
//! All mutations and receipts are test-only, including first-attempt clipping.
use super::{OrdinaryBoundary, state::SolverState};
use crate::joint_root_motion_wire::{
    NormalizedKey, PoseBinding, RootControlEvent, RootControlMode, RootMotionMode,
    RootPose, ValidatedRootMotion,
};
use clap::Parser;
use std::cell::Cell;
use std::sync::atomic::Ordering::SeqCst;

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static TRIGGER: Cell<Option<u32>> = const { Cell::new(None) };
    static ROOT: Cell<bool> = const { Cell::new(false) };
    static FIRST_C2: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn first_h(default: f32) -> f32 {
    match TRIGGER.with(Cell::take) {
        None => return default,
        Some(0) => (),
        Some(skip) => {
            TRIGGER.with(|counter| counter.set(Some(skip - 1)));
            return default;
        }
    }
    match std::env::var("PPF_PRIVATE_CONTROL_MODE").unwrap().as_str() {
        "normal" => {},
        "direct" => {
            let bits = std::env::var("PPF_PRIVATE_CONTROL_FIRST_BITS").unwrap().parse().unwrap();
            let h = f32::from_bits(bits);
            assert!(h > 0. && h.is_finite() && h <= default);
            return h;
        }
        "c2" => FIRST_C2.with(|flag| flag.set(true)),
        "pcg" => super::step::arm_private_pcg_only(),
        "b3" => super::step::PRIVATE_TEST_AFFINE_B3.with(|flag| flag.set(true)),
        "b3_pcg" => super::step::arm_private_b3_pcg(),
        "c4" => super::step::set_private_test_commit_stage(1),
        "post_c5" => super::step::set_private_test_commit_stage(2),
        other => panic!("unknown test mode {other}"),
    }
    default
}

pub(super) fn reject_c2() -> bool { FIRST_C2.with(|flag| flag.replace(false)) }

// Exercise the native root transaction with a second rigid carrier. Avoid
// making the standalone CPU fixture depend on a particular Blender exporter.
pub(crate) fn install_carrier_root() {
    if !ROOT.with(Cell::get) { return; }
    let key = |time_s, dx, yaw: f64| NormalizedKey {
        time_s, pose: RootPose {
            center_world_m: [-0.55 + dx, 0., 0.],
            rotation_world_wxyz: [(yaw * 0.5).cos(), 0., 0., (yaw * 0.5).sin()],
        },
    };
    let control_events = if std::env::var("PPF_PRIVATE_CONTROL_ROOT").as_deref() == Ok("events") {
        vec![
            RootControlEvent { time_s: 0.00235, mode: RootControlMode::Static,
                pose_binding: Some(PoseBinding::CurrentHold) },
            RootControlEvent { time_s: 0.019, mode: RootControlMode::Dynamic,
                pose_binding: None },
            RootControlEvent { time_s: 0.025, mode: RootControlMode::Kinematic,
                pose_binding: Some(PoseBinding::RigidDeltaV1) },
        ]
    } else { vec![] };
    let carrier = ValidatedRootMotion {
        scene_uuid: "clock-scene".into(), body_uuid: "carrier".into(),
        runtime_body_index: 1, mode: RootMotionMode::Kinematic,
        keys: vec![key(0., 0., 0.), key(0.00235, 0.0004, 0.0007), key(0.125, 0.005, 0.018)],
        control_events, reference_transform: None,
    };
    let mut guard = super::SOLVER.lock().unwrap();
    let state = guard.as_mut().unwrap();
    super::with_device(|device| {
        state.roots.install(device, 1, vec![carrier], vec![(0, 8), (8, 8)])?;
        Ok(())
    }).unwrap();
}

pub(super) fn observe(
    state: &SolverState, after: &OrdinaryBoundary, verdict: &str, start_bits: u64,
    requested: f32, plan: crate::joint_root_motion_state::NativeStep, clock: (u64, u32, u32),
) {
    if !ENABLED.with(Cell::get) { return; }
    let sample = serde_json::json!({
        "verdict": verdict, "start": f64::from_bits(start_bits),
        "requested": requested.to_bits(), "planned": plan.integration_dt_s.to_bits(),
        "target": plan.end_s, "end": f64::from_bits(clock.0), "clock": clock,
        "current": after.current, "previous": after.previous,
        "rigid": after.rigid, "rotation": after.rotation, "friction": after.friction,
        "fixed": after.fixed, "history": after.controlled_history,
        "omega": after.grain_omega, "x": state.positions.host(),
        "boundaries": super::roots::PRIVATE_TEST_BOUNDARY_COUNT.load(SeqCst),
        "root": state.roots.transaction.as_ref().map(|tx| tx.accepted_boundary_history().unwrap()),
    });
    eprintln!("CONTROL_RECEIPT {sample}");
}

#[test]
#[ignore = "run tools/controlled_retry_fixture.py with the CPU test executable"]
fn replay_controlled_trial() {
    let path = std::env::var("PPF_PRIVATE_CONTROL_SCENE").unwrap();
    let output = std::env::var("PPF_PRIVATE_CONTROL_OUTPUT").unwrap();
    std::fs::create_dir(&output).expect("test output must be new");
    let mut argv = vec!["test", "--path", &path, "--output", &output];
    let bin = std::path::Path::new(&path).join("bin");
    if bin.join("pdrd_object_animation_v1.json").exists() {
        argv.push("--require-pdrd-object-animation-v1");
    }
    if bin.join("pdrd_object_spring_v1.json").exists() {
        argv.push("--require-pdrd-object-spring-v1");
    }
    let args = crate::args::ProgramArgs::try_parse_from(argv).unwrap();
    assert!(super::ordinary_retry_audit_enabled());
    crate::begin_output(&args);
    let mut scene = crate::scene::Scene::new(&args);
    let sim_args = scene.args();
    let mut backend = crate::backend::Backend::new(scene.make_mesh());
    backend.mesh_residual_policy = crate::args::MeshResidualPolicy::Native;
    let data = crate::fresh_authority_dataset(&mut scene);
    let param = crate::builder::make_param(&sim_args);
    ENABLED.with(|flag| flag.set(true));
    ROOT.with(|flag| flag.set(std::env::var_os("PPF_PRIVATE_CONTROL_ROOT").is_some()));
    super::roots::PRIVATE_TEST_BOUNDARY_COUNT.store(0, SeqCst);
    let skip = std::env::var("PPF_PRIVATE_CONTROL_SKIP")
        .map(|s| s.parse::<u32>().unwrap()).unwrap_or(0);
    TRIGGER.with(|counter| counter.set(Some(skip)));
    backend.run(&args, &sim_args, data, param, scene, None, None);
}
