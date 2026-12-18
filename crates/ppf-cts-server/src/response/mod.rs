// Fork modification: changed from the upstream baseline.
// File: crates/ppf-cts-server/src/response/mod.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Status-response JSON builder. Every status poll from a client funnels
// through here, so the field set is the protocol contract.

use std::path::PathBuf;

use serde_json::{json, Value};

use crate::config::EngineConfig;
use ppf_cts_core::state::{Build, ServerState, Solver};
use ppf_cts_formats::files::{session_data_dir, session_dir};

fn sealed_mesh_pcg_acceptance(session: &std::path::Path) -> Option<Value> {
    let text = std::fs::read_to_string(session.join("param.toml")).ok()?;
    let config: toml::Table = toml::from_str(&text).ok()?;
    match config.get("param")?.as_table()?.get("mesh_pcg_acceptance") {
        None => None,
        Some(value) => match value.as_str()? {
            mode @ ("strict" | "recursive") => Some(json!(mode)),
            _ => None,
        },
    }
}

mod scene_info;
pub(crate) mod drive_resume;
 pub(crate) mod resume_request;
mod shape;
mod summary;

fn trial_mode_for_line(line: &str) -> Option<&'static str> {
    match line {
        "[PPFbone3 trial] backend=cpu mode=strict recipe=G-CPU+D2-CUDA"
        | "[PPFbone3 trial] backend=cuda mode=strict recipe=G-CPU+D2-CUDA" => Some("strict"),
        "[PPFbone3 trial] backend=cpu mode=animation recipe=G-CPU+D2-CUDA"
        | "[PPFbone3 trial] backend=cuda mode=animation recipe=G-CPU+D2-CUDA" => Some("animation"),
        _ => None,
    }
}

fn command_solver_mode(command: &str) -> Option<&'static str> {
    let mut sealed = command
        .lines()
        .filter_map(|line| line.strip_prefix("@rem PPF_SESSION_SOLVER_MODE="));
    if let Some(mode) = sealed.next() {
        return match (mode, sealed.next()) {
            ("strict", None) => Some("strict"),
            ("animation", None) => Some("animation"),
            _ => None,
        };
    }
    // The earlier Windows recipe explicitly froze the switch in ordinary
    // batches. The echo line identifies those batches and the mode must
    // agree with the actual switch assignment.
    let mut labels = command.lines()
        .filter_map(|line| line.strip_prefix("@echo ").and_then(trial_mode_for_line));
    let mut switches = command.lines().filter_map(|line| {
        line.strip_prefix("@set \"PPF_ANIMATION_BOUNDED_PROGRESS=")
            .and_then(|value| value.strip_suffix('"'))
    });
    match (labels.next(), labels.next(), switches.next(), switches.next()) {
        (Some("strict"), None, Some(""), None) => Some("strict"),
        (Some("animation"), None, Some("1"), None) => Some("animation"),
        _ => None,
    }
}

#[cfg(windows)]
pub(crate) fn check_legacy_r14_animation_resume(command_path: &std::path::Path, stdout_path: &std::path::Path) -> Result<(), String> {
    use std::io::{BufRead, BufReader};

    let command = std::fs::read_to_string(command_path).map_err(|e| format!("read solver run script: {e}"))?;
    let assignments: Vec<_> = command.lines().filter_map(|line|
        line.strip_prefix("@set \"PPF_ANIMATION_BOUNDED_PROGRESS=")
            .and_then(|value| value.strip_suffix('"'))).collect();
    if assignments.len() > 1 || assignments.iter().any(|value| *value != "") {
        return Err("UNSUPPORTED_SOLVER_MODE: transfer again and start a new run".into());
    }
    for tail in command.split("--sealed-solver-mode=").skip(1) {
        let value = tail.split_whitespace().next().unwrap_or("").trim_matches('"');
        if value != "strict" {
            return Err("UNSUPPORTED_SOLVER_MODE: transfer again and start a new run".into());
        }
    }
    let mode = command_solver_mode(&command);
    if mode == Some("animation") || ((command.contains("PPF_SESSION_SOLVER_MODE=") || command.contains("PPF_ANIMATION_BOUNDED_PROGRESS=") || command.contains("[PPFbone3 trial]")) && mode.is_none()) {
        return Err("UNSUPPORTED_SOLVER_MODE: transfer again and start a new run".into());
    }
    if mode == Some("strict") {
        return Ok(());
    }
    let log = match std::fs::File::open(stdout_path) {
        Ok(log) => log,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("read historical solver mode: {error}")),
    };
    if BufReader::new(log).lines().map_while(Result::ok)
        .any(|line| trial_mode_for_line(&line) == Some("animation"))
    {
        return Err("LEGACY_ANIMATION_RESUME_REQUIRES_RETRANSFER: transfer again and start a new run, or resume with the previous interpreter".into());
    }
    Ok(())
}

/// Build the full status response value.
///
/// The base map (status / data / frame / initialized / error /
/// violations / root / upload_id / hashes / protocol_version /
/// hardware / git_branch) is always populated. Optional fields:
///   * `progress` + `info` while building, or while the solver is
///     running with a known `total_frames`.
///   * `scene_info` when `<root>/scene_info.json` exists.
///   * `summary` while the solver is `Running` / `Saving`.
///   * `average_summary` in any non-active state (`Idle` or `Failed`)
///     when log files exist.
pub fn build_response(state: &ServerState, config: &EngineConfig) -> Value {
    let native_request=resume_request::accepted(&state.root,state.total_frames,state.resume_from_frame,state.requested_target_frame);
    let mut effective=state.clone();
    if let Some(ref doc)=native_request {effective.requested_target_frame=doc["requested_target_frame"].as_i64().and_then(|v|i32::try_from(v).ok());effective.resume_from_frame=doc["restored_frame"].as_i64().and_then(|v|i32::try_from(v).ok());}
    let retained = !effective.root.is_empty()
        && crate::executor::retained_checkpoints(std::path::Path::new(&effective.root));
    let mut saved = if effective.root.is_empty() {
        Vec::new()
    } else {
        scene_info::list_saved_state_frames(&effective.root)
    };
    // --load -1 resolves the newest on-disk frame, not the last surviving
    // picker entry. Never silently rewind to an older compatible checkpoint.
    let latest_on_disk = saved.last().copied();
    let missing_drive_history = !retained
        && drive_resume::filter(std::path::Path::new(&effective.root), &mut saved, config);
    if retained || missing_drive_history {
        effective.resumable = false;
    }
    let state=&effective;
    let mut m = shape::base_map(state, config);

    if retained {
        m.insert("resume_block_reason".into(), Value::String("CHECKPOINTS_FROM_PREVIOUS_BUILD".into()));
    } else if missing_drive_history {
        m.insert("resume_block_reason".into(), Value::String(drive_resume::REASON.into()));
    } else if saved.last().copied() != latest_on_disk {
        m.insert("resume_latest_block_reason".into(), Value::String(drive_resume::REASON.into()));
    }
    if let Some(doc)=native_request {m.insert("resume_native_request".into(),doc);}
    shape::insert_progress(&mut m, state);

    if !state.root.is_empty() {
        if let Some(v) = scene_info::load_scene_info(&state.root) {
            m.insert("scene_info".into(), v);
        }

        // The full ascending list of resumable checkpoint frames. Always
        // present (possibly empty) when a root is set, so the addon's
        // Resume dialog can populate its checkpoint list independently of
        // whether `scene_info.json` exists yet.
        let info_path = session_dir(&PathBuf::from(&state.root));
        if state.build == Build::Built && saved.iter().any(|&frame| frame > 0) {
            if let Some(mode) = sealed_mesh_pcg_acceptance(&info_path) {
                m.insert("sealed_mesh_pcg_acceptance".into(), mode);
            }
        }
        m.insert("saved_states".into(), json!(saved));
        match state.solver {
            Solver::Running | Solver::Saving => {
                let live = summary::build_live_summary(
                    state.frame,
                    &info_path,
                    &summary::LIVE_SUMMARY_CHANNELS,
                );
                m.insert("summary".into(), Value::Object(live));
            }
            _ => {
                let pairs = summary::average_summary_pairs(&config.log_filenames);
                let data_dir = session_data_dir(&PathBuf::from(&state.root));
                let avg = summary::build_average_summary(&data_dir, &pairs);
                if !avg.is_empty() {
                    m.insert("average_summary".into(), Value::Object(avg));
                }
            }
        }
    }

    Value::Object(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use crate::PROTOCOL_VERSION;
    use ppf_cts_core::state::{Build, Data, ServerState, Solver};

    #[test]
    fn solver_mode_reports_new_seals_and_unambiguous_old_ordinary_batches() {
        assert_eq!(command_solver_mode("@rem PPF_SESSION_SOLVER_MODE=animation\r\n"), Some("animation"));
        assert_eq!(command_solver_mode("@rem PPF_SESSION_SOLVER_MODE=strict\n@rem PPF_SESSION_SOLVER_MODE=animation"), None);
        let legacy = "@set \"PPF_ANIMATION_BOUNDED_PROGRESS=1\"\r\n@echo [PPFbone3 trial] backend=cpu mode=animation recipe=G-CPU+D2-CUDA\r\n";
        assert_eq!(command_solver_mode(legacy), Some("animation"));
        assert_eq!(command_solver_mode(&legacy.replace("=1", "=")), None);
        assert_eq!(command_solver_mode(&legacy.replace("=1", "=").replace("mode=animation", "mode=strict")), Some("strict"));
        assert_eq!(command_solver_mode("@echo off\npython -I _r14_solver_launcher.py"), None);
    }

    #[cfg(windows)]
    #[test]
    fn historical_mode_guard_rejects_animation_and_unknown_before_launch() {
        let dir = tempfile::tempdir().unwrap();
        let command = dir.path().join("command.bat");
        let log = dir.path().join("stdout.log");
        for (text, stdout, allowed) in [
            ("@rem PPF_SESSION_SOLVER_MODE=strict\n", "", true),
            ("@echo off\n", "", true),
            ("@rem PPF_SESSION_SOLVER_MODE=animation\n", "", false),
            ("@rem PPF_SESSION_SOLVER_MODE=unknown\n", "", false),
            ("@rem PPF_SESSION_SOLVER_MODE=strict\n@rem PPF_SESSION_SOLVER_MODE=animation\n", "", false),
            ("python -I _r14_solver_launcher.py\n", "[PPFbone3 trial] backend=cuda mode=animation recipe=G-CPU+D2-CUDA\n", false),
        ] {
            std::fs::write(&command, text).unwrap();
            std::fs::write(&log, stdout).unwrap();
            assert_eq!(check_legacy_r14_animation_resume(&command, &log).is_ok(), allowed, "{text}");
        }
    }

    #[test]
    fn ready_state_response_has_required_fields() {
        let s = ServerState {
            name: "demo".into(),
            root: "/tmp/demo".into(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            upload_id: "abc123abc123".into(),
            data_hash: "deadbeef".into(),
            ..Default::default()
        };
        let cfg = EngineConfig::default();
        let r = build_response(&s, &cfg);
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "READY");
        assert_eq!(m["data"], "READY");
        assert_eq!(m["upload_id"], "abc123abc123");
        assert_eq!(m["protocol_version"], PROTOCOL_VERSION);
        assert!(m.contains_key("hardware"));
        // The build this server's runs use is on every response, empty when
        // unknown, because an attaching add-on refuses a server that does not
        // say.
        assert_eq!(m["solver_target_dir"], "");
        assert_eq!(m["solver_backend"], "");
        // No build progress when not building.
        assert!(!m.contains_key("progress"));
    }

    #[test]
    fn building_state_includes_progress() {
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Building,
            build_progress: 0.42,
            build_info: "Encoding meshes...".into(),
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "BUILDING");
        assert_eq!(m["progress"], 0.42);
        assert_eq!(m["info"], "Encoding meshes...");
    }

    #[test]
    fn running_state_includes_solver_progress_when_total_frames_known() {
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 30,
            total_frames: 120,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "BUSY");
        assert_eq!(m["progress"], 0.25);
        assert_eq!(m["info"], "Simulation Running, frame 30/120");
    }

    #[test]
    fn response_carries_initialized_flag() {
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 0,
            initialized: true,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "BUSY");
        assert_eq!(m["frame"], 0);
        assert_eq!(
            m["initialized"], true,
            "addon needs this flag to leave 'Initializing' before frame 1 lands",
        );

        let s_pre = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 0,
            initialized: false,
            ..Default::default()
        };
        let r_pre = build_response(&s_pre, &EngineConfig::default());
        assert_eq!(r_pre["initialized"], false);
    }

    #[test]
    fn running_state_omits_progress_when_total_frames_unknown() {
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 30,
            total_frames: 0,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert_eq!(m["status"], "BUSY");
        assert!(!m.contains_key("progress"));
        assert!(!m.contains_key("info"));
    }

    #[test]
    fn violations_parse_back_into_nested_json() {
        let s = ServerState {
            violations: vec![r#"{"type":"tri-tri","elem0":1,"elem1":2}"#.into()],
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let arr = r["violations"].as_array().unwrap();
        assert_eq!(arr[0]["type"], "tri-tri");
        assert_eq!(arr[0]["elem0"], 1);
    }

    #[test]
    fn running_state_emits_live_summary_with_frame_seed() {
        let dir = tempfile::tempdir().unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 7,
            total_frames: 120,
            ..Default::default()
        };
        // Empty data dir, but the summary is still emitted with the
        // `frame` seed and the formatted (N/A) log fields, so the
        // addon's "Realtime Statistics" panel has rows to render.
        // `cfg.log_filenames` is intentionally bogus here: the live
        // summary uses the pinned `LIVE_SUMMARY_CHANNELS` table and
        // ignores the harvested map for its six channels.
        let cfg = EngineConfig {
            log_filenames: vec![("pcg-iter".into(), "wrong.out".into())],
            ..Default::default()
        };
        let r = build_response(&s, &cfg);
        let summary = r["summary"].as_object().expect("summary present");
        assert_eq!(summary["frame"], "7");
        assert!(summary.contains_key("time-per-frame"));
        assert!(summary.contains_key("num-contact"));
        assert!(summary.contains_key("pcg-iter"));
        // Channels with no `.out` file backing render as "N/A".
        assert_eq!(summary["time-per-frame"], "N/A");
        assert_eq!(summary["num-contact"], "N/A");
        assert_eq!(summary["pcg-iter"], "N/A");
        // No `average_summary` while running.
        assert!(!r.as_object().unwrap().contains_key("average_summary"));
    }

    #[test]
    fn live_summary_reads_pinned_files_regardless_of_harvest() {
        // Smoke test for the regression that motivated
        // `LIVE_SUMMARY_CHANNELS`: even when the harvester points
        // `pcg-iter` at a non-existent path, the live summary should
        // still resolve the value from the canonical
        // `advance.iter.out` file the CUDA solver actually writes.
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("advance.iter.out"), "0 7\n1 9\n").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 1,
            ..Default::default()
        };
        let cfg = EngineConfig {
            log_filenames: vec![("pcg-iter".into(), "solver.pcg_iter.out".into())],
            ..Default::default()
        };
        let r = build_response(&s, &cfg);
        assert_eq!(r["summary"]["pcg-iter"], "9.00");
    }

    #[test]
    fn live_summary_averages_per_iteration_channels_over_latest_step() {
        // Per-Newton-iteration channels (matrix-assembly, num-contact,
        // pcg-iter, pcg-linsolve) are averaged over the latest step (all
        // rows sharing the last timestamp), not just the last row. Here
        // step t=0 had one iteration; step t=1 had three.
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("advance.matrix_assembly.out"), "0 5\n1 8\n1 12\n1 16\n").unwrap();
        std::fs::write(data.join("advance.num_contact.out"), "0 10\n1 30\n1 40\n1 50\n").unwrap();
        std::fs::write(data.join("advance.iter.out"), "0 2\n1 3\n1 4\n1 5\n").unwrap();
        std::fs::write(data.join("advance.linsolve.out"), "0 1\n1 100\n1 140\n1 180\n").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 1,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert_eq!(r["summary"]["matrix-assembly"], "12ms"); // avg(8,12,16)
        // Sub-thousand count averages render with a fixed two decimals
        // (even when the average is whole).
        assert_eq!(r["summary"]["num-contact"], "40.00"); // avg(30,40,50)
        assert_eq!(r["summary"]["pcg-iter"], "4.00"); // avg(3,4,5)
        assert_eq!(r["summary"]["pcg-linsolve"], "140ms"); // avg(100,140,180)
    }

    #[test]
    fn live_summary_abbreviates_large_count_channels() {
        // Count averages at or above 1000 get a k/M suffix so the cell
        // reads `12.44k` instead of a long digit run like `12439.30`.
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("advance.num_contact.out"), "0 12439.3\n").unwrap();
        std::fs::write(data.join("advance.iter.out"), "0 1500\n").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 1,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert_eq!(r["summary"]["num-contact"], "12.44k");
        assert_eq!(r["summary"]["pcg-iter"], "1.50k");
    }

    #[test]
    fn live_summary_reports_toi_advanced_and_dyn_consumed() {
        // toi-advanced (advanced fractional step size) and dyn-consumed
        // (contact-Hessian memory ratio) are ratios in [0, 1], rendered
        // as percentages. dyn-consumed is live-only.
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("session").join("output").join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("advance.toi_advanced.out"), "0 0.5\n1 0.95\n").unwrap();
        std::fs::write(data.join("advance.dyn_consumed.out"), "0 0.1\n1 0.42\n").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 1,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert_eq!(r["summary"]["toi-advanced"], "95.00%");
        assert_eq!(r["summary"]["dyn-consumed"], "42.00%");
    }

    #[test]
    fn running_state_emits_live_summary_even_when_log_filenames_empty() {
        // The `summary` field appears unconditionally during a sim,
        // so the addon's Realtime Statistics panel doesn't disappear
        // when the src-tree harvest at startup found no log channels
        // (e.g., the binary is running from a deployed bundle with
        // no src/ tree).
        let dir = tempfile::tempdir().unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Running,
            frame: 3,
            ..Default::default()
        };
        let cfg = EngineConfig::default(); // log_filenames: vec![]
        let r = build_response(&s, &cfg);
        let summary = r["summary"].as_object().expect("summary present");
        assert_eq!(summary["frame"], "3");
        assert_eq!(summary["time-per-frame"], "N/A");
        assert_eq!(summary["time-per-step"], "N/A");
        assert_eq!(summary["num-contact"], "N/A");
        assert_eq!(summary["newton-steps"], "N/A");
        assert_eq!(summary["pcg-iter"], "N/A");
        // `stretch` is omitted (max-sigma not readable). Same for the
        // GPU-utilization rows when no nvidia-smi: those keys are
        // simply absent.
        assert!(!summary.contains_key("stretch"));
    }

    #[test]
    fn idle_state_emits_average_summary_when_log_files_exist() {
        let dir = tempfile::tempdir().unwrap();
        // executor::solver writes logs at `<root>/session/output/data/`.
        let data = dir.path().join("session").join("output").join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("tpf.out"), "0 1000\n1 2000\n").unwrap();
        std::fs::write(data.join("nc.out"), "0 100\n1 500\n").unwrap();

        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let cfg = EngineConfig {
            log_filenames: vec![
                ("time-per-frame".into(), "tpf.out".into()),
                ("num-contact".into(), "nc.out".into()),
            ],
            ..Default::default()
        };
        let r = build_response(&s, &cfg);
        let avg = r["average_summary"].as_object().expect("average_summary present");
        assert!(avg.contains_key("time-per-frame"));
        // No live `summary` when idle.
        assert!(!r.as_object().unwrap().contains_key("summary"));
    }

    #[test]
    fn idle_state_omits_average_summary_when_no_log_files() {
        let dir = tempfile::tempdir().unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let cfg = EngineConfig {
            log_filenames: vec![("time-per-frame".into(), "tpf.out".into())],
            ..Default::default()
        };
        let r = build_response(&s, &cfg);
        let m = r.as_object().unwrap();
        assert!(!m.contains_key("summary"));
        assert!(!m.contains_key("average_summary"));
    }

    // The error-only response invariants are exercised in
    // `error::tests::text_decode_renders_full_tcmd_shape`.

    #[test]
    fn scene_info_merges_simulated_frames_and_last_saved() {
        let dir = tempfile::tempdir().unwrap();
        // build_worker writes `<root>/scene_info.json`.
        let static_info = serde_json::json!({
            "Vertices": "100",
            "Total Frames": "120",
            "FPS": "60",
        });
        std::fs::write(
            dir.path().join("scene_info.json"),
            serde_json::to_string(&static_info).unwrap(),
        )
        .unwrap();
        // The solver writes `vert_<N>.bin` (per-frame exports) and
        // `state_<N>.bin.gz` (resume checkpoints) under
        // `<root>/session/output/`. "Last Saved" reflects the latter.
        let output = dir.path().join("session").join("output");
        std::fs::create_dir_all(&output).unwrap();
        std::fs::write(output.join("vert_0.bin"), b"").unwrap();
        std::fs::write(output.join("vert_1.bin"), b"").unwrap();
        std::fs::write(output.join("vert_2.bin"), b"").unwrap();
        std::fs::write(output.join("state_5.bin.gz"), b"").unwrap();
        std::fs::write(output.join("state_12.bin.gz"), b"").unwrap();

        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let info = r["scene_info"].as_object().expect("scene_info present");
        assert_eq!(info["Vertices"], "100");
        assert_eq!(info["Total Frames"], "120");
        assert_eq!(info["FPS"], "60");
        assert_eq!(info["Simulated Frames"], "3");
        assert_eq!(info["Last Saved"], "12");
        // The full ascending checkpoint list rides alongside scene_info.
        assert_eq!(r["saved_states"], json!([5, 12]));
    }

    #[test]
    fn keyed_old_checkpoint_reports_reason_not_resumable() {
        let dir = tempfile::tempdir().unwrap();
        let session = session_dir(dir.path());
        std::fs::create_dir_all(session.join("bin")).unwrap();
        std::fs::create_dir_all(session.join("output")).unwrap();
        std::fs::write(session.join("output/state_5.bin.gz"), b"old").unwrap();
        std::fs::write(session.join("bin/pdrd_object_animation_v1.json"), b"{}").unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            resumable: true,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert_eq!(r["saved_states"], json!([]));
        assert_eq!(r["resume_block_reason"], drive_resume::REASON);
        assert_ne!(r["status"], "RESUMABLE");
        assert!(s.resumable);
    }

    #[test]
    fn scene_info_last_saved_none_when_no_save_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("scene_info.json"), r#"{"Vertices":"5"}"#).unwrap();
        std::fs::create_dir_all(dir.path().join("session").join("output")).unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let info = r["scene_info"].as_object().expect("scene_info present");
        assert_eq!(info["Simulated Frames"], "0");
        assert_eq!(info["Last Saved"], "None");
    }

    #[test]
    fn saved_states_empty_array_when_no_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        // A root with an empty `session/output/` and no scene_info.json:
        // `saved_states` must still be present as an empty array.
        std::fs::create_dir_all(dir.path().join("session").join("output")).unwrap();
        let s = ServerState {
            root: dir.path().to_string_lossy().into_owned(),
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        let m = r.as_object().unwrap();
        assert!(m.contains_key("saved_states"));
        assert_eq!(r["saved_states"], json!([]));
    }

    #[test]
    fn saved_states_absent_when_no_root() {
        // With no root set, the whole root-derived block is skipped, so
        // `saved_states` must not appear at all.
        let s = ServerState {
            data: Data::Uploaded,
            build: Build::Built,
            solver: Solver::Idle,
            ..Default::default()
        };
        let r = build_response(&s, &EngineConfig::default());
        assert!(!r.as_object().unwrap().contains_key("saved_states"));
    }
}
