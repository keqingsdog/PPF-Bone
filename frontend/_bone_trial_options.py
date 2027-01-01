"""Launch options for the Windows native CPU and CUDA solvers."""
from pathlib import Path

ANIMATION_SWITCH = "PPF_ANIMATION_BOUNDED_PROGRESS"
UNAPPROVED_EXPERIMENTS = {
    "PPF_BODY_FULL_REUSE",
    "PPF_ESCAPE_RETRY_GROWTH",
    "PPF_ESCAPE_RIGID_BOUNDARY_PREFIX",
    "PPF_MIXED_CUDA_HOST_ITER_PRECOND",
    "PPF_MIXED_SCHUR_PRECOND",
    "PPF_MIXED_PRECOND_TRACE",
    "PPF_PCG_TIMING_RECEIPT",
}

def validate_preserved_mode(launcher_path, mode):
    """Check the existing command before a preserve-output rebuild replaces it."""
    launcher_path = Path(launcher_path)
    try:
        command = launcher_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        command = ""
    lines = command.splitlines()
    seal = "@rem PPF_SESSION_SOLVER_MODE="
    sealed_modes = [line[len(seal):] for line in lines if line.startswith(seal)]
    if sealed_modes:
        previous = sealed_modes[0] if len(sealed_modes) == 1 else None
    else:
        switch = '@set "' + ANIMATION_SWITCH + '='
        assignments = [line[len(switch):] for line in lines if line.startswith(switch)]
        previous = {('1"',): "animation", ('"',): "strict", (): "strict"}.get(tuple(assignments))
        check_legacy_r14_animation_resume(launcher_path.with_name("stdout.log"))
    assignments = [line[len('@set "' + ANIMATION_SWITCH + '='):] for line in lines
                   if line.startswith('@set "' + ANIMATION_SWITCH + '=')]
    if assignments and (len(assignments) != 1 or assignments[0] != '"'):
        raise ValueError("UNSUPPORTED_SOLVER_MODE: transfer again and start a new run")
    for tail in command.split("--sealed-solver-mode=")[1:]:
        if not tail.split() or tail.split()[0].strip('"') != "strict":
            raise ValueError("UNSUPPORTED_SOLVER_MODE: transfer again and start a new run")
    if previous != mode:
        raise ValueError("SOLVER_MODE_CHECKPOINT_MISMATCH: transfer again and start a new run to change Solver Mode")


def check_legacy_r14_animation_resume(stdout_path):
    """Keep a previous unsealed animation run from continuing in strict."""
    labels = {
        f"[PPFbone3 trial] backend={backend} mode=animation recipe=G-CPU+D2-CUDA"
        for backend in ("cpu", "cuda")
    }
    try:
        log = Path(stdout_path).open(encoding="utf-8-sig", errors="replace")
    except FileNotFoundError:
        return
    with log:
        if any(line.rstrip("\r\n") in labels for line in log):
            raise ValueError(
                "LEGACY_ANIMATION_RESUME_REQUIRES_RETRANSFER: transfer again and start "
                "a new run, or resume with the previous interpreter"
            )


def candidate_switches(backend, mode):
    """Native feature switches shared by the CLI and compatibility runs."""
    switches = ["BODY_FULL_NATIVE", "BODY_FULL_FACTOR_COMPACT", "SPARSE_CAPTURE_ARITH",
                "SPARSE_CAPTURE_COMPACT", "COMPACT_JOINT_H_EXPORT",
                "RIGID_FILTER_PRUNE", "ESCAPE_RIGID_EARLY_PRESSURE",
                "ESCAPE_RIGID_BOUNDED_PREFIX", "ESCAPE_RIGID_BATCH", "ESCAPE_RIGID_WARM", "ESCAPE_RIGID_FINISH_TAIL", "ESCAPE_MIXED_PRESSURE"]
    if backend == "cpu":
        switches += ["CPU_C2_PARALLEL_PROBE", "CPU_RIGID_QUERY_CULL", "CPU_EE_QUERY_PROBE",
                     "CPU_POINT_QUERY_PROBE", "CPU_MIXED_QUERY_CULL", "CCD_SKIP_COVERED_POINT_EDGE"]
    elif backend == "cuda":
        switches += ["JOINT_STRIDE_GRAPH", "JOINT_CLASSIC_PRODUCT_GRAPH", "ROOT_EXACT_FINAL",
                     "BODY_FULL_NATIVE_CONTACT_ONLY", "BODY_FULL_ANCHORED_FREE_FLIGHT",
                     "CUDA_CONTACT_MERGE_REFIT", "MIXED_CUDA_SMALL_SCHUR"]
    else:
        raise ValueError(f"unknown backend {backend!r}")
    if mode != "strict":
        raise ValueError("Animation Mode is no longer supported; transfer again to start a new run")
    if backend == "cuda":
        switches.extend(("INTERSECTION_SKIP_ZERO_OFFSET", "BODY_FULL_SCRATCH_REUSE",
                         "BODY_FULL_CAPTURE_SCRATCH_REUSE"))
    options = {"PPF_" + switch: "1" for switch in switches}
    if backend == "cpu":
        options["PPF_B32_CERTIFICATE_MODE"] = "reuse"
    if backend in ("cpu", "cuda"): options["PPF_RIGID_PMX_DIRECT_FAST"] = "1"
    return options

def configured(backend, mode="strict"):
    if mode != "strict":
        raise ValueError(f"animation solver_mode is no longer supported, got {mode!r}")
    if backend not in ("cpu", "cuda"):
        return mode, {}, [ANIMATION_SWITCH, "PPF_MIXED_CUDA_SMALL_SCHUR"]
    enabled = candidate_switches(backend, mode)
    managed = {ANIMATION_SWITCH} | UNAPPROVED_EXPERIMENTS | set(candidate_switches("cpu", "strict")) | set(candidate_switches("cuda", "strict"))
    managed.update(['PPF_RIGID_PMX_DIRECT_FAST', 'PPF_RIGID_ENDPOINT_CERTIFY', 'PPF_RIGID_ENDPOINT_TRACE', 'PPF_RIGID_PMX_DIRECT_FAST_TRACE', 'PPF_ESCAPE_RIGID_CURVE_REFINE', 'PPF_ESCAPE_RIGID_EARLY_LOCAL', 'PPF_ESCAPE_RIGID_CURVE_QUARTERS', 'PPF_ESCAPE_RIGID_CURVE_TRACE', 'PPF_ESCAPE_RIGID_EARLY_TRACE'])
    return mode, enabled, sorted(managed - enabled.keys())


def solver_env(env, backend, mode="strict"):
    explicit_schur_off = (env.get("PPF_MIXED_SCHUR_PRECOND") in ("0", "off", "OFF")
                          or env.get("PPF_MIXED_CUDA_SMALL_SCHUR") == "0")
    mode, enabled, cleared = configured(backend, mode)
    for name in cleared:
        env.pop(name, None)
    env.update(enabled)
    if backend == "cuda" and explicit_schur_off:
        env["PPF_MIXED_CUDA_SMALL_SCHUR"] = "0"
    if enabled:
        print(f"[PPF] backend={backend}", flush=True)
    return env


def configure_ordinary_batch(command_path, build_dir, mode="strict"):
    directory = Path(build_dir)
    try:
        backend = (directory / ".ppf-backend").read_text(encoding="utf-8-sig").strip().lower()
    except FileNotFoundError:
        backend = None
    mode, enabled, cleared = configured(backend, mode)
    header = ["@rem PPF_SESSION_SOLVER_MODE=" + mode, "@setlocal DisableDelayedExpansion"]
    if backend == "cuda":
        header += ['@set "_PPF_SMALL_SCHUR_OFF="',
                   '@(set | findstr /x /l /c:"PPF_MIXED_SCHUR_PRECOND=0" '
                   '/c:"PPF_MIXED_SCHUR_PRECOND=off" /c:"PPF_MIXED_SCHUR_PRECOND=OFF" '
                   '/c:"PPF_MIXED_CUDA_SMALL_SCHUR=0" >nul) && set "_PPF_SMALL_SCHUR_OFF=1"']
    header.extend('@set "' + name + '="' for name in cleared)
    header.extend('@set "' + name + '=' + value + '"' for name, value in enabled.items())
    if backend == "cuda":
        header += ['@if defined _PPF_SMALL_SCHUR_OFF set "PPF_MIXED_CUDA_SMALL_SCHUR=0"',
                   '@set "_PPF_SMALL_SCHUR_OFF="']
    if enabled:
        header.append(f"@echo [PPF] backend={backend}")
    path = Path(command_path)
    path.write_bytes(("\r\n".join(header) + "\r\n").encode("ascii") + path.read_bytes())
