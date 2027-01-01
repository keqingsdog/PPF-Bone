"""Read the connected local product and its built recovery setting."""

import json
from pathlib import Path


def author_options(state, bone_data, groups=()):
    """Automatic scene-wide recovery. Never read retired scope/limit settings."""
    request = {"version": 1, "enabled": True, "finish_priority": True}
    # Respect deliberate exclusions from old trial files only while both
    # bodies still exist. A removed target cannot invalidate a new transfer.
    saved = getattr(state, "escape_protect_pairs", ())
    if saved:
        bodies = {row["body_uuid"] for row in (bone_data or {}).get("bindings", ())}
        exclusions = {tuple(sorted((p.body_a_uuid, p.body_b_uuid))) for p in saved
                      if p.body_a_uuid in bodies and p.body_b_uuid in bodies
                      and p.body_a_uuid != p.body_b_uuid}
        if exclusions:
            request["protect_body_pairs"] = [list(pair) for pair in sorted(exclusions)]
    return request


def unavailable_reason(backend, response, *, loki=False):
    if backend is None or backend.backend_type != "win_native":
        return "软限位面密度模式需要新版 Windows 本地求解器" if loki else "本次脱困功能需要连接支持它的 Windows 本地求解器"
    from .connection import selected_product_profile

    try:
        root = Path(backend.current_directory)
        selected = selected_product_profile(str(root), backend._device, backend._gpu_backend)
        source = Path(selected.source_root) if selected and selected.local_source else root
        if loki and not (source / "frontend" / "_soft_static_.py").is_file():
            return "当前求解器无法传输面密度模式，请连接配套测试版"
        if not loki and not (source / "frontend" / "_ppf_escape_.py").is_file():
            return "此求解器的构建程序不支持脱困，请连接新版求解器"

        if selected is not None:
            executable = selected.exe_path
        else:
            target = response.get("solver_target_dir")
            if not target or not Path(target).is_absolute():
                return "无法确认当前求解器版本，请重新连接"
            executable = Path(target) / "release" / "ppf-contact-solver.exe"
            if not executable.is_file() and Path(target) == root / "target":
                executable = root / "bin" / "ppf-contact-solver.exe"
        if loki:
            marker = executable.with_name("ppf_static_loki_v1.supported")
            if executable.is_file() and marker.read_text(encoding="ascii").strip() == "1":
                return None
            return "当前求解器不支持面密度模式，请连接配套测试版"
        marker = executable.with_name("ppf_escape_v3.supported")
        if executable.is_file() and marker.read_text(encoding="ascii").strip() == "3":
            return None
    except (OSError, ValueError):
        pass
    return ("当前求解器不支持面密度模式，请连接配套测试版" if loki
            else "当前求解器不支持新版「允许穿透」，请升级求解器或关闭开关")


def _local_session_path(backend, response):
    if backend is None or backend.backend_type != "win_native":
        return None
    root = response.get("root")
    if not root or not Path(root).is_absolute():
        return None
    return Path(root) / "session"


def _local_session_config(backend, response):
    session = _local_session_path(backend, response)
    if session is None:
        return None
    sidecar = session / "ppf_escape_v1.json"
    try:
        payload = json.loads(sidecar.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None
    if (isinstance(payload, dict) and type(payload.get("version")) is int
            and payload["version"] == 1 and payload.get("enabled") is True):
        return payload
    return None


def local_session_enabled(backend, response):
    return _local_session_config(backend, response) is not None


def local_session_matches_switch(backend, response, enabled):
    payload = _local_session_config(backend, response)
    if enabled:
        # A pre-update scoped upload must be rebuilt before the first run.
        return (payload is not None and payload.get("finish_priority") is True
                and "mesh_scope" not in payload and "allow_pairs" not in payload
                and payload.get("allow_self_contact", True) is True)
    return payload is None


def resume_blocked(backend, response):
    session = _local_session_path(backend, response)
    return session is not None and (
        (session / "ppf_escape_v1.json").is_file()
        or (session / "output" / "ppf_escape_events.jsonl").is_file()
    )


def _reverse_lines(stream):
    """Read the JSONL tail backwards, allowing a large terminal record."""
    offset = stream.seek(0, 2)
    fragments = []
    while offset:
        size = min(offset, 16_384)
        offset -= size
        stream.seek(offset)
        first, *lines = stream.read(size).split(b"\n")
        if lines:
            fragments.append(lines.pop())
            yield b"".join(reversed(fragments))
            yield from reversed(lines)
            fragments.clear()
        fragments.append(first)
    if fragments:
        yield b"".join(reversed(fragments))


def finished_event(backend, response):
    session = _local_session_path(backend, response)
    if session is None or not local_session_enabled(backend, response):
        return None
    log = session / "output" / "ppf_escape_events.jsonl"
    try:
        with log.open("rb") as stream:
            for line in _reverse_lines(stream):
                if b'"end"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict) or event.get("event") != "end":
                    continue
                opened, restored, remaining = (event.get(key) for key in ("opened", "restored", "remaining"))
                if (type(opened) is int and type(restored) is int and 0 <= restored <= opened
                        and isinstance(remaining, list) and opened - restored == len(remaining)
                        and (not remaining or event.get("accepted_overlap") is True)):
                    return event
                return None
    except OSError:
        return None
    return None


def finished_summary(backend, response):
    event = finished_event(backend, response)
    if event is not None:
        return event["opened"], event["restored"]
    return None
