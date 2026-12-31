"""Optional contact recovery input for a built session."""

import json
import math
import os
from pathlib import Path
from uuid import UUID


FIELD = "ppf_escape_v1"
SIDECAR = FIELD + ".json"
DOCUMENT = {"version": 1, "enabled": True}
_PAIR_KEYS = {"allow_body_pairs": "allow_pairs", "protect_body_pairs": "protect_pairs"}
_AUTHOR_KEYS = DOCUMENT.keys() | _PAIR_KEYS.keys() | {
    "allow_self_contact", "max_seconds", "max_pairs", "mesh_scope", "allow_unresolved_end", "finish_priority",
}


def _invalid(message):
    raise ValueError(f"PPF_ESCAPE_CONFIG_INVALID: {message}")


def _valid_uuid(uid):
    if not isinstance(uid, str):
        return False
    try:
        parsed = UUID(uid)
        return parsed.int != 0 and str(parsed) == uid
    except ValueError:
        return False


def _body_pairs(value, key):
    if not isinstance(value, list) or (key == "allow_body_pairs" and not value):
        _invalid("指定脱困范围必须包含至少一对骨骼代理")
    result = []
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(uid, str) for uid in pair):
            _invalid("骨骼代理对必须由两个有效 UUID 组成")
        if not all(_valid_uuid(uid) for uid in pair) or pair[0] == pair[1]:
            _invalid("骨骼代理对必须由两个不同的有效 UUID 组成")
        result.append(tuple(sorted(pair)))
    return sorted(set(result))


def _mesh_scope(value):
    if not isinstance(value, dict) or value.keys() != {"a", "b"}:
        _invalid("物体范围需要两个明确端点")
    result = {}
    for key, endpoint in value.items():
        required = {"object_uuid", "vertex_count"}
        if (not isinstance(endpoint, dict) or not required <= endpoint.keys() <= required | {"local_vertices"}
                or not _valid_uuid(endpoint["object_uuid"]) or type(endpoint["vertex_count"]) is not int
                or endpoint["vertex_count"] <= 0):
            _invalid("无效的脱困物体或顶点数")
        row = dict(endpoint)
        if "local_vertices" in endpoint:
            vertices = endpoint["local_vertices"]
            if (not isinstance(vertices, list) or not vertices or any(
                    type(index) is not int or not 0 <= index < endpoint["vertex_count"] for index in vertices)):
                _invalid("局部脱困范围需要有效的顶点组")
            row["local_vertices"] = sorted(set(vertices))
        result[key] = row
    if result["a"]["object_uuid"] == result["b"]["object_uuid"]:
        _invalid("物体范围需要两个不同物体")
    return result


def parse_request(params):
    if FIELD not in params:
        return None
    value = params[FIELD]
    if (not isinstance(value, dict) or not DOCUMENT.keys() <= value.keys() <= _AUTHOR_KEYS
            or type(value["version"]) is not int or value["version"] != 1
            or value["enabled"] is not True):
        _invalid("无效的脱困请求，请重新传输")
    result = dict(DOCUMENT)
    for key in _PAIR_KEYS.keys() & value.keys():
        result[key] = _body_pairs(value[key], key)
    if "finish_priority" in value:
        if type(value["finish_priority"]) is not bool:
            _invalid("优先跑完开关必须为布尔值")
        if value["finish_priority"]:
            result["finish_priority"] = True
    if "allow_unresolved_end" in value:
        if type(value["allow_unresolved_end"]) is not bool:
            _invalid("末帧重叠取回开关必须为布尔值")
        result["allow_unresolved_end"] = value["allow_unresolved_end"]
    if "allow_self_contact" in value:
        if type(value["allow_self_contact"]) is not bool:
            _invalid("自碰撞脱困开关必须为布尔值")
        result["allow_self_contact"] = value["allow_self_contact"]
    if "mesh_scope" in value:
        if _PAIR_KEYS.keys() & value.keys():
            _invalid("物体范围和骨骼代理范围需要分别传输")
        result["mesh_scope"] = _mesh_scope(value["mesh_scope"])
        result["allow_self_contact"] = False
    if "max_seconds" in value:
        seconds = value["max_seconds"]
        if type(seconds) not in (int, float) or not 0 < seconds <= 60 or not math.isfinite(seconds):
            _invalid("放行时间上限必须大于 0 秒且不超过 60 秒")
        result["max_seconds"] = float(seconds)
    if "max_pairs" in value:
        count = value["max_pairs"]
        if type(count) is not int or not 1 <= count <= 32:
            _invalid("同时放行对数上限必须介于 1 与 32 之间")
        result["max_pairs"] = count
    return result


def _resolve_mesh_endpoint(fixed, document, expected_type):
    objects = fixed._statistics_objects if fixed is not None else []
    matches = [row for row in objects if row["object_uuid"] == document["object_uuid"]
               and row["dynamics_type"] == expected_type]
    if len(matches) != 1:
        _invalid(f"当前构建未唯一识别 {expected_type} 物体 {document['object_uuid']}")
    item = matches[0]
    mapping = item["vertex_indices"]
    if len(mapping) != document["vertex_count"]:
        _invalid(f"物体「{item['object_name']}」的求解顶点顺序不可直接解析，请重新传输")
    indices = document.get("local_vertices")
    vertices = sorted(mapping if indices is None else (mapping[index] for index in indices))
    object_index = item["object_index"]
    static = item["static_object"]
    owner = None if static else fixed._object_vert_index
    vertex_count = len(fixed._static_vert[1]) if static else len(owner) if owner is not None else 0
    if (not vertices or len(set(vertices)) != len(vertices) or any(
            not 0 <= index < vertex_count or (owner is not None and owner[index] != object_index)
            for index in vertices)):
        _invalid(f"物体「{item['object_name']}」含无法唯一归属的脱困顶点")
    return {"pool": "static" if static else "dynamic", "object_index": object_index, "vertices": vertices}


def resolve_request(request, receipt, fixed=None):
    if request is None:
        return None
    resolved = {key: value for key, value in request.items() if key not in _PAIR_KEYS and key != "mesh_scope"}
    rows = (receipt or {}).get("bindings", ())
    index_by_body = {row["body_uuid"]: row["runtime_body_index"] for row in rows}
    for author_key, native_key in _PAIR_KEYS.items():
        if author_key not in request:
            continue
        pairs = []
        for first, second in request[author_key]:
            indices = (index_by_body.get(first), index_by_body.get(second))
            if (any(type(index) is not int or index < 0 for index in indices)
                    or indices[0] == indices[1]):
                _invalid(f"当前构建未唯一识别骨骼代理对 {first} / {second}")
            pairs.append(sorted(indices))
        resolved[native_key] = sorted(pairs)
    if "mesh_scope" in request:
        scope = request["mesh_scope"]
        resolved["mesh_scope"] = {
            "a": _resolve_mesh_endpoint(fixed, scope["a"], "STATIC"),
            "b": _resolve_mesh_endpoint(fixed, scope["b"], "SHELL"),
        }
    return resolved


def require_solver(executable, *, finish_priority=False):
    executable = Path(executable)
    version = "3" if finish_priority else "2"
    marker = executable.with_name(f"ppf_escape_v{version}.supported")
    try:
        supported = executable.is_file() and marker.read_text(encoding="ascii").strip() == version
    except (OSError, UnicodeError):
        supported = False
    if not supported:
        mode = "新版「允许穿透」" if finish_priority else "脱困"
        raise ValueError(f"PPF_ESCAPE_CAPABILITY_UNAVAILABLE: 所选求解器不支持{mode}。"
                         "请连接支持的求解器，或关闭开关后重新传输。")


def configure_session(session_path, config):
    sidecar = Path(session_path) / SIDECAR
    if config is None:
        sidecar.unlink(missing_ok=True)
        return
    temp = sidecar.with_suffix(".json.tmp")
    temp.write_text(json.dumps(config, separators=(",", ":")), encoding="ascii")
    os.replace(temp, sidecar)
