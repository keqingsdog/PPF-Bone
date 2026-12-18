"""One immutable mixed job per transfer. Never infer identity from the newest folder."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
import uuid

import bpy
import numpy as np

from . import integration as mode
from .drivers import snapshot, STEPS

STAMP = 'mixed-transfer.npz'


def session(context):
    """Pure RNA lookup; safe from a UI poll, no directory scan."""
    path = getattr(context.active_object, "ppfmix_session", "") or mode.settings(context).ppfmix_destination
    return Path(bpy.path.abspath(path)) if path else None


def base_dir():
    if bpy.data.filepath:
        from ..core.manifest import manifest_path_for
        return Path(manifest_path_for(bpy.data.filepath)).parent / "mixed"
    return Path(bpy.app.tempdir or tempfile.gettempdir()) / "ppf-mixed"


@contextmanager
def allocate(cfg):
    previous = cfg.ppfmix_cells, cfg.ppfmix_destination
    external = cfg.ppfmix_cell_mesher == "EXTERNAL"
    cells, destination = (Path(bpy.path.abspath(p)) if p else None for p in previous)
    if external and (not cells or not cells.is_file() or cells.suffix.lower() != ".npz"):
        raise ValueError("已有体网格模式需要与当前表面对应的 NPZ")
    if not bpy.data.filepath and any(p.startswith("//") for p in previous):
        raise ValueError("请先保存工程再使用相对路径，或清空高级路径使用临时缓存")
    # Explicit fresh paths are honored. Never reuse a previous output; a
    # matching prior job may have come from an older authored .blend.
    if destination is not None and destination.exists():
        if not (destination / "info.toml").is_file():
            raise ValueError("指定解算目录已存在，请指定新目录或留空")
        destination = None
        if not external:
            cells = None
    if not external and cells is not None and cells.exists():
        # A one-field override from a previous transfer should not block a
        # fresh job or silently reuse somebody else's unrelated .npz.
        if destination is None and (cells.parent / "session" / STAMP).is_file():
            cells = None
        else:
            raise ValueError("指定 NPZ 已存在，请指定新文件或留空")
    job = None
    try:
        if destination is None or cells is None:
            base = base_dir()
            base.mkdir(parents=True, exist_ok=True)
            job = Path(tempfile.mkdtemp(dir=base, prefix="run-"))
            cells = cells or job / "cells.npz"
            destination = destination or job / "session"
        cfg.ppfmix_cells, cfg.ppfmix_destination = str(cells), str(destination)
        yield
    finally:
        cfg.ppfmix_cells, cfg.ppfmix_destination = previous
        # Only remove an empty directory we created ourselves. Never walk
        # previous jobs, user-provided paths or external input directories.
        if job is not None:
            try:
                job.rmdir()
            except OSError:
                pass


def store(root, capture, obj):
    if not mode.integrated():
        return ""
    job_id = uuid.uuid4().hex
    # Keep enough information to reject stale geometry and moved bindings.
    # No pickle, executable path, global setting, or scene mutation.
    np.savez_compressed(root / STAMP, job_id=np.asarray(job_id),
                        **capture, **geometry(obj))
    return job_id


def geometry(obj):
    data = {}
    for key, item in (("surface", obj), ("mesh", mode.source_of(obj))):
        me = item.data
        for name, collection, field, count, dtype in (
                ('co', me.vertices, 'co', len(me.vertices) * 3, np.float32),
                ('edges', me.edges, 'vertices', len(me.edges) * 2, np.int32),
                ('loops', me.loops, 'vertex_index', len(me.loops), np.int32),
                ('faces', me.polygons, 'loop_start', len(me.polygons), np.int32)):
            a = np.empty(count, dtype=dtype)
            if count:
                collection.foreach_get(field, a)
            data[key + "_" + name] = a
        for name in ('ppf_region_a', 'ppf_region_b', 'ppf_shell', 'ppf_rod',
                     'ppf_fixed_surface', 'ppf_dynamic_rigid', 'ppf_solid_slot',
                     'ppf_shell_slot', 'ppf_rod_slot'):
            attr = me.attributes.get(name)
            if attr is None:
                continue
            a = np.empty(len(attr.data), dtype=np.int32 if attr.data_type == 'INT' else np.bool_)
            if len(a):
                attr.data.foreach_get('value', a)
            data[key + "_" + name] = a
    if mode.integrated():
        from .slot_data import stamp
        data.update(stamp(mode.source_of(obj).ppfmix_settings))
    return data


def bind(obj, root, job_id):
    if job_id:
        obj.ppfmix_session = str(root)
        obj.ppfmix_job_id = job_id


def verify(context, root, obj):
    """Validate before launching a solver or creating a single shape key."""
    token = getattr(obj, "ppfmix_job_id", "")
    path = root / STAMP
    if not token and not path.exists():
        # Compatibility only: 0.2.1 wrote static displays with no transform
        # contract. Do not silently use a legacy cache on an animated mesh.
        if obj.animation_data or obj.parent or obj.constraints:
            raise ValueError("旧缓存未记录动画变换，请重新传输")
        return np.asarray(obj.matrix_world, dtype=float)[None]
    if not token or not path.is_file() or sum(1 for o in bpy.data.objects if
            getattr(o, "ppfmix_job_id", "") == token) != 1:
        raise ValueError("解算表面缺少唯一的缓存绑定，请从原网格重新传输")
    with np.load(path, allow_pickle=False) as saved:
        if saved["job_id"].item() != token:
            raise ValueError("当前物体与缓存编号不一致，请重新传输")
        live = {**snapshot(context, obj), **geometry(obj)}
        if "material_slots" not in saved and "material_slots" in live:
            # 0.2.2 did not stamp settings. Only an untouched legacy list
            # may read those jobs; an explicit slot edit requires transfer.
            cfg = mode.source_of(obj).ppfmix_settings
            if all(s.legacy_defaults for s in cfg.material_slots):
                live.pop("material_slots")
        if set(saved.files) != set(live) | {"job_id"}:
            raise ValueError("驱动、网格或分区已改变，请重新传输")
        for name, value in live.items():
            old = saved[name]
            matches = old.shape == value.shape and (
                np.allclose(old, value, rtol=0, atol=2e-6)
                if name in {"owner", "display", "base", "left", "right"}
                else np.array_equal(old, value))
            if not matches:
                raise ValueError("帧范围、动画、驱动或原网格已改变，请重新传输")
    return live["display"][::STEPS]
