# File: core/fluid_cache.py
# License: Apache v2.0

"""Clean-room Fluid Simulator frame decoder, cache, pre-run octree preview,
Flow View geometry builders (Streamlines, Arrows, Colors, Cells), and
background RK3 Tracer engine."""

import math
import struct
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import numpy as np

FRAME_MAGIC = b"PPFFLUID"
FRAME_VERSION = 2
BLOCK = 8
BLOCK_CELLS = BLOCK ** 3
_FILE_HEADER = struct.Struct("<8sII")
_SIM_HEADER = struct.Struct("<IIQ3ddd3f2f2f2I2f2If")
_BLOCK_BYTES = 16 + 2 * 4 * BLOCK_CELLS
_WORK_FIELDS = (
    "last_iterations",
    "most_iterations",
    "last_residual",
    "most_residual",
    "cut_short",
    "blocks",
    "seconds",
)


def blender_to_solver_pts(pts: np.ndarray) -> np.ndarray:
    """Convert (..., 3) Blender Z-up points to Solver Y-up (x, z, -y)."""
    p = np.asarray(pts, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = p[..., 0]
    out[..., 1] = p[..., 2]
    out[..., 2] = -p[..., 1]
    return out


def solver_to_blender_vecs(vecs: np.ndarray) -> np.ndarray:
    """Convert (..., 3) Solver Y-up vectors/points to Blender Z-up (x, -z, y)."""
    v = np.asarray(vecs, dtype=np.float32)
    out = np.empty_like(v)
    out[..., 0] = v[..., 0]
    out[..., 1] = -v[..., 2]
    out[..., 2] = v[..., 1]
    return out


def solver_box_to_blender_box(lo_s: np.ndarray, hi_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert an axis-aligned box from Solver Y-up to Blender Z-up."""
    lo_b = np.array([lo_s[0], -hi_s[2], lo_s[1]], dtype=np.float64)
    hi_b = np.array([hi_s[0], -lo_s[2], hi_s[1]], dtype=np.float64)
    return lo_b, hi_b


class _LevelIndex:
    """Fast vectorized block lookup for one octree level."""

    def __init__(self, axes: list[np.ndarray], keys: np.ndarray, index: np.ndarray):
        self.axes = axes
        self.keys = keys
        self.index = index

    def find(self, block_xyz: np.ndarray) -> np.ndarray:
        n = len(block_xyz)
        if n == 0 or len(self.keys) == 0:
            return np.full(n, -1, dtype=np.int64)
        found = np.ones(n, dtype=bool)
        key = np.zeros(n, dtype=np.int64)
        for axis, vals in enumerate(self.axes):
            rank = np.minimum(np.searchsorted(vals, block_xyz[:, axis]), len(vals) - 1)
            found &= vals[rank] == block_xyz[:, axis]
            key = key * len(vals) + rank
        at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        return np.where(found & (self.keys[at] == key), self.index[at], -1)


class DecodedFluidFrame:
    """One simulator's decoded `PPFFLUID` v2 air frame."""

    def __init__(
        self,
        sim_index: int,
        origin_solver: np.ndarray,
        cell: float,
        sim_time: float,
        wind_solver: np.ndarray,
        max_speed: float,
        max_pressure: float,
        blocks: np.ndarray,
        velocity: np.ndarray,
        pressure: np.ndarray,
        work: dict,
    ):
        self.sim_index = int(sim_index)
        self.origin = np.asarray(origin_solver, dtype=np.float64)
        self.cell = float(cell)
        self.time = float(sim_time)
        self.wind = np.asarray(wind_solver, dtype=np.float32)
        self.wind_blender = solver_to_blender_vecs(self.wind)
        self.max_speed = float(max_speed)
        self.max_pressure = float(max_pressure)
        self.blocks = blocks  # (N, 4) int32 [bx, by, bz, level] in solver Y-up
        self.velocity = velocity  # (N, 3, 8, 8, 8) float32 solver Y-up
        self.pressure = pressure  # (N, 8, 8, 8) float32 Pa
        self.work = dict(work)
        self._levels: Optional[dict[int, _LevelIndex]] = None
        self._bounds_blender: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._level_counts: Optional[dict[int, int]] = None

    def level_counts(self) -> dict[int, int]:
        if self._level_counts is None:
            counts: dict[int, int] = {}
            if len(self.blocks) > 0:
                lvls, cnts = np.unique(self.blocks[:, 3], return_counts=True)
                for lv, c in zip(lvls.tolist(), cnts.tolist()):
                    counts[int(lv)] = int(c) * BLOCK_CELLS
            self._level_counts = counts
        return self._level_counts

    def bounds_blender(self) -> tuple[np.ndarray, np.ndarray]:
        """World-space bounding box of all stored blocks in Blender Z-up."""
        if self._bounds_blender is None:
            if len(self.blocks) == 0:
                o = solver_to_blender_vecs(self.origin.astype(np.float32)).astype(np.float64)
                span = max(self.cell * BLOCK, 0.25)
                self._bounds_blender = (o - span, o + span)
            else:
                scales = (self.cell * BLOCK) * (2.0 ** self.blocks[:, 3].astype(np.float64))
                lo_s = self.origin[None, :] + self.blocks[:, :3].astype(np.float64) * scales[:, None]
                hi_s = lo_s + scales[:, None]
                self._bounds_blender = solver_box_to_blender_box(lo_s.min(axis=0), hi_s.max(axis=0))
        return self._bounds_blender

    def _level_table(self) -> dict[int, _LevelIndex]:
        if self._levels is None:
            table: dict[int, _LevelIndex] = {}
            if len(self.blocks) > 0:
                for lvl in np.unique(self.blocks[:, 3]).tolist():
                    idx = np.nonzero(self.blocks[:, 3] == lvl)[0]
                    at = self.blocks[idx, :3].astype(np.int64)
                    axes = [np.unique(at[:, a]) for a in range(3)]
                    key = np.zeros(len(at), dtype=np.int64)
                    for a, vals in enumerate(axes):
                        key = key * len(vals) + np.searchsorted(vals, at[:, a])
                    order = np.argsort(key)
                    table[int(lvl)] = _LevelIndex(axes, key[order], idx[order])
            self._levels = table
        return self._levels

    def _at_cells(self, data: np.ndarray, outside: np.ndarray, level: int, cells: np.ndarray) -> np.ndarray:
        out = np.repeat(outside[None], len(cells), axis=0)
        left = np.arange(len(cells))
        table = self._level_table()
        for have in sorted(table, key=lambda k: (k != level, k)):
            if len(left) == 0:
                break
            at = cells[left]
            if have >= level:
                own = at >> (have - level)
                found = table[have].find(own >> 3)
                hit = found >= 0
                if not np.any(hit):
                    continue
                if have == level:
                    c = own[hit] & 7
                    out[left[hit]] = data[found[hit], :, c[:, 2], c[:, 1], c[:, 0]]
                else:
                    center = (at[hit] + 0.5) / (2.0 ** (have - level))
                    out[left[hit]] = self._interpolate(data, outside, have, center)
            elif have == level - 1:
                child = at << 1
                found = table[have].find(child >> 3)
                hit = found >= 0
                if not np.any(hit):
                    continue
                total = np.zeros((int(hit.sum()), data.shape[1]), dtype=np.float64)
                for corner in range(8):
                    c = (child[hit] + [corner & 1, (corner >> 1) & 1, corner >> 2]) & 7
                    total += data[found[hit], :, c[:, 2], c[:, 1], c[:, 0]]
                out[left[hit]] = total / 8.0
            else:
                continue
            left = left[~hit]
        return out

    def _interpolate(self, data: np.ndarray, outside: np.ndarray, level: int, pos: np.ndarray) -> np.ndarray:
        low = np.floor(pos - 0.5)
        frac = pos - 0.5 - low
        low_i = low.astype(np.int64)
        out = np.zeros((len(pos), data.shape[1]), dtype=np.float64)
        for corner in range(8):
            bit = np.array([corner & 1, (corner >> 1) & 1, corner >> 2])
            w = np.prod(np.where(bit, frac, 1.0 - frac), axis=1)
            out += w[:, None] * self._at_cells(data, outside, level, low_i + bit)
        return out

    def sample_solver(self, pts_solver: np.ndarray, channel: str = "velocity") -> np.ndarray:
        at = np.asarray(pts_solver, dtype=np.float64).reshape(-1, 3)
        vector = channel == "velocity"
        data = self.velocity if vector else self.pressure[:, None]
        outside = self.wind.astype(np.float64) if vector else np.zeros(1, dtype=np.float64)
        out = np.repeat(outside[None], len(at), axis=0)
        if len(at) == 0 or len(self.blocks) == 0:
            return (out if vector else out[:, 0]).astype(np.float32)
        place = (at - self.origin) / self.cell
        left = np.nonzero(np.all(np.abs(place) < 2.0 ** 62, axis=1))[0]
        for level, table in self._level_table().items():
            if len(left) == 0:
                break
            pos = place[left] / (2.0 ** level)
            hit = table.find(np.floor(pos).astype(np.int64) >> 3) >= 0
            if np.any(hit):
                out[left[hit]] = self._interpolate(data, outside, level, pos[hit])
                left = left[~hit]
        return (out if vector else out[:, 0]).astype(np.float32)

    def sample_blender(self, pts_blender: np.ndarray, channel: str = "velocity") -> np.ndarray:
        pts_s = blender_to_solver_pts(pts_blender)
        res = self.sample_solver(pts_s, channel=channel)
        if channel == "velocity":
            return solver_to_blender_vecs(res)
        return res

    def sample_vorticity_magnitude_blender(self, pts_blender: np.ndarray, eps: Optional[float] = None) -> np.ndarray:
        """Compute |curl(v)| (1/s) at Blender Z-up points via central differences."""
        pts = np.asarray(pts_blender, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return np.zeros(0, dtype=np.float32)
        h = float(eps) if eps is not None else max(self.cell, 1e-4)
        inv2h = 0.5 / h
        ex = np.array([h, 0.0, 0.0])
        ey = np.array([0.0, h, 0.0])
        ez = np.array([0.0, 0.0, h])
        vpx = self.sample_blender(pts + ex, "velocity")
        vmx = self.sample_blender(pts - ex, "velocity")
        vpy = self.sample_blender(pts + ey, "velocity")
        vmy = self.sample_blender(pts - ey, "velocity")
        vpz = self.sample_blender(pts + ez, "velocity")
        vmz = self.sample_blender(pts - ez, "velocity")
        dvdx = (vpx - vmx) * inv2h
        dvdy = (vpy - vmy) * inv2h
        dvdz = (vpz - vmz) * inv2h
        wx = dvdy[:, 2] - dvdz[:, 1]
        wy = dvdz[:, 0] - dvdx[:, 2]
        wz = dvdx[:, 1] - dvdy[:, 0]
        return np.sqrt(wx * wx + wy * wy + wz * wz).astype(np.float32)


def _frame_headers(raw):
    if len(raw) < _FILE_HEADER.size:
        raise ValueError(f"fluid frame truncated ({len(raw)} bytes)")
    magic, version, n_sims = _FILE_HEADER.unpack_from(raw, 0)
    if magic != FRAME_MAGIC:
        raise ValueError("invalid fluid frame magic")
    if version != FRAME_VERSION:
        raise ValueError(f"unsupported fluid frame version {version} (expected {FRAME_VERSION})")
    end = _FILE_HEADER.size + n_sims * _SIM_HEADER.size
    if len(raw) < end:
        raise ValueError("fluid frame header table truncated")
    for i in range(n_sims):
        h = _SIM_HEADER.unpack_from(raw, _FILE_HEADER.size + i * _SIM_HEADER.size)
        sim_idx, n_blocks, offset = h[:3]
        if offset != end:
            raise ValueError(f"fluid sim {sim_idx} offset mismatch ({offset} != {end})")
        end += n_blocks * _BLOCK_BYTES
        if len(raw) < end:
            raise ValueError(f"fluid sim {sim_idx} payload truncated")
        yield h


def decode_fluid_frame_bytes(raw: bytes) -> dict[int, DecodedFluidFrame]:
    """Parse raw bytes of `fluid_<N>.bin` into `{sim_index: DecodedFluidFrame}`."""
    out: dict[int, DecodedFluidFrame] = {}
    for h in _frame_headers(raw):
        sim_idx, n_blocks, offset = h[:3]
        origin = np.array(h[3:6], dtype=np.float64)
        cell = float(h[6])
        sim_time = float(h[7])
        wind = np.array(h[8:11], dtype=np.float32)
        max_speed = float(h[11])
        max_pressure = float(h[12])
        scale_v = np.float32(h[13])
        scale_p = np.float32(h[14])
        work = dict(zip(_WORK_FIELDS, h[15:]))
        blocks = np.frombuffer(raw, "<i4", 4 * n_blocks, offset).reshape(n_blocks, 4).astype(np.int32).copy()
        off = offset + 16 * n_blocks
        vel_f16 = np.frombuffer(raw, "<f2", n_blocks * 3 * BLOCK_CELLS, off)
        off += vel_f16.nbytes
        vel = (vel_f16.astype(np.float32) * scale_v).reshape(n_blocks, 3, BLOCK, BLOCK, BLOCK)
        pres_f16 = np.frombuffer(raw, "<f2", n_blocks * BLOCK_CELLS, off)
        pres = (pres_f16.astype(np.float32) * scale_p).reshape(n_blocks, BLOCK, BLOCK, BLOCK)
        out[int(sim_idx)] = DecodedFluidFrame(
            sim_idx, origin, cell, sim_time, wind, max_speed, max_pressure, blocks, vel, pres, work
        )
    return out


# ---------------------------------------------------------------------------
# Global session frame cache & Flow View derived caches
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_DECODED_BUDGET_BYTES = 256 << 20
_WRITE_BACKLOG_BYTES = 64 << 20
_writer = None
_queued_bytes = 0
_frame_version: int = 0
_preview_version: int = 0
_tracer_version: int = 0


@dataclass
class _FrameRecord:
    sequence: int
    names: tuple[str, ...]
    summaries: dict
    decoded_bytes: int
    raw: Optional[bytes]
    file: Optional[Path] = None


@dataclass
class _FluidCache:
    session_id: str = ""
    generation: int = 0
    names: tuple[str, ...] = ()
    index: dict[int, _FrameRecord] = field(default_factory=dict)
    decoded: OrderedDict = field(default_factory=OrderedDict)
    decoded_bytes: int = 0
    sequence: int = 0
    replacements: int = 0
    directory: Optional[TemporaryDirectory] = None
    disk_lock: threading.Lock = field(default_factory=threading.Lock)
    warned: bool = False


_cache = _FluidCache()


def _new_session(session_id=""):
    global _cache
    generation = _cache.generation + 1
    _cache.decoded.clear()
    _cache.decoded_bytes = 0
    _cache.index.clear()
    _cache = _FluidCache(session_id=session_id, generation=generation)


def _cleanup(function, *args, **kwargs):
    try:
        _writer.submit(function, *args, **kwargs)
    except RuntimeError:
        function(*args, **kwargs)  # Interpreter shutdown already stopped the executor.


def _frame_name(names, index):
    return names[index] if index < len(names) else f"Sim {index}"


def _summarize(raw, names):
    summaries = {}
    decoded_bytes = 0
    for header in _frame_headers(raw):
        index, count, offset = header[:3]
        # Charge four float32 fields, block coordinates, and the lazy lookup
        # arrays. Bounds and simulator bookkeeping have a fixed allowance.
        decoded_bytes += count * (4 * BLOCK_CELLS * 4 + 16 + 40) + 512
        blocks = np.frombuffer(raw, "<i4", 4 * count, offset).reshape(count, 4)
        levels, counts = np.unique(blocks[:, 3], return_counts=True)
        level_counts = {int(level): int(n) * BLOCK_CELLS for level, n in zip(levels, counts)}
        summary = dict(zip(_WORK_FIELDS, header[15:]))
        summary.update(
            level_counts=level_counts, cell_size=float(header[6]),
            max_speed=float(header[11]), max_pressure=float(header[12]),
            cells=max(count, int(summary["blocks"])) * BLOCK_CELLS,
        )
        summaries[_frame_name(names, index)] = summary
    return summaries, decoded_bytes


def _decode_record(record, raw):
    return {_frame_name(record.names, index): frame
            for index, frame in decode_fluid_frame_bytes(raw).items()}


def _cache_failure(cache, reason):
    with _lock:
        if cache is not _cache or cache.warned:
            return
        cache.warned = True
    message = f"流体回看缓存不可用：{reason}。布料动画取帧可继续。"
    try:
        from ..models.console import console
        console.write(message)
    except Exception:
        print(message)


def _forget_decoded(cache, key):
    item = cache.decoded.pop(key, None)
    if item is not None:
        cache.decoded_bytes -= item[1]


def _remember_decoded(cache, key, by_name):
    cost = cache.index[key].decoded_bytes
    if cost > _DECODED_BUDGET_BYTES:
        return
    while cache.decoded and cache.decoded_bytes + cost > _DECODED_BUDGET_BYTES:
        oldest = next(iter(cache.decoded))
        _forget_decoded(cache, oldest)
        entry = cache.index[oldest]
        if entry.raw is None and entry.file is None:
            del cache.index[oldest]  # No disk copy was available after an I/O failure.
    cache.decoded[key] = (by_name, cost)
    cache.decoded_bytes += cost


def _write_raw_frame(cache, key, record, raw, queued):
    global _queued_bytes, _frame_version
    try:
        with _lock:
            if cache is not _cache or cache.index.get(key) is not record:
                return
        with cache.disk_lock:
            if cache.directory is None:
                cache.directory = TemporaryDirectory(prefix="ppf-fluid-", ignore_cleanup_errors=True)
                weakref.finalize(cache, _cleanup, cache.directory.cleanup)
            file = Path(cache.directory.name) / f"{record.sequence}.bin"
        weakref.finalize(record, _cleanup, file.unlink, missing_ok=True)
        if file.write_bytes(raw) != len(raw):
            raise OSError("short write in flow frame cache")
        with _lock:
            record.file = file
            record.raw = None
    except (OSError, ValueError, RuntimeError) as exc:
        _cache_failure(cache, exc)
        # Keep a decodable recent frame if disk storage is unavailable, still
        # respecting the same size limit. Cloth/PDRD fetch must never wait on a
        # user action or inherit this optional cache's errors.
        fallback = None
        try:
            if record.decoded_bytes <= _DECODED_BUDGET_BYTES:
                fallback = _decode_record(record, raw)
        except (ValueError, MemoryError) as decode_exc:
            _cache_failure(cache, decode_exc)
        with _lock:
            record.raw = None
            if cache is _cache and cache.index.get(key) is record and key not in cache.decoded:
                if fallback is not None:
                    _remember_decoded(cache, key, fallback)
                if key not in cache.decoded:
                    del cache.index[key]
                    _frame_version += 1
    finally:
        if queued:
            with _lock:
                _queued_bytes -= len(raw)


def _read_frame(cache, key):
    global _frame_version
    with _lock:
        if cache is not _cache or (record := cache.index.get(key)) is None:
            return None
        if key in cache.decoded:
            cache.decoded.move_to_end(key)
            return cache.decoded[key][0]
        raw, file = record.raw, record.file
    if raw is None and file is None:
        return None
    try:
        by_name = _decode_record(record, raw if raw is not None else file.read_bytes())
    except (OSError, ValueError, MemoryError) as exc:
        _cache_failure(cache, exc)
        with _lock:
            if cache is _cache and cache.index.get(key) is record and key not in cache.decoded:
                del cache.index[key]
                _frame_version += 1
        return None
    with _lock:
        if cache is not _cache or cache.index.get(key) is not record:
            return None
        if key not in cache.decoded:
            _remember_decoded(cache, key, by_name)
        return by_name


def mark_preview_dirty():
    global _preview_version
    _preview_version += 1


def invalidate_tracers():
    global _tracer_version
    _tracer_version += 1
    _tracer_engine.reset()


def get_cache_versions() -> tuple[int, int, int]:
    return _frame_version, _preview_version, _tracer_version


def clear_fluid_cache():
    global _frame_version
    with _lock:
        _new_session()
        _frame_version += 1
    _tracer_engine.reset()


def set_fluid_sim_manifest(session_id: str, sim_names: list[str]):
    global _frame_version
    with _lock:
        if session_id != _cache.session_id:
            _new_session(session_id)
        _cache.names = tuple(sim_names)
        _frame_version += 1


def store_fluid_frame_bytes(session_id: str, solver_frame: int, raw: bytes, sim_names: list[str]):
    global _frame_version, _writer, _queued_bytes
    if not raw:
        return
    with _lock:
        if session_id != _cache.session_id:
            _new_session(session_id)
            _frame_version += 1
        cache = _cache
        if sim_names:
            cache.names = tuple(sim_names)
        names = cache.names
    try:
        summaries, decoded_bytes = _summarize(raw, names)
    except (ValueError, MemoryError) as exc:
        _cache_failure(cache, exc)
        return
    key = int(solver_frame)
    with _lock:
        if cache is not _cache:
            return
        if key in cache.index:
            cache.replacements += 1
            _forget_decoded(cache, key)
        cache.sequence += 1
        record = _FrameRecord(cache.sequence, names, summaries, decoded_bytes, raw)
        cache.index[key] = record
        _frame_version += 1
        if _writer is None:
            _writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="PPF fluid spool")
        if _queued_bytes + len(raw) <= _WRITE_BACKLOG_BYTES:
            try:
                _writer.submit(_write_raw_frame, cache, key, record, raw, True)
            except RuntimeError:
                pass  # Shutdown or thread creation denied; the caller can still persist the frame.
            else:
                _queued_bytes += len(raw)
                return
    # The producer may outpace the disk on very large raw frames. Slow the
    # producer instead of letting queued bytes grow without bound.
    _write_raw_frame(cache, key, record, raw, False)


def get_fetched_fluid_frames() -> list[int]:
    with _lock:
        return sorted(_cache.index)


def get_fluid_frame_for_blender_frame(
    blender_frame: int, start_frame: int = 1
) -> tuple[Optional[dict[str, DecodedFluidFrame]], int, int]:
    """Return `(by_sim_name, shown_solver_frame, requested_solver_frame)`.

    When the exact solver frame is not yet fetched, holds the nearest earlier
    fetched frame so playback stays smooth while fetching.
    """
    req = max(0, int(blender_frame) - int(start_frame))
    with _lock:
        cache = _cache
        if not cache.index:
            return None, -1, req
        chosen = req if req in cache.index else max((key for key in cache.index if key < req), default=None)
        if chosen is None:
            chosen = min(cache.index)
    frame = _read_frame(cache, chosen)
    return frame, chosen if frame is not None else -1, req


def get_last_run_stats(sim_name: str) -> Optional[dict]:
    """Return Last Run summary metrics for `sim_name`, or None if no frames fetched."""
    with _lock:
        cache = _cache
        if not cache.index:
            return None
        latest_k = max(cache.index)
        latest = cache.index[latest_k].summaries.get(sim_name)
        if latest is None:
            return None
        fetched = len(cache.index)
        history = [frame.summaries[sim_name] for frame in cache.index.values() if sim_name in frame.summaries]
    return {
        **latest, "level_counts": dict(latest["level_counts"]),
        "latest_frame": latest_k, "fetched_count": fetched,
        "mem_mb": latest["cells"] * 96.0 / (1024.0 * 1024.0),
        "most_iterations": max(row["most_iterations"] for row in history),
        "most_residual": max(row["most_residual"] for row in history),
        "cut_short": sum(row["cut_short"] for row in history),
        "max_speed": max(row["max_speed"] for row in history),
        "max_pressure": max(row["max_pressure"] for row in history),
    }


def get_global_range(sim_name: str, quantity: str, frame: DecodedFluidFrame) -> float:
    """Automatic color-bar top value rounded cleanly up."""
    with _lock:
        if quantity in ("SPEED", "PRESSURE"):
            field = "max_speed" if quantity == "SPEED" else "max_pressure"
            history = (entry.summaries[sim_name][field] for entry in _cache.index.values()
                       if sim_name in entry.summaries)
            raw = max(getattr(frame, field), max(history, default=0.0))
        else:
            # Vorticity uses the current frame's own max (set by caller if sampled)
            raw = max(frame.max_speed / max(frame.cell, 1e-4), 1.0)
    if raw <= 1e-6:
        return 1.0
    exp = math.floor(math.log10(raw))
    base = 10.0 ** exp
    for mult in (1.0, 1.5, 2.0, 2.5, 5.0, 10.0):
        if raw <= mult * base:
            return mult * base
    return 10.0 * base


# ---------------------------------------------------------------------------
# Color maps (Turbo / Viridis-like perceptual ramp + diverging pressure ramp)
# ---------------------------------------------------------------------------

_SPEED_STOPS = np.array(
    [
        [0.08, 0.14, 0.42],
        [0.10, 0.45, 0.78],
        [0.14, 0.74, 0.56],
        [0.86, 0.86, 0.22],
        [0.98, 0.42, 0.12],
        [0.95, 0.10, 0.18],
    ],
    dtype=np.float32,
)

_LEVEL_PALETTE = [
    (0.95, 0.45, 0.12, 0.85),
    (0.95, 0.78, 0.18, 0.82),
    (0.35, 0.82, 0.35, 0.78),
    (0.16, 0.72, 0.82, 0.74),
    (0.26, 0.48, 0.92, 0.70),
    (0.62, 0.36, 0.90, 0.66),
    (0.88, 0.34, 0.72, 0.62),
    (0.75, 0.75, 0.78, 0.58),
]


def level_color(level: int) -> tuple[float, float, float, float]:
    return _LEVEL_PALETTE[int(level) % len(_LEVEL_PALETTE)]


def map_scalar_colors(values: np.ndarray, top: float, diverging: bool = False, alpha: float = 1.0) -> np.ndarray:
    """Map scalar array (N,) -> (N, 4) float32 RGBA."""
    v = np.asarray(values, dtype=np.float32)
    t_top = max(float(top), 1e-6)
    out = np.empty((len(v), 4), dtype=np.float32)
    if diverging:
        # Blue (-top) -> light neutral (0) -> Red/Orange (+top)
        u = np.clip(v / t_top, -1.0, 1.0)
        pos = np.clip(u, 0.0, 1.0)
        neg = np.clip(-u, 0.0, 1.0)
        base = np.array([0.88, 0.90, 0.94], dtype=np.float32)
        c_pos = np.array([0.92, 0.22, 0.14], dtype=np.float32)
        c_neg = np.array([0.12, 0.36, 0.88], dtype=np.float32)
        out[:, :3] = base[None, :] * (1.0 - pos[:, None] - neg[:, None]) + c_pos[None, :] * pos[:, None] + c_neg[None, :] * neg[:, None]
    else:
        u = np.clip(v / t_top, 0.0, 1.0) * (len(_SPEED_STOPS) - 1)
        idx = np.minimum(np.floor(u).astype(np.int32), len(_SPEED_STOPS) - 2)
        frac = (u - idx)[:, None]
        out[:, :3] = _SPEED_STOPS[idx] * (1.0 - frac) + _SPEED_STOPS[idx + 1] * frac
    out[:, 3] = float(alpha)
    return out


# ---------------------------------------------------------------------------
# Pre-run Octree Preview ("Show Grid")
# ---------------------------------------------------------------------------

def build_preview_grid_slice(context, sim, axis_idx: int, slice_frac: float) -> Optional[dict]:
    """Build a fast preview of the starting adaptive octree grid cut by one slice.

    Returns dict with `slice_coord`, `bounds`, `lines_by_level` (level -> (2*M, 3) f32),
    `counts_by_level`, `total_cells`, `mem_mb`, `cell_size`, `reason`, `exceeds_max`.
    """
    from ..models.fluid_sim import (
        BYTES_PER_CELL_ESTIMATE,
        collect_sim_geometry_stats,
        resolve_effective_cell_size,
    )

    geometry_stats = collect_sim_geometry_stats(context, sim)
    pts, _, _ = geometry_stats
    if len(pts) == 0:
        return None
    eff_cell, reason, est_total, max_mb = resolve_effective_cell_size(context, sim, geometry_stats=geometry_stats)

    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    margin = max(eff_cell * sim.surface_cells * 2.0, float(np.linalg.norm(hi - lo)) * 0.25, eff_cell * BLOCK)
    dom_lo = lo - margin
    dom_hi = hi + margin
    span = dom_hi - dom_lo
    slice_coord = float(dom_lo[axis_idx] + np.clip(slice_frac, 0.0, 1.0) * span[axis_idx])

    # Build a 2D adaptive quadtree on the slice plane matching the 3D octree grading:
    # fine near geometry points (distance <= surface_cells * h_l), coarser away.
    u_ax, v_ax = [a for a in range(3) if a != axis_idx]
    max_lvl = max(0, min(int(sim.levels) - 1, 7))
    # Subsample geometry points for fast distance queries
    if len(pts) > 4000:
        step = max(1, len(pts) // 4000)
        q_pts = pts[::step]
    else:
        q_pts = pts

    # Start with coarse root cells covering [dom_lo, dom_hi] on (u_ax, v_ax)
    top_h = eff_cell * (2.0 ** max_lvl)
    # Cap root grid size so preview stays instant (< 5 ms)
    while max(span[u_ax], span[v_ax]) / top_h > 32.0 and max_lvl < 10:
        max_lvl += 1
        top_h = eff_cell * (2.0 ** max_lvl)

    u0 = math.floor(dom_lo[u_ax] / top_h) * top_h
    v0 = math.floor(dom_lo[v_ax] / top_h) * top_h
    nu = max(1, min(40, int(math.ceil((dom_hi[u_ax] - u0) / top_h))))
    nv = max(1, min(40, int(math.ceil((dom_hi[v_ax] - v0) / top_h))))

    # Active cells: list of (u_min, v_min, level)
    cells = [(u0 + i * top_h, v0 + j * top_h, max_lvl) for i in range(nu) for j in range(nv)]
    surface_band = float(sim.surface_cells)
    leaf_by_level: dict[int, list[tuple[float, float, float]]] = {}

    for lvl in range(max_lvl, -1, -1):
        if not cells:
            break
        h = eff_cell * (2.0 ** lvl)
        centers = np.empty((len(cells), 3), dtype=np.float64)
        for idx, (uc, vc, _) in enumerate(cells):
            centers[idx, axis_idx] = slice_coord
            centers[idx, u_ax] = uc + 0.5 * h
            centers[idx, v_ax] = vc + 0.5 * h
        # Min distance from each cell center to geometry points (chunked to stay light)
        min_d2 = np.full(len(cells), np.inf, dtype=np.float64)
        for s in range(0, len(q_pts), 512):
            sub = q_pts[s : s + 512]
            diff = centers[:, None, :] - sub[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff).min(axis=1)
            np.minimum(min_d2, d2, out=min_d2)
        thresh = (surface_band * h + 1.1 * h) ** 2
        next_cells = []
        leaves = leaf_by_level.setdefault(lvl, [])
        for idx, (uc, vc, _) in enumerate(cells):
            if lvl > 0 and min_d2[idx] <= thresh and len(next_cells) < 16000:
                hh = 0.5 * h
                next_cells.append((uc, vc, lvl - 1))
                next_cells.append((uc + hh, vc, lvl - 1))
                next_cells.append((uc, vc + hh, lvl - 1))
                next_cells.append((uc + hh, vc + hh, lvl - 1))
            else:
                leaves.append((uc, vc, h))
        cells = next_cells

    lines_by_level: dict[int, np.ndarray] = {}
    counts_by_level: dict[int, int] = {}
    for lvl, rects in leaf_by_level.items():
        if not rects:
            continue
        arr = np.asarray(rects, dtype=np.float32)  # (M, 3): u, v, h
        M = len(arr)
        segs = np.empty((M, 8, 3), dtype=np.float32)
        u_lo = arr[:, 0]
        v_lo = arr[:, 1]
        u_hi = u_lo + arr[:, 2]
        v_hi = v_lo + arr[:, 2]
        segs[:, :, axis_idx] = slice_coord
        # 4 edges of each cell square
        segs[:, 0, u_ax], segs[:, 0, v_ax] = u_lo, v_lo
        segs[:, 1, u_ax], segs[:, 1, v_ax] = u_hi, v_lo
        segs[:, 2, u_ax], segs[:, 2, v_ax] = u_hi, v_lo
        segs[:, 3, u_ax], segs[:, 3, v_ax] = u_hi, v_hi
        segs[:, 4, u_ax], segs[:, 4, v_ax] = u_hi, v_hi
        segs[:, 5, u_ax], segs[:, 5, v_ax] = u_lo, v_hi
        segs[:, 6, u_ax], segs[:, 6, v_ax] = u_lo, v_hi
        segs[:, 7, u_ax], segs[:, 7, v_ax] = u_lo, v_lo
        lines_by_level[lvl] = segs.reshape(-1, 3)
        # Estimate 3D count proportionally to slice area / cell size
        counts_by_level[lvl] = max(BLOCK_CELLS, int(M * max(1.0, span[axis_idx] / max(eff_cell * (2 ** lvl), 1e-4) * 0.25)))

    est_mem = (est_total * BYTES_PER_CELL_ESTIMATE) / (1024.0 * 1024.0)
    return {
        "slice_coord": slice_coord,
        "bounds": (dom_lo, dom_hi),
        "lines_by_level": lines_by_level,
        "counts_by_level": counts_by_level,
        "total_cells": est_total,
        "mem_mb": est_mem,
        "max_mb": max_mb,
        "cell_size": eff_cell,
        "reason": reason,
        "exceeds_max": est_total > int(sim.max_cells),
    }


# ---------------------------------------------------------------------------
# Flow View Geometry Builders (Colors, Arrows, Streamlines, Cells)
# ---------------------------------------------------------------------------

def _slice_plane_contours_and_solids(context, sim_name: str, axis_idx: int, slice_coord: float):
    """Compute white contour segments where the slice cuts influenced objects,
    plus closed solid triangle meshes for interior masking."""
    from ..models.fluid_sim import get_groups_for_fluid_sim
    from ..core.uuid_registry import resolve_assigned

    scene = context.scene
    depsgraph = context.evaluated_depsgraph_get()
    groups = get_groups_for_fluid_sim(scene, sim_name)
    contour_segs = []
    solid_boxes = []

    for grp in groups:
        is_solid_like = grp.object_type in ("SOLID", "PDRD", "STATIC")
        for assigned in grp.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is None or obj.type != "MESH" or obj.name not in scene.objects:
                continue
            eval_obj = obj.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            try:
                n_v = len(mesh.vertices)
                if n_v == 0:
                    continue
                v_local = np.empty(n_v * 3, dtype=np.float64)
                mesh.vertices.foreach_get("co", v_local)
                v_local = v_local.reshape(n_v, 3)
                M = np.asarray(obj.matrix_world, dtype=np.float64)
                vw = v_local @ M[:3, :3].T + M[:3, 3]
                mesh.calc_loop_triangles()
                n_t = len(mesh.loop_triangles)
                if n_t == 0:
                    continue
                tris = np.empty(n_t * 3, dtype=np.int64)
                mesh.loop_triangles.foreach_get("vertices", tris)
                tris = tris.reshape(n_t, 3)
                d = vw[:, axis_idx] - slice_coord
                dt = d[tris]
                # Triangles straddling the plane
                cross = (dt.min(axis=1) <= 0.0) & (dt.max(axis=1) >= 0.0) & ~((dt == 0.0).all(axis=1))
                if np.any(cross):
                    ct = tris[cross]
                    for t in ct:
                        pts_hit = []
                        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                            da, db = d[a], d[b]
                            if (da <= 0.0 < db) or (db <= 0.0 < da):
                                frac = da / (da - db)
                                pts_hit.append(vw[a] + frac * (vw[b] - vw[a]))
                        if len(pts_hit) == 2:
                            contour_segs.append(pts_hit[0])
                            contour_segs.append(pts_hit[1])
                if is_solid_like:
                    solid_boxes.append((vw, tris))
            finally:
                eval_obj.to_mesh_clear()

    segs_arr = (
        np.asarray(contour_segs, dtype=np.float32).reshape(-1, 3)
        if contour_segs
        else np.zeros((0, 3), dtype=np.float32)
    )
    return segs_arr, solid_boxes


def _points_inside_closed_mesh_2d_slice(pts: np.ndarray, solid_meshes: list) -> np.ndarray:
    """Fast ray-cast parity test along +X to detect points inside solid meshes on the slice."""
    inside = np.zeros(len(pts), dtype=bool)
    if len(pts) == 0 or not solid_meshes:
        return inside
    for vw, tris in solid_meshes:
        lo = vw.min(axis=0)
        hi = vw.max(axis=0)
        cand = np.nonzero(
            (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
            & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
            & (pts[:, 2] >= lo[2]) & (pts[:, 2] <= hi[2])
        )[0]
        if len(cand) == 0:
            continue
        p0 = vw[tris[:, 0]]
        p1 = vw[tris[:, 1]]
        p2 = vw[tris[:, 2]]
        # Ray along +X: test triangle projection on YZ plane
        y0, z0 = p0[:, 1], p0[:, 2]
        y1, z1 = p1[:, 1], p1[:, 2]
        y2, z2 = p2[:, 1], p2[:, 2]
        ymin = np.minimum(np.minimum(y0, y1), y2)
        ymax = np.maximum(np.maximum(y0, y1), y2)
        zmin = np.minimum(np.minimum(z0, z1), z2)
        zmax = np.maximum(np.maximum(z0, z1), z2)
        for idx in cand:
            px, py, pz = pts[idx]
            m = (py >= ymin) & (py <= ymax) & (pz >= zmin) & (pz <= zmax)
            if not np.any(m):
                continue
            # Barycentric test on YZ
            dy1, dz1 = y1[m] - y0[m], z1[m] - z0[m]
            dy2, dz2 = y2[m] - y0[m], z2[m] - z0[m]
            det = dy1 * dz2 - dy2 * dz1
            valid = np.abs(det) > 1e-12
            if not np.any(valid):
                continue
            dy = py - y0[m][valid]
            dz = pz - z0[m][valid]
            inv_d = 1.0 / det[valid]
            u = (dy * dz2[valid] - dy2[valid] * dz) * inv_d
            v = (dy1[valid] * dz - dy * dz1[valid]) * inv_d
            hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
            if not np.any(hit):
                continue
            x0v = p0[m, 0][valid][hit]
            x1v = p1[m, 0][valid][hit]
            x2v = p2[m, 0][valid][hit]
            xhit = x0v + u[hit] * (x1v - x0v) + v[hit] * (x2v - x0v)
            if int(np.count_nonzero(xhit > px)) % 2 == 1:
                inside[idx] = True
    return inside


def build_flow_colors_slice(
    context,
    sim_name: str,
    frame: DecodedFluidFrame,
    axis_idx: int,
    slice_frac: float,
    quantity: str,
    opacity: float,
    auto_range: bool,
    manual_top: float,
) -> dict:
    """Build triangulated colored slice mesh + object cut contour + colorbar range."""
    lo, hi = frame.bounds_blender()
    span = np.maximum(hi - lo, frame.cell)
    slice_coord = float(lo[axis_idx] + np.clip(slice_frac, 0.0, 1.0) * span[axis_idx])
    u_ax, v_ax = [a for a in range(3) if a != axis_idx]

    # Sample up to 2x per finest cell, capped to keep interactive frame rates
    step_u = max(frame.cell * 0.5, span[u_ax] / 140.0)
    step_v = max(frame.cell * 0.5, span[v_ax] / 140.0)
    nu = max(8, min(140, int(round(span[u_ax] / step_u)) + 1))
    nv = max(8, min(140, int(round(span[v_ax] / step_v)) + 1))
    us = np.linspace(lo[u_ax], hi[u_ax], nu)
    vs = np.linspace(lo[v_ax], hi[v_ax], nv)
    ug, vg = np.meshgrid(us, vs, indexing="ij")
    pts = np.empty((nu * nv, 3), dtype=np.float64)
    pts[:, axis_idx] = slice_coord
    pts[:, u_ax] = ug.ravel()
    pts[:, v_ax] = vg.ravel()

    diverging = quantity == "PRESSURE"
    if quantity == "SPEED":
        vel = frame.sample_blender(pts, "velocity")
        scalars = np.linalg.norm(vel, axis=1)
        top = get_global_range(sim_name, "SPEED", frame) if auto_range else manual_top
        label = "风速 (m/s)"
    elif quantity == "PRESSURE":
        scalars = frame.sample_blender(pts, "pressure")
        top = get_global_range(sim_name, "PRESSURE", frame) if auto_range else manual_top
        label = "压力 (Pa)"
    else:
        scalars = frame.sample_vorticity_magnitude_blender(pts, eps=max(frame.cell, min(step_u, step_v)))
        raw_max = float(scalars.max()) if len(scalars) else 1.0
        top = max(raw_max, 1e-3) if auto_range else manual_top
        label = "涡量 (1/s)"

    colors = map_scalar_colors(scalars, top, diverging=diverging, alpha=opacity)
    contours, solid_meshes = _slice_plane_contours_and_solids(context, sim_name, axis_idx, slice_coord)
    if solid_meshes:
        inside = _points_inside_closed_mesh_2d_slice(pts, solid_meshes)
        if np.any(inside):
            colors[inside] = np.array([0.36, 0.36, 0.39, opacity], dtype=np.float32)

    # Build triangle indices for (nu, nv) grid
    ii, jj = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    a = (ii * nv + jj).ravel()
    b = a + 1
    c = a + nv
    d = c + 1
    indices = np.empty((len(a) * 2, 3), dtype=np.int32)
    indices[0::2, 0], indices[0::2, 1], indices[0::2, 2] = a, c, d
    indices[1::2, 0], indices[1::2, 1], indices[1::2, 2] = a, d, b

    return {
        "verts": pts.astype(np.float32),
        "colors": colors,
        "indices": indices,
        "contours": contours,
        "slice_coord": slice_coord,
        "top": float(top),
        "diverging": diverging,
        "label": label,
    }


def build_flow_arrows_slice(
    context,
    sim_name: str,
    frame: DecodedFluidFrame,
    axis_idx: int,
    slice_frac: float,
    density: float,
    auto_range: bool,
    manual_top: float,
) -> dict:
    """Build 2D slice velocity arrows scaled by sqrt(speed)."""
    lo, hi = frame.bounds_blender()
    span = np.maximum(hi - lo, frame.cell)
    slice_coord = float(lo[axis_idx] + np.clip(slice_frac, 0.0, 1.0) * span[axis_idx])
    u_ax, v_ax = [a for a in range(3) if a != axis_idx]

    base_n = max(6, min(64, int(round(22 * max(0.2, float(density))))))
    aspect = span[u_ax] / max(span[v_ax], 1e-6)
    nu = max(4, min(64, int(round(base_n * math.sqrt(max(aspect, 0.25))))))
    nv = max(4, min(64, int(round(base_n / math.sqrt(max(aspect, 0.25))))))
    us = np.linspace(lo[u_ax], hi[u_ax], nu)
    vs = np.linspace(lo[v_ax], hi[v_ax], nv)
    ug, vg = np.meshgrid(us, vs, indexing="ij")
    pts = np.empty((nu * nv, 3), dtype=np.float64)
    pts[:, axis_idx] = slice_coord
    pts[:, u_ax] = ug.ravel()
    pts[:, v_ax] = vg.ravel()

    vel = frame.sample_blender(pts, "velocity").astype(np.float64)
    speed = np.linalg.norm(vel, axis=1)
    top = get_global_range(sim_name, "SPEED", frame) if auto_range else manual_top
    keep = speed > max(top * 0.01, 1e-4)
    contours, _ = _slice_plane_contours_and_solids(context, sim_name, axis_idx, slice_coord)
    if not np.any(keep):
        return {
            "line_verts": np.zeros((0, 3), dtype=np.float32),
            "line_colors": np.zeros((0, 4), dtype=np.float32),
            "contours": contours,
            "slice_coord": slice_coord,
            "top": float(top),
            "diverging": False,
            "label": "风速 (m/s)",
        }

    p_k = pts[keep]
    v_k = vel[keep]
    s_k = speed[keep]
    cell_gap = min(span[u_ax] / max(nu - 1, 1), span[v_ax] / max(nv - 1, 1))
    # Length grows with sqrt(speed) so slow air remains legible
    length = cell_gap * 0.85 * np.sqrt(np.clip(s_k / max(top, 1e-6), 0.0, 1.5))
    dirs = v_k / np.maximum(s_k[:, None], 1e-8)
    tips = p_k + dirs * length[:, None]

    # Build arrowhead wings in slice plane
    n_axis = np.zeros(3, dtype=np.float64)
    n_axis[axis_idx] = 1.0
    perp = np.cross(dirs, n_axis[None, :])
    plen = np.linalg.norm(perp, axis=1)
    # Fallback perpendicular if velocity is nearly normal to slice
    fallback = np.zeros(3, dtype=np.float64)
    fallback[u_ax] = 1.0
    perp_fb = np.cross(dirs, fallback[None, :])
    perp = np.where(plen[:, None] > 1e-5, perp, perp_fb)
    perp /= np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-8)

    head_back = tips - dirs * (0.28 * length[:, None])
    wing1 = head_back + perp * (0.16 * length[:, None])
    wing2 = head_back - perp * (0.16 * length[:, None])

    M = len(p_k)
    verts = np.empty((M * 6, 3), dtype=np.float32)
    verts[0::6] = p_k
    verts[1::6] = tips
    verts[2::6] = tips
    verts[3::6] = wing1
    verts[4::6] = tips
    verts[5::6] = wing2

    col = map_scalar_colors(s_k, top, diverging=False, alpha=0.95)
    cols = np.repeat(col, 6, axis=0)
    return {
        "line_verts": verts,
        "line_colors": cols,
        "contours": contours,
        "slice_coord": slice_coord,
        "top": float(top),
        "diverging": False,
        "label": "风速 (m/s)",
    }


def build_flow_streamlines(
    sim_name: str,
    frame: DecodedFluidFrame,
    density: float,
    auto_range: bool,
    manual_top: float,
) -> dict:
    """Integrate 3D RK2 streamlines across active blocks with tail fade."""
    top = get_global_range(sim_name, "SPEED", frame) if auto_range else manual_top
    if len(frame.blocks) == 0:
        return {
            "line_verts": np.zeros((0, 3), dtype=np.float32),
            "line_colors": np.zeros((0, 4), dtype=np.float32),
            "top": float(top),
            "diverging": False,
            "label": "风速 (m/s)",
        }

    # Pick seed points weighted toward active blocks with highest velocity deviation
    n_seeds = max(40, min(900, int(round(240 * max(0.2, float(density))))))
    rng = np.random.default_rng(1337)
    dv = frame.velocity - frame.wind[None, :, None, None, None]
    blk_energy = np.linalg.norm(dv, axis=1).mean(axis=(1, 2, 3))
    weights = blk_energy + 1e-4
    weights /= weights.sum()
    chosen = rng.choice(len(frame.blocks), size=n_seeds, replace=True, p=weights)
    blks = frame.blocks[chosen]
    scales = (frame.cell * BLOCK) * (2.0 ** blks[:, 3].astype(np.float64))
    jitter = rng.random((n_seeds, 3))
    seeds_s = frame.origin[None, :] + (blks[:, :3].astype(np.float64) + jitter) * scales[:, None]
    pts = solver_to_blender_vecs(seeds_s.astype(np.float32)).astype(np.float64)

    n_steps = 22
    lo, hi = frame.bounds_blender()
    dom_diag = max(float(np.linalg.norm(hi - lo)), frame.cell * 8.0)
    ds = max(frame.cell * 1.5, dom_diag * 0.012)

    traj = np.empty((n_steps + 1, n_seeds, 3), dtype=np.float32)
    speeds = np.empty((n_steps + 1, n_seeds), dtype=np.float32)
    traj[0] = pts.astype(np.float32)

    v0 = frame.sample_blender(pts, "velocity").astype(np.float64)
    s0 = np.linalg.norm(v0, axis=1)
    speeds[0] = s0.astype(np.float32)

    cur = pts.copy()
    for step in range(n_steps):
        v = frame.sample_blender(cur, "velocity").astype(np.float64)
        sp = np.linalg.norm(v, axis=1)
        alive = sp > max(top * 0.01, 1e-4)
        if not np.any(alive):
            traj[step + 1 :] = cur.astype(np.float32)
            speeds[step + 1 :] = 0.0
            break
        dir1 = np.zeros_like(v)
        dir1[alive] = v[alive] / sp[alive, None]
        mid = cur + 0.5 * ds * dir1
        vm = frame.sample_blender(mid, "velocity").astype(np.float64)
        spm = np.linalg.norm(vm, axis=1)
        dir2 = np.zeros_like(vm)
        am = spm > max(top * 0.01, 1e-4)
        dir2[am] = vm[am] / spm[am, None]
        cur = cur + ds * dir2
        traj[step + 1] = cur.astype(np.float32)
        speeds[step + 1] = spm.astype(np.float32)

    # Convert (n_steps+1, n_seeds, 3) into segment pairs with tail->head fade
    p0 = traj[:-1].reshape(-1, 3)
    p1 = traj[1:].reshape(-1, 3)
    s_seg = speeds[1:].reshape(-1)
    step_idx = np.repeat(np.arange(n_steps, dtype=np.float32), n_seeds)
    # Fade in from tail (alpha 0.05) to bright head (alpha 0.95)
    alpha0 = 0.05 + 0.90 * (step_idx / max(n_steps, 1))
    alpha1 = 0.05 + 0.90 * ((step_idx + 1.0) / max(n_steps, 1))
    seg_len = np.linalg.norm(p1 - p0, axis=1)
    valid = (seg_len > 1e-6) & (s_seg > max(top * 0.01, 1e-4))
    if not np.any(valid):
        return {
            "line_verts": np.zeros((0, 3), dtype=np.float32),
            "line_colors": np.zeros((0, 4), dtype=np.float32),
            "top": float(top),
            "diverging": False,
            "label": "风速 (m/s)",
        }

    p0, p1 = p0[valid], p1[valid]
    c = map_scalar_colors(s_seg[valid], top, diverging=False, alpha=1.0)
    c0 = c.copy()
    c1 = c.copy()
    c0[:, 3] = alpha0[valid]
    c1[:, 3] = alpha1[valid]

    M = len(p0)
    verts = np.empty((M * 2, 3), dtype=np.float32)
    cols = np.empty((M * 2, 4), dtype=np.float32)
    verts[0::2], verts[1::2] = p0, p1
    cols[0::2], cols[1::2] = c0, c1

    return {
        "line_verts": verts,
        "line_colors": cols,
        "top": float(top),
        "diverging": False,
        "label": "风速 (m/s)",
    }


def build_flow_cells_slice(
    context,
    sim_name: str,
    frame: DecodedFluidFrame,
    axis_idx: int,
    slice_frac: float,
) -> dict:
    """Extract actual solver octree cell outlines cut by a slice plane."""
    lo, hi = frame.bounds_blender()
    span = np.maximum(hi - lo, frame.cell)
    slice_coord = float(lo[axis_idx] + np.clip(slice_frac, 0.0, 1.0) * span[axis_idx])
    u_ax, v_ax = [a for a in range(3) if a != axis_idx]
    contours, _ = _slice_plane_contours_and_solids(context, sim_name, axis_idx, slice_coord)

    lines_by_level: dict[int, np.ndarray] = {}
    counts = frame.level_counts()
    if len(frame.blocks) > 0:
        scales = (frame.cell * BLOCK) * (2.0 ** frame.blocks[:, 3].astype(np.float64))
        lo_s = frame.origin[None, :] + frame.blocks[:, :3].astype(np.float64) * scales[:, None]
        hi_s = lo_s + scales[:, None]
        # Convert each block's AABB to Blender Z-up
        lo_b = np.column_stack([lo_s[:, 0], -hi_s[:, 2], lo_s[:, 1]])
        hi_b = np.column_stack([hi_s[:, 0], -lo_s[:, 2], hi_s[:, 1]])
        hit = (lo_b[:, axis_idx] <= slice_coord) & (hi_b[:, axis_idx] >= slice_coord)
        if np.any(hit):
            for lvl in np.unique(frame.blocks[hit, 3]).tolist():
                m = hit & (frame.blocks[:, 3] == lvl)
                b_lo = lo_b[m]
                b_hi = hi_b[m]
                # Draw block outlines + 2x2 internal cell grid (keeps GPU vertex budget tight even for 100k blocks)
                sub = 4 if len(b_lo) <= 400 else (2 if len(b_lo) <= 2000 else 1)
                segs = []
                for idx in range(len(b_lo)):
                    u0, u1 = float(b_lo[idx, u_ax]), float(b_hi[idx, u_ax])
                    v0, v1 = float(b_lo[idx, v_ax]), float(b_hi[idx, v_ax])
                    for k in range(sub + 1):
                        f = k / sub
                        u_val = u0 + f * (u1 - u0)
                        v_val = v0 + f * (v1 - v0)
                        p_a, p_b = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
                        p_a[axis_idx] = p_b[axis_idx] = slice_coord
                        p_a[u_ax], p_a[v_ax] = u_val, v0
                        p_b[u_ax], p_b[v_ax] = u_val, v1
                        segs.append(p_a)
                        segs.append(p_b)
                        q_a, q_b = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
                        q_a[axis_idx] = q_b[axis_idx] = slice_coord
                        q_a[u_ax], q_a[v_ax] = u0, v_val
                        q_b[u_ax], q_b[v_ax] = u1, v_val
                        segs.append(q_a)
                        segs.append(q_b)
                lines_by_level[int(lvl)] = np.asarray(segs, dtype=np.float32).reshape(-1, 3)

    return {
        "lines_by_level": lines_by_level,
        "counts_by_level": counts,
        "total_cells": sum(counts.values()),
        "cell_size": frame.cell,
        "contours": contours,
        "slice_coord": slice_coord,
    }


# ---------------------------------------------------------------------------
# Background RK3 Tracer Engine ("Tracers")
# ---------------------------------------------------------------------------

class FluidTracerEngine:
    """Advects massless tracer particles through fetched fluid frames using RK3.

    Runs incrementally in small batches so Blender stays responsive, caches
    per-frame positions + trails, and slides particles along bounding surfaces.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._signature = None
        self._sim_name = ""
        self._frames_done: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._sorted_keys: list[int] = []
        self._next_idx: int = 0
        self._pos: Optional[np.ndarray] = None
        self._age: Optional[np.ndarray] = None
        self._history: Optional[np.ndarray] = None  # (trail, count, 3)
        self._seed_bounds: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._rng = np.random.default_rng(2026)

    def reset(self):
        with self._lock:
            self._signature = None
            self._frames_done.clear()
            self._sorted_keys = []
            self._next_idx = 0
            self._pos = None
            self._age = None
            self._history = None

    def progress(self) -> tuple[int, int]:
        with self._lock:
            return len(self._frames_done), len(self._sorted_keys)

    def _spawn_points(self, count: int, release_mode: str, axis_idx: int, slice_frac: float,
                      lo: np.ndarray, hi: np.ndarray, box_bounds) -> np.ndarray:
        if release_mode == "OBJECT_BOX" and box_bounds is not None:
            b_lo, b_hi = box_bounds
            return b_lo[None, :] + self._rng.random((count, 3)) * np.maximum(b_hi - b_lo, 1e-4)[None, :]
        if release_mode == "SLICE":
            pts = lo[None, :] + self._rng.random((count, 3)) * np.maximum(hi - lo, 1e-4)[None, :]
            pts[:, axis_idx] = lo[axis_idx] + np.clip(slice_frac, 0.0, 1.0) * (hi[axis_idx] - lo[axis_idx])
            return pts
        # AROUND_OBJECTS: bias toward inner 70% of active fluid bounding box
        center = 0.5 * (lo + hi)
        half = 0.35 * np.maximum(hi - lo, 1e-4)
        return (center - half)[None, :] + self._rng.random((count, 3)) * (2.0 * half)[None, :]

    def ensure_and_step(
        self,
        sim_name: str,
        fps: float,
        release_mode: str,
        box_bounds,
        axis_idx: int,
        slice_frac: float,
        steady: bool,
        release_frame: int,
        count: int,
        life: int,
        trail: int,
        max_steps_per_call: int = 3,
    ):
        with _lock:
            cache = _cache
            keys = sorted(k for k, entry in cache.index.items() if sim_name in entry.summaries)
            generation = (cache.generation, cache.replacements)
        if not keys:
            return
        sig = (
            generation,
            sim_name,
            tuple(keys),
            round(float(fps), 3),
            release_mode,
            tuple(np.round(box_bounds[0], 4).tolist() + np.round(box_bounds[1], 4).tolist()) if box_bounds else None,
            axis_idx if release_mode == "SLICE" else -1,
            round(float(slice_frac), 3) if release_mode == "SLICE" else 0.0,
            bool(steady),
            int(release_frame),
            int(count),
            int(life),
            int(trail),
        )
        with self._lock:
            if self._signature != sig:
                self._signature = sig
                self._sim_name = sim_name
                self._frames_done.clear()
                self._sorted_keys = list(keys)
                self._next_idx = 0
                self._rng = np.random.default_rng(2026)
                self._pos = None
                self._age = None
                self._history = None

        dt_frame = 1.0 / max(float(fps), 1.0)
        n_count = max(10, min(5000, int(count)))
        n_life = max(2, int(life))
        n_trail = max(1, min(60, int(trail)))

        for _ in range(max_steps_per_call):
            with self._lock:
                if self._signature != sig or self._next_idx >= len(self._sorted_keys):
                    break
                position = self._next_idx
                fk = self._sorted_keys[position]
            loaded = _read_frame(cache, fk)
            frm = loaded.get(sim_name) if loaded is not None else None
            with self._lock:
                if self._signature != sig or self._next_idx != position:
                    return
                if frm is None:
                    return
                lo, hi = frm.bounds_blender()
                if self._pos is None:
                    self._pos = self._spawn_points(n_count, release_mode, axis_idx, slice_frac, lo, hi, box_bounds)
                    if steady:
                        self._age = self._rng.integers(0, n_life, size=n_count, dtype=np.int32)
                    else:
                        self._age = np.zeros(n_count, dtype=np.int32)
                    self._history = np.repeat(self._pos[None, :, :], n_trail, axis=0)
                else:
                    # RK3 advection (Ralston/Kutta 3rd order) sub-stepped to <= 1 cell
                    prev_fk = self._sorted_keys[self._next_idx - 1]
                    dt_total = max(1, fk - prev_fk) * dt_frame
                    substeps = max(1, min(6, int(math.ceil(max(frm.max_speed, 0.1) * dt_total / max(frm.cell * 2.0, 1e-3)))))
                    dt_sub = dt_total / substeps
                    p = self._pos
                    for _s in range(substeps):
                        k1 = frm.sample_blender(p, "velocity").astype(np.float64)
                        k2 = frm.sample_blender(p + 0.5 * dt_sub * k1, "velocity").astype(np.float64)
                        k3 = frm.sample_blender(p + dt_sub * (-k1 + 2.0 * k2), "velocity").astype(np.float64)
                        p = p + (dt_sub / 6.0) * (k1 + 4.0 * k2 + k3)
                    self._pos = p
                    self._age += 1
                    # Respawn expired or out-of-bounds particles
                    oob = np.any((self._pos < lo[None, :] - frm.cell * 4.0) | (self._pos > hi[None, :] + frm.cell * 4.0), axis=1)
                    dead = (self._age >= n_life) | oob
                    if steady and np.any(dead):
                        n_dead = int(dead.sum())
                        fresh = self._spawn_points(n_dead, release_mode, axis_idx, slice_frac, lo, hi, box_bounds)
                        self._pos[dead] = fresh
                        self._age[dead] = 0
                        self._history[:, dead, :] = fresh[None, :, :]
                    self._history = np.roll(self._history, shift=1, axis=0)
                    self._history[0] = self._pos

                vel_now = frm.sample_blender(self._pos, "velocity")
                sp_now = np.linalg.norm(vel_now, axis=1).astype(np.float32)
                # Store snapshot: (points_Nx3, trails_TxNx3, speeds_N)
                self._frames_done[fk] = (
                    self._pos.astype(np.float32).copy(),
                    self._history.astype(np.float32).copy(),
                    sp_now.copy(),
                )
                self._next_idx += 1

    def get_frame(self, solver_frame: int):
        with _lock:
            generation = (_cache.generation, _cache.replacements)
        with self._lock:
            if self._signature is None or self._signature[0] != generation:
                return None
            return self._frames_done.get(int(solver_frame))


_tracer_engine = FluidTracerEngine()


def get_tracer_engine() -> FluidTracerEngine:
    return _tracer_engine
