"""Shared Static/PDRD attachment, expressed in the native 6-DOF chart.

One reference track carries every anchor; rotation keys are in a right-handed
hinge frame. A shared point is never also written as a Pin. Other points on
the moving Static piece get the *same* sampled transform, not endpoint chords.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

WIRE = "pdrd_object_animation_v1.json"
SEAL = "mixed-static-anchors.json"


@dataclass(frozen=True)
class StaticTrack:
    ids: np.ndarray
    times: np.ndarray
    shift: np.ndarray
    delta: np.ndarray

    def at_keys(self, x):
        return (x - self.shift[0])[None] @ self.delta.transpose(0, 2, 1) + self.shift[:, None]


def _basis(points, tol):
    """Choose the rank at f32 solver precision and reject ambiguous geometry."""
    if len(points) == 1:
        return [False]*3, np.eye(3)
    d = points.astype("<f4").astype(float)
    d -= d[0].copy()
    lengths = np.linalg.norm(d, axis=1)
    i = int(lengths.argmax())
    if lengths[i] <= 8*tol:
        raise ValueError("Static 锚点重合或过近，无法确定转轴")
    axis = d[i] / lengths[i]
    radius = np.linalg.norm(np.cross(d, axis), axis=1).max()
    if radius > 8*tol:
        return [True]*3, np.eye(3)
    if radius > tol:
        raise ValueError("Static 锚点接近共线，无法可靠区分铰链与完全固定")
    v = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    v /= np.linalg.norm(v)
    return [False, True, True], np.column_stack([axis, v, np.cross(axis, v)])


def _quaternions(rotations):
    """Largest-diagonal WXYZ reconstruction, hemisphere-continuous across keys."""
    out = []
    for m in rotations:
        x, y, z = m.diagonal()
        q = np.array([[1+x+y+z, m[2,1]-m[1,2], m[0,2]-m[2,0], m[1,0]-m[0,1]],
                      [m[2,1]-m[1,2], 1+x-y-z, m[0,1]+m[1,0], m[0,2]+m[2,0]],
                      [m[0,2]-m[2,0], m[0,1]+m[1,0], 1-x+y-z, m[1,2]+m[2,1]],
                      [m[1,0]-m[0,1], m[0,2]+m[2,0], m[1,2]+m[2,1], 1-x-y+z]])
        v = q[q.diagonal().argmax()]
        v /= np.linalg.norm(v)
        if out and np.dot(out[-1], v) < 0:
            v *= -1
        out.append(v)
    return np.array(out)


def _orbit(track, points):
    # A lerp+shortest-SLERP orbit is a constant, an affine translation and
    # v*cos(angle(t)) + w*sin(angle(t)). The small-angle nlerp fallback
    # depends only on the same total angle. Comparing keys *alone* would
    # wrongly accept two incompatible curves with coincident endpoints.
    q = _quaternions(track.delta[1:] @ track.delta[:-1].transpose(0, 2, 1))
    q[q[:, 0] < 0] *= -1
    sin = np.linalg.norm(q[:, 1:], axis=1)
    axis = np.divide(q[:, 1:], sin[:, None], out=np.zeros_like(q[:, 1:]), where=sin[:, None]>1e-14)
    d = (points-track.shift[0])[None] @ track.delta[:-1].transpose(0, 2, 1)
    w = np.cross(axis[:, None], d)
    return np.diff(track.shift, axis=0), 2*np.arctan2(sin, q[:, 0]), np.cross(w, axis[:, None]), w


def _same_path(carrier, other, points, tol):
    if not len(points) or other is carrier:
        return True
    if not np.array_equal(carrier.times, other.times):
        return False
    if np.any(np.linalg.norm(carrier.at_keys(points)-other.at_keys(points), axis=-1)>tol):
        return False
    # Fast path for independently assigned empties with the same trajectory.
    if np.array_equal(carrier.delta, other.delta) and np.array_equal(carrier.shift, other.shift):
        return True
    va, a, ca, sa = _orbit(carrier, points)
    vb, b, cb, sb = _orbit(other, points)
    norm = lambda u: np.linalg.norm(u, axis=-1)
    if np.any(norm(va-vb)>tol):
        return False
    # Ignore rotation only when the complete excursion of both orbits
    # is below the scene resolution (includes a point on a fixed axis).
    ra, rb = norm(ca), norm(cb)
    moving = (ra*a[:, None] + rb*b[:, None]) > tol
    return not np.any(moving & ((np.maximum(ra, rb)*np.abs(a-b)[:, None] > tol)
                               | (norm(ca-cb)*a[:, None] > tol)
                               | (norm(sa-sb)*a[:, None] > tol)))


@dataclass(frozen=True)
class Carrier:
    ids: np.ndarray
    followers: np.ndarray
    track: StaticTrack
    mask: list
    basis: np.ndarray

    def payload(self, x, rev):
        t = self.track
        q = _quaternions(t.delta @ self.basis)
        anchors = {"vertex_ids": rev[self.ids].tolist(), "follower_ids": rev[self.followers].tolist()}
        frames = [dict(time_s=float(s), origin_world_m=p.tolist(), rotation_world_wxyz=r.tolist())
                  for s, p, r in zip(t.times, t.shift, q)]
        row = dict(runtime_body_index=0, euler_order="XYZ", location_mask=[True]*3,
                   rotation_mask=self.mask, reference_origin_world_m=x[self.ids[0]].tolist(),
                   reference_rotation_world_wxyz=q[0].tolist(), reference_frames=frames,
                   keys=[dict(time_s=0., location_m=[0.]*3, euler_rad=[0.]*3)],
                   mixed_static_anchors=anchors)
        wire = dict(version=1, kind="ppf.pdrd_object_animation", bodies=[row])
        seal = dict(version=1, rotation_mask=self.mask, **anchors)
        return wire, seal

    def write(self, folder, x, rev, block):
        wire, seal = self.payload(x, rev)
        t = self.track
        (folder/WIRE).write_text(json.dumps(wire, allow_nan=False), encoding="utf-8")
        (folder.parent/SEAL).write_text(json.dumps(seal, indent=2), encoding="utf-8")
        if not len(self.followers):
            return ""
        return write_transform_pin(folder, x, rev, block, self.followers, t, self.basis)


def write_transform_pin(folder, x, rev, block, ids, t, basis, pull=0.):
    """Single pin encoding for ordinary Static and PDRD carrier followers."""
    n = len(t.times)
    q = _quaternions(t.delta @ basis)
    np.asarray(rev[ids], "<u8").tofile(folder/f"pin-ind-{block}.bin")
    local = (x[ids] - t.shift[0]) @ basis
    for suffix, a in [("", local), ("-time", t.times), ("-translation", t.shift),
                      ("-quaternion", q), ("-scale", np.ones((n, 3))),
                      ("-interp", np.zeros(n-1)), ("-handles", np.zeros((n-1, 4)))]:
        dt = "u1" if suffix == "-interp" else "<f8"
        np.asarray(a, dt).tofile(folder/f"pin-{block}-op-0{suffix}.bin")
    return (f'\n[pin-{block}]\npin = {len(ids)}\noperation_count = 1\npull = {float(pull)}\n'
            f'\n[pin-{block}-op-0]\ntype = "transform_keyframes"\nkeyframe_count = {n}\n'
            f"t_start = 0.0\nt_end = {float(t.times[-1])}\nrest_tx = 0.0\nrest_ty = 0.0\nrest_tz = 0.0\n")


def prepare(x, plan, pinned, drives, soft):
    ids = np.intersect1d(plan.body[0], pinned) if plan.body else np.empty(0, dtype=np.int64)
    if not len(ids):
        return None, pinned, drives
    tracks, ordinary = [], []
    for drive in drives:
        if isinstance(drive, StaticTrack):
            if not np.intersect1d(drive.ids, ids).size:
                ordinary.append(drive)
                continue
            if not np.isin(drive.ids, pinned).all():
                raise ValueError("Static 锚点的驱动范围与刚体不一致")
            tracks.append(drive)
        else:
            if np.intersect1d(drive[0], ids).size:
                raise ValueError("Static 刚体锚点不支持逐点 NPZ 插值；请绑定 Empty 并以刚性变换驱动")
            ordinary.append(drive)
    used = np.concatenate([t.ids for t in tracks]) if tracks else np.empty(0, dtype=np.int64)
    if len(np.unique(used)) != len(used):
        raise ValueError("Static 锚点不能绑定多个驱动")
    followers = np.setdiff1d(used, ids)
    claimed = np.union1d(ids, followers)
    if len(np.intersect1d(claimed, soft)):
        raise ValueError("Static 刚体锚点及同一载体必须是硬约束，不能叠加软拉力")
    p = x[ids]
    tol = 16*np.finfo("f4").eps*max(abs(p[0]).max(), np.linalg.norm(plan.body[1], axis=1).max())
    mask, basis = _basis(p, tol)
    times = tracks[0].times if tracks else np.array([0.])
    held = StaticTrack(np.setdiff1d(ids, used), times, np.tile(p[0], (len(times), 1)),
                       np.tile(np.eye(3), (len(times), 1, 1)))
    # No averaging, scale or nearest-fit correction. Each requested path,
    # including held points, must agree with one rigid carrier over the
    # complete interval. Rotations about a shared hinge remain unconstrained.
    for t in tracks or [held]:
        if all(_same_path(t, other, x[other.ids], tol) for other in [*tracks, held]):
            return Carrier(ids, followers, t, mask, basis), np.setdiff1d(pinned, claimed), ordinary
    raise ValueError("Static 锚点目标不相容：点间距离、转动或中间轨迹不满足同一个刚性变换，请检查各驱动与未绑定的固定点")


def needs_anchor_solver(root):
    """Fail closed if a copied session lost its anchor wire or ownership."""
    import tomllib
    root = Path(root)
    b = root/"bin"
    info = tomllib.loads((root/"info.toml").read_text(encoding="utf-8"))
    counts = info["count"]
    n = counts.get("mixed_static_anchor_count", 0)
    if not n and not (b/WIRE).exists() and not (root/SEAL).exists():
        return False
    if counts["wall"] or counts["sphere"]:
        raise ValueError("此锚点预览仅支持网格碰撞面，请移除模板中的解析墙面或球体")
    try:
        seal = json.loads((root/SEAL).read_text(encoding="utf-8"))
        wire = json.loads((b/WIRE).read_text(encoding="utf-8"))
        row, = wire["bodies"]
        ids, rest = seal["vertex_ids"], seal["follower_ids"]
        owners = np.fromfile(b/"pdrd_vert_index.bin", "<u4")
        if (wire["version"] != 1 or wire["kind"] != "ppf.pdrd_object_animation" or
                row["location_mask"] != [True]*3 or row["runtime_body_index"] != 0):
            raise ValueError
        if rest:
            # The companion Pin must consume *the same* transform array
            # including its interior interpolation, not just the same ends.
            last = counts["pin_block"]-1
            block, op = info[f"pin-{last}"], info[f"pin-{last}-op-0"]
            frames = row["reference_frames"]
            if (block["pull"]!=0. or block["pin"]!=len(rest) or block["operation_count"]!=1
                    or op["type"]!="transform_keyframes" or op["keyframe_count"]!=len(frames)
                    or not np.array_equal(np.fromfile(b/f"pin-ind-{last}.bin","<u8"),rest)):
                raise ValueError
            for suffix,key in [("time","time_s"),("translation","origin_world_m"),
                               ("quaternion","rotation_world_wxyz")]:
                vals = np.fromfile(b/f"pin-{last}-op-0-{suffix}.bin", "<f8")
                if not np.array_equal(vals, np.array([r[key] for r in frames]).ravel()):
                    raise ValueError
            scale = np.fromfile(b/f"pin-{last}-op-0-scale.bin", "<f8")
            interp = np.fromfile(b/f"pin-{last}-op-0-interp.bin", "u1")
            if (len(scale)!=3*len(frames) or not np.all(scale==1.) or
                    len(interp)!=len(frames)-1 or interp.any()):
                raise ValueError
        pins = [int(v) for i in range(counts["pin_block"]) for v in np.fromfile(b/f"pin-ind-{i}.bin", "<u8")]
        if (not n or n != len(ids) or len(owners) != counts["vert"] or seal["version"] != 1
                or len(set(ids+rest)) != len(ids+rest) or min(ids+rest) < 0
                or row["mixed_static_anchors"] != dict(vertex_ids=ids, follower_ids=rest)
                or row["rotation_mask"] != seal["rotation_mask"] or not np.all(owners[ids]==1)
                or (rest and not np.all(owners[rest]==0)) or set(ids).intersection(pins)
                or not set(rest).issubset(pins) or len(pins)!=len(set(pins))):
            raise ValueError
    except (ValueError, OSError, IndexError, TypeError, KeyError) as exc:
        raise ValueError("Static 锚点清单、刚体节点或固定组不一致，请重新导出") from exc
    return True
