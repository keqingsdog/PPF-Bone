"""Source-point weights on physical mixed slots, reduced in native element order.

Keeps the original material/contact tables, surface, shared vertex IDs and
hinge averaging intact. No vertex-global parameter is ever overwritten.
"""
from dataclasses import dataclass

import numpy as np

from ._scene_object_ import _interp_samples


_SOLID = {"young-mod", "friction", "deformation-damping", "plasticity"}
_KEYS = {"SOLID": _SOLID, "SHELL": _SOLID | {
    "bend", "bending-damping", "strain-limit", "bend-plasticity", "bend-warp", "bend-weft"}}


@dataclass
class Field:
    key: str
    indices: np.ndarray
    times: list
    coeff: np.ndarray
    target: float

    def write(self, table, animated, offset, count, axis):
        """Blend from each final, real row (including inherited material values)."""
        idx = self.indices + offset
        if (self.coeff.shape != (len(self.times), len(idx)) or
                (len(idx) and (idx.min() < offset or idx.max() >= offset+count or (np.diff(idx) <= 0).any()))):
            raise ValueError("物理槽权重的单元编号错位，请重新传输")
        frames = animated.get(self.key, ())
        keyed = len(self.times) > 1
        if keyed and (len(frames) != len(axis) or not frames):
            raise ValueError("Shell 权重缺少匹配的场景采样表")
        for frame, row in enumerate((table[self.key], *frames)):
            if len(row) < offset + count:
                raise ValueError(f"物理槽权重 {self.key} 单元数不足")
            w = (_interp_samples(self.coeff, self.times, axis[frame - 1])
                 if keyed and frame else self.coeff[0])
            # Tables are lists shared with the ordinary assembler. Keep a
            # literal zero weight byte-identical and a literal one exact.
            for j, a in zip(idx, w):
                if a:
                    base = float(row[j])
                    row[j] = self.target if a == 1 else base + (self.target - base) * float(a)


def _parse(kind, uid, values, key, data, n):
    prefix = f"{kind} 槽 {uid} / {key}"
    if (key not in _KEYS[kind] or not isinstance(data, dict)
            or set(data) != {"times", "weights", "target"}):
        raise ValueError(prefix + " 不支持此权重格式")
    if key in ("plasticity", "bend-plasticity", "strain-limit") and values.get(key, 0.) <= 0:
        raise ValueError(prefix + " 需要先启用对应的物理参数")
    target = data["target"]
    if (type(target) not in (float, int) or not np.isfinite(float(target))
            or target < 0 or target > np.finfo("f4").max or (target and not np.float32(target))
            or (key == "young-mod" and not target)):
        raise ValueError(prefix + " 的目标值无效")
    t, w = np.asarray(data["times"]), np.asarray(data["weights"])
    if (t.ndim != 1 or not t.size or t.dtype.kind not in "uif"
            or not np.isfinite(t).all() or t[0] != 0 or (t[1:] <= t[:-1]).any()):
        raise ValueError(prefix + " 的时间必须从 0 严格递增")
    if len(t) > 1 and kind != "SHELL":
        raise ValueError(prefix + " 只支持静态权重")
    if (w.shape != (len(t), n) or w.dtype.kind not in "uif" or not np.isfinite(w).all()
            or np.any(w < 0) or np.any(w > 1)):
        raise ValueError(prefix + " 的权重须按原始点一一对应，取值为 0 至 1")
    return float(target), t.astype(float).tolist(), w.astype(np.float64, copy=False)


def _volume_fields(cells, d, matrix):
    """Extend independent fields over this slot's own tetrahedral graph.

    The one-to-one TetGen input already carries exact original IDs. Back
    vertices inherit their corresponding source points. All other new points
    (including split-cell centers) follow the ordinary discrete harmonic rule.
    Boundary and interior are local to the slot; another slot never supplies
    a solve row, even on a shared vertex or on a generated interface.
    """
    source = np.concatenate((d["source_ids"], d["back_sources"]))
    nodes, local = np.unique(cells, return_inverse=True)
    local = local.reshape(cells.shape)
    if (not len(nodes) or nodes[0] < 0 or nodes[-1] >= len(d["vertices"]) or
            np.any(source < -1) or np.any(source >= matrix.shape[0])):
        raise ValueError("Solid 权重顶点编号或加厚来源不匹配")
    mapped = nodes < len(source)
    mapped[mapped] = source[nodes[mapped]] >= 0
    known = np.flatnonzero(mapped)
    unknown = np.flatnonzero(~mapped)
    if not len(known):
        raise ValueError("Solid 权重找不到原始边界点")
    w = np.empty((len(nodes), matrix.shape[1]), np.float64)
    w[known] = matrix[source[nodes[known]]]
    if len(unknown):
        from ._decoder_ import _harmonic_interior_operator_strict
        op = _harmonic_interior_operator_strict(len(nodes), local, known, unknown)
        # Measure partition-of-unity residual on this factorization. Do
        # not hide singular/unstable extensions with a blind clamp.
        raw = op.apply(np.column_stack((w[known], np.ones(len(known)))))
        residual = float(np.max(np.abs(raw[:, -1] - 1.)))
        eps = max(2e-13, 4 * residual)
        val = np.asarray(raw[:, :-1])
        if (not np.isfinite(raw).all() or residual > 1e-7
                or np.min(val) < -eps or np.max(val) > 1. + eps):
            raise ValueError("Solid 内点权重延拓不稳定，请检查体网格")
        w[unknown] = np.clip(val, 0., 1.)
        same = (w[known] == w[known[0]]).all(axis=0)
        w[np.ix_(unknown, same)] = w[known[0], same]
    return w[local].mean(axis=1)


def compile_maps(m, d, slots, extras, maps):
    from ._mixed_scene_ import _skin_ids
    if not isinstance(maps, dict) or not maps:
        raise ValueError("随心配权重表为空或格式错误")
    by_kind = {"shell": [], "tet": [], "skin": []}
    uv = set()
    skin_ids = None
    for name, rows in maps.items():
        if (name not in slots or not isinstance(name, str) or not name.isdigit()
                or int(name) <= 0 or not isinstance(rows, dict) or not rows):
            raise ValueError("随心配权重引用了无效的物理槽")
        uid = int(name)
        kind = slots[name]["kind"]
        if kind not in _KEYS:
            raise ValueError(f"{kind} 不支持参数权重")
        parsed = {k: _parse(kind, uid, extras.get(uid, {}), k, row, len(m.source))
                  for k, row in rows.items()}
        if kind == "SHELL":
            idx = np.flatnonzero(d["shell_face_ids"] == uid)
            if not len(idx):
                raise ValueError(f"Shell 槽 {uid} 没有对应的面，请重新传输")
            faces = m.plan.surface[idx]
            for key, (target, times, weights) in parsed.items():
                coeff = np.stack([w[faces].mean(axis=1) for w in weights])
                if target and key in ("bend-warp", "bend-weft") and coeff.any():
                    uv.add(uid)
                by_kind["shell"].append(Field(key, idx, times, coeff, target))
        else:
            if "friction" in parsed:
                if skin_ids is None:
                    skin_ids = _skin_ids(m, d, slots)
                idx = np.flatnonzero(skin_ids == uid)
                if not len(idx):
                    raise ValueError(f"Solid 槽 {uid} 没有可应用摩擦权重的原始外皮")
                faces = m.skin[idx]
                if np.any(faces >= len(m.source)):
                    raise ValueError("Solid 摩擦权重不能落在自动生成的内部面")
                target, times, w = parsed.pop("friction")
                coeff = w[0][faces].mean(axis=1)
                by_kind["skin"].append(Field("friction", idx, times, coeff[None], target))
            if parsed:
                idx = np.flatnonzero(d["tet_ids"][~d["static_cell_mask"]] == uid)
                if not len(idx):
                    raise ValueError(f"Solid 槽 {uid} 没有对应的体单元，请重新传输")
                w = np.column_stack([entry[-1][0] for entry in parsed.values()])
                reduced = _volume_fields(m.tets[idx], d, w)
                for i, (key, (target, times, _)) in enumerate(parsed.items()):
                    by_kind["tet"].append(Field(key, idx, times, reduced[None, :, i], target))
    m.weight_fields = by_kind
    return uv


def seed_schedules(mixed, table, animated):
    """Seed new keyed columns in the same global order as ordinary groups.

    At this point the existing tables contain every original Shell, plus
    ordinary Solid surfaces. Mixed skin rows are appended later by the
    unchanged mixed assembler. Start from the corresponding unweighted row;
    never smear an animated slot across its object or its group.
    """
    for m in mixed.values():
        if not m.weight_fields:
            continue
        for field in m.weight_fields["shell"]:
            if len(field.times) == 1:
                continue
            axis = m.weight_times
            if (not axis or not set(field.times).issubset(axis)
                    or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)):
                raise ValueError("Shell 权重采样未并入场景时间轴，请重新传输")
            if field.key not in animated:
                animated[field.key] = [list(table[field.key]) for _ in axis]

