"""Virtual pressure boundary for explicitly opted-in mixed SHELL components.

No new vertices, volume mesh, contact triangles, or repaired original faces.
The caller alone exports the returned rows as a pressure-only sidecar.  All
indices refer to the supplied, unmodified original shell/vertex arrays.
"""
from collections import defaultdict
import numpy as np
from ._mixed_cells_ import (_edges, _closed_components, _seam_rings,
                            _solid_cap_groups, _annular_lid, _adaptive_seam_caps)
from .ppf_autoclose.geometry import audit_surface


def _components(faces):
    neighbors = [set() for _ in faces]
    for entries in _edges(faces).values():
        rows = [i for i, _ in entries]
        for j in rows[1:]:
            neighbors[rows[0]].add(j)
            neighbors[j].add(rows[0])
    seen = set()
    for seed in range(len(faces)):
        if seed in seen:
            continue
        todo, rows = [seed], []
        seen.add(seed)
        while todo:
            row = todo.pop()
            rows.append(row)
            for j in neighbors[row]:
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        yield np.asarray(sorted(rows), dtype=np.int64)


def _directed_rim(faces):
    inc = _edges(faces)
    if any(len(rows) > 2 for rows in inc.values()):
        raise ValueError("Shell pressure closure: non-manifold edge")
    if any(len(rows) == 2 and rows[0][1] == rows[1][1] for rows in inc.values()):
        raise ValueError("Shell pressure closure: inconsistent source face orientation")
    return {k: rows[0][1] for k, rows in inc.items() if len(rows) == 1}


def _oriented_cap(tris, target):
    """Orient each candidate patch by its directed source boundary, not a guessed normal."""
    f = np.asarray(tris, dtype=np.int64).copy()
    edges = _edges(f)
    boundary = {k for k, rows in edges.items() if len(rows) == 1}
    if boundary != set(target) or any(len(rows) > 2 for rows in edges.values()):
        raise ValueError("Shell pressure closure: cap does not match its rim exactly")
    neighbors = [[] for _ in f]
    flip = np.full(len(f), -1, np.int8)
    for edge, rows in edges.items():
        if len(rows) == 1:
            j, sign = rows[0]
            # Cap orientation must be opposite the original boundary halfedge.
            required = int(sign == target[edge])
            if flip[j] >= 0 and flip[j] != required:
                raise ValueError("Shell pressure closure: cap/source orientation conflict")
            flip[j] = required
        else:
            (a, u), (b, v) = rows
            neighbors[a].append((b, int(u == v)))
            neighbors[b].append((a, int(u == v)))
    todo = list(np.flatnonzero(flip >= 0))
    for j in todo:
        for k, reverse in neighbors[j]:
            required = int(flip[j]) ^ reverse
            if flip[k] < 0:
                flip[k] = required
                todo.append(k)
            elif flip[k] != required:
                raise ValueError("Shell pressure closure: non-orientable cap")
    if np.any(flip < 0):
        raise ValueError("Shell pressure closure: cap contains a disconnected island")
    f[flip == 1] = f[flip == 1, ::-1]
    return f


def _normalized_surface_audit(x, f, closed):
    used, indices = np.unique(f, return_inverse=True)
    pts = x[used]
    scale = float(np.ptp(pts, axis=0).max())
    if not np.isfinite(scale) or scale <= 0 or len(np.unique(pts, axis=0)) != len(pts):
        raise ValueError("Shell pressure closure: invalid size or coincident unwelded vertices")
    audit_surface((pts-pts.min(axis=0))/scale, indices.reshape(-1, 3), closed)


def _assert_positive_winding(x, faces):
    try:
        parts = list(_closed_components(x, faces, "Shell pressure closure"))
    except (KeyError, IndexError) as exc:
        raise ValueError("Shell pressure closure: invalid vertex fan") from exc
    if len(parts) != 1 or not np.array_equal(parts[0][0], faces[parts[0][1]]):
        raise ValueError("Shell pressure closure: source normals must be consistently outward (positive volume)")


def build_pressure_caps(x, faces, ids, enabled_slots, pressure):
    """Return one pressure-only cap record per opted-in open shell component.

    Each record contains shell_rows (indices into faces), slot_ids, triangles
    (original vertex IDs), boundary_edges (directed source halfedges), and
    owner_shell_row.  The whole component must have one actual pressure value.
    Zero-pressure components generate nothing, even with the preference enabled.
    Later positive pressure requires a new Build (or Transfer if flags change).
    """
    x, faces, ids, pressure = map(np.asarray, (x, faces, ids, pressure))
    if (x.ndim != 2 or x.shape[1:] != (3,) or not np.isfinite(x).all() or
        faces.ndim != 2 or faces.shape[1:] != (3,) or faces.dtype.kind not in 'iu' or
        ids.shape != (len(faces),) or ids.dtype.kind not in 'iu' or
        pressure.shape != (len(faces),) or not np.isfinite(pressure).all() or np.any(pressure < 0) or
        (len(faces) and (int(faces.min()) < 0 or int(faces.max()) >= len(x)))):
        raise ValueError('Shell pressure closure: invalid input arrays')
    x = np.asarray(x, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    raw = np.asarray(enabled_slots)
    if raw.ndim != 1 or (raw.size and (raw.dtype.kind not in 'iu' or np.any(raw <= 0) or len(np.unique(raw)) != len(raw))):
        raise ValueError('Shell pressure closure: invalid enabled slot IDs')
    enabled = set(map(int, raw))
    if not enabled <= set(map(int, ids)):
        raise ValueError('Shell pressure closure: unused or non-SHELL slot ID')
    records = []
    parts = list(_components(faces))
    vertex_use = defaultdict(int)
    for rows in parts:
        for v in np.unique(faces[rows]):
            vertex_use[int(v)] += 1
    for rows in parts:
        source = faces[rows]
        slots = np.unique(ids[rows])
        p = pressure[rows]
        positive = bool(np.any(p > 0))
        # Inflating only: a zero-pressure Shell is ordinary cloth, not a volume.
        if not positive:
            continue
        # Source orientation is immutable; never fix it by changing real faces.
        rim = _directed_rim(source)
        if positive and not np.all(p == p[0]):
            raise ValueError('Shell pressure closure: every face of a connected shell must have the same pressure')
        if not rim:
            if positive:
                _assert_positive_winding(x, source)
            continue
        if not all(int(s) in enabled for s in slots):
            raise ValueError('Shell pressure closure: enable temporary pressure closure on every slot of the open component')
        if not np.all(p == p[0]):
            raise ValueError('Shell pressure closure: every face of a connected shell must have the same pressure')
        if any(vertex_use[int(v)] > 1 for v in np.unique(source)):
            raise ValueError('Shell pressure closure: disconnected shells share a non-manifold vertex')
        _normalized_surface_audit(x, source, False)
        rings = _seam_rings(rim)
        rims = [(rows, set(tuple(sorted((int(a),int(b)))) for a,b in zip(r,np.roll(r,-1))),
                 'Shell pressure closure', r) for r in rings]
        groups = list(_solid_cap_groups(x, rims))
        # Same-plane nested outlines use an annular patch, not overlapping lids.
        # Try checked original-index candidates jointly, so an earlier valid lid
        # cannot unnecessarily exclude a later disjoint nonplanar lid.
        tries = 0
        def close_remaining(index, caps):
            nonlocal tries
            if index == len(groups):
                full = np.vstack([source,*caps])
                _assert_positive_winding(x, full)
                _normalized_surface_audit(x, full, True)
                return np.vstack(caps)
            group = groups[index]
            target = {k: rim[k] for g in group for k in g[1]}
            if len(group) > 1:
                candidates = (_annular_lid(x,[g[3] for g in group],source,caps),)
            else:
                candidates = _adaptive_seam_caps(x,group[0][3],source,caps)
            for candidate in candidates:
                tries += 1
                if tries > 128:
                    raise ValueError('Shell pressure closure: joint cap search exceeded safe budget')
                try:
                    return close_remaining(index+1,[*caps,_oriented_cap(candidate,target)])
                except ValueError:
                    continue
            raise ValueError('Shell pressure closure: no valid nonintersecting, outward, closed cap using only original rim vertices')
        if not groups:
            raise ValueError('Shell pressure closure: no valid boundary group')
        caps = close_remaining(0, [])
        bedges = np.asarray([(a,b) if sign else (b,a) for (a,b),sign in sorted(rim.items())],dtype=np.int64)
        if not np.isin(caps,np.unique(bedges)).all():
            raise ValueError('Shell pressure closure: cap invented a non-boundary vertex')
        records.append(dict(shell_rows=rows, slot_ids=slots, triangles=caps,
                            boundary_edges=bedges, owner_shell_row=int(rows[0])))
    return records
