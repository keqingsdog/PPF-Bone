"""Topology contract for mixed materials on a conforming tetrahedral mesh.

Labels are defined on cells and explicit shell faces, never guessed from
interpolated weights on the visible surface. The caller must classify/make
the conforming tet mesh before calling this module.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MixedRegionTopology:
    surface: np.ndarray
    elastic_tets: np.ndarray
    static_tets: np.ndarray
    static_vertices: np.ndarray
    shell_faces: np.ndarray
    shell_surface_rows: np.ndarray


def _elements(rows, width, n, label):
    r = np.asarray(rows)
    if not r.size:
        return np.empty((0, width), dtype=np.int64)
    if r.ndim != 2 or r.shape[1] != width or r.dtype.kind not in "iu":
        raise ValueError(f"{label}: expected {width} integer vertex IDs per row")
    if r.min() < 0 or r.max() >= n:
        raise ValueError(f"{label}: vertex ID outside the mesh")
    r = r.astype(np.int64)
    key = np.sort(r, axis=1)
    if np.any(np.diff(key, axis=1) == 0) or len(np.unique(key, axis=0)) != len(key):
        raise ValueError(f"{label}: repeated vertex or element")
    return r


def partition_mixed_regions(vertices, tetrahedra, static_cell_mask, shell_faces=(), fixed_surface_faces=(), fixed_surface_vertices=()):
    """Keep the one exterior, remove Static cells from elasticity, weld shared IDs.

    Appends true standalone shell triangles; if a shell face is an existing
    exterior face, it marks that collision row instead of duplicating it.
    """
    x = np.asarray(vertices, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("vertices: expected finite 3D positions")
    t = _elements(tetrahedra, 4, len(x), "tetrahedra")
    sh = _elements(shell_faces, 3, len(x), "shell faces")
    fixed_faces = _elements(fixed_surface_faces, 3, len(x), "fixed surface faces")
    fixed_ids = _elements(np.asarray(fixed_surface_vertices).reshape(-1,1), 1, len(x), "fixed surface vertices").ravel()
    mask = np.asarray(static_cell_mask)
    if mask.shape != (len(t),) or mask.dtype.kind not in "biu" or np.any((mask != 0) & (mask != 1)):
        raise ValueError("Static mask: expected one 0/1 label per tetrahedron")
    mask = mask.astype(bool)
    if len(t):
        delta = x[t[:,1:]] - x[t[:,:1]]
        det = np.linalg.det(delta)
        scale = np.linalg.norm(delta, axis=2).max(axis=1)
        if np.any(np.abs(det) <= 1e-12 * scale**3):
            raise ValueError("degenerate tetrahedron")
        neg = det < 0
        t[neg, 2:4] = t[neg, 2:4][:, ::-1]
    membrane = np.r_[sh,fixed_faces]
    if len(membrane):
        delta = x[membrane[:,1:]]-x[membrane[:,:1]]
        if np.any(np.linalg.norm(np.cross(delta[:,0],delta[:,1]),axis=1) <= 1e-12*np.max(np.linalg.norm(delta,axis=2),axis=1)**2):
            raise ValueError("degenerate Shell or Static collision face")
    incidence = {}
    for a,b,c,d in t:
        for row in ((b,c,d),(a,d,c),(a,b,d),(a,c,b)):
            incidence.setdefault(tuple(sorted(row)), []).append(row)
    if any(len(rows)>2 for rows in incidence.values()):
        raise ValueError("non-manifold tetrahedral interface")
    for rows in incidence.values():
        if len(rows)==2:
            a,b=rows
            # Positive tets consuming the same face must occupy opposite sides.
            if a in (b,b[1:]+b[:1],b[2:]+b[:2]):
                raise ValueError("相邻体单元位于共用面的同侧，静止网格已折叠")
    exterior = [rows[0] for rows in incidence.values() if len(rows) == 1]
    index = {tuple(sorted(row)): i for i,row in enumerate(exterior)}
    rows = []
    for face in sh:
        key = tuple(sorted(face))
        if key in incidence and len(incidence[key]) == 2:
            raise ValueError("interior cell face cannot be a collision Shell")
        if key not in index:
            index[key] = len(exterior)
            exterior.append(tuple(face))
        rows.append(index[key])
    pins = np.unique(np.r_[t[mask].ravel(),fixed_ids])
    for face in fixed_faces:
        key = tuple(sorted(face))
        if not np.isin(face,pins).all() or key in index or key in incidence:
            raise ValueError("fixed collision face must be an independent surface of pinned vertices")
        index[key] = len(exterior)
        exterior.append(tuple(face))

    if np.intersect1d(pins,np.unique(t[~mask])).size and len(t[~mask]) and np.isin(t[~mask],pins).all():
        raise ValueError("Static partition leaves no free Solid vertex")
    return MixedRegionTopology(
        np.asarray(exterior,dtype=np.int64).reshape(-1,3),
        t[~mask],t[mask],pins,sh,np.asarray(rows,dtype=np.int64)
    )
