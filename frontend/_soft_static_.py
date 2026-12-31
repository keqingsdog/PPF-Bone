"""Painted Static guidance weights for the existing quasistatic pull objective."""

import numpy as np


def painted_pins(document, stiffness, vertices, faces, name):
    """Return hard indices, soft indices, and a positive per-soft-vertex k."""
    weights, hard, soft = _painted_weights(document, len(vertices), name)
    if not len(soft):
        return hard, soft, np.empty(0, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        # Interpolate compliance from zero (hard) to 1/k (fully painted).
        values = stiffness / weights[soft]
        if document["area_weighted"]:
            area = _lumped_vertex_area(vertices, faces, name)
            positive_area = area > 0.0
            if not positive_area.any() or np.any(~positive_area[soft]):
                raise ValueError(f"STATIC '{name}' has a painted vertex with zero rest area.")
            # Retain the reference slider's per-vertex units. This is a
            # relative distribution within one mesh, sensitive to resolution.
            values *= area[soft] / np.mean(area[positive_area])
        values = values.astype(np.float32)
    if not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError(f"STATIC '{name}' painted stiffness is outside the positive float32 range.")
    return hard, soft, values


def loki_pins(document, local_vertices, faces, world_transform, name):
    """Return hard indices, soft indices, and a positive per-vertex mass in kg."""
    weights, hard, soft = _painted_weights(document, len(local_vertices), name)
    if document["area_weighted"]:
        raise ValueError(f"STATIC '{name}' cannot combine Loki density and relative vertex area.")
    density = document.get("loki_surface_density_kg_m2")
    if type(density) not in (int, float) or not np.isfinite(density) or density <= 0.0:
        raise ValueError(f"STATIC '{name}' Loki surface density must be finite and positive (kg/m²).")
    if not len(soft):
        return hard, soft, np.empty(0, dtype=np.float32)
    linear = None
    if world_transform is not None:
        transform = np.asarray(world_transform, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError(f"STATIC '{name}' has an invalid initial world transform.")
        linear = transform[:3, :3]
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        area = _lumped_vertex_area(local_vertices, faces, name, linear)
        if np.any(area[soft] <= 0.0):
            raise ValueError(f"STATIC '{name}' has a painted vertex with zero world rest area.")
        masses = (density * area[soft] / weights[soft]).astype(np.float32)
    if not np.isfinite(masses).all() or np.any(masses <= 0.0):
        raise ValueError(f"STATIC '{name}' Loki vertex mass is outside the positive float32 range.")
    return hard, soft, masses


def _painted_weights(document, vertex_count, name):
    if not isinstance(document, dict) or type(document.get("area_weighted")) is not bool:
        raise ValueError(f"STATIC '{name}' has an invalid compliance map.")
    weights = np.asarray(document.get("weights"), dtype=np.float64)
    if (weights.shape != (vertex_count,) or not np.isfinite(weights).all()
            or np.any((weights < 0.0) | (weights > 1.0))):
        raise ValueError(f"STATIC '{name}' needs one compliance weight in [0, 1] per vertex.")
    return weights, np.flatnonzero(weights == 0.0), np.flatnonzero(weights > 0.0)


def _lumped_vertex_area(vertices, faces, name, linear=None):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if (
        faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer)
        or np.any(faces < 0) or np.any(faces >= len(vertices))
    ):
        raise ValueError(f"STATIC '{name}' has invalid triangles for area weighting.")
    a, b, c = vertices[faces].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    if linear is not None:
        # Map the edges rather than subtract two large world positions.
        ab, ac = ab @ linear.T, ac @ linear.T
    share = np.linalg.norm(np.cross(ab, ac), axis=1) / 6.0
    if not np.isfinite(share).all():
        raise ValueError(f"STATIC '{name}' has non-finite rest areas.")
    areas = np.zeros(len(vertices), dtype=np.float64)
    np.add.at(areas, faces.ravel(), np.repeat(share, 3))
    return areas
