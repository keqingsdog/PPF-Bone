"""Exact start-frame overlap exemption for same-armature MMD bone proxies.

Runs inside ``prepare_transport_bones()`` (while ``evaluate_at_start_frame``
is active) when ``state.mmd_exempt_initial_overlap`` is enabled. Pairs that
already intersect or lie closer than ``contact_offset_a + contact_offset_b``
at the start frame are merged as a final exclusion overlay into
``result["cross_link_collision_pairs_v1"]`` without modifying
``collision_filter_v1`` or any 16-layer collision group settings.
"""
from __future__ import annotations

import time
import uuid

import numpy as np
from mathutils import Vector  # pyright: ignore
from mathutils.bvhtree import BVHTree  # pyright: ignore

from ...models.console import console
from ...models.groups import get_group_by_uuid, iterate_object_groups
from ...models.intersection_allowances import (
    INTER_GROUP_ALLOWANCE,
    INTER_OBJECT_ALLOWANCE,
    allowed_object_uuids,
)
from ..numpy_mesh_utils import loop_triangle_indices
from ..pc2 import display_only_modifier_names
from ..utils import eval_deform_local_positions
from ..uuid_registry import get_object_by_uuid

MAX_COLLISION_PAIRS = 65536
_DIST_EPS = 1e-6
_EDGE_BLOCK = 64
_BROADPHASE_BLOCK = 512
_WINDING_INSIDE_MIN = 0.75
_WINDING_OUTSIDE_MAX = 0.25
_WINDING_BOUNDARY_EPS = 1e-12


def _is_canonical_uuid(value) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = uuid.UUID(value)
    except (ValueError, TypeError, AttributeError):
        return False
    return str(parsed) == value and parsed.int != 0


def _pack_collision_filter(record) -> int:
    """Mirror ``Runtime/frontend/_collision_filter_.py`` and ``intersection.rs``."""
    if not record or not record.get("enabled"):
        return 0
    groups = int(record.get("groups", 0)) & 0xFFFF
    mask = int(record.get("mask", 0)) & 0xFFFF
    return (groups | (mask << 16)) or 0x00010000


def _admitted_mask_vector(packed_a: np.ndarray, packed_b: np.ndarray) -> np.ndarray:
    eff_a = np.where(packed_a == np.uint32(0), np.uint32(0xFFFFFFFF), packed_a)
    eff_b = np.where(packed_b == np.uint32(0), np.uint32(0xFFFFFFFF), packed_b)
    mask16 = np.uint32(0xFFFF)
    shift16 = np.uint32(16)
    return (
        ((eff_a & (eff_b >> shift16) & mask16) != np.uint32(0))
        & ((eff_b & (eff_a >> shift16) & mask16) != np.uint32(0))
    )


def _extract_proxy_geometry(context, proxy, group_type: str | None):
    mesh = proxy.data
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.polygons) == 0:
        return None
    tris = loop_triangle_indices(mesh)
    if len(tris) == 0:
        return None
    n_v = len(mesh.vertices)
    needs_eval = (
        getattr(mesh, "shape_keys", None) is not None
        or any(mod.show_viewport for mod in proxy.modifiers)
    )
    local_verts = None
    if needs_eval:
        exclude = display_only_modifier_names(proxy, group_type) if group_type else ()
        local_verts = eval_deform_local_positions(
            proxy, context, exclude_modifier_names=exclude
        )
    if local_verts is None:
        flat = np.empty(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", flat)
        local_verts = flat.reshape(n_v, 3)
    return local_verts.astype(np.float64, copy=False), tris


class _ProxyBody:
    __slots__ = (
        "body_uuid",
        "armature_uuid",
        "proxy_name",
        "group_uuid",
        "offset",
        "allow_inter_object",
        "allow_inter_group",
        "packed_filter",
        "world_verts",
        "tris",
        "raw_min",
        "raw_max",
        "_bvh",
        "_edges",
        "_edge_min",
        "_edge_max",
        "_sample_pts",
        "_sample_vecs",
        "_closed_oriented",
        "_probe_points",
    )

    def __init__(
        self,
        body_uuid: str,
        armature_uuid: str,
        proxy_name: str,
        group_uuid: str,
        offset: float,
        allow_inter_object: bool,
        allow_inter_group: bool,
        packed_filter: int,
        world_verts: np.ndarray,
        tris: np.ndarray,
    ):
        self.body_uuid = body_uuid
        self.armature_uuid = armature_uuid
        self.proxy_name = proxy_name
        self.group_uuid = group_uuid
        self.offset = offset
        self.allow_inter_object = allow_inter_object
        self.allow_inter_group = allow_inter_group
        self.packed_filter = packed_filter
        self.world_verts = world_verts
        self.tris = tris
        self.raw_min = world_verts.min(axis=0)
        self.raw_max = world_verts.max(axis=0)
        self._bvh = None
        self._edges = None
        self._edge_min = None
        self._edge_max = None
        self._sample_pts = None
        self._sample_vecs = None
        self._closed_oriented = None
        self._probe_points = None

    def is_closed_oriented(self) -> bool:
        """True iff every directed half-edge has an exact opposite half-edge and no degenerate triangles."""
        if self._closed_oriented is not None:
            return self._closed_oriented
        tris = self.tris
        if len(tris) < 4:
            self._closed_oriented = False
            return False
        v0 = self.world_verts[tris[:, 0]]
        v1 = self.world_verts[tris[:, 1]]
        v2 = self.world_verts[tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area2 = np.sum(cross * cross, axis=1)
        if np.any(~np.isfinite(area2)) or np.any(area2 <= 1e-24):
            self._closed_oriented = False
            return False
        e0 = tris[:, [0, 1]]
        e1 = tris[:, [1, 2]]
        e2 = tris[:, [2, 0]]
        directed = np.vstack((e0, e1, e2))
        if np.any(directed[:, 0] == directed[:, 1]):
            self._closed_oriented = False
            return False
        n_verts = int(len(self.world_verts))
        fwd = directed[:, 0].astype(np.int64) * n_verts + directed[:, 1].astype(np.int64)
        rev = directed[:, 1].astype(np.int64) * n_verts + directed[:, 0].astype(np.int64)
        fwd_sorted = np.sort(fwd)
        if np.any(fwd_sorted[1:] == fwd_sorted[:-1]):
            self._closed_oriented = False
            return False
        rev_sorted = np.sort(rev)
        self._closed_oriented = bool(np.array_equal(fwd_sorted, rev_sorted))
        return self._closed_oriented

    def probe_points(self) -> np.ndarray:
        """Deterministic, vertex-permutation-invariant probe points (one per connected component)."""
        if self._probe_points is not None:
            return self._probe_points
        verts = self.world_verts
        tris = self.tris
        n = len(verts)
        if n == 0:
            self._probe_points = np.empty((0, 3), dtype=np.float64)
            return self._probe_points
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a_idx, b_idx, c_idx in tris.tolist():
            ra, rb, rc = find(a_idx), find(b_idx), find(c_idx)
            if ra != rb:
                parent[rb] = ra
            ra = find(a_idx)
            if ra != rc:
                parent[rc] = ra

        comp_best: dict[int, tuple[tuple[float, float, float], np.ndarray]] = {}
        used = np.unique(tris.reshape(-1)).tolist()
        for idx in used:
            r = find(idx)
            pt = verts[idx]
            key = (float(pt[0]), float(pt[1]), float(pt[2]))
            prev = comp_best.get(r)
            if prev is None or key < prev[0]:
                comp_best[r] = (key, pt)
        pts = [v[1] for _, v in sorted(comp_best.items(), key=lambda kv: kv[1][0])]
        self._probe_points = np.stack(pts, axis=0) if pts else np.empty((0, 3), dtype=np.float64)
        return self._probe_points

    def bvh(self) -> BVHTree:
        if self._bvh is None:
            self._bvh = BVHTree.FromPolygons(
                self.world_verts.tolist(),
                self.tris.tolist(),
                all_triangles=True,
            )
        return self._bvh

    def _ensure_edges(self):
        if self._edges is not None:
            return
        t = self.tris
        raw_edges = np.concatenate(
            (t[:, (0, 1)], t[:, (1, 2)], t[:, (2, 0)]),
            axis=0,
        )
        # Canonicalize (lo, hi) and deduplicate undirected triangle edges.
        lo = np.minimum(raw_edges[:, 0], raw_edges[:, 1])
        hi = np.maximum(raw_edges[:, 0], raw_edges[:, 1])
        packed = (lo.astype(np.uint64) << np.uint64(32)) | hi.astype(np.uint64)
        uniq = np.unique(packed)
        e0 = (uniq >> np.uint64(32)).astype(np.int64)
        e1 = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int64)
        edges = np.stack((e0, e1), axis=1)
        p0 = self.world_verts[edges[:, 0]]
        p1 = self.world_verts[edges[:, 1]]
        self._edges = edges
        self._edge_min = np.minimum(p0, p1)
        self._edge_max = np.maximum(p0, p1)

    def sample_points(self) -> tuple[np.ndarray, list[Vector]]:
        """Vertices + unique edge midpoints + triangle centroids (lazily cached)."""
        if self._sample_pts is None:
            self._ensure_edges()
            verts = self.world_verts
            edge_mid = 0.5 * (verts[self._edges[:, 0]] + verts[self._edges[:, 1]])
            t = self.tris
            tri_center = (verts[t[:, 0]] + verts[t[:, 1]] + verts[t[:, 2]]) / 3.0
            pts = np.concatenate((verts, edge_mid, tri_center), axis=0)
            self._sample_pts = pts
            self._sample_vecs = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in pts]
        return self._sample_pts, self._sample_vecs


def _any_point_within(
    source: _ProxyBody,
    target: _ProxyBody,
    thresh: float,
) -> bool:
    """Return True if any sample point on ``source`` lies strictly within ``thresh`` of ``target``."""
    pts, vecs = source.sample_points()
    lo = target.raw_min - thresh
    hi = target.raw_max + thresh
    mask = (
        (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
        & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
        & (pts[:, 2] >= lo[2]) & (pts[:, 2] <= hi[2])
    )
    idxs = np.nonzero(mask)[0]
    if idxs.size == 0:
        return False
    bvh_t = target.bvh()
    for i in idxs.tolist():
        loc, _normal, _face_idx, dist = bvh_t.find_nearest(vecs[i], thresh)
        if loc is not None and dist < thresh:
            return True
    return False


def _any_edge_pair_within(
    a: _ProxyBody,
    b: _ProxyBody,
    thresh: float,
) -> bool:
    """Exact chunked segment-segment distance check for edges inside the inflated AABB overlap."""
    inter_min = np.maximum(a.raw_min, b.raw_min) - thresh
    inter_max = np.minimum(a.raw_max, b.raw_max) + thresh
    if np.any(inter_min > inter_max):
        return False
    a._ensure_edges()
    b._ensure_edges()
    ma = np.all((a._edge_max >= inter_min) & (a._edge_min <= inter_max), axis=1)
    mb = np.all((b._edge_max >= inter_min) & (b._edge_min <= inter_max), axis=1)
    ea = a._edges[ma]
    eb = b._edges[mb]
    na, nb = len(ea), len(eb)
    if na == 0 or nb == 0:
        return False

    thresh_sq = thresh * thresh
    eps = 1e-12
    a_p1_all = a.world_verts[ea[:, 0]]
    a_d1_all = a.world_verts[ea[:, 1]] - a_p1_all
    b_p2_all = b.world_verts[eb[:, 0]]
    b_d2_all = b.world_verts[eb[:, 1]] - b_p2_all

    for ia in range(0, na, _EDGE_BLOCK):
        p1 = a_p1_all[ia:ia + _EDGE_BLOCK, None, :]
        d1 = a_d1_all[ia:ia + _EDGE_BLOCK, None, :]
        aa = np.sum(d1 * d1, axis=-1)
        deg_a = aa <= eps
        safe_aa = np.where(~deg_a, aa, 1.0)
        for ib in range(0, nb, _EDGE_BLOCK):
            p2 = b_p2_all[None, ib:ib + _EDGE_BLOCK, :]
            d2 = b_d2_all[None, ib:ib + _EDGE_BLOCK, :]
            r = p1 - p2
            ee = np.sum(d2 * d2, axis=-1)
            ff = np.sum(d2 * r, axis=-1)
            cc = np.sum(d1 * r, axis=-1)
            bb = np.sum(d1 * d2, axis=-1)
            denom = aa * ee - bb * bb
            deg_b = ee <= eps
            safe_denom = np.where(denom > eps, denom, 1.0)
            s = np.where(
                (~deg_a) & (~deg_b) & (denom > eps),
                np.clip((bb * ff - cc * ee) / safe_denom, 0.0, 1.0),
                0.0,
            )
            safe_ee = np.where(~deg_b, ee, 1.0)
            t_nom = bb * s + ff

            t = np.where(deg_b, 0.0, t_nom / safe_ee)
            s = np.where((~deg_b) & (t < 0.0), np.where(deg_a, 0.0, np.clip(-cc / safe_aa, 0.0, 1.0)), s)
            t = np.where((~deg_b) & (t < 0.0), 0.0, t)
            s = np.where((~deg_b) & (t > 1.0), np.where(deg_a, 0.0, np.clip((bb - cc) / safe_aa, 0.0, 1.0)), s)
            t = np.where((~deg_b) & (t > 1.0), 1.0, t)

            t = np.where(deg_a & (~deg_b), np.clip(ff / safe_ee, 0.0, 1.0), t)
            s = np.where(deg_b & (~deg_a), np.clip(-cc / safe_aa, 0.0, 1.0), s)
            s = np.where(deg_a, 0.0, s)

            diff = r + s[..., None] * d1 - t[..., None] * d2
            dist_sq = np.sum(diff * diff, axis=-1)
            if bool(np.any(dist_sq < thresh_sq)):
                return True
    return False


def _winding_number_point(point: np.ndarray, target: _ProxyBody) -> float | None:
    """Exact 3D generalized winding number via Van Oosterom-Strackee solid angle.

    Returns ``None`` if the point lies on/within numerical degeneracy of a triangle
    or produces a non-finite result (caller conservatively preserves collision).
    """
    tris = target.tris
    verts = target.world_verts
    a = verts[tris[:, 0]] - point
    b = verts[tris[:, 1]] - point
    c = verts[tris[:, 2]] - point
    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    lc = np.linalg.norm(c, axis=1)
    if np.any(la <= _WINDING_BOUNDARY_EPS) or np.any(lb <= _WINDING_BOUNDARY_EPS) or np.any(lc <= _WINDING_BOUNDARY_EPS):
        return None
    ab = np.sum(a * b, axis=1)
    bc = np.sum(b * c, axis=1)
    ca = np.sum(c * a, axis=1)
    num = np.sum(a * np.cross(b, c), axis=1)
    den = la * lb * lc + ab * lc + bc * la + ca * lb
    if np.any((np.abs(num) <= _WINDING_BOUNDARY_EPS) & (den <= _WINDING_BOUNDARY_EPS)):
        return None
    omega = 2.0 * np.arctan2(num, den)
    w = float(np.sum(omega) / (4.0 * np.pi))
    if not np.isfinite(w):
        return None
    return w


def _point_inside_bvh(point: np.ndarray, target: _ProxyBody, *, uncertain_out: list | None = None) -> bool:
    """Exact solid-angle containment test for a closed, consistently oriented mesh.

    For non-closed, non-manifold, inconsistently oriented, or numerically degenerate
    meshes, conservatively returns ``False`` (preserves collision) and records the
    mesh in ``uncertain_out`` when provided.
    """
    lo = target.raw_min
    hi = target.raw_max
    if (
        point[0] < lo[0] or point[0] > hi[0]
        or point[1] < lo[1] or point[1] > hi[1]
        or point[2] < lo[2] or point[2] > hi[2]
    ):
        return False
    if not target.is_closed_oriented():
        if uncertain_out is not None:
            uncertain_out.append((target.proxy_name, "non_closed_or_unoriented"))
        return False
    w = _winding_number_point(point, target)
    if w is None:
        if uncertain_out is not None:
            uncertain_out.append((target.proxy_name, "degenerate_boundary_query"))
        return False
    aw = abs(w)
    if aw >= _WINDING_INSIDE_MIN:
        return True
    if aw <= _WINDING_OUTSIDE_MAX:
        return False
    if uncertain_out is not None:
        uncertain_out.append((target.proxy_name, f"ambiguous_winding={w:.4f}"))
    return False


def _body_contained_in(inner: _ProxyBody, outer: _ProxyBody, *, uncertain_out: list | None = None) -> bool:
    """True iff any connected component of ``inner`` lies strictly inside ``outer``."""
    probes = inner.probe_points()
    for i in range(len(probes)):
        if _point_inside_bvh(probes[i], outer, uncertain_out=uncertain_out):
            return True
    return False


def _pair_overlaps(a: _ProxyBody, b: _ProxyBody, *, uncertain_out: list | None = None) -> bool:
    thresh = a.offset + b.offset + _DIST_EPS
    if (
        a.raw_min[0] - thresh > b.raw_max[0]
        or b.raw_min[0] - thresh > a.raw_max[0]
        or a.raw_min[1] - thresh > b.raw_max[1]
        or b.raw_min[1] - thresh > a.raw_max[1]
        or a.raw_min[2] - thresh > b.raw_max[2]
        or b.raw_min[2] - thresh > a.raw_max[2]
    ):
        return False
    # 1. Exact triangle-triangle intersection
    if a.bvh().overlap(b.bvh()):
        return True
    # 2. contact_offset proximity check (vertices + edge midpoints + face centroids, then edge-edge)
    if thresh > 0.0:
        if _any_point_within(a, b, thresh) or _any_point_within(b, a, thresh):
            return True
        if _any_edge_pair_within(a, b, thresh):
            return True
    # 3. Full containment (one closed body strictly inside the other, permutation-invariant)
    if (
        _body_contained_in(a, b, uncertain_out=uncertain_out)
        or _body_contained_in(b, a, uncertain_out=uncertain_out)
    ):
        return True
    return False


def _broadphase_candidates(bodies: list[_ProxyBody]):
    """Yield (i, j) with i < j passing inflated AABB overlap AND Layer 1 filter."""
    n = len(bodies)
    if n < 2:
        return
    pad = np.array([b.offset + _DIST_EPS for b in bodies], dtype=np.float64)[:, None]
    aabb_min = np.stack([b.raw_min for b in bodies], axis=0) - pad
    aabb_max = np.stack([b.raw_max for b in bodies], axis=0) + pad
    packed = np.array([b.packed_filter for b in bodies], dtype=np.uint32)

    for start in range(0, n - 1, _BROADPHASE_BLOCK):
        end = min(start + _BROADPHASE_BLOCK, n - 1)
        min_i = aabb_min[start:end]
        max_i = aabb_max[start:end]
        min_j = aabb_min[start:]
        max_j = aabb_max[start:]
        overlap = (
            (min_i[:, 0:1] <= max_j[None, :, 0])
            & (min_j[None, :, 0] <= max_i[:, 0:1])
            & (min_i[:, 1:2] <= max_j[None, :, 1])
            & (min_j[None, :, 1] <= max_i[:, 1:2])
            & (min_i[:, 2:3] <= max_j[None, :, 2])
            & (min_j[None, :, 2] <= max_i[:, 2:3])
        )
        # Keep only strict upper triangle (global i < global j).
        ii_local, jj_local = np.nonzero(overlap)
        if ii_local.size == 0:
            continue
        ii = ii_local + start
        jj = jj_local + start
        upper = ii < jj
        if not np.any(upper):
            continue
        ii = ii[upper]
        jj = jj[upper]
        # Layer 1 pruning: 16-layer symmetric collision group filter.
        keep = _admitted_mask_vector(packed[ii], packed[jj])
        if not np.any(keep):
            continue
        for i_idx, j_idx in zip(ii[keep].tolist(), jj[keep].tolist()):
            yield i_idx, j_idx


def apply_mmd_initial_overlap_exemptions(context, state, result, bone_index):
    """Detect start-frame overlapping same-armature MMD proxy pairs and merge exclusions."""
    bindings = result.get("bindings")
    if not bindings:
        return None
    t0 = time.perf_counter()

    scene = context.scene
    world_scaling = float(getattr(state, "world_scaling", 1.0))
    from .mesh import use_object_contact_lengths
    from .params import group_contact_lengths
    from .proxy_start import projection_lookup
    projected_proxy = projection_lookup(scene)

    filter_objects = (result.get("collision_filter_v1") or {}).get("objects") or {}

    # Seed existing exclusions from cross-link exclusions and collide_connected=False pairs.
    existing_pairs = set()
    for pair in result.get("cross_link_collision_pairs_v1") or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = pair
            if _is_canonical_uuid(a) and _is_canonical_uuid(b) and a != b:
                existing_pairs.add((a, b) if a < b else (b, a))
    excluded_pairs = set(existing_pairs)

    groups_by_uuid = {}
    for group in iterate_object_groups(scene):
        groups_by_uuid.setdefault(group.uuid, group)
    group_cache = {}
    bodies_by_arm: dict[str, list[_ProxyBody]] = {}
    name_by_uuid: dict[str, str] = {}

    for row in bindings:
        if row.get("enabled") is not True:
            continue
        body_uuid = row.get("body_uuid")
        arm_uuid = row.get("armature_uuid")
        if not _is_canonical_uuid(body_uuid) or not _is_canonical_uuid(arm_uuid):
            continue

        # Layer 2 seed: adjacent bone with collide_connected disabled.
        parent_body = row.get("parent_body_uuid")
        physics = row.get("physics") or {}
        if (
            parent_body not in (None, "WORLD")
            and _is_canonical_uuid(parent_body)
            and parent_body != body_uuid
            and physics.get("collide_connected") is False
        ):
            excluded_pairs.add(
                (parent_body, body_uuid) if parent_body < body_uuid else (body_uuid, parent_body)
            )

        bone = bone_index.get(arm_uuid, {}).get(row.get("bone_uuid"))
        proxy = get_object_by_uuid(body_uuid)
        if proxy is None and bone is not None:
            proxy = bone.s1_bone_physics.proxy
        if proxy is None:
            continue

        is_mmd = (
            bool(proxy.get("s1_mmd_source"))
            or bool(proxy.get("s1_mmd_source_object"))
            or (bone is not None and bone.s1_bone_physics.joint_control_mode == "MMD")
        )
        if not is_mmd or proxy.type != "MESH":
            continue

        group_uuid = row.get("group_uuid") or ""
        group = groups_by_uuid.get(group_uuid) if group_uuid else None
        cache_key = (group_uuid, body_uuid if group is not None and use_object_contact_lengths(group) else None)
        if cache_key not in group_cache:
            if group is not None:
                _gap, offset = group_contact_lengths(
                    group, world_scaling, projected_proxy=projected_proxy, obj=proxy,
                )
                group_cache[cache_key] = (
                    group.object_type,
                    max(0.0, float(offset)),
                    allowed_object_uuids(group, INTER_OBJECT_ALLOWANCE),
                    allowed_object_uuids(group, INTER_GROUP_ALLOWANCE),
                )
            else:
                group_cache[cache_key] = (None, 0.0, set(), set())

        group_type, offset, allow_inter_obj, allow_inter_grp = group_cache[cache_key]
        geom = _extract_proxy_geometry(context, proxy, group_type)
        if geom is None:
            continue
        local_verts, tris = geom
        mat = np.asarray(row["proxy_world_matrix_blender"], dtype=np.float64)
        world_verts = local_verts @ mat[:3, :3].T + mat[:3, 3]
        packed_filter = _pack_collision_filter(filter_objects.get(body_uuid))

        entry = _ProxyBody(
            body_uuid=body_uuid,
            armature_uuid=arm_uuid,
            proxy_name=proxy.name,
            group_uuid=group_uuid,
            offset=offset,
            allow_inter_object=body_uuid in allow_inter_obj,
            allow_inter_group=body_uuid in allow_inter_grp,
            packed_filter=packed_filter,
            world_verts=world_verts,
            tris=tris,
        )
        bodies_by_arm.setdefault(arm_uuid, []).append(entry)
        name_by_uuid[body_uuid] = proxy.name

    new_pairs = set()
    uncertain_notes = []
    for bodies in bodies_by_arm.values():
        if len(bodies) < 2:
            continue
        for i, j in _broadphase_candidates(bodies):
            a = bodies[i]
            b = bodies[j]
            key = (a.body_uuid, b.body_uuid) if a.body_uuid < b.body_uuid else (b.body_uuid, a.body_uuid)
            # Layer 2 pruning: adjacent disabled + cross-link / existing exclusions.
            if key in excluded_pairs or key in new_pairs:
                continue
            # Layer 3 pruning: existing object/group-level intersection allowances.
            if a.allow_inter_object and b.allow_inter_object:
                continue
            if (
                a.group_uuid != b.group_uuid
                and a.allow_inter_group
                and b.allow_inter_group
            ):
                continue
            if _pair_overlaps(a, b, uncertain_out=uncertain_notes):
                new_pairs.add(key)

    if uncertain_notes:
        unique_uncertain = sorted(set(uncertain_notes))
        sample_u = ", ".join(f"{name}({why})" for name, why in unique_uncertain[:5])
        console.write(
            f"[MMD Overlap Exempt] 检测到 {len(unique_uncertain)} 处非闭合/退化包含判定，"
            f"已保守保留碰撞保护。示例: {sample_u}"
        )

    if not new_pairs:
        return None

    merged = sorted(existing_pairs | new_pairs)
    if len(merged) > MAX_COLLISION_PAIRS:
        raise ValueError(
            f"MMD 初始重叠豁免后碰撞排除对数 ({len(merged)}) 超过协议上限 {MAX_COLLISION_PAIRS}"
        )
    result["cross_link_collision_pairs_v1"] = [[a, b] for a, b in merged]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    sample = sorted(new_pairs)[:5]
    sample_text = ", ".join(
        f"({name_by_uuid.get(a, a[:8])} ↔ {name_by_uuid.get(b, b[:8])})"
        for a, b in sample
    )
    console.write(
        f"[MMD Overlap Exempt] 已豁免 {len(new_pairs)} 对起始帧重叠/过近刚体"
        f"（合计排除 {len(merged)} 对，耗时 {elapsed_ms:.1f} ms）。"
        f"示例: {sample_text}"
    )
    return result["cross_link_collision_pairs_v1"]
