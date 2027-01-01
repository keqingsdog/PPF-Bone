"""Per-element physical colors. No material, attribute, or viewport writes.

The existing physics overlay invokes this from POST_VIEW. Keep the geometry
pass independent of GPU resources so it also runs in headless Blender.
"""
from collections import OrderedDict
from colorsys import hsv_to_rgb
from functools import lru_cache
from time import monotonic
import bpy
from bpy.app.handlers import persistent
import numpy as np

# Same hue families as the original five group colors. Increase legibility
# on dark backgrounds and leave the rendered shading and selection visible.
PALETTE = {
    "SOLID":     ((.91, .095, .06, .44), "Solid 实体"),
    "SHELL":     ((.07, .83, .19, .42), "Shell 壳面"),
    "STATIC":    ((.055, .29, 1., .48), "Static 静态"),
    "PDRD":      ((.79, .065, .92, .44), "PDRD 刚体"),
    "ROD":       ((1., .82, .045, .94), "Rod 杆边"),
    "ANCHOR":    ((1., .27, .025, 1.), "Static 点与锚点"),
    "INTERFACE": ((.92, .96, 1., .84), "双区交界"),
    "CONFLICT":  ((1., .03, .15, .8), "互斥标记"),
}
# Keep all slot variants inside the parent material's hue family. Only these
# three roles have per-element material UIDs; old 0 tags use PALETTE verbatim.
_SLOT_HUES = {"SOLID": (-20., 22.), "SHELL": (84., 166.), "ROD": (36., 71.)}
_cache = OrderedDict()
_pending_edit = {}
_EDIT_REFRESH_SECONDS = 0.065
_failures = set()
_marker_shaders = {}
_face_shaders = {}


def legend_fields():
    """Read-only color swatches, not saved user colors or render materials."""
    def getter(key):
        def get_color(self):
            return PALETTE[key][0][:3]
        return get_color
    return {"legend_" + key.lower(): bpy.props.FloatVectorProperty(
        name=name, size=3, subtype="COLOR", min=0., max=1.,
        options={'SKIP_SAVE'}, get=getter(key))
        for key, (_, name) in PALETTE.items()}


def role(i):
    return f"Solid {i}" if i > 0 else f"Static {-i}" if i < 0 else "外部"


def active_sides(obj):
    if obj.mode != "EDIT":
        return None
    import bmesh
    bm = bmesh.from_edit_mesh(obj.data)
    f = bm.faces.active
    if f is None or f.hide:
        return None
    def value(name):
        layer = bm.faces.layers.int.get(name)
        return int(f[layer]) if layer is not None else 0
    return value("ppf_region_a"), value("ppf_region_b")


def draw_legend(box, context, group):
    from ..models.groups import get_addon_data
    from .integration import settings
    cfg = settings(context)
    region = box.box()
    on = group.show_overlay_color and not get_addon_data(context.scene).state.hide_overlay_colors
    region.label(text=("物体模式 · 分区物理色" if on else "物理色已隐藏"),
                 icon="HIDE_OFF" if on else "HIDE_ON")
    grid = region.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
    for key, (_, name) in PALETTE.items():
        row = grid.row(align=True)
        dot = row.row(align=True)
        dot.ui_units_x = 1.3
        dot.prop(cfg, "legend_" + key.lower(), text="")
        row.label(text=name)
    region.label(text="双区共面：分色并标白线；同类区看 A/B 编号")
    sides = active_sides(context.active_object)
    if sides is not None:
        region.label(text=f"活动面 A：{role(sides[0])}   B：{role(sides[1])}")


def draw_targets(context, state):
    """Use the same enabled group / member / global switches as ordinary tint."""
    from ..models.groups import iterate_active_object_groups, iterate_object_groups_unordered
    from ..core.uuid_registry import get_object_by_uuid
    if not state or getattr(state, "hide_overlay_colors", False):
        return
    viewport = getattr(context, "space_data", None)
    # Mixed faces draw in a dedicated overlay, not through Object Color.
    # Honor the current Solid viewport, while leaving its chosen base color alone.
    if (getattr(viewport, "type", None) != "VIEW_3D"
            or getattr(getattr(context, "area", None), "type", None) != "VIEW_3D"
            or getattr(getattr(context, "region", None), "type", None) != "WINDOW"
            or not viewport.overlay.show_overlays
            or viewport.shading.type != "SOLID"):
        return
    if not any(group.active and group.object_type == "MIXED" and group.show_overlay_color
               for group in iterate_object_groups_unordered(context.scene)):
        return
    active = context.active_object
    seen = set()
    for group in iterate_active_object_groups(context.scene):
        if group.object_type != "MIXED" or not group.show_overlay_color:
            continue
        for ref in group.assigned_objects:
            if not ref.included or not ref.uuid or ref.uuid in seen:
                continue
            seen.add(ref.uuid)
            try:
                src = get_object_by_uuid(ref.uuid)
            except (RuntimeError, ValueError):
                continue
            if not src or src.type != "MESH":
                continue
            # Don't tint twice when the source and a copied surface coincide.
            candidates = (src,)
            if getattr(active, "s1mix_source", None) == src and active.type == "MESH":
                candidates = (src, active) if src.mode == "EDIT" else (active, src)
            for obj in candidates:
                if obj.mode not in {"OBJECT", "EDIT"} or obj.hide_viewport:
                    continue
                if obj.visible_get(view_layer=context.view_layer, viewport=viewport):
                    yield obj
                    break


def _read(collection, field, count, dtype=np.int32):
    result = np.empty(count, dtype=dtype)
    if count:
        collection.foreach_get(field, result)
    return result


def _same_positions(a, b):
    n = len(a.vertices) * 3
    return len(a.vertices) == len(b.vertices) and np.array_equal(
        _read(a.vertices, "co", n, np.float32), _read(b.vertices, "co", n, np.float32))


def geometry(obj, mesh=None, *, selection=None, slots=None, verify_unchanged=False):
    """Return draw lists without touching the original mesh, even in Edit Mode."""
    if obj.mode != "EDIT":
        return _mesh_geometry(obj, mesh if mesh is not None else obj.data, False, selection, slots)
    import bmesh
    # Blender 4.3 exposes no BMFace/BMEdge.layers.bool. Object.to_mesh()
    # ALONE is a stale snapshot until leaving Edit Mode (even on evaluated
    # objects); a duplicate or deletion may have changed all indices. Use
    # its temporary non-Main storage ONLY, populated from a private copy of
    # the live BMesh. No update_from_editmode, edit flush, mode or ID changes.
    bm = bmesh.from_edit_mesh(obj.data)
    temp = obj.to_mesh()
    try:
        if (temp is None or temp == obj.data or temp.is_editmode or
                bpy.data.meshes.get(temp.name) == temp):
            raise RuntimeError("无法取得独立的编辑网格快照")
        copy = bm.copy()
        try:
            copy.to_mesh(temp)
        finally:
            copy.free()
        if mesh is not None and mesh != obj.data:
            # Live BMesh owns all attributes, hiding and selection. Read
            # evaluated positions only while its index domain is identical.
            from .deformation import topology
            if topology(temp) != topology(mesh) or (verify_unchanged and not _same_positions(temp, mesh)):
                # Never paint stale evaluated topology or transfer labels across
                # an unclassified modifier that changes point positions.
                return np.empty((0, 3), np.float32), {}, {}, np.empty(0, np.int32)
            if not verify_unchanged:
                co = _read(mesh.vertices, "co", 3 * len(temp.vertices), np.float32)
                temp.vertices.foreach_set("co", co)
                temp.update()
                temp.calc_loop_triangles()
        return _mesh_geometry(obj, temp, True, selection, slots)
    finally:
        obj.to_mesh_clear()


def _mesh_geometry(obj, mesh, edit, selection, slots=None):
    nv, nf, ne = len(mesh.vertices), len(mesh.polygons), len(mesh.edges)
    def attr(name, domain="FACE", integer=False):
        item = mesh.attributes.get(name)
        dtype = np.int32 if integer else np.bool_
        expected = "INT" if integer else "BOOLEAN"
        n = nf if domain == "FACE" else ne
        if item is None or item.domain != domain or item.data_type != expected:
            return np.zeros(n, dtype=dtype)
        return _read(item.data, "value", n, dtype)
    coords = _read(mesh.vertices, "co", nv * 3, np.float32).reshape((-1, 3))
    triangles = mesh.loop_triangles
    nt = len(triangles)
    tri = _read(triangles, "vertices", nt * 3).reshape((-1, 3))
    ids = _read(triangles, "polygon_index", nt)
    a, b = attr("ppf_region_a", integer=True), attr("ppf_region_b", integer=True)
    shell = attr("ppf_shell")
    plate = attr("ppf_fixed_surface")
    rigid = attr("ppf_dynamic_rigid")
    rod = attr("ppf_rod", "EDGE")
    edges = None
    if edit:
        hidden_v = _read(mesh.vertices, "hide", nv, np.bool_)
        hidden_e = _read(mesh.edges, "hide", ne, np.bool_)
        hidden_f = _read(mesh.polygons, "hide", nf, np.bool_)
        edges = _read(mesh.edges, "vertices", 2 * ne).reshape((-1, 2))
        hidden_e |= hidden_v[edges].any(axis=1)
        if nf and hidden_e.any():
            loop_edges = _read(mesh.loops, "edge_index", len(mesh.loops))
            starts = _read(mesh.polygons, "loop_start", nf)
            hidden_f |= np.logical_or.reduceat(hidden_e[loop_edges], starts)
        visible = ~hidden_f[ids]
        tri, ids = tri[visible], ids[visible]
        rod &= ~hidden_e
        if selection is not None:
            selected = _read(mesh.polygons, "select", nf, np.bool_)[ids]
    # Compact per-face role numbers: 0 exterior, 1..4 physical faces,
    # 5 invalid overlap. A/B can both be Solid or both be Static.
    left = np.where(a > 0, 1, np.where(a < 0, 2, 0))
    right = np.where(b > 0, 1, np.where(b < 0, 2, 0))
    lone = (left == 0) & (right != 0)
    left[lone], right[lone] = right[lone], 0
    both = (left != 0) & (right != 0)
    conflict = ((plate & ((left != 0) | shell | rigid)) |
                (rigid & (shell | both)) | (both & (a == b)))
    for mask, number in ((shell, 3), (rigid, 4)):
        right[mask & (left != 0) & ~both] = number
        left[mask & (left == 0)] = number
    left[plate] = 2
    left[conflict], right[conflict] = 5, 0
    left, right = left[ids], right[ids]
    dual = right != 0
    split = tri[dual]
    # Split instead of tinting two coplanar triangles over one another.
    # Every dual face also has a white line, including same-type interfaces.
    line = np.empty((0, 2), dtype=np.int32)
    if len(split):
        midpoint = np.arange(nv, nv + len(split), dtype=np.int32)
        coords = np.concatenate((coords, (coords[split[:, 1]] + coords[split[:, 2]]) * .5))
        line = np.column_stack((split[:, 0], midpoint))
        first = np.column_stack((split[:, 0], split[:, 1], midpoint))
        second = np.column_stack((split[:, 0], midpoint, split[:, 2]))
    faces = {}
    for num, name in enumerate(("SOLID", "STATIC", "SHELL", "PDRD", "CONFLICT"), 1):
        own = (left == num) & ~dual
        parts = [tri[own]]
        if len(split):
            ls, rs = left[dual] == num, right[dual] == num
            parts.extend((first[ls], second[rs]))
        if any(len(p) for p in parts):
            faces[name] = np.concatenate(parts)
            if slots is not None:
                # Same masks and order as the emitted triangles, including
                # both halves of an old, explicitly layered interface.
                layer = None
                if name in _SLOT_HUES:
                    layer = attr("ppf_" + name.lower() + "_slot", integer=True)
                elif name == "STATIC":
                    # Legacy volumes and ordinary Static plates used to share
                    # one palette entry. Keep each user's new swatch separate.
                    src = getattr(obj, "s1mix_source", None) or obj
                    cfg = getattr(src, "s1mix_settings", None)
                    kinds = {s.kind: s.uid for s in getattr(cfg, "material_slots", ())}
                    if "STATIC_VOLUME" in kinds:
                        layer = np.where(plate, kinds.get("FIXED_FACE", 0), kinds["STATIC_VOLUME"])
                if layer is not None and layer.any():
                    uid = layer[ids]
                    tags = [uid[own]]
                    if len(split):
                        tags.extend((uid[dual][ls], uid[dual][rs]))
                    slots[name] = np.concatenate(tags)
            if edit and selection is not None:
                flags = [selected[own]]
                if len(split):
                    flags.extend((selected[dual][ls], selected[dual][rs]))
                selection[name] = np.concatenate(flags)
    segments = {}
    if len(line):
        segments["INTERFACE"] = line
        if slots is not None:
            slots["_split_triangles"] = split
        if edit and selection is not None:
            selection["INTERFACE"] = selected[dual]
    if rod.any():
        if edges is None:
            edges = _read(mesh.edges, "vertices", 2 * ne).reshape((-1, 2))
        segments["ROD"] = edges[rod]
        if slots is not None:
            layer = attr("ppf_rod_slot", "EDGE", integer=True)
            if layer.any():
                slots["ROD"] = layer[rod]
        if edit and selection is not None:
            selection["ROD"] = _read(mesh.edges, "select", ne, np.bool_)[rod]
    hard = np.zeros(nv, dtype=np.bool_)
    hard[tri[((a < 0) | (b < 0) | plate)[ids]].ravel()] = True
    body = np.unique(tri[rigid[ids]])
    static = obj.vertex_groups.get("PPF Static")
    # Explicit Static tags also pin ordinary Shell/Solid boundary points.
    # Show only the tagged skin, never infer or tint a volume center.
    anchors = body[hard[body]]
    if static is not None:
        explicit = np.fromiter((v.index for v in mesh.vertices
                                if any(g.group == static.index and g.weight >= .999 for g in v.groups)),
                               dtype=np.int32)
        anchors = np.union1d(anchors, explicit)
    if edit:
        anchors = anchors[~hidden_v[anchors]]
        if selection is not None:
            selection["ANCHOR"] = _read(mesh.vertices, "select", nv, np.bool_)[anchors]
    return coords, faces, segments, anchors


# A maximum of eight 24-bit window-depth increments in a conventional
# [-w,+w] clip volume, vanishing at the near plane. This is deliberately
# NOT a translation along a world normal or a disabled depth test.
_DEPTH_BIAS = 8.0 / (1 << 24)


def overlay_projection(projection):
    # z' = z - epsilon (z + w). Keep x, y and w exactly; perspective and
    # orthographic cameras behave identically in normalized depth.
    out = projection.copy()
    for i in range(4):
        out[2][i] = projection[2][i] - _DEPTH_BIAS * (projection[2][i] + projection[3][i])
    return out


_FACE_VERTEX = """
    void main() {
        vec3 worldPos = (ppf.model * vec4(pos, 1.0)).xyz;
        gl_Position = ppf.proj * (ppf.view * vec4(worldPos, 1.0));
"""
_FACE_FRAGMENT = "void main() { fragColor = color; }"
_SPLIT_VERTEX = "side = splitSide;"
_SPLIT_FRAGMENT = """
    void main() {
        if ((side.x < 0.0) != (side.y > 0.5)) discard;
        fragColor = color;
    }
"""


def _face_shader(window, split):
    """Match Workbench's model -> view -> projection order, not a CPU-folded MVP."""
    import gpu
    key = (window, split)
    if key not in _face_shaders:
        try:
            info = gpu.types.GPUShaderCreateInfo()
            info.vertex_in(0, 'VEC3', 'pos')
            info.typedef_source("struct PPFTransform { mat4 model; mat4 view; mat4 proj; };")
            info.uniform_buf(0, 'PPFTransform', 'ppf')
            info.push_constant('VEC4', 'color')
            if split:
                info.vertex_in(1, 'VEC2', 'splitSide')
                varying = gpu.types.GPUStageInterfaceInfo("ppf_iface")
                varying.smooth('VEC2', 'side')
                info.vertex_out(varying)
            info.vertex_source(_FACE_VERTEX + (_SPLIT_VERTEX if split else "") + "}")
            info.fragment_out(0, 'VEC4', 'fragColor')
            info.fragment_source(_SPLIT_FRAGMENT if split else _FACE_FRAGMENT)
            shader = gpu.shader.create_from_info(info)
            transform = gpu.types.GPUUniformBuf(np.zeros(48, dtype=np.float32))
        except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
            print("PPF 随心配：当前后端不支持贴面着色，使用原预览", exc)
            shader, transform = gpu.shader.from_builtin("UNIFORM_COLOR"), None
        _face_shaders[key] = shader, transform
    return _face_shaders[key]


def _split_attributes(coords, indices, original):
    # A legacy dual face is stored as [a,b,m] / [a,m,c]. Rasterize [a,b,c]
    # twice instead: identical depth planes and complementary fragment masks.
    # sign = weight(b) - weight(c), second half owns strictly negative values.
    base = len(coords) - len(original)
    left, right = indices[:, 2] >= base, indices[:, 1] >= base
    both = left | right
    tri = indices.copy()
    tri[left] = original[indices[left, 2] - base]
    tri[right] = original[indices[right, 1] - base]
    side = np.zeros((len(tri), 3, 2), np.float32)
    side[both, :, 0] = (0., 1., -1.)
    side[right, :, 1] = 1.
    return {"pos": coords[tri.ravel()], "splitSide": side.reshape(-1, 2)}


def _marker_shader(window):
    """A screen-space diamond avoids modifying the write-only GL point-size state."""
    import gpu
    if window not in _marker_shaders:
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC3', 'pos')
        info.vertex_in(1, 'VEC2', 'corner')
        info.push_constant('MAT4', 'mvp')
        info.push_constant('VEC2', 'radiusNDC')
        info.push_constant('VEC4', 'color')
        info.vertex_source("""
            void main() {
                vec4 clip = mvp * vec4(pos, 1.0);
                clip.xy += radiusNDC * corner * clip.w;
                gl_Position = clip;
            }
        """)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.fragment_source("void main() { fragColor = color; }")
        _marker_shaders[window] = gpu.shader.create_from_info(info)
    return _marker_shaders[window]


def _groups(name, elements, selection):
    flags = selection.get(name)
    if flags is None:
        yield elements, False
    else:
        for selected, mask in ((False, ~flags), (True, flags)):
            if mask.any():
                yield elements[mask], selected


@lru_cache(maxsize=512)
def _slot_color(name, uid):
    base = PALETTE[name][0]
    if uid <= 0 or name not in _SLOT_HUES:
        return base
    # Three independent rotations. Odd strides retain all 31 UID bits before
    # conversion to HSV. Initial phases separate ordinary adjacent IDs and the
    # legacy swatch. Never use collection order, names, a PRNG or a slot count.
    def phase(stride, offset):
        return ((uid * stride + offset) & 0xffffffff) / 2**32

    low, high = _SLOT_HUES[name]
    hue = low + (high - low) * phase(0x473CB123, 0x64CEA673)
    sat = .655 + .345 * phase(0x5954BCEF, 0xC2BD5025)
    value = .43 + .57 * phase(0x6C1848AF, 0x0A525ED3)
    return (*hsv_to_rgb(hue % 360. / 360., sat, value), base[3])


_ROLE = {"RIGID": "PDRD", "FIXED_FACE": "STATIC", "STATIC_VOLUME": "STATIC"}


def preview_rgb(slot):
    rgb = slot.get("preview_rgb")
    if rgb is not None and len(rgb) == 3:
        return tuple(rgb)
    name = _ROLE.get(slot.kind, slot.kind)
    if name not in PALETTE:
        return PALETTE["ANCHOR"][0][:3]
    return _slot_color(name, 0 if slot.legacy_defaults else slot.uid)[:3]


def _overrides(obj):
    # Read at draw time, not when geometry batches are cached. A picker edit
    # never rebuilds GPU geometry. ID 0 belongs to the first slot of the type.
    colors, seen = {}, set()
    src = getattr(obj, "s1mix_source", None) or obj
    for slot in src.s1mix_settings.material_slots:
        if slot.kind in {"STATIC", "FIXED"}:
            continue
        name = _ROLE.get(slot.kind, slot.kind)
        if "preview_rgb" in slot:
            colors[name, slot.uid] = preview_rgb(slot)
            if name not in seen and slot.kind != "STATIC_VOLUME":
                colors[name, 0] = colors[name, slot.uid]
        if slot.kind != "STATIC_VOLUME":
            seen.add(name)
    return colors


def _color(name, edit, selected, uid=0, overrides=None):
    r, g, b, a = _slot_color(name, int(uid))
    if overrides:
        r, g, b = overrides.get((name, int(uid)), (r, g, b))
    if edit:
        # Preserve native edit highlights and wire edges, including select-all.
        a *= (.44 if selected else .74)
    return r, g, b, a


def _tint_groups(name, elements, selection, slots):
    """Group by stable UID and selection in a single pass over sorted keys."""
    layer = slots.get(name)
    if layer is None or not len(layer) or layer.min() == layer.max():
        uid = int(layer[0]) if layer is not None and len(layer) else 0
        for indices, selected in _groups(name, elements, selection):
            yield ((name, uid) if uid > 0 else name), indices, selected
        return
    # A negative or missing value is not an authored positive UID.
    keys = np.maximum(layer, 0).astype(np.int64) << 1
    if name in selection:
        keys |= selection[name]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    boundaries = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start == end:
            continue
        rows = order[start:end]
        key = int(keys[start])
        uid = key >> 1
        yield ((name, uid) if uid else name), elements[rows], bool(key & 1)


def _replay_layer(obj):
    """Cheap classification for the cache stamp. Check ownership on rebuild."""
    if len(obj.modifiers) == 1:
        from ..core import pc2
        m = obj.modifiers[0]
        if (m.name == pc2.MODIFIER_NAME and m.type == "MESH_CACHE"
                and m.cache_format == "PC2" and m.filepath):
            if m.show_viewport:
                return m
            # Bake All keeps this disabled modifier for Restore. In that
            # case Blender evaluates the absolute keys, not the PC2 file.
            keys = obj.data.shape_keys
            if (not m.show_render and keys and not keys.use_relative
                    and len(keys.key_blocks) > 1
                    and keys.key_blocks[1].name.startswith("ContactSolverBake_")):
                return m
    return None


def _retained_bake(obj, scene, mod):
    # After Save As the *disabled* cache can still reference the original
    # .blend's directory. Only accept the exact modifier saved by Bake All.
    from ..core import full_bake_restore as full, single_bake_restore as single
    try:
        for row in scene.get(full.KEY, {}).get("items", ()):
            if row.get("obj") == obj and row.get("data") == obj.data:
                signatures = row.get("mod_signatures", ())
                return bool(row.get("cache_path") and len(signatures) == 1
                            and single._modifier_matches(mod, signatures[0], row["cache_path"]))
    except (AttributeError, ReferenceError, ValueError, TypeError, KeyError):
        pass  # Malformed or stale recovery data is never a display credential.
    return False


def _display_mesh(obj, context):
    """Use Blender's displayed, evaluated positions on a proved source domain."""
    mesh = obj.data
    if not obj.modifiers and not mesh.shape_keys:
        return mesh, False
    from .deformation import require_stable, topology
    verify_unchanged = False
    try:
        require_stable(obj)
    except ValueError:
        mod = _replay_layer(obj)
        if mod is None or mod.show_viewport or not _retained_bake(obj, context.scene, mod):
            # The capture/export guard remains strict. Overlay only: a
            # modifier such as Smooth by Angle can be accepted at draw time
            # if its output proves identical geometry, not by modifier name.
            verify_unchanged = True
    eval_obj = obj.evaluated_get(context.evaluated_depsgraph_get())
    evaluated = eval_obj.data
    if obj.mode == "EDIT" and evaluated.is_editmode and not len(evaluated.vertices):
        # Some Blender builds lazily expose empty evaluated mesh arrays for
        # an edit cage until its tessellation has actually been read. Never
        # leave a temporary mesh outstanding across the later BMesh copy.
        temp = eval_obj.to_mesh()
        try:
            if temp is None or not len(temp.vertices):
                return (None, True) if verify_unchanged else (mesh, False)
        finally:
            eval_obj.to_mesh_clear()
        evaluated = eval_obj.data
    # Edit topology is validated against the live, private BMesh in geometry().
    if obj.mode != "EDIT":
        if topology(mesh) != topology(evaluated):
            return None, verify_unchanged
        if verify_unchanged:
            # The author labels live on the input mesh, even if a visual
            # modifier removes attributes without changing the geometry.
            return (mesh if _same_positions(mesh, evaluated) else None), True
    return evaluated, verify_unchanged


def _make_batches(obj, context):
    import gpu
    from gpu_extras.batch import batch_for_shader
    mesh, verify_unchanged = _display_mesh(obj, context)
    if mesh is None:
        return []
    selection, slots = {}, {}
    coords, faces, segments, anchors = geometry(
        obj, mesh, selection=selection, slots=slots, verify_unchanged=verify_unchanged)
    result = []

    def submit(shader, mode, geometry_by_role, original=None):
        for name, rows in geometry_by_role.items():
            for token, indices, selected in _tint_groups(name, rows, selection, slots):
                # Don't upload an entire character's positions once for each
                # tiny patch. Total position count is bounded by drawn corners.
                if original is not None:
                    batch = batch_for_shader(shader, mode, _split_attributes(coords, indices, original))
                elif indices.size < len(coords):
                    batch = batch_for_shader(shader, mode, {"pos": coords[indices.ravel()]})
                else:
                    batch = batch_for_shader(shader, mode, {"pos": coords}, indices=indices)
                result.append((token, shader, batch, selected))

    if faces:
        window = context.window.as_pointer() if context.window else 0
        shader, transform = _face_shader(window, "INTERFACE" in segments)
        submit(shader, "TRIS", faces, slots.get("_split_triangles") if transform is not None else None)
    if segments:
        submit(gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR"), "LINES", segments)
    if len(anchors):
        marker = _marker_shader(context.window.as_pointer() if context.window else 0)
        unit = np.asarray(((-1,0), (0,-1), (1,0), (-1,0), (1,0), (0,1)), dtype=np.float32)
        for ids, selected in _groups("ANCHOR", anchors, selection):
            attrs = {"pos": np.repeat(coords[ids], 6, axis=0),
                     "corner": np.tile(unit, (len(ids), 1))}
            result.append(("ANCHOR", marker, batch_for_shader(marker, "TRIS", attrs), selected))
    return result


def _sample_stamp(obj, context):
    # Blender 4.3 can advance MESH_CACHE without any geometry update in the
    # depsgraph callback. Never show frame N's rest/previous tint on frame N+1.
    layer = _replay_layer(obj)
    if layer is not None:
        return (context.scene.frame_current_final, layer.filepath,
                None if layer.show_viewport else context.scene.as_pointer())
    if obj.modifiers or obj.data.shape_keys:
        return context.scene.frame_current_final
    return None


def _batches(obj, context):
    w = context.window
    key = (obj.as_pointer(), obj.data.as_pointer(), w.as_pointer() if w else 0, obj.mode)
    stamp = _sample_stamp(obj, context)
    cached = _cache.get(key)
    # Selection-only edit notifications can arrive in bursts. Keep the
    # existing GPU batch until the short coalescing window ends. Real
    # topology/coordinate changes still drop the batch immediately.
    deadline = _pending_edit.get(key)
    refresh_due = deadline is not None and monotonic() >= deadline
    if cached is None or cached[0] != stamp or refresh_due:
        _pending_edit.pop(key, None)
        if cached is None and len(_cache) >= 24:
            evicted, _ = _cache.popitem(last=False)
            _pending_edit.pop(evicted, None)
        # A single replaceable entry, not 24 retained copies of a playing mesh.
        cached = _cache[key] = stamp, _make_batches(obj, context)
    _cache.move_to_end(key)
    return cached[1]


def draw_regions(context, state):
    """Only bias this overlay's projection. Restore both stacks on every exit."""
    import gpu
    for obj in draw_targets(context, state):
        before = gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get()
        try:
            batches = _batches(obj, context)
            if not batches:
                continue
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(False)
            edit = obj.mode == 'EDIT'
            overrides = _overrides(obj)
            window = context.window.as_pointer() if context.window else 0
            split = any(b[0] == "INTERFACE" for b in batches)
            face, transform = _face_shaders.get((window, split), (None, None))
            if transform is not None and any(b[1] is face for b in batches):
                # std140 matrices are column-major. Upload once per draw, not per slot.
                mats = (obj.matrix_world, gpu.matrix.get_model_view_matrix(), gpu.matrix.get_projection_matrix())
                transform.update(np.asarray(mats, dtype=np.float32).transpose(0, 2, 1).copy())
            with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
                gpu.matrix.load_projection_matrix(overlay_projection(gpu.matrix.get_projection_matrix()))
                gpu.matrix.multiply_matrix(obj.matrix_world)
                for token, shader, batch, selected in batches:
                    name, uid = token if isinstance(token, tuple) else (token, 0)
                    shader.bind()
                    shader.uniform_float("color", _color(name, edit, selected, uid, overrides))
                    if shader is face and transform is not None:
                        shader.uniform_block("ppf", transform)
                    elif name in {"INTERFACE", "ROD"}:
                        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
                        width = (3. if name == "ROD" else 1.8)
                        shader.uniform_float("lineWidth", width * (.75 if edit else 1.))
                    elif name == "ANCHOR":
                        w, h = gpu.state.viewport_get()[2:]
                        diameter = 7. if edit else 9.
                        shader.uniform_float("mvp", gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
                        shader.uniform_float("radiusNDC", (diameter / max(1,w), diameter / max(1,h)))
                    batch.draw(shader)
        except (RuntimeError, TypeError, ValueError, ReferenceError, AttributeError, IndexError) as exc:
            sig = (obj.name_full, str(exc))
            if sig not in _failures:
                _failures.add(sig)
                print("PPF 随心配：分区物理色显示失败", *sig)
        finally:
            gpu.state.depth_mask_set(before[2])
            gpu.state.depth_test_set(before[1])
            gpu.state.blend_set(before[0])


def _redraw_pending_edit():
    if not _pending_edit:
        return None
    now = monotonic()
    wait = min(_pending_edit.values()) - now
    if wait > 0:
        return wait
    # Only request a redraw: GPU batches must be built in POST_VIEW.
    # Evict due entries even for a currently hidden/closed viewport.
    for key, deadline in tuple(_pending_edit.items()):
        if deadline <= now:
            _cache.pop(key, None)
            _pending_edit.pop(key, None)
    from ..core.utils import redraw_all_windows
    redraw_all_windows("VIEW_3D")
    return max(.001, min(_pending_edit.values()) - monotonic()) if _pending_edit else None


@persistent
def _invalidate(scene, graph):
    from ..core.capture_origin import is_timeline_batch_active
    if is_timeline_batch_active():
        return
    if not _cache:
        return
    geometry, edit_only = set(), set()
    for update in graph.updates:
        if not isinstance(update.id, (bpy.types.Object, bpy.types.Mesh)):
            continue
        source = update.id.original
        if update.is_updated_geometry:
            geometry.add(source.as_pointer())
        elif isinstance(source, bpy.types.Mesh) and source.is_editmode:
            # Blender may report selection changes with every flag false.
            edit_only.add(source.as_pointer())
    if not geometry and not edit_only:
        return
    now = monotonic()
    for key in tuple(_cache):
        if key[0] in geometry or key[1] in geometry:
            _cache.pop(key, None)
            _pending_edit.pop(key, None)
        elif key[3] == "EDIT" and key[1] in edit_only:
            # Leading deadline: repeated redraw events cannot postpone
            # selection/visibility updates indefinitely.
            _pending_edit.setdefault(key, now + _EDIT_REFRESH_SECONDS)
    if _pending_edit and not bpy.app.timers.is_registered(_redraw_pending_edit):
        bpy.app.timers.register(_redraw_pending_edit, first_interval=_EDIT_REFRESH_SECONDS)


@persistent
def clear(*_):
    _cache.clear()
    _pending_edit.clear()
    if bpy.app.timers.is_registered(_redraw_pending_edit):
        bpy.app.timers.unregister(_redraw_pending_edit)
    _marker_shaders.clear()
    _face_shaders.clear()
    _failures.clear()


def _pairs():
    hooks = bpy.app.handlers
    return ((hooks.depsgraph_update_post, _invalidate),
            (hooks.undo_post, clear), (hooks.redo_post, clear), (hooks.load_pre, clear))


def register():
    for hooks, fn in _pairs():
        if fn not in hooks:
            hooks.append(fn)


def unregister():
    for hooks, fn in _pairs():
        if fn in hooks:
            hooks.remove(fn)
    clear()
