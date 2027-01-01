"""Fit PPF bone proxies to weighted source vertices."""
import math

import bpy
import numpy as np
from mathutils import Matrix
from ..i18n import register_class
from ..i18n.props import BoolProperty, FloatProperty
from .bone_proxy import selected_bones, update_proxies, box_geometry, capsule_geometry, sphere_geometry
from ..models.proxy_generation import effective_proxy_quality, effective_proxy_face_mode
from ..models.bone_bindings import bone_world_frame_scale
from .bone_weight_deform import deform_weight_contour
from .bone_weight_thickness import check_padded_clearance, pad_fitted_proxy
from .bone_weight_precision import MAX_SAMPLES, fit_height_envelope

_DEFAULT_PRECISE_STRENGTH = 1.0


def _initialize_inline_precision(wm, context):
    # Initialize the displayed slider only on the first opt-in, not when a
    # user deliberately set it to zero or picked any intermediate value.
    if wm.s1_bone_fit_precision and not wm.is_property_set('s1_bone_fit_strength'):
        wm.s1_bone_fit_strength = _DEFAULT_PRECISE_STRENGTH




def _minimum_weight_property(**kwargs):
    return FloatProperty(name='Minimum Weight', description='Use every positive skin weight at zero; otherwise include weights at or above the threshold.',
                         default=0.0, min=0.0, max=1.0, **kwargs)


def _contour_fit_property(**kwargs):
    return FloatProperty(name='Contour Fit',
                         description='Reshape the starter proxy toward the convex skin-weight footprint; zero keeps the starter shape and adjusts its size if needed',
                         default=0.0, min=0.0, max=1.0, subtype='FACTOR', **kwargs)


def _thickness_offset_property(**kwargs):
    return FloatProperty(
        name='Thickness Offset (mm)',
        description='Expand fitted geometry outward in millimeters. Precision Fit moves each cap outward and preserves the outline. This does not change the solver contact offset.',
        default=0.0, min=0.0, soft_max=10.0, max=1000.0, precision=3, **kwargs)

def _precision_fit_property(**kwargs):
    return BoolProperty(
        name='Precision Fit',
        description='Try to follow concave details where the source supports it. If a valid proxy cannot be built, use the convex fit and report the fallback.',
        default=False,
        **kwargs,
    )


def draw_inline_fit(layout, context):
    wm = context.window_manager
    controls = layout.column(align=True)
    settings = controls.row(align=True)
    settings.prop(wm, 's1_bone_fit_weight_threshold')
    settings.prop(wm, 's1_bone_fit_strength', slider=True)
    settings.prop(wm, 's1_bone_fit_precision', toggle=True)
    settings.prop(wm, 's1_bone_fit_thickness_offset')
    controls.operator_context = 'EXEC_DEFAULT'
    action = controls.row()
    action.enabled = context.mode in {'POSE', 'OBJECT'}
    op = action.operator('s1_ppf.fit_bone_proxies_to_weights', text='按蒙皮权重拟合代理', icon='MOD_ARMATURE')
    op.weight_threshold = wm.s1_bone_fit_weight_threshold
    op.fit_strength = wm.s1_bone_fit_strength
    op.precision_fit = wm.s1_bone_fit_precision
    op.thickness_offset_mm = wm.s1_bone_fit_thickness_offset



def _contact_group_index(scene):
    """Snapshot first-match lookup and active counts for this read-only fit."""
    from ..models.groups import iterate_object_groups
    groups, counts = {}, {}
    for group in iterate_object_groups(scene):
        key = group.uuid
        groups.setdefault(key, group)
        if group.active:
            counts[key] = counts.get(key, 0) + 1
    return groups, counts


def _known_absolute_contact_offset(scene, arm, bone, *, index=None):
    """Read only this existing owner's definite static absolute contact setting."""
    from ..core.utils import get_id_fcurves
    from .bone_proxy import is_owned_bone_group
    settings = bone.s1_bone_physics
    if not settings.group_uuid:
        return 0.0
    groups, counts = index if index is not None else _contact_group_index(scene)
    group = groups.get(settings.group_uuid)
    proxy = settings.proxy
    if (settings.physical_model != 'RIGID' or not settings.body_uuid
            or not is_owned_bone_group(group, 'PDRD', settings.body_uuid)
            or group.use_group_bounding_box_diagonal
            or proxy is None or proxy.type != 'MESH' or not proxy.get('s1_bone_proxy_owned')
            or proxy.get('_s1_solver_uuid') != settings.body_uuid
            or proxy.get('s1_bone_uuid') != settings.bone_uuid
            or proxy.get('s1_armature_uuid') != arm.s1_armature_uuid
            or proxy.data is None or proxy.data.shape_keys is not None
            or any(mod.show_viewport for mod in proxy.modifiers)):
        return 0.0
    if counts.get(settings.group_uuid, 0) != 1:
        return 0.0
    offset = float(group.contact_offset)
    if not math.isfinite(offset) or offset <= 0.0:
        return 0.0
    anim = scene.animation_data
    if anim:
        if anim.nla_tracks:
            return 0.0
        paths = {group.path_from_id('contact_offset'), group.path_from_id('use_group_bounding_box_diagonal')}
        if any(c.data_path in paths for c in (*get_id_fcurves(scene), *anim.drivers)):
            return 0.0
    # group_contact_lengths scales both this absolute offset and world-space
    # geometry by the same solver-wide scale. Their relation is unchanged in
    # the already world-sized proxy frame; never infer a group-relative value.
    return offset


_FIT_FAILURES = (ValueError, RuntimeError, np.linalg.LinAlgError)


def _nearest_fit(attempt, strength, padding):
    """Try the request first, then a bounded search on three reduction paths.

    Loss is relative to the request. At equal loss keep the contour first.
    Refine the first feasible interval, without assuming global monotonicity.
    """
    paths = []
    if padding > 0.0:
        paths.append((0., padding))
    if strength > 0.0:
        paths.append((strength, 0.))
    if len(paths) == 2:
        paths.append((strength, padding))
    result = attempt(strength, padding)
    if result is not None:
        return result, strength, padding
    lower = 0.
    for upper in (.02, .08, .20, .40, .70, 1.):
        winners = []
        for ds, dp in paths:
            s, p = strength - upper*ds, padding - upper*dp
            candidate = attempt(s, p)
            if candidate is not None:
                winners.append((ds, dp, candidate, s, p))
        if winners:
            best = None
            for ds, dp, candidate, s, p in winners:
                lo, hi = lower, upper
                for _ in range(7):
                    mid = (lo+hi)*.5
                    trial = attempt(strength-mid*ds, padding-mid*dp)
                    if trial is None:
                        lo = mid
                    else:
                        hi, candidate = mid, trial
                        s, p = strength-mid*ds, padding-mid*dp
                key = (hi, int(ds > 0) + int(dp > 0), int(ds > 0))
                if best is None or key < best[0]:
                    best = (key, candidate, s, p)
            return best[1:]
        lower = upper
    return None


def _sheet_geometry(xyz, source, budget, strength, clearance):
    vertices, faces = fit_height_envelope(xyz, source, budget, strength)
    if clearance > 0.0:
        from .bone_weight_repair import repair
        try:
            candidate_v, candidate_f, changes = repair(xyz, source, vertices, faces, clearance)
        except (AssertionError, KeyError, StopIteration) as exc:
            # The repair routine verifies edge pairing and boundary lookup.
            # Never use its partial triangulation when this fails.
            raise ValueError('Invalid repair topology') from exc
        if candidate_v is None:
            raise ValueError('Concave proxy lacks local clearance')
        if len(changes) > 1:
            vertices, faces = candidate_v.tolist(), candidate_f.tolist()
    return vertices, faces


def _accept_geometry(vertices, faces, frame, settings):
    """Only on a failed commit: identify invalid generated meshes in isolation."""
    from .bone_proxy import validate_closed_mesh
    from ..core.bone_mass_math import resolve_mass
    from ..core.bone_proxy_volume import measure_volume
    mesh = bpy.data.meshes.new('PPF_fit_probe')
    try:
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        validate_closed_mesh(mesh)
        if settings.mass_mode == 'MASS':
            result = measure_volume(mesh, frame, moments=True)
            resolve_mass('MASS', settings.density, settings.target_mass_kg, result['volume_m3'])
    finally:
        bpy.data.meshes.remove(mesh)


def _fit_one(stock, weighted, source, strength, padding, precision, clearance, validate=None):
    """Keep the full selected point set. Cache only within this bone's retries."""
    xyz = np.asarray(weighted, dtype=float)[:, :3]
    if not np.isfinite(xyz).all():
        return None
    base, faces = stock
    convex = {}
    sheet = None
    if precision and len(xyz) <= MAX_SAMPLES:
        try:
            sheet = _sheet_geometry(xyz.tolist(), source,
                                    sum(len(f)-2 for f in faces), strength, clearance)
        except _FIT_FAILURES:
            pass  # Unsupported footprint, cost cap or unrepaired contact clearance.

    def finish(mesh, amount, is_sheet, retry):
        vertices, polygons = mesh
        if amount > 0.0:
            axis = None
            if is_sheet:
                v = np.asarray(vertices)
                axis = v[-1] - v[len(v)//2-1]
                length = np.linalg.norm(axis)
                if not np.isfinite(length) or length <= 1.e-12:
                    raise ValueError('Invalid cap axis')
                axis = axis / length
            vertices = pad_fitted_proxy(vertices, polygons, xyz, amount, sheet_axis=axis)
        elif retry:
            # Zero expansion must still pass coverage and self-intersection checks.
            from .bone_weight_thickness import _valid
            v = np.asarray(vertices, dtype=float)
            if not _valid(v, v, polygons, xyz):
                raise ValueError('Invalid unpadded candidate')
        if clearance > 0.0:
            check_padded_clearance(vertices, polygons, clearance)
        if validate is not None:
            validate(vertices, polygons)
        return (vertices, polygons, is_sheet)

    def attempt(s, p):
        retry = s != strength or p != padding or validate is not None
        if sheet is not None and s == strength:
            try:
                return finish(sheet, p, True, retry)
            except _FIT_FAILURES:
                pass
        if s not in convex:
            try:
                convex[s] = deform_weight_contour(base, faces, weighted, s)
            except _FIT_FAILURES:
                convex[s] = None
        if convex[s] is None:
            return None
        try:
            return finish((convex[s], faces), p, False, retry)
        except _FIT_FAILURES:
            return None

    return _nearest_fit(attempt, strength, padding)


def _fit_bone(args, settings, validate=None):
    result = _fit_one(*args, validate=validate)
    stock, weighted, source, strength, padding, precision, clearance = args
    if result is not None or clearance <= 0.:
        return result, None
    # Very dense poles or narrow bands may never clear the requested distance.
    # Only then try fewer rings, never a smaller contact distance. Use the
    # same starter dimensions, shape, face mode and complete weight selection.
    shape = settings.shape
    levels = (('VERY_HIGH', 'HIGH', 'LOW') if shape == 'BOX' else
              ('VERY_HIGH', 'HIGH', 'MEDIUM', 'LOW', 'VERY_LOW'))
    quality = effective_proxy_quality(settings)
    if quality not in levels:
        return None, None
    face_mode = effective_proxy_face_mode(settings)
    x, y, z = np.ptp(np.asarray(stock[0]), axis=0)
    for level in levels[levels.index(quality)+1:]:
        if shape == 'BOX':
            simple = box_geometry(x, y, z, face_mode, level)
        elif shape == 'SPHERE':
            simple = sphere_geometry(x*.5, level, face_mode)
        else:
            simple = capsule_geometry(x, y*.5, level, face_mode=face_mode)
        result = _fit_one(simple, weighted, source, strength, padding, False,
                          clearance, validate=validate)
        if result is not None:
            return result, level
    return None, None


def _commit_fits(context, arm, rows, inputs, used, skipped):
    """The normal path is still one atomic update. Retry only after rollback."""
    try:
        return update_proxies(context, authoring_rows=rows)
    except (ValueError, RuntimeError):
        # Binding ownership, identity and scene-level checks stay authoritative.
        # Only retry if an independently rejected generated mesh is found.
        changed = False
        for name in list(rows):
            vertices, faces, frame = rows[name]['geometry']
            settings = arm.data.bones[name].s1_bone_physics

            def validate(v, f):
                _accept_geometry(v, f, frame, settings)

            try:
                validate(vertices, faces)
                continue
            except _FIT_FAILURES:
                changed = True
            result, level = _fit_bone(inputs[name], settings, validate=validate)
            if result is None:
                skipped.append(name)
                rows.pop(name)
                used.pop(name)
                continue
            (v, f, sheet), strength, padding = result
            rows[name]['geometry'] = (v, f, frame)
            used[name] = strength, padding, sheet, level
        if not changed:
            raise
    return update_proxies(context, authoring_rows=rows) if rows else 0


class PPF_OT_FitBoneProxiesToWeights(bpy.types.Operator):
    bl_idname = 's1_ppf.fit_bone_proxies_to_weights'
    bl_label = 'Fit Bone Proxies to Skin Weights'
    bl_description = 'Fit proxies to mesh vertices weighted to the selected bones.'
    bl_options = {'REGISTER', 'UNDO'}

    weight_threshold: _minimum_weight_property()
    fit_strength: _contour_fit_property()
    precision_fit: _precision_fit_property()
    thickness_offset_mm: _thickness_offset_property()

    def draw(self, context):
        self.layout.prop(self, 'weight_threshold')
        self.layout.prop(self, 'fit_strength', slider=True)
        self.layout.prop(self, 'precision_fit', toggle=True)
        self.layout.prop(self, 'thickness_offset_mm')

    def execute(self, context):
        try:
            arm, bones = selected_bones(context)
            sources = [obj for obj in context.scene.objects if obj.type == 'MESH'
                       and any(m.type == 'ARMATURE' and m.object == arm for m in obj.modifiers)]
            fit_strength = getattr(self, 'fit_strength', 0.0)
            thickness_offset = self.thickness_offset_mm * 0.001
            threshold = float(self.weight_threshold)
            precision_requested = getattr(self, 'precision_fit', False)
            if precision_requested and not self.properties.is_property_set('fit_strength'):
                # Also cover direct invocation with no strength argument.
                # Record it so Blender's Adjust Last Operation UI agrees.
                self.fit_strength = fit_strength = _DEFAULT_PRECISE_STRENGTH
            precision = bool(fit_strength > 0.0 and precision_requested)
            points, source_faces = {}, {}
            arm_inverse = arm.matrix_world.inverted()
            for obj in sources:
                groups = {vg.index: bone for bone in bones
                          if (vg := obj.vertex_groups.get(bone.name)) is not None}
                if not groups:
                    continue
                transforms = {index: bone.matrix_local.inverted() @ arm_inverse @ obj.matrix_world
                              for index, bone in groups.items()}
                targets = {idx: (bone.name, transforms[idx], points.setdefault(bone.name, []))
                           for idx, bone in groups.items()}
                # Keep sparse topology only for groups still eligible for the
                # height envelope. The convex fallback always gets every point.
                indices = {}
                for vertex in obj.data.vertices:
                    for membership in vertex.groups:
                        target = targets.get(membership.group)
                        if target is None:
                            continue
                        weight = membership.weight
                        if weight <= 0 or weight < threshold:
                            continue
                        name, transform, samples = target
                        if precision and len(samples) < MAX_SAMPLES:
                            indices.setdefault(name, {})[vertex.index] = len(samples)
                        samples.append((transform @ vertex.co, weight))
                eligible = [(name, mapping) for name, mapping in indices.items()
                            if len(points[name]) <= MAX_SAMPLES and len(mapping) >= 3]
                if eligible:
                    mesh = obj.data
                    mesh.calc_loop_triangles()
                    if not len(mesh.loop_triangles):
                        continue
                    triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
                    mesh.loop_triangles.foreach_get('vertices', triangles.ravel())
                    # Skip triangles outside selected groups in one vectorized
                    # pass; shared vertices may contribute to multiple bones.
                    lookup = {}
                    for name, mapping in eligible:
                        for vertex_id, sample_id in mapping.items():
                            lookup.setdefault(vertex_id, {})[name] = sample_id
                    mask = np.zeros(len(mesh.vertices), dtype=bool)
                    mask[list(lookup)] = True
                    for i, j, k in triangles[mask[triangles].all(axis=1)].tolist():
                        a, b, c = lookup[i], lookup[j], lookup[k]
                        for name, sample_id in a.items():
                            if name in b and name in c:
                                source_faces.setdefault(name, []).append((sample_id, b[name], c[name]))
            contact_index = None
            rows, inputs, used, skipped = {}, {}, {}, []
            for bone in bones:
                if not points.get(bone.name):
                    skipped.append(bone.name)
                    continue
                x, y, z = zip(*(point for point, _ in points[bone.name]))
                lo = (min(x), min(y), min(z))
                hi = (max(x), max(y), max(z))
                center = [(a+b)/2 for a,b in zip(lo,hi)]
                frame, scale = bone_world_frame_scale(arm, bone)
                size = [max((b-a)*scale, 0.001) for a,b in zip(lo,hi)]
                settings = bone.s1_bone_physics
                shape = settings.shape
                quality = effective_proxy_quality(settings)
                face_mode = effective_proxy_face_mode(settings)
                if shape == 'CUSTOM':
                    skipped.append(bone.name)
                    continue
                if shape == 'BOX':
                    vertices, faces = box_geometry(size[1], size[0], size[2], face_mode, quality)
                elif shape == 'SPHERE':
                    radius = max(0.0005, max(math.dist(point, center) * scale
                                             for point, _weight in points[bone.name]))
                    vertices, faces = sphere_geometry(radius, quality, face_mode)
                elif shape == 'CAPSULE':
                    cx, cy, cz = center
                    samples = [(math.hypot(point.x-cx, point.z-cz) * scale,
                                abs(point.y-cy) * scale) for point, _weight in points[bone.name]]
                    radius = max(0.0005, max(radial for radial, _ in samples))
                    # Each cap covers this far beyond the straight segment at
                    # a given radial distance from the bone's local Y axis.
                    radius_squared = radius * radius
                    half_shaft = max(axial - math.sqrt(max(0., radius_squared - radial**2))
                                     for radial, axial in samples)
                    length = 2 * radius + max(2 * half_shaft, 0.001)
                    vertices, faces = capsule_geometry(length, radius, quality, face_mode=face_mode)
                else:
                    raise ValueError(f'{bone.name}: unsupported proxy shape {shape}')
                cx, cy, cz = center
                weighted = [((point.y-cy)*scale, -(point.x-cx)*scale, (point.z-cz)*scale, weight)
                            for point, weight in points[bone.name]]
                if contact_index is None:
                    contact_index = _contact_group_index(context.scene)
                offset = _known_absolute_contact_offset(context.scene, arm, bone, index=contact_index)
                args = ((vertices, faces), weighted, source_faces.get(bone.name, []),
                        fit_strength, thickness_offset, precision, offset)
                result, level = _fit_bone(args, settings)
                if result is None:
                    skipped.append(bone.name)
                    continue
                (vertices, faces, sheet), actual_s, actual_p = result
                inputs[bone.name] = args
                used[bone.name] = actual_s, actual_p, sheet, level
                frame = frame @ Matrix.Translation(tuple(v*scale for v in center)) @ Matrix.Rotation(math.pi/2, 4, 'Z')
                rows[bone.name] = {'settings': {}, 'geometry': (vertices, faces, frame)}
            count = _commit_fits(context, arm, rows, inputs, used, skipped) if rows else 0
            adjusted = 0
            simplified = 0
            convex = 0
            for name, (s, p, sheet, level) in used.items():
                changed = s != fit_strength or p != thickness_offset
                adjusted += int(changed)
                simplified += int(level is not None)
                convex += int(precision and not sheet)
                if changed or level or (precision and not sheet):
                    method = 'sheet' if sheet else 'convex'
                    if level:
                        method += ' ' + level
                    print(f'[PPF fit] {name}  {method}  {s:.2%}  {1000*p:.4f} mm')
            summary = [f'已拟合 {count} 个代理']
            if convex:
                summary.append(f'{convex} 个采用凸包络')
            if adjusted:
                summary.append(f'{adjusted} 个自动调整参数')
            if simplified:
                summary.append(f'{simplified} 个简化网格')
            if skipped:
                summary.append(f'{len(skipped)} 根骨骼保持原状')
                print('[PPF fit] Unchanged:', ', '.join(skipped))
            self.report({'INFO'}, '，'.join(summary))
            return {'FINISHED'} if count else {'CANCELLED'}
        except (ValueError, RuntimeError) as exc:
            # An invalid binding or scene must not be forced through a write.
            print('[PPF fit] Unchanged:', exc)
            self.report({'INFO'}, '代理保持原状，请检查骨骼选择、绑定和场景设置')
            return {'CANCELLED'}


def register():
    register_class(PPF_OT_FitBoneProxiesToWeights)
    bpy.types.WindowManager.s1_bone_fit_weight_threshold = _minimum_weight_property(options={'SKIP_SAVE'})
    bpy.types.WindowManager.s1_bone_fit_strength = _contour_fit_property(options={'SKIP_SAVE'})
    bpy.types.WindowManager.s1_bone_fit_thickness_offset = _thickness_offset_property(options={'SKIP_SAVE'})
    bpy.types.WindowManager.s1_bone_fit_precision = _precision_fit_property(options={'SKIP_SAVE'}, update=_initialize_inline_precision)


def unregister():
    del bpy.types.WindowManager.s1_bone_fit_precision
    del bpy.types.WindowManager.s1_bone_fit_thickness_offset
    del bpy.types.WindowManager.s1_bone_fit_strength
    del bpy.types.WindowManager.s1_bone_fit_weight_threshold
    try:
        bpy.utils.unregister_class(PPF_OT_FitBoneProxiesToWeights)
    except RuntimeError:
        pass
