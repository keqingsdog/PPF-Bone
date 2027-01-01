"""Read-only GPU display of actual bone proxies, independent of solver data."""
from .. import i18n as _ppf_i18n
import bpy
import bmesh
import gpu
from time import perf_counter
from collections import deque
from mathutils import Matrix, Vector
from ..core.compat import pose_bone_hidden, pose_bone_selected
from ..core import idle_guard
from bpy.app.handlers import persistent
from ..i18n.props import BoolProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty
from gpu_extras.batch import batch_for_shader

_handler = None
_registered = False
_rebuilding = False
_generation = 0
_snapshots = {}  # Primitive viewport keys -> immutable primitive draw data.
_geometry_snapshots = {}  # Viewport -> primitive proxy tokens and copied geometry.
_known_proxy_meshes = set()
_geometry_serial = 0
_mesh_revisions = {}  # Stable mesh key -> monotonic dirtiness, shared by all viewports.
_object_revisions = {}  # Stable proxy key -> evaluated deformation dirtiness.
_geometry_stable_keys = {}  # viewport -> {stable proxy key: proxy identity}
_mesh_pointer_to_stable = {}
_mesh_name_to_stable = {}
_view_publications = {}  # Primitive matrix/geometry signature, revision and original birth.
_publication_serial = 0
_cpu_stats = {key: deque(maxlen=2048) for key in
              ('producer_ms', 'capture_ms', 'evaluation_ms', 'local_geometry_ms')}
_gpu_views = {}  # Viewport -> GPU resources; never RNA. Created only inside draw.
_dynamic_plans = {}  # viewport -> primitive object identity/topology plans
_dynamic_packets = {}  # viewport -> immutable current-frame vertex/matrix data
_dynamic_serial = 0
_dynamic_graph_serial = 0
_dynamic_reuse = {}  # viewport -> one immutable evaluated packet and its provenance
_native_consumed = {}  # scene -> generation/epoch/frame/completion serial
_fast_views = {}  # viewport -> generation for plans covering all visible entries
_native_overlay_signature = ()
_gpu_stats = {'shaders': 0, 'batches': 0, 'draw_ms': deque(maxlen=2048),
              'upload_ms': deque(maxlen=2048)}
_GPU_UPLOAD_BUDGET = .002
_producer_running = False
_visibility_pending = True
_reported_errors = set()
_REFRESH_INTERVAL = 1. / 30.  # Normal display sampling cadence, not an Undo cooldown.
_snapshot_dirty = True
_ui_signature = None
_signature_checked_at = 0.0
_signature_context = None
_SIGNATURE_INTERVAL = 0.1
_display_scene_cache = {}
_draw_stamp = None
_ui_check_pending = True
_live_preview = {}  # Scene pointer -> (generation, proxy identity -> read-only preview matrix token).
_live_preview_plans = {}  # Scene pointer -> (generation, immutable read-only pose-preview plan).
_live_preview_dirty = False
_live_preview_active = False
_live_preview_confirm_pending = False
_pose_transform_deferred = False
# Post-confirm bridge: retained live matrices until the static snapshot has
# caught up with the settled author write-back. See _confirm_bridge_drained.
_snapshot_serial = 0
_bridge_entry_serial = -1
_bridge_follow_pending = False
_bridge_wait_refresh = False


def _redraw():
    manager = getattr(bpy.context, 'window_manager', None)
    if manager is None:
        return
    for window in manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                for region in area.regions:
                    if region.type == 'WINDOW':
                        region.tag_redraw()


def _redraw_pending_views():
    """Wake only viewports able to consume a pending upload."""
    global _native_overlay_signature
    manager = getattr(bpy.context, 'window_manager', None)
    if manager is None:
        _native_overlay_signature = ()
        return
    signature = []
    for window in manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is None:
                continue
            with bpy.context.temp_override(window=window, area=area, region=region):
                key = _viewport_key(bpy.context)
                visible = bool(bpy.context.space_data.overlay.show_overlays)
                signature.append((key, visible))
                view = _gpu_views.get(key)
                if visible and view and view.get('inflight') is not None:
                    region.tag_redraw()
    _native_overlay_signature = tuple(signature)


def _remove_handler():
    global _handler
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, 'WINDOW')
        _handler = None


def _sync_handler(*_args):
    global _handler
    if _rebuilding or not _registered:
        return
    wanted = any(getattr(scene, 's1_bone_display', None) and
                 scene.s1_bone_display.enabled for scene in bpy.data.scenes)
    if wanted and _handler is None:
        _handler = bpy.types.SpaceView3D.draw_handler_add(draw, (), 'WINDOW', 'POST_VIEW')
    elif not wanted:
        _remove_handler()


def _update_display(self, context):
    """RNA property updates require exactly two positional parameters."""
    _invalidate_snapshots(geometry=False)
    if _registered and not _rebuilding:
        _ensure_producer()
        from . import joint_axes_overlay
        joint_axes_overlay.display_changed()


class PPF_PG_BoneDisplay(bpy.types.PropertyGroup):
    show_joint_axes: BoolProperty(name='显示关节轴向', default=True,
        description='原生默认：关节 +X / +Y / +Z 对应子骨骼局部 +Y / −X / +Z。手调轴向优先；MMD 使用源 Joint 轴向。', update=_update_display)
    mmd_joint_list_view: BoolProperty(
        name='列表显示约束关系',
        description='勾选后以列表形式展示当前骨骼关联的全部 MMD 关节约束，点击即可切换并支持行内删除；取消勾选则使用紧凑下拉栏',
        default=False,
    )
    enabled: BoolProperty(name='GPU 总闸', default=False, update=_update_display)
    proxy_enabled: BoolProperty(name='显示代理', default=True, update=_update_display)
    live_refresh: BoolProperty(name='实时刷新', description='姿态模式或骨骼编辑模式移动/旋转/缩放骨骼时仅实时刷新 GPU 代理预览；不改写代理矩阵、网格或作者记录，确认后才走原有同步写入', default=False, update=_update_display)
    faces: BoolProperty(name='透明表面', default=True, update=_update_display)
    edges: BoolProperty(name='叠加线框', default=True, update=_update_display)
    in_front: BoolProperty(name='叠加层透视', default=False, update=_update_display)
    selected_only: BoolProperty(name='叠加层仅选中', default=False, update=_update_display)
    opacity: FloatProperty(name='表面不透明度', default=0.18, min=0.0, max=1.0, update=_update_display)
    cross_links: BoolProperty(name='链间弹簧', description='连接示意，非力大小；软体锚点位置为近似', default=True, update=_update_display)
    cross_link_color: FloatVectorProperty(name='连接颜色', subtype='COLOR', size=4, default=(1.0, 0.55, 0.08, 0.9), min=0.0, max=1.0, update=_update_display)
    cross_link_width: FloatProperty(name='连接线宽', default=2.0, min=1.0, max=10.0, update=_update_display)
    cross_link_in_front: BoolProperty(name='连接透视显示', description='仅让链间弹簧穿过实体显示，避免骨内锚点被代理或角色表面遮挡', default=True, update=_update_display)
    refresh_fps: IntProperty(name='共享刷新频率', description='所有已启用场景共用采样计时，采用其中最高频率；空闲时不重复生成几何。不影响解算步长和时间轴播放速度。', default=30, min=1, max=60, update=_update_display)


def _edit_record(proxy):
    import json
    from ..core import bone_author_follow
    record = json.loads(proxy.get('s1_bone_author_follow_v1', '{}'))
    metadata = bone_author_follow._edit_metadata.get((proxy.get('s1_armature_uuid'),
                                                    proxy.get('s1_bone_uuid'),
                                                    proxy.get('_s1_solver_uuid')))
    if metadata:
        record.update(metadata)
    return record


def bindings(context):
    """Resolve live owner identities in this scene and view layer; never repair."""
    if not _identity_ready():
        return
    from collections import Counter
    from ..core.bone_proxy_visibility import MANAGED
    visible_managed_ids = None
    def visible(proxy):
        nonlocal visible_managed_ids
        if not proxy.get(MANAGED):
            return proxy.visible_get(view_layer=context.view_layer, viewport=context.space_data)
        if proxy.hide_viewport:
            return False
        if visible_managed_ids is None:
            visible_managed_ids = set()
            stack = [context.view_layer.layer_collection]
            while stack:
                node = stack.pop()
                collection = node.collection
                if node.exclude or node.hide_viewport or collection.hide_viewport:
                    continue
                visible_managed_ids.update(obj.as_pointer() for obj in collection.objects if obj.get(MANAGED))
                stack.extend(node.children)
        return proxy.as_pointer() in visible_managed_ids
    scene_objs = tuple(context.scene.objects)
    scene_obj_ptrs = {obj.as_pointer() for obj in scene_objs}
    vl_obj_ptrs = {obj.as_pointer() for obj in context.view_layer.objects}
    body_counts = Counter(uid for obj in scene_objs if (uid := obj.get('_s1_solver_uuid')))
    proxy_counts = Counter(
        bone.s1_bone_physics.proxy.as_pointer()
        for arm in scene_objs if arm.type == 'ARMATURE' and (
            arm.mode != 'EDIT' or (context.mode == 'EDIT_ARMATURE' and context.object == arm))
        for bone in arm.data.bones if bone.s1_bone_physics.proxy is not None)
    from ..models.bone_bindings import proxy_parent_armature
    for arm in scene_objs:
        if arm.type != 'ARMATURE' or arm.as_pointer() not in vl_obj_ptrs:
            continue
        if not arm.visible_get(view_layer=context.view_layer, viewport=context.space_data):
            continue
        current_edit_arm = context.mode == 'EDIT_ARMATURE' and context.object == arm and arm.mode == 'EDIT'
        if arm.mode == 'EDIT' and not current_edit_arm:
            from types import SimpleNamespace
            import json
            for proxy in scene_objs:
                if not proxy.get('s1_bone_proxy_owned') or proxy.type != 'MESH':
                    continue
                try:
                    if proxy_parent_armature(proxy) != arm:
                        continue
                    record = _edit_record(proxy)
                    display = record.get('display', {})
                    edit = arm.data.edit_bones.get(record.get('bone_name', ''))
                    if (edit is None or not display.get('enabled') or edit.hide
                            or display.get('body_uuid') != proxy.get('_s1_solver_uuid')
                            or display.get('bone_uuid') != proxy.get('s1_bone_uuid')
                            or body_counts[display['body_uuid']] != 1
                            or not visible(proxy)):
                        continue
                    selected = bool(edit.select or edit.select_head or edit.select_tail)
                    yield proxy, display['physical_model'], selected, SimpleNamespace(**display)
                except (ValueError, TypeError, KeyError, ReferenceError):
                    continue
            continue
        arm_uuid = arm.s1_armature_uuid
        if not arm_uuid:
            continue
        pose_bones = arm.pose.bones if arm.pose is not None else None
        is_edit_arm = current_edit_arm
        is_pose_arm = (context.object == arm and context.mode == 'POSE')
        edit_bones = arm.data.edit_bones if is_edit_arm else None
        for bone in arm.data.bones:
            s = bone.s1_bone_physics
            proxy = s.proxy
            if not s.enabled or proxy is None or proxy.type != 'MESH':
                continue
            p_ptr = proxy.as_pointer()
            if p_ptr not in scene_obj_ptrs or p_ptr not in vl_obj_ptrs:
                continue
            edit_bone = edit_bones.get(bone.name) if edit_bones is not None else None
            if is_edit_arm and edit_bone is None:
                continue
            pose_bone = pose_bones.get(bone.name) if pose_bones is not None else None
            if edit_bone is not None:
                bone_hidden = bool(edit_bone.hide)
            else:
                bone_hidden = pose_bone_hidden(pose_bone) if pose_bone is not None else bool(bone.hide)
            if (bone_hidden
                    or (proxy.mode == 'EDIT' and proxy.get('s1_bone_proxy_visibility_editing'))
                    or not visible(proxy)
                    or not proxy.get('s1_bone_proxy_owned')
                    or not s.body_uuid or not s.bone_uuid
                    or body_counts[s.body_uuid] != 1
                    or proxy_counts[p_ptr] != 1
                    or proxy.get('_s1_solver_uuid') != s.body_uuid
                    or proxy.get('s1_bone_uuid') != s.bone_uuid
                    or proxy.get('s1_armature_uuid') != arm_uuid):
                continue
            if bone.collections and not any(c.is_visible_effectively for c in bone.collections):
                continue
            # Copies with a stale shared pointer must not draw twice.
            try:
                owner = proxy_parent_armature(proxy)
            except ValueError:
                continue
            if owner is not None and owner != arm:
                continue
            selected = bool(edit_bone and (edit_bone.select or edit_bone.select_head or edit_bone.select_tail)) or (not proxy.get(MANAGED) and proxy.visible_get(view_layer=context.view_layer, viewport=context.space_data) and proxy.select_get(view_layer=context.view_layer)) or bool(
                is_pose_arm and pose_bone and pose_bone_selected(pose_bone))
            yield proxy, s.physical_model, selected, s


def edit_preview_matrix(context, proxy):
    """Project the author's offset into live Edit rest space, without writes.

    The raw offset carries inverse pose scale when proxy geometry was already
    baked at author scale. Applying it once also keeps offset translations in
    rest-bone space; multiplying pose scale again would displace the center.
    Length changes use the same reference as author-follow commit: shift the
    default center by half the length delta and stretch proxy-local X, retaining
    the author's extra translation, rotation and transverse dimensions. The
    shared source-mesh pivot also preserves translations authored in Edit Mesh.
    Legacy offsets describe current placement only, never historical recovery.
    """
    if (not _identity_ready() or context.mode != 'EDIT_ARMATURE'
            or getattr(getattr(context, 'screen', None), 'is_animation_playing', False)):
        return None
    from ..core import bone_author_follow
    try:
        if (not bone_author_follow._finite_invertible(proxy.matrix_world)
                or not bone_author_follow._author_scene(context.scene)):
            return None  # Native frames, playback caches and busy jobs retain authority.
        for arm in context.scene.objects:
            if arm.type != 'ARMATURE' or arm.mode != 'EDIT':
                continue
            import json
            from mathutils import Matrix, Vector
            from ..models.bone_bindings import proxy_parent_armature
            if proxy_parent_armature(proxy) != arm:
                continue
            record = _edit_record(proxy)
            for edit_bone in arm.data.edit_bones:
                if edit_bone.name != record.get('bone_name'):
                    continue
                if edit_bone is None:
                    return None
                offset = Matrix([record['offset'][i:i+4] for i in range(0,16,4)])
                reference_length = bone_author_follow._reference_length((
                    Matrix([record['arm_world'][i:i+4] for i in range(0, 16, 4)]),
                    Vector(record['rest_head']), Vector(record['rest_tail'])))
                from math import isfinite
                from mathutils import Matrix
                length = float(edit_bone.length)
                if (reference_length is None or not isfinite(reference_length)
                        or reference_length <= 1.e-8 or not isfinite(length) or length <= 1.e-8):
                    return None
                ratio = length / reference_length
                center_delta = Matrix.Translation((0., (length - reference_length) * .5, 0.))
                axial_scale = bone_author_follow.author_length_stretch(proxy, ratio)
                matrix = arm.matrix_world @ edit_bone.matrix @ center_delta @ offset @ axial_scale
                if bone_author_follow._finite_invertible(matrix):
                    return matrix
                return None
    except (ReferenceError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return None  # A retiring/rebuilding owner must not leave a stale preview.
    return None


def _identity_ready():
    """Check primitive lifecycle flags before touching Scene/Object/Mesh RNA."""
    if _rebuilding:
        return False
    from ..core import bone_author_follow
    from .dynamics.group_ops import cleanup_identity_rebuilding
    return not bone_author_follow._identity_rebuilding and not cleanup_identity_rebuilding()


def geometry(proxy, depsgraph, *, world_matrix=None, _local=False):
    """Copy geometry synchronously; no source mesh or RNA escapes this call.

    Production callers run after a completed fresh view-layer evaluation, outside
    the region draw callback. Even hidden managed meshes use an owned evaluated
    temporary; drawing must never iterate the original Mesh.vertices collection.
    """
    if not _identity_ready():
        return (), (), ()
    if proxy.mode == 'EDIT':
        # Live Edit Mesh is copied only in the stable main-loop producer. Never
        # retain the BMesh/verts/loops through an event or an Undo boundary.
        mesh = bmesh.from_edit_mesh(proxy.data)
        verts = list(mesh.verts)
        indices = {v: i for i, v in enumerate(verts)}
        matrix = world_matrix if world_matrix is not None else proxy.matrix_world.copy()
        positions = (tuple(tuple(v.co) for v in verts) if _local
                     else tuple(tuple(matrix @ v.co) for v in verts))
        edges = tuple((indices[e.verts[0]], indices[e.verts[1]]) for e in mesh.edges)
        triangles = tuple(tuple(indices[loop.vert] for loop in tri) for tri in mesh.calc_loop_triangles())
        return positions, edges, triangles
    from array import array
    from mathutils import Vector
    evaluated = proxy.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
    if mesh is None:
        return (), (), ()
    try:
        coordinates = array('f', [0.]) * (len(mesh.vertices) * 3)
        mesh.vertices.foreach_get('co', coordinates)
        edge_indices = array('i', [0]) * (len(mesh.edges) * 2)
        mesh.edges.foreach_get('vertices', edge_indices)
        mesh.calc_loop_triangles()
        triangle_indices = array('i', [0]) * (len(mesh.loop_triangles) * 3)
        mesh.loop_triangles.foreach_get('vertices', triangle_indices)
        matrix = evaluated.matrix_world.copy()
        if world_matrix is not None:
            matrix = world_matrix @ proxy.matrix_world.inverted() @ matrix
        positions = (tuple(tuple(coordinates[i:i+3]) for i in range(0, len(coordinates), 3))
                     if _local else tuple(tuple(matrix @ Vector(coordinates[i:i+3]))
                                          for i in range(0, len(coordinates), 3)))
        edges = tuple(tuple(edge_indices[i:i+2]) for i in range(0, len(edge_indices), 2))
        triangles = tuple(tuple(triangle_indices[i:i+3]) for i in range(0, len(triangle_indices), 3))
        return positions, edges, triangles
    finally:
        evaluated.to_mesh_clear()


def _viewport_key(context):
    # ViewLayer/Window RNA wrappers can get a new as_pointer() after Undo even
    # though the viewport is the same. Use names for the view-layer component
    # so geometry/GPU caches survive Ctrl+Z; keep scene pointer at index 3
    # because scale handoff addresses views by scene ID.
    return (context.window.as_pointer(), context.area.as_pointer(), context.region.as_pointer(),
            context.scene.as_pointer(), getattr(context.view_layer, 'name', ''))


def _matrix_token(matrix):
    return tuple(float(value) for row in matrix for value in row)


def _mesh_bbox_signature(mesh):
    try:
        box = mesh.bound_box
        if not box:
            return ()
        axes = [tuple(float(corner[axis]) for corner in box) for axis in range(3)]
        return tuple(round(value, 5) for axis_values in axes
                     for value in (min(axis_values), max(axis_values)))
    except (AttributeError, ReferenceError, TypeError, ValueError):
        return ()


def _stable_proxy_key(proxy):
    return str(proxy.get('_s1_solver_uuid') or proxy.get('s1_bone_uuid') or proxy.name)


def _known_mesh_key(mesh):
    try:
        ptr = mesh.as_pointer()
    except ReferenceError:
        return ''
    return _mesh_pointer_to_stable.get(ptr) or _mesh_name_to_stable.get(mesh.name) or ''


def _model_matrix(context, proxy, depsgraph):
    """Copy only the placement; local evaluated vertices remain independently cached."""
    preview = edit_preview_matrix(context, proxy)
    if proxy.mode == 'EDIT':
        return _matrix_token(preview if preview is not None else proxy.matrix_world)
    evaluated_world = proxy.evaluated_get(depsgraph).matrix_world.copy()
    if preview is not None:
        evaluated_world = preview @ proxy.matrix_world.inverted() @ evaluated_world
    return _matrix_token(evaluated_world)



def _scene_user_counts():
    # Exactly the inverse of Object.users_scene. No retained RNA, and no
    # sharing the inventory across viewport evaluation barriers.
    from collections import Counter
    return Counter(obj.as_pointer() for scene in bpy.data.scenes for obj in scene.objects)


def _cross_link_segments(context, depsgraph=None, plan=None, *, binding_rows=None):
    """Copy schematic anchors into world coordinates in the stable producer.

    Only endpoints with the same valid visible proxy ownership as the overlay
    participate. No Bone or PoseBone wrapper survives this function.
    """
    from collections import Counter
    from math import isfinite
    from ..models.groups import iterate_object_groups
    from ..models.bone_bindings import armature_data_owner_counts
    data_owners = armature_data_owner_counts()
    groups = {g.uuid: g for g in iterate_object_groups(context.scene)}
    scene_users = _scene_user_counts()
    visible = {}
    for proxy, model, selected, owner in (bindings(context) if binding_rows is None else binding_rows):
        group = groups.get(owner.group_uuid)
        if (group is None or not group.active
                or group.object_type != ('SOLID' if model == 'SOFT' else 'PDRD')
                or len(group.assigned_objects) != 1
                or group.assigned_objects[0].uuid != owner.body_uuid
                or not group.assigned_objects[0].included
                or scene_users[proxy.as_pointer()] != 1):
            continue
        key = (proxy.get('s1_armature_uuid'), owner.bone_uuid)
        visible[key] = bool(selected)
    arms = [a for a in context.scene.objects if a.type == 'ARMATURE' and a.s1_armature_uuid]
    arm_counts = Counter(a.s1_armature_uuid for a in arms)
    link_counts = Counter(row.link_uuid for a in arms for row in a.s1_cross_links if row.link_uuid)
    result = []
    for arm in arms:
        if (arm_counts[arm.s1_armature_uuid] != 1 or arm.library or arm.data.library
                or data_owners[arm.data.as_pointer()] != 1 or scene_users[arm.as_pointer()] != 1):
            continue
        bones = {}
        duplicates = set()
        if arm.mode == 'EDIT':
            import json
            primitive_bones = []
            for proxy in context.scene.objects:
                if proxy.get('s1_armature_uuid') != arm.s1_armature_uuid:
                    continue
                try:
                    record = _edit_record(proxy)
                    if record.get('bone_name'):
                        primitive_bones.append((record.get('bone_uuid'), record['bone_name']))
                except (ValueError, TypeError):
                    continue
        else:
            primitive_bones = [(bone.s1_bone_physics.bone_uuid, bone.name) for bone in arm.data.bones]
        for uid, name in primitive_bones:
            if uid in bones:
                duplicates.add(uid)
            elif uid:
                bones[uid] = name
        for row in arm.s1_cross_links:
            a, b = row.bone_a_uuid, row.bone_b_uuid
            if (not row.enabled or not row.link_uuid or link_counts[row.link_uuid] != 1
                    or not (row.tension_enabled or row.compression_enabled)
                    or not a or not b or a == b or a in duplicates or b in duplicates
                    or (arm.s1_armature_uuid, a) not in visible
                    or (arm.s1_armature_uuid, b) not in visible):
                continue
            selected = bool(visible[(arm.s1_armature_uuid, a)] or visible[(arm.s1_armature_uuid, b)])
            if context.scene.s1_bone_display.selected_only and not selected:
                continue
            try:
                points = []
                for uid, anchor in ((a, row.anchor_a_bone), (b, row.anchor_b_bone)):
                    name = bones[uid]
                    eval_arm = arm.evaluated_get(depsgraph) if depsgraph is not None and arm.mode != 'EDIT' else arm
                    bone = (arm.data.edit_bones.get(name) if arm.mode == 'EDIT' else eval_arm.pose.bones.get(name))
                    if bone is None:
                        break
                    point = eval_arm.matrix_world @ bone.matrix @ Vector(anchor)
                    if not all(isfinite(v) for v in point):
                        break
                    points.append(tuple(point))
                if len(points) == 2:
                    color = (row.preview_color if row.preview_color_custom
                             else context.scene.s1_bone_display.cross_link_color)
                    color = tuple(float(v) for v in color)
                    result.append((points[0], points[1], selected, color))
                    if plan is not None and arm.mode != 'EDIT':
                        endpoints = []
                        for uid in (a, b):
                            source_bone = arm.data.bones[bones[uid]]
                            settings = source_bone.s1_bone_physics
                            proxy = settings.proxy
                            if proxy is None:
                                break
                            endpoints.append((source_bone.name, settings.bone_uuid, settings.body_uuid,
                                              proxy.name, proxy.session_uid, proxy.as_pointer()))
                        if len(endpoints) == 2:
                            plan.append((arm.name, arm.session_uid, arm.s1_armature_uuid,
                                         endpoints[0], endpoints[1], tuple(row.anchor_a_bone),
                                         tuple(row.anchor_b_bone), selected, color))
            except (KeyError, ReferenceError, RuntimeError, ValueError, TypeError):
                continue
    return tuple(result)

def _capture_view(context, generation):
    started = perf_counter()
    try:
        return _capture_view_impl(context, generation)
    finally:
        _cpu_stats['capture_ms'].append((perf_counter()-started)*1000.)


_pose_offset_diagnostics = set()
_frame_epochs = {}
_frame_publications = {}
_frame_known_targets = {}
_frame_publishing = False
_frame_plans = {}
_frame_link_plans = {}


def _constrained_pose_bones(arm):
    """Include externally driven poses in the already-built playback plan."""
    if arm.parent is not None or any(not c.mute for c in arm.constraints):
        return frozenset(b.name for b in arm.data.bones)
    roots = set()
    for pose in arm.pose.bones:
        for constraint in pose.constraints:
            if constraint.mute:
                continue
            # IK can change ancestor poses as well as descendants.
            if constraint.type in {'IK', 'SPLINE_IK'}:
                return frozenset(b.name for b in arm.data.bones)
            roots.add(pose.name)
    if not roots:
        return frozenset()
    children = {}
    for bone in arm.data.bones:
        if bone.parent is not None:
            children.setdefault(bone.parent.name, []).append(bone.name)
    names = set(roots)
    stack = list(roots)
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in names:
                names.add(child)
                stack.append(child)
    return frozenset(names)


def _pose_display_matrices(context, depsgraph, *, allow_cache=True, targets=None, plan=None):
    """Build evaluated rigid placements once per capture, without RNA writes."""
    from ..core import bone_author_follow as follow
    from ..core import rigid_pose
    from ..core.single_bake_restore import frozen_proxy
    from ..models.bone_bindings import proxy_parent_armature, armature_data_owner_counts
    data_owners = armature_data_owner_counts()
    from collections import Counter
    arm_counts = Counter(o.s1_armature_uuid for o in bpy.data.objects if o.type == 'ARMATURE')
    result = {}
    key = context.scene.get(rigid_pose.CACHE_KEY)
    index = rigid_pose._cache.get(key) if key else None
    bindings = (index or {}).get('receipt', {}).get('bindings', ()) if allow_cache else ()
    cached = {(r['armature_uuid'], r['bone_uuid'], r['body_uuid']) for r in bindings}
    scene_users = _scene_user_counts()
    for arm in context.scene.objects:
        if arm.type != 'ARMATURE' or arm.mode == 'EDIT':
            continue
        if arm.library or arm.data.library or scene_users[arm.as_pointer()] > 1 or data_owners[arm.data.as_pointer()] > 1:
            continue
        proxy_counts = Counter(b.s1_bone_physics.proxy.as_pointer() for b in arm.data.bones if b.s1_bone_physics.proxy)
        driven = follow.time_driven_bones(arm) | _constrained_pose_bones(arm)
        evaluated = arm.evaluated_get(depsgraph)
        for bone in arm.data.bones:
            settings = bone.s1_bone_physics
            proxy = settings.proxy
            if (not settings.enabled or settings.physical_model != 'RIGID' or proxy is None
                    or proxy.type != 'MESH' or proxy.mode == 'EDIT' or frozen_proxy(context.scene, proxy)
                    or not ((arm.s1_armature_uuid, settings.bone_uuid, settings.body_uuid) in cached or bone.name in driven)
                    or any(m.type == 'MESH_CACHE' and m.show_viewport for m in proxy.modifiers)
                                        or (proxy.animation_data and (proxy.animation_data.action or proxy.animation_data.drivers or proxy.animation_data.nla_tracks))
                    or any(not c.mute for c in proxy.constraints)
                    or (proxy.data.shape_keys is not None and proxy.data.shape_keys.animation_data
                        and (proxy.data.shape_keys.animation_data.action or proxy.data.shape_keys.animation_data.drivers
                             or proxy.data.shape_keys.animation_data.nla_tracks))):
                continue
            if targets is not None:
                targets.add(proxy.as_pointer())
            try:
                owner = proxy_parent_armature(proxy)
                valid = (context.scene.objects.get(proxy.name) == proxy and scene_users[proxy.as_pointer()] <= 1
                         and proxy_counts[proxy.as_pointer()] == 1 and proxy.get('s1_bone_proxy_owned')
                         and proxy.get('s1_bone_uuid') == settings.bone_uuid
                         and proxy.get('s1_armature_uuid') == arm.s1_armature_uuid
                         and proxy.get('_s1_solver_uuid') == settings.body_uuid
                         and (owner == arm or (owner is None and arm_counts[arm.s1_armature_uuid] == 1)))
                if not valid:
                    continue
                raw_record = proxy.get(follow._AUTHOR_RECORD)
                offset = follow.display_author_offset(settings, proxy, raw_record)
                row_key = (context.scene.as_pointer(), arm.as_pointer(), bone.name, proxy.as_pointer())
                if offset is not None:
                    authority = 'durable'
                elif row_key in follow._seen and row_key not in follow._unproven:
                    offset, authority = follow._seen[row_key][2], 'baseline'
                else:
                    offset, authority = None, 'unavailable'
            except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
                continue
            pose = evaluated.pose.bones.get(bone.name)
            if authority not in ('durable', 'baseline') or pose is None:
                diagnostic = (arm.s1_armature_uuid, settings.bone_uuid, settings.body_uuid, authority)
                if diagnostic not in _pose_offset_diagnostics:
                    _pose_offset_diagnostics.add(diagnostic)
                    print('PPF bone overlay: trusted author offset unavailable:', diagnostic)
                continue
            matrix = evaluated.matrix_world @ pose.matrix @ offset
            if follow._finite_invertible(matrix):
                result[proxy.as_pointer()] = _matrix_token(matrix)
                if plan is not None:
                    plan.append((arm.name, arm.session_uid, bone.name, proxy.name, proxy.session_uid, proxy.as_pointer(), settings.bone_uuid, settings.body_uuid, _matrix_token(offset), authority, raw_record))
    return result


def _live_preview_enabled(scene):
    """True when the scene requests read-only interactive GPU proxy preview."""
    display = getattr(scene, 's1_bone_display', None)
    return bool(display is not None and display.enabled and display.proxy_enabled
                and getattr(display, 'live_refresh', False) and (display.faces or display.edges))


def _build_live_preview_plan(context):
    """Snapshot primitive read-only bindings for one live-preview generation.

    Only names, pointers and immutable copied offsets are retained; no RNA
    wrapper or proxy matrix/mesh is stored or written.
    """
    from collections import Counter
    from ..core import bone_author_follow as follow
    from ..core.single_bake_restore import frozen_proxy
    from ..models.bone_bindings import proxy_parent_armature, armature_data_owner_counts
    scene = context.scene
    scene_key = scene.as_pointer()
    data_owners = armature_data_owner_counts()
    arm_counts = Counter(o.s1_armature_uuid for o in bpy.data.objects if o.type == 'ARMATURE')
    scene_users = _scene_user_counts()
    plan = []
    for arm in scene.objects:
        if arm.type != 'ARMATURE' or arm.mode == 'EDIT':
            continue
        if (arm.library or arm.data.library or scene_users[arm.as_pointer()] > 1
                or data_owners.get(arm.data.as_pointer(), 0) > 1 or not arm.s1_armature_uuid):
            continue
        proxy_counts = Counter(b.s1_bone_physics.proxy.as_pointer()
                               for b in arm.data.bones if b.s1_bone_physics.proxy)
        arm_ptr = arm.as_pointer()
        for bone in arm.data.bones:
            settings = bone.s1_bone_physics
            proxy = settings.proxy
            if (not settings.enabled or proxy is None or proxy.type != 'MESH'
                    or proxy.mode == 'EDIT' or frozen_proxy(scene, proxy)):
                continue
            if (any(m.type == 'MESH_CACHE' and m.show_viewport for m in proxy.modifiers)
                    or (proxy.animation_data and (proxy.animation_data.action
                        or proxy.animation_data.drivers or proxy.animation_data.nla_tracks))
                    or any(not c.mute for c in proxy.constraints)
                    or (proxy.data.shape_keys is not None and proxy.data.shape_keys.animation_data
                        and (proxy.data.shape_keys.animation_data.action
                             or proxy.data.shape_keys.animation_data.drivers
                             or proxy.data.shape_keys.animation_data.nla_tracks))):
                continue
            try:
                owner = proxy_parent_armature(proxy)
                valid = (scene.objects.get(proxy.name) == proxy and scene_users[proxy.as_pointer()] <= 1
                         and proxy_counts[proxy.as_pointer()] == 1
                         and proxy.get('s1_bone_proxy_owned')
                         and proxy.get('s1_bone_uuid') == settings.bone_uuid
                         and proxy.get('s1_armature_uuid') == arm.s1_armature_uuid
                         and proxy.get('_s1_solver_uuid') == settings.body_uuid
                         and (owner == arm or (owner is None
                                               and arm_counts[arm.s1_armature_uuid] == 1)))
                if not valid:
                    continue
                raw_record = proxy.get(follow._AUTHOR_RECORD)
                offset = follow.display_author_offset(settings, proxy, raw_record)
                row_key = (scene_key, arm_ptr, bone.name, proxy.as_pointer())
                if offset is None:
                    if row_key in follow._seen:
                        offset = follow._seen[row_key][2]
                    else:
                        pose_bone = arm.pose.bones.get(bone.name) if arm.pose is not None else None
                        if pose_bone is None:
                            continue
                        bone_world = arm.matrix_world @ pose_bone.matrix
                        if not follow._finite_invertible(bone_world):
                            continue
                        offset = bone_world.inverted() @ proxy.matrix_world
                plan.append((arm.name, arm_ptr, arm.s1_armature_uuid, arm.session_uid,
                             bone.name, proxy.as_pointer(), settings.bone_uuid,
                             settings.body_uuid, offset.copy()))
            except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
                continue
    _live_preview_plans[scene_key] = (_generation, tuple(plan))


def _live_pose_matrices(context):
    """Evaluate read-only proxy placements from current bone poses.

    This never writes proxy matrix_world, mesh data or author records; it only
    copies evaluated pose matrices into immutable tokens for the draw handler.
    """
    from ..core import bone_author_follow as follow
    scene = context.scene
    scene_key = scene.as_pointer()
    plan = _live_preview_plans.get(scene_key)
    if plan is None or plan[0] != _generation:
        try:
            _build_live_preview_plan(context)
        except Exception:
            return {}
        plan = _live_preview_plans.get(scene_key)
    if plan is None or plan[0] != _generation:
        return {}
    try:
        depsgraph = context.evaluated_depsgraph_get()
    except (AttributeError, RuntimeError):
        return {}
    arms = {}
    arm_lookup = {}
    result = {}
    for (arm_name, arm_ptr, arm_uuid, arm_session_uid, bone_name, identity,
         bone_uuid, body_uuid, offset) in plan[1]:
        arm = arm_lookup.get(arm_name)
        if arm is None:
            arm = scene.objects.get(arm_name)
            arm_lookup[arm_name] = arm if arm is not None else False
        if (not arm or arm.type != 'ARMATURE' or arm.mode == 'EDIT'
                or arm.as_pointer() != arm_ptr or arm.session_uid != arm_session_uid
                or arm.s1_armature_uuid != arm_uuid):
            continue
        cached = arms.get(arm_ptr)
        if cached is None:
            try:
                evaluated = arm.evaluated_get(depsgraph)
                cached = (evaluated.pose.bones, evaluated.matrix_world.copy())
            except (ReferenceError, RuntimeError):
                continue
            arms[arm_ptr] = cached
        pose_bones, arm_world = cached
        pose = pose_bones.get(bone_name)
        if pose is None:
            continue
        try:
            matrix = arm_world @ pose.matrix @ offset
        except (ReferenceError, RuntimeError, TypeError, ValueError):
            continue
        if follow._finite_invertible(matrix):
            result[identity] = _matrix_token(matrix)
    return result


def _edit_bone_display_matrices(context, *, filter_ids=None):
    """Read-only GPU proxy placements driven by live EditBones in EDIT_ARMATURE."""
    arm = getattr(context, 'object', None)
    if (arm is None or arm.type != 'ARMATURE' or arm.mode != 'EDIT'
            or getattr(context, 'mode', '') != 'EDIT_ARMATURE'):
        return {}
    from ..core import bone_author_follow as follow
    from ..core.single_bake_restore import frozen_proxy
    scene = context.scene
    scene_key = scene.as_pointer()
    arm_ptr = arm.as_pointer()
    arm_world = arm.matrix_world
    edit_bones = arm.data.edit_bones
    result = {}
    for bone in arm.data.bones:
        settings = bone.s1_bone_physics
        proxy = settings.proxy
        if not settings.enabled or proxy is None or proxy.type != 'MESH' or proxy.mode == 'EDIT':
            continue
        identity = proxy.as_pointer()
        if filter_ids is not None and identity not in filter_ids:
            continue
        if frozen_proxy(scene, proxy):
            continue
        edit_bone = edit_bones.get(bone.name)
        if edit_bone is None:
            continue
        try:
            edit_world = arm_world @ edit_bone.matrix
            if not follow._finite_invertible(edit_world):
                continue
            raw_record = proxy.get(follow._AUTHOR_RECORD)
            offset = follow.display_author_offset(settings, proxy, raw_record)
            if offset is None:
                row_key = (scene_key, arm_ptr, bone.name, identity)
                if row_key in follow._seen:
                    offset = follow._seen[row_key][2]
                else:
                    rest_world = arm_world @ bone.matrix_local
                    if not follow._finite_invertible(rest_world):
                        continue
                    offset = rest_world.inverted() @ proxy.matrix_world
            off = offset.copy()
            old_len = float(bone.length)
            new_len = float(edit_bone.length)
            if (old_len > 1.0e-6 and new_len > 1.0e-6
                    and abs(new_len / old_len - 1.0) > 1.0e-5):
                ratio = new_len / old_len
                off.translation.y += (new_len - old_len) * 0.5
                box = proxy.bound_box
                if box:
                    xs = [float(corner[0]) for corner in box]
                    pivot = (min(xs) + max(xs)) * 0.5
                else:
                    pivot = 0.0
                stretch = (Matrix.Translation((pivot, 0.0, 0.0))
                           @ Matrix.Diagonal((ratio, 1.0, 1.0, 1.0))
                           @ Matrix.Translation((-pivot, 0.0, 0.0)))
                matrix = edit_world @ off @ stretch
            else:
                matrix = edit_world @ off
            if follow._finite_invertible(matrix):
                result[identity] = _matrix_token(matrix)
        except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
            continue
    return result


def _refresh_live_preview(generation):
    """Publish read-only proxy pose previews for live-refreshing viewports."""
    global _live_preview
    changed = False
    live_mode = False
    manager = getattr(bpy.context, 'window_manager', None)
    try:
        windows = tuple(manager.windows) if manager is not None else ()
    except (AttributeError, RuntimeError):
        windows = ()
    seen = set()
    for window in windows:
        try:
            scene = window.scene
            screen = window.screen
        except (AttributeError, ReferenceError):
            continue
        if scene is None or screen is None:
            continue
        scene_key = scene.as_pointer()
        if scene_key in seen:
            continue
        seen.add(scene_key)
        if not _live_preview_enabled(scene):
            if _live_preview.pop(scene_key, None) is not None:
                changed = True
            _live_preview_plans.pop(scene_key, None)
            continue
        area = next((a for a in screen.areas if a.type == 'VIEW_3D'), None)
        region = (next((r for r in area.regions if r.type == 'WINDOW'), None)
                  if area is not None else None)
        if area is None or region is None:
            continue
        try:
            with bpy.context.temp_override(window=window, area=area, region=region):
                context = bpy.context
                if context.mode == 'POSE':
                    matrices = _live_pose_matrices(context)
                elif context.mode == 'EDIT_ARMATURE':
                    matrices = _edit_bone_display_matrices(context)
                else:
                    if _live_preview.pop(scene_key, None) is not None:
                        changed = True
                    continue
                previous = _live_preview.get(scene_key)
                if (previous is None or previous[0] != generation
                        or previous[1] != matrices):
                    _live_preview[scene_key] = (generation, matrices)
                    changed = True
                live_mode = True
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    for scene_key in tuple(_live_preview):
        if scene_key not in seen:
            _live_preview.pop(scene_key, None)
            changed = True
    return changed, live_mode


def _wake_author_confirm():
    """Let the existing frame-pump author-follow confirm path settle writes."""
    try:
        from ..core import facade
        facade._wake_engine()
    except Exception:
        pass


def _confirm_bridge_drained():
    """Read-only: the author-follow post-confirm writes have drained.

    Falls back to drained when the follow module cannot be polled, so a
    missing follow state never blocks the overlay bridge forever.
    """
    try:
        from ..core import bone_author_follow as follow
        return not follow.has_pending()
    except Exception:
        return True


@persistent
def _frame_placement_pre(scene, _depsgraph=None):
    global _ui_check_pending
    key = scene.as_pointer()
    _frame_epochs[key] = _frame_epochs.get(key, 0) + 1
    _frame_publications.pop(key, None)
    for viewport in tuple(_dynamic_packets):
        if viewport[3] == key:
            _dynamic_packets.pop(viewport, None)
    _ui_check_pending = True
    if _registered and not _rebuilding:
        try:
            if idle_guard.gpu_display_enabled():
                _ensure_producer()
        except Exception:
            pass


@persistent
def _playback_stopped(scene, _depsgraph=None):
    """Rebuild once after playback; never change the user's display switch."""
    global _snapshot_dirty, _ui_check_pending
    display = getattr(scene, 's1_bone_display', None)
    if not _registered or _rebuilding or display is None or not display.enabled:
        return
    _snapshot_dirty = True
    _ui_check_pending = True
    _ensure_producer()


def _dynamic_frame(scene, depsgraph, epoch, viewport=None):
    """Copy supported evaluated meshes into a scene/frame-scoped packet."""
    global _dynamic_serial
    viewports = (viewport,) if viewport is not None else tuple(k for k in _dynamic_plans if k[3] == scene.as_pointer() and k[4] == depsgraph.view_layer.as_pointer())
    for view_key in viewports:
        _dynamic_frame_view(scene, depsgraph, epoch, view_key)


def _dynamic_frame_view(scene, depsgraph, epoch, viewport, *, reuse=False):
    global _dynamic_serial
    plan = _dynamic_plans.get(viewport)
    if not plan or plan[0] != _generation:
        return
    scene_key = scene.as_pointer()
    frame = float(scene.frame_current_final)
    source = (_generation, scene_key, depsgraph.as_pointer(), depsgraph.view_layer.as_pointer(),
              frame, _dynamic_graph_serial, plan)
    previous = _dynamic_reuse.get(viewport)
    if (reuse and previous is not None and previous[0] == source
            and _depsgraph_changed in bpy.app.handlers.depsgraph_update_post
            and epoch == _frame_epochs.get(scene_key)):
        # A no-op evaluation can advance the overlay's publication epoch.
        # Republish only after the producer's evaluation barrier, and only
        # if no depsgraph update (including unrelated driver inputs) occurred.
        rows, serial = previous[1:]
        _dynamic_packets[viewport] = (_generation, epoch, frame, rows, serial)
        return
    _dynamic_reuse.pop(viewport, None)
    rows = {}
    for name, uid, identity, mesh_uid, vertex_count, mesh_ptr, mesh_revision in plan[1]:
        obj = scene.objects.get(name)
        if (obj is None or obj.session_uid != uid or obj.as_pointer() != identity
                or obj.type != 'MESH' or obj.data.session_uid != mesh_uid
                or _mesh_revisions.get(mesh_ptr, 0) != mesh_revision):
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            if len(mesh.vertices) != vertex_count:
                continue
            coords = [0.] * (vertex_count * 3)
            mesh.vertices.foreach_get('co', coords)
            positions = tuple(zip(coords[0::3], coords[1::3], coords[2::3]))
            from math import isfinite
            matrix = _matrix_token(evaluated.matrix_world)
            if not all(isfinite(x) for x in coords) or not all(isfinite(x) for x in matrix):
                continue
            rows[identity] = (positions, matrix, mesh_ptr, mesh_revision)
        finally:
            evaluated.to_mesh_clear()
    if epoch == _frame_epochs.get(scene_key):
        _dynamic_serial += 1
        _dynamic_packets[viewport] = (_generation, epoch, frame, rows, _dynamic_serial)
        if len(rows) == len(plan[1]) and source[5] == _dynamic_graph_serial:
            _dynamic_reuse[viewport] = (source, rows, _dynamic_serial)


def _native_frame_publication(scene, packet):
    """Compose completed native pose primitives with the stable author plan."""
    from math import isfinite
    from ..core import bone_author_follow as follow
    from ..core.single_bake_restore import frozen_proxy
    scene_key = scene.as_pointer()
    planned = _frame_plans.get(scene_key)
    if planned is None or planned[0] != _generation:
        return None
    by_id = {(r[2], r[4], r[5]): r for r in packet[9]}
    matrices, worlds = {}, {}
    for row in packet[9]:
        arm = scene.objects.get(row[0])
        if arm is None or arm.mode == 'EDIT' or arm.session_uid != row[1] or arm.s1_armature_uuid != row[2]:
            continue
        bone = arm.data.bones.get(row[3])
        if bone is None or bone.s1_bone_physics.bone_uuid != row[4] or bone.s1_bone_physics.body_uuid != row[5]:
            continue
        matrix = Matrix(tuple(row[7][i:i+4] for i in range(0,16,4)))
        if follow._finite_invertible(matrix):
            worlds[(row[2], row[4], row[5])] = matrix
    for arm_name, arm_uid, bone_name, proxy_name, proxy_uid, identity, bone_uuid, body_uuid, offset, authority, record in planned[1]:
        arm = scene.objects.get(arm_name); proxy = scene.objects.get(proxy_name)
        if (arm is None or proxy is None or frozen_proxy(scene, proxy) or arm.mode == 'EDIT' or arm.session_uid != arm_uid
                or proxy.session_uid != proxy_uid or proxy.as_pointer() != identity
                or proxy.get('s1_armature_uuid') != arm.s1_armature_uuid
                or proxy.get('s1_bone_uuid') != bone_uuid or proxy.get('_s1_solver_uuid') != body_uuid
                or proxy.get(follow._AUTHOR_RECORD) != record):
            continue
        bone = arm.data.bones.get(bone_name)
        if (bone is None or not bone.s1_bone_physics.enabled or bone.s1_bone_physics.proxy != proxy
                or bone.s1_bone_physics.bone_uuid != bone_uuid or bone.s1_bone_physics.body_uuid != body_uuid):
            continue
        if authority == 'baseline':
            baseline_key = (scene_key, arm.as_pointer(), bone_name, identity)
            if baseline_key not in follow._seen or baseline_key in follow._unproven or _matrix_token(follow._seen[baseline_key][2]) != offset:
                continue
        item = by_id.get((arm.s1_armature_uuid, bone_uuid, body_uuid))
        world = worlds.get((arm.s1_armature_uuid, bone_uuid, body_uuid))
        if item is None or item[6] != 'PDRD' or world is None:
            continue
        matrix = world @ Matrix(tuple(offset[i:i+4] for i in range(0,16,4)))
        if follow._finite_invertible(matrix):
            matrices[identity] = _matrix_token(matrix)
    links = {}
    arm_cache, endpoint_cache, point_cache = {}, {}, {}
    def endpoint(arm_key, ep):
        key = (arm_key, ep)
        if key in endpoint_cache:
            return endpoint_cache[key]
        arm_name, arm_uid, arm_uuid = arm_key
        if arm_key not in arm_cache:
            arm = scene.objects.get(arm_name)
            arm_cache[arm_key] = (arm if arm is not None and arm.mode != 'EDIT'
                                  and arm.session_uid == arm_uid and arm.s1_armature_uuid == arm_uuid else None)
        arm = arm_cache[arm_key]
        if arm is None:
            endpoint_cache[key] = None
            return None
        name, bone_uuid, body_uuid, proxy_name, proxy_uid, identity = ep
        bone = arm.data.bones.get(name); proxy = scene.objects.get(proxy_name)
        world = worlds.get((arm_uuid, bone_uuid, body_uuid))
        if (bone is None or proxy is None or world is None or proxy.session_uid != proxy_uid
                or proxy.as_pointer() != identity or proxy.get('s1_armature_uuid') != arm_uuid
                or proxy.get('s1_bone_uuid') != bone_uuid or proxy.get('_s1_solver_uuid') != body_uuid
                or not proxy.get('s1_bone_proxy_owned') or not bone.s1_bone_physics.enabled
                or bone.s1_bone_physics.proxy != proxy or bone.s1_bone_physics.bone_uuid != bone_uuid
                or bone.s1_bone_physics.body_uuid != body_uuid):
            world = None
        endpoint_cache[key] = world
        return world
    for view_key, rows in _frame_link_plans.get(scene_key, {}).items():
        segments = []
        for arm_name, arm_uid, arm_uuid, ep_a, ep_b, anchor_a, anchor_b, selected, color in rows:
            arm_key = (arm_name, arm_uid, arm_uuid)
            points = []
            for ep, anchor in ((ep_a, anchor_a), (ep_b, anchor_b)):
                key = (arm_key, ep, tuple(anchor))
                if key not in point_cache:
                    world = endpoint(arm_key, ep)
                    point = tuple(world @ Vector(anchor)) if world is not None else None
                    point_cache[key] = point if point is not None and all(isfinite(v) for v in point) else None
                point = point_cache[key]
                if point is None:
                    break
                points.append(point)
            if len(points) == 2:
                segments.append((points[0], points[1], selected, color))
        links[view_key] = tuple(segments)
    return matrices, links


def _consume_native_completion(scene, packet):
    """Publish exactly this completed pose for the current overlay epoch."""
    from ..core import rigid_pose
    key = scene.as_pointer()
    epoch = _frame_epochs.get(key)
    if (not _registered or _rebuilding or epoch is None or not _identity_ready()
            or packet is None or rigid_pose.pose_completion(scene) is not packet):
        return False
    generation = _generation
    token = (generation, epoch, scene.frame_current, float(scene.frame_subframe), packet[1])
    if _native_consumed.get(key) == token and key in _frame_publications:
        return True
    try:
        completed = _native_frame_publication(scene, packet)
        if (completed is None or generation != _generation or _frame_epochs.get(key) != epoch
                or rigid_pose.pose_completion(scene) is not packet):
            return False
        _frame_publications[key] = (generation, epoch, float(scene.frame_current_final), completed[0], completed[1])
        _native_consumed[key] = token
        _redraw()
        return True
    except Exception as exc:
        _frame_publications.pop(key, None)
        _native_consumed.pop(key, None)
        print('PPF bone overlay: native completion unavailable:', exc)
        return False


def native_pose_completed(scene):
    """Observer invoked after core pose commit; never touches dynamic PC2."""
    from ..core import rigid_pose
    if _frame_publishing:
        return False
    return _consume_native_completion(scene, rigid_pose.pose_completion(scene))


@persistent
def _frame_placement_post(scene, depsgraph=None):
    global _frame_publishing
    if not _registered or _rebuilding or _frame_publishing or depsgraph is None or not _identity_ready():
        _frame_publications.pop(scene.as_pointer(), None)
        return
    try:
        from ..core.capture_origin import is_timeline_batch_active
        if is_timeline_batch_active():
            _frame_publications.pop(scene.as_pointer(), None)
            return
    except Exception:
        pass
    from ..core import rigid_pose
    key = scene.as_pointer()
    epoch = _frame_epochs.get(key)
    if epoch is None:
        return
    generation = _generation
    _frame_publishing = True
    try:
        try:
            _dynamic_frame(scene, depsgraph, epoch)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError) as exc:
            for viewport in tuple(_dynamic_packets):
                if viewport[3] == key:
                    _dynamic_packets.pop(viewport, None)
            print('PPF dynamic overlay frame unavailable:', exc)
        if rigid_pose.has_bone_pose_cache(scene):
            packet = rigid_pose.pose_completion(scene)
            if packet is None:
                return
            _consume_native_completion(scene, packet)
            return
        planned = _frame_plans.get(key)
        if planned is None or planned[0] != generation:
            return
        matrices = {}
        evaluated_arms = {}
        from ..core import bone_author_follow as follow
        from ..core.single_bake_restore import frozen_proxy
        for arm_name, arm_uid, bone_name, proxy_name, proxy_uid, identity, bone_uuid, body_uuid, offset, authority, record in planned[1]:
            arm = scene.objects.get(arm_name)
            proxy = scene.objects.get(proxy_name)
            if (arm is None or proxy is None or frozen_proxy(scene, proxy) or arm.mode == 'EDIT' or arm.session_uid != arm_uid or proxy.session_uid != proxy_uid
                    or not arm.s1_armature_uuid or proxy.get('s1_armature_uuid') != arm.s1_armature_uuid
                    or proxy.as_pointer() != identity or proxy.get('s1_bone_uuid') != bone_uuid
                    or proxy.get('_s1_solver_uuid') != body_uuid
                    or proxy.get(follow._AUTHOR_RECORD) != record):
                continue
            bone = arm.data.bones.get(bone_name)
            if (bone is None or not bone.s1_bone_physics.enabled or bone.s1_bone_physics.proxy != proxy
                    or bone.s1_bone_physics.bone_uuid != bone_uuid or bone.s1_bone_physics.body_uuid != body_uuid):
                continue
            if authority == 'baseline':
                baseline_key = (key, arm.as_pointer(), bone_name, identity)
                if baseline_key not in follow._seen or baseline_key in follow._unproven or _matrix_token(follow._seen[baseline_key][2]) != offset:
                    continue
            ev = evaluated_arms.get(arm_uid)
            if ev is None:
                ev = arm.evaluated_get(depsgraph)
                evaluated_arms[arm_uid] = ev
            pose = ev.pose.bones.get(bone_name)
            if pose is None:
                continue
            mat = ev.matrix_world @ pose.matrix @ Matrix(tuple(offset[i:i+4] for i in range(0,16,4)))
            if follow._finite_invertible(mat):
                matrices[identity] = _matrix_token(mat)
        links = {}
        # Cross-link plans are prepared by the stable producer per viewport.
        for view_key, rows in _frame_link_plans.get(key, {}).items():
            segments = []
            for arm_name, arm_uid, arm_uuid, endpoint_a, endpoint_b, anchor_a, anchor_b, selected, color in rows:
                arm = scene.objects.get(arm_name)
                if (arm is None or arm.mode == 'EDIT' or arm.session_uid != arm_uid
                        or not arm_uuid or arm.s1_armature_uuid != arm_uuid):
                    continue
                valid = True
                for bone_name, bone_uuid, body_uuid, proxy_name, proxy_uid, identity in (endpoint_a, endpoint_b):
                    bone = arm.data.bones.get(bone_name)
                    proxy = scene.objects.get(proxy_name)
                    if (bone is None or proxy is None or proxy.session_uid != proxy_uid
                            or proxy.as_pointer() != identity or not proxy.get('s1_bone_proxy_owned')
                            or proxy.get('s1_armature_uuid') != arm_uuid
                            or proxy.get('s1_bone_uuid') != bone_uuid or proxy.get('_s1_solver_uuid') != body_uuid
                            or not bone.s1_bone_physics.enabled or bone.s1_bone_physics.proxy != proxy
                            or bone.s1_bone_physics.bone_uuid != bone_uuid
                            or bone.s1_bone_physics.body_uuid != body_uuid):
                        valid = False
                        break
                if not valid:
                    continue
                a_name, b_name = endpoint_a[0], endpoint_b[0]
                ev = evaluated_arms.get(arm_uid)
                if ev is None:
                    ev = arm.evaluated_get(depsgraph)
                    evaluated_arms[arm_uid] = ev
                a, b = ev.pose.bones.get(a_name), ev.pose.bones.get(b_name)
                if a is None or b is None:
                    continue
                from math import isfinite
                point_a = tuple(ev.matrix_world @ a.matrix @ Vector(anchor_a))
                point_b = tuple(ev.matrix_world @ b.matrix @ Vector(anchor_b))
                if all(isfinite(v) for v in (*point_a, *point_b)):
                    segments.append((point_a, point_b, selected, color))
            links[view_key] = tuple(segments)
        if _generation == generation and _frame_epochs.get(key) == epoch:
            _frame_publications[key] = (_generation, epoch, float(scene.frame_current_final), matrices, links)
            _redraw()
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError) as exc:
        _frame_publications.pop(key, None)
        print('PPF bone overlay: frame placement unavailable:', exc)
    finally:
        _frame_publishing = False


def _capture_view_impl(context, generation):
    """Build one immutable viewport snapshot after an actual evaluation barrier."""
    global _geometry_serial, _publication_serial
    if generation != _generation or not _identity_ready():
        return None
    # Undo post only schedules this future event-loop operation. Successful
    # evaluation, rather than elapsed time, qualifies the newly restored IDs.
    evaluation_started = perf_counter()
    context.view_layer.update()
    _cpu_stats['evaluation_ms'].append((perf_counter()-evaluation_started)*1000.)
    if generation != _generation or not _identity_ready():
        return None
    depsgraph = context.evaluated_depsgraph_get()
    settings = context.scene.s1_bone_display
    options = (bool(settings.faces), bool(settings.edges), bool(settings.in_front), float(settings.opacity))
    key = _viewport_key(context)
    pose_targets = set()
    pose_plan = []
    if context.mode == 'EDIT_ARMATURE':
        pose_matrices = _edit_bone_display_matrices(context)
    else:
        pose_matrices = _pose_display_matrices(context, depsgraph, targets=pose_targets, plan=pose_plan)
    _frame_known_targets[context.scene.as_pointer()] = frozenset(pose_targets)
    _frame_plans[context.scene.as_pointer()] = (_generation, tuple(pose_plan))
    geometry_cache = _geometry_snapshots.get(key, {})
    stable_index = _geometry_stable_keys.get(key, {})
    staged_geometry = {}
    staged_stable = {}
    source_rows = []
    entries = []
    dynamic_plan = []
    fast_unsupported = False
    proxy_enabled = settings.enabled and settings.proxy_enabled and (settings.faces or settings.edges)
    links_enabled = settings.enabled and settings.cross_links
    binding_rows = tuple(bindings(context)) if proxy_enabled or links_enabled else ()
    if proxy_enabled:
        from ..models.bone_bindings import effective_preview_color
        for proxy, model, selected, owner in binding_rows:
            if generation != _generation or not _identity_ready():
                return None
            # The shared source-pivot API stays synchronous in this stable
            # producer; it is never called by draw and no source RNA is cached.
            identity = proxy.as_pointer()
            mesh = proxy.data
            mesh_ptr = mesh.as_pointer()
            stable_proxy_key = _stable_proxy_key(proxy)
            stable_mesh_key = f'{stable_proxy_key}|{mesh.name}'
            _mesh_pointer_to_stable[mesh_ptr] = stable_mesh_key
            _mesh_name_to_stable[mesh.name] = stable_mesh_key
            mesh_signature = (len(mesh.vertices), len(mesh.polygons), _mesh_bbox_signature(mesh))
            # Frame-sensitive evaluated geometry stays conservative. Plain
            # rigid proxies have no frame/pose/world matrix in their mesh token.
            visible_modifiers = [m for m in proxy.modifiers if m.show_viewport]
            dynamic_fast = (all(m.type == 'MESH_CACHE' for m in visible_modifiers)
                            and bool(visible_modifiers or mesh.shape_keys))
            if not dynamic_fast and (visible_modifiers or mesh.shape_keys):
                fast_unsupported = True
            dynamic_frame = (float(context.scene.frame_current_final)
                             if not dynamic_fast and (proxy.modifiers or mesh.shape_keys) else None)
            shape_keys = mesh.shape_keys
            shape_signature = ((shape_keys.name, len(shape_keys.key_blocks))
                               if shape_keys is not None else 0)
            token = (
                stable_proxy_key,
                proxy.get('_s1_solver_uuid'),
                proxy.get('s1_bone_uuid'),
                stable_mesh_key,
                mesh_signature,
                proxy.mode,
                _mesh_revisions.get(stable_mesh_key, 0),
                0 if dynamic_fast else _object_revisions.get(stable_proxy_key, 0),
                dynamic_frame,
                tuple((modifier.name, modifier.type, bool(modifier.show_viewport))
                      for modifier in proxy.modifiers),
                shape_signature,
            )
            cached = geometry_cache.get(identity)
            if cached is None:
                previous_identity = stable_index.get(stable_proxy_key)
                if previous_identity is not None and previous_identity != identity:
                    previous = geometry_cache.get(previous_identity)
                    if previous is not None:
                        cached = previous
            if cached is not None and cached[0] == token:
                positions, edges, triangles = cached[1]
                serial = cached[2]
            else:
                geometry_started = perf_counter()
                positions, edges, triangles = geometry(proxy, depsgraph, _local=True)
                _cpu_stats['local_geometry_ms'].append((perf_counter()-geometry_started)*1000.)
                _geometry_serial += 1
                serial = _geometry_serial
            staged_geometry[identity] = (token, (positions, edges, triangles), serial)
            staged_stable[stable_proxy_key] = identity
            matrix = pose_matrices.get(identity) or _model_matrix(context, proxy, depsgraph)
            source_rows.append((identity, serial, matrix))
            if positions and (not settings.selected_only or selected):
                color = tuple(float(value) for value in effective_preview_color(owner, model))
                entries.append((positions, edges, triangles, color, bool(selected), (identity, serial), matrix))
                if dynamic_fast:
                    dynamic_plan.append((proxy.name, proxy.session_uid, identity,
                                         mesh.session_uid, len(positions), stable_mesh_key,
                                         _mesh_revisions.get(stable_mesh_key, 0)))
    if generation != _generation or not _identity_ready():
        return None
    if settings.enabled and settings.proxy_enabled and (settings.faces or settings.edges):
        _geometry_snapshots[key] = staged_geometry
        _geometry_stable_keys[key] = staged_stable
    link_plan = []
    segments = _cross_link_segments(context, plan=link_plan, binding_rows=binding_rows) if links_enabled else ()
    scene_key = context.scene.as_pointer()
    new_dynamic_plan = (_generation, tuple(dynamic_plan))
    plan_changed = _dynamic_plans.get(key) != new_dynamic_plan
    _dynamic_plans[key] = new_dynamic_plan
    if not dynamic_plan:
        _dynamic_packets.pop(key, None)
        _dynamic_reuse.pop(key, None)
    # The first producer runs after an evaluation barrier, including when no
    # frame-change callback has fired since opening a saved scene.
    epoch = _frame_epochs.setdefault(scene_key, 0)
    if dynamic_plan:
        try:
            _dynamic_frame_view(context.scene, depsgraph, epoch, key, reuse=True)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError) as exc:
            _dynamic_packets.pop(key, None)
            _dynamic_reuse.pop(key, None)
            print('PPF dynamic overlay frame unavailable:', exc)
    _frame_link_plans.setdefault(scene_key, {})[key] = tuple(link_plan)
    covered = pose_targets | {row[2] for row in dynamic_plan}
    if (context.mode != 'EDIT_ARMATURE' and not fast_unsupported
            and all(item[5][0] in covered for item in entries)
            and len(segments) == len(link_plan)):
        _fast_views[key] = _generation
    else:
        _fast_views.pop(key, None)
    if epoch is not None and generation == _generation:
        previous_frame = _frame_publications.get(scene_key)
        frame_links = dict(previous_frame[4]) if previous_frame and previous_frame[:2] == (generation, epoch) else {}
        frame_links[key] = segments
        _frame_publications[scene_key] = (generation, epoch, float(context.scene.frame_current_final), pose_matrices, frame_links)
    if _live_preview_enabled(context.scene):
        try:
            _build_live_preview_plan(context)
        except Exception:
            _live_preview_plans.pop(scene_key, None)
    else:
        _live_preview_plans.pop(scene_key, None)
        _live_preview.pop(scene_key, None)
    link_style = (tuple(float(v) for v in settings.cross_link_color), float(settings.cross_link_width),
                  bool(settings.cross_link_in_front))
    previous = _view_publications.get(key)
    source_token = tuple(source_rows)
    source_token = (source_token, segments)
    if previous is None or previous[0] != source_token:
        _publication_serial += 1
        previous = (source_token, _publication_serial, perf_counter())
        _view_publications[key] = previous
    return key, (options, tuple(entries), previous[2], previous[1],
                 tuple(sorted(row[0] for row in source_rows)), segments, link_style)


def _refresh_snapshots(generation):
    """Resolve fresh UI contexts per tick; never cache their RNA wrappers."""
    global _snapshots, _snapshot_serial
    staged = {}
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is None:
                continue
            with bpy.context.temp_override(window=window, area=area, region=region):
                result = _capture_view(bpy.context, generation)
            if result is not None:
                key, snapshot = result
                staged[key] = snapshot
    if generation == _generation and _identity_ready():
        from ..core.bone_scale_preview import forget_view
        for key in _snapshots.keys() - staged.keys():
            forget_view(key)
        _snapshots = staged
        _snapshot_serial += 1
        for key in tuple(_geometry_snapshots):
            if key not in staged:
                _geometry_snapshots.pop(key, None)
                _geometry_stable_keys.pop(key, None)
                _view_publications.pop(key, None)
        for key in tuple(_gpu_views):
            if key not in staged:
                _gpu_views.pop(key, None)
                forget_view(key)
        for key in tuple(_dynamic_reuse):
            if key not in staged:
                _dynamic_reuse.pop(key, None)
        _known_proxy_meshes.clear()
        _known_proxy_meshes.update(
            cached[0][3] for viewport in _geometry_snapshots.values() for cached in viewport.values()
        )


def gpu_cache_metrics(reset=False):
    """Bounded primitive diagnostics for private profiling; no mesh/RNA reads."""
    result = {key: value for key, value in _gpu_stats.items()
              if key not in ('draw_ms', 'upload_ms')}
    for key in ('draw_ms', 'upload_ms'):
        samples = sorted(_gpu_stats[key])
        result[key] = {'n': len(samples),
                       'p95': samples[min(len(samples)-1, int(len(samples)*.95))] if samples else 0.,
                       'max': max(samples, default=0.)}
    for key, values in _cpu_stats.items():
        samples = sorted(values)
        result[key] = {'n': len(samples),
                       'p95': samples[min(len(samples)-1, int(len(samples)*.95))] if samples else 0.,
                       'max': max(samples, default=0.)}
    result['viewports'] = len(_gpu_views)
    now = perf_counter()
    result['displays'] = [
        {'viewport': key, 'revision': view['display_revision'],
         'age_ms': (now-view['display_birth'])*1000. if view['display'] else None,
         'inflight_revision': (view['inflight'][3] if len(view['inflight']) > 3
                               else max((item[5][1] for item in view['inflight'][1]), default=0))
                              if view['inflight'] else None}
        for key, view in _gpu_views.items()]
    if reset:
        _gpu_stats['shaders'] = _gpu_stats['batches'] = 0
        _gpu_stats['draw_ms'].clear()
        _gpu_stats['upload_ms'].clear()
        for samples in _cpu_stats.values():
            samples.clear()
    return result


def _upload_view(key, snapshot):
    """Bound GPU uploads per callback; keep the last complete display meanwhile.

    A single driver call cannot be interrupted. Record its actual duration so a
    slow first allocation cannot be hidden by the soft between-proxy budget.
    """
    view = _gpu_views.get(key)
    if view is None:
        view = {'shader': gpu.shader.from_builtin('UNIFORM_COLOR'),
                'link_shader': gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR'),
                'batches': {}, 'display': None, 'inflight': None,
                'latest': None, 'latest_birth': 0., 'inflight_birth': 0.,
                'display_birth': 0., 'display_revision': 0, 'identities': None,
                'link_key': None, 'link_batches': (), 'dynamic': {},
                'display_items': (), 'model_cache': {}}
        _gpu_views[key] = view
        _gpu_stats['shaders'] += 2
    shader = view['shader']
    now = perf_counter()
    # CPU publication removes a retired owner immediately. Geometry serial
    # changes alone never cancel a valid upload. Lifecycle clears the whole view.
    # Owner membership is published with the completed CPU snapshot. A dirty
    # geometry cache may be empty while this snapshot remains safe to display.
    identities = snapshot[4]
    if view['identities'] != identities:
        view.update(identities=identities, inflight=None, display=None,
                    display_revision=0, display_birth=now)
        view['batches'].clear()
    if (view['display'] is snapshot and view['latest'] is snapshot
            and view['inflight'] is None):
        return view
    if view['latest'] is not snapshot:
        view['latest'] = snapshot
        view['latest_birth'] = snapshot[2] if len(snapshot) > 2 else now
    if view['inflight'] is None:
        view['inflight'] = view['latest']
        view['inflight_birth'] = view['latest_birth']
    target = view['inflight']  # Fixed primitive snapshot until fully uploaded.
    started = perf_counter()
    needed = {item[5] for item in target[1]}
    current_geometry = {(identity, cached[2])
                        for identity, cached in _geometry_snapshots.get(key, {}).items()}
    retained = needed | current_geometry | ({item[5] for item in view['display'][1]}
                         if view['display'] else set())
    for geometry_key in tuple(view['batches']):
        if geometry_key not in retained:
            view['batches'].pop(geometry_key)
    for item in target[1]:
        positions, edges, triangles, _color, _selected, geometry_key = item[:6]
        if geometry_key in view['batches']:
            continue
        upload_start = perf_counter()
        face_batch = (batch_for_shader(shader, 'TRIS', {'pos': positions}, indices=triangles)
                      if triangles else None)
        # Build fallback wires once, independent of selection/style changes.
        draw_edges = edges or tuple(sorted({tuple(sorted((tri[i], tri[(i+1) % 3])))
                                            for tri in triangles for i in range(3)}))
        edge_batch = (batch_for_shader(shader, 'LINES', {'pos': positions}, indices=draw_edges)
                      if draw_edges else None)
        view['batches'][geometry_key] = (face_batch, edge_batch, bool(edges))
        _gpu_stats['batches'] += int(face_batch is not None) + int(edge_batch is not None)
        _gpu_stats['upload_ms'].append((perf_counter()-upload_start)*1000.)
        if perf_counter()-started >= _GPU_UPLOAD_BUDGET:
            break
    if needed.issubset(view['batches']):
        revision = (target[3] if len(target) > 3
                    else max((item[5][1] for item in target[1]), default=0))
        # Style-only publication does not pretend old geometry became younger.
        if view['display'] is None or revision != view['display_revision']:
            view['display_birth'] = view['inflight_birth']
        view['display_revision'] = revision
        if view['display'] is not target:
            view['display'] = target
            # Sorting and Matrix construction move out of the per-redraw draw loop.
            view['display_items'] = tuple(sorted(target[1],
                                                key=lambda item: (item[4], item[3])))
            view['model_cache'] = {}
        view['inflight'] = None
        latest_needed = {item[5] for item in view['latest'][1]}
        for geometry_key in tuple(view['batches']):
            if geometry_key not in needed | current_geometry | latest_needed:
                view['batches'].pop(geometry_key)
        if view['latest'] is not target:
            bpy.context.region.tag_redraw()
    else:
        bpy.context.region.tag_redraw()
    return view


def _dynamic_vertex_buffer(fmt, positions):
    vertex = gpu.types.GPUVertBuf(format=fmt, len=len(positions))
    vertex.attr_fill(id='pos', data=positions)
    return vertex


def _dynamic_packet_row(packet, identity):
    row = packet[3].get(identity)
    if row is None or _mesh_revisions.get(row[2], 0) != row[3]:
        return None
    return row


def _dynamic_display_row(packet, viewport, geometry_key):
    identity, serial = geometry_key
    row = _dynamic_packet_row(packet, identity)
    cached = _geometry_snapshots.get(viewport, {}).get(identity)
    if (row is None or cached is None or cached[2] != serial
            or cached[0][3] != row[2] or cached[0][6] != row[3]):
        return None
    return row


def scale_handoff_keys(key):
    """Only serials already eligible for draw or retained in the GPU queue."""
    view = _gpu_views.get(key, {})
    snapshots = (_snapshots.get(key), view.get('display'), view.get('latest'), view.get('inflight'))
    return {item[5] for snapshot in snapshots if snapshot is not None for item in snapshot[1]}


def scale_handoff_views(scene_id):
    views = set(_gpu_views) | set(_snapshots)
    return {key: scale_handoff_keys(key) for key in views if key[3] == scene_id}


def _scale_draw_model(model, geometry_key, active, handoff):
    identity = geometry_key[0]
    if active is not None and identity in active:
        model = model @ active[identity]
    if handoff is not None and geometry_key in handoff:
        model = model @ handoff[geometry_key]
    return model


def _note_draw_context(context):
    """Selection/visibility edits redraw the viewport without a depsgraph
    event. The draw handler compares a cheap stamp and arms ONE producer
    pass when it changed; an idle viewport never arms anything."""
    global _draw_stamp, _ui_check_pending
    # Let the producer's signature compare decide whether anything changed;
    # arming it costs one bounded pass that sleeps again when equal.
    try:
        if context.mode == 'EDIT_ARMATURE' and context.object and context.object.type == 'ARMATURE':
            edit_bones = context.object.data.edit_bones
            bone_stamp = tuple((b.name, bool(b.select or b.select_head or b.select_tail), bool(b.hide))
                               for b in edit_bones)
            active_name = edit_bones.active.name if edit_bones.active is not None else ''
        else:
            bones = (getattr(context, 'selected_pose_bones', None)
                     or getattr(context, 'selected_bones', None) or ())
            bone_rows = []
            for b in bones:
                bd = getattr(b, 'bone', b)
                bp = getattr(bd, 's1_bone_physics', None)
                if bp is not None:
                    bone_rows.append((bd.name, bool(bp.enabled),
                                      bp.proxy.as_pointer() if bp.proxy else 0))
                else:
                    bone_rows.append((b.name, False, 0))
            bone_stamp = tuple(bone_rows)
            active_name = (context.object.data.bones.active.name
                           if context.object and context.object.type == 'ARMATURE'
                           and context.object.data.bones.active is not None else '')
        display = getattr(getattr(context, 'scene', None), 's1_bone_display', None)
        display_enabled = bool(getattr(display, 'enabled', False))
        stamp = (
            context.scene.as_pointer() if context.scene else 0,
            context.mode,
            context.object.as_pointer() if context.object else 0,
            active_name,
            tuple(o.as_pointer() for o in (context.selected_objects or ())),
            bone_stamp,
            getattr(context.view_layer, 'name', '') if context.view_layer else '',
            bool(getattr(context.space_data, 'local_view', False)),
            bool(getattr(getattr(context.space_data, 'overlay', None), 'show_overlays', True)),
            display_enabled,
            bool(getattr(display, 'proxy_enabled', True)),
            bool(getattr(display, 'selected_only', False)),
        )
    except (ValueError, RuntimeError, AttributeError, ReferenceError):
        return
    if stamp == _draw_stamp:
        return
    _draw_stamp = stamp
    if display_enabled:
        _ui_check_pending = True
        _ensure_producer()


def draw():
    # Completed primitive snapshots only; no retired Mesh/Object/owner reads.
    if _rebuilding or _producer_running or not _registered or not _identity_ready():
        return
    if not idle_guard.gpu_display_enabled():
        return
    context = bpy.context
    if (not context.area or context.area.type != 'VIEW_3D'
            or not context.region or context.region.type != 'WINDOW'
            or not context.space_data.overlay.show_overlays):
        return
    _note_draw_context(context)
    key = _viewport_key(context)
    snapshot = _snapshots.get(key)
    if snapshot is None:
        return
    started = perf_counter()
    blend = gpu.state.blend_get()
    depth = gpu.state.depth_test_get()
    mask = gpu.state.depth_mask_get()
    width = gpu.state.line_width_get()
    try:
        view = _upload_view(key, snapshot)
        if view['display'] is None:
            return
        (faces, edges_enabled, in_front, opacity), _raw_items = view['display'][:2]
        items = view['display_items']
        if not items and _raw_items:
            items = tuple(sorted(_raw_items, key=lambda item: (item[4], item[3])))
            view['display_items'] = items
        shader = view['shader']
        segments, (link_color, link_width, link_in_front) = view['display'][5:7]
        scene_key = context.scene.as_pointer()
        live_entry = _live_preview.get(scene_key)
        live_matrices = (live_entry[1] if live_entry is not None
                         and live_entry[0] == _generation and live_entry[1] else None)
        epoch = _frame_epochs.get(scene_key)
        publication = _frame_publications.get(scene_key)
        current = (publication is not None and publication[0] == _generation and publication[1] == epoch)
        packet = _dynamic_packets.get(key)
        dynamic_current = (packet is not None and packet[0] == _generation and packet[1] == epoch)
        dynamic_ids = {r[2] for r in _dynamic_plans.get(key, (None, ()))[1]}
        if current:
            segments = publication[4].get(key, segments)
        elif epoch is not None and scene_key in _frame_known_targets:
            segments = ()

        link_shader = view['link_shader']
        if view['link_key'] != segments:
            groups = {}
            for a, b, selected, color in segments:
                # Keep authored color even while editing selected connections.
                # All keys/positions are copied scalars, never live RNA.
                groups.setdefault((selected, color), []).extend((a, b))
            view['link_batches'] = tuple(
                (selected, color, batch_for_shader(link_shader, 'LINES', {'pos': pts}))
                for (selected, color), pts in groups.items())
            view['link_key'] = segments
        # Build every dynamic buffer before drawing any dynamic member, so
        # allocation/upload failure cannot leave a partially rendered frame.
        dynamic_ready = {}
        try:
            if dynamic_current:
                for entry in items:
                    positions0, edges0, triangles0, _color, _selected, geometry_key0, _matrix = entry
                    identity0 = geometry_key0[0]
                    if identity0 not in dynamic_ids or identity0 not in packet[3]:
                        continue
                    row = _dynamic_display_row(packet, key, geometry_key0)
                    if row is None:
                        continue
                    positions, _current_matrix, mesh_ptr, mesh_revision = row
                    topology = (len(positions), edges0, triangles0)
                    resource = view['dynamic'].get(identity0)
                    if resource is None or resource[0] != topology:
                        fmt = gpu.types.GPUVertFormat()
                        fmt.attr_add(id='pos', comp_type='F32', len=3, fetch_mode='FLOAT')
                        faces_index = gpu.types.GPUIndexBuf(type='TRIS', seq=triangles0) if triangles0 else None
                        edge_index = gpu.types.GPUIndexBuf(type='LINES', seq=edges0) if edges0 else None
                        resource = [topology, fmt, faces_index, edge_index, None, None, None, None]
                        view['dynamic'][identity0] = resource
                    stamp = (packet[0], packet[1], packet[4])
                    if resource[4] != stamp:
                        vertex = _dynamic_vertex_buffer(resource[1], positions)
                        resource[5] = vertex
                        resource[6] = gpu.types.GPUBatch(type='TRIS', buf=vertex, elem=resource[2]) if resource[2] else None
                        resource[7] = gpu.types.GPUBatch(type='LINES', buf=vertex, elem=resource[3]) if resource[3] else None
                        resource[4] = stamp
                    dynamic_ready[identity0] = (resource[6], resource[7], bool(edges0))
        except (RuntimeError, TypeError, ValueError) as exc:
            print('PPF dynamic overlay GPU upload unavailable:', exc)
            return
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE' if in_front else 'LESS_EQUAL')
        gpu.state.depth_mask_set(False)
        from ..core import bone_scale_preview
        scale_preview = bone_scale_preview.matrices(key)
        handoff = bone_scale_preview.handoff_matrices(key)
        if handoff:
            bone_scale_preview.limit_handoff(key, scale_handoff_keys(key))
        model_cache = view['model_cache']
        batches = view['batches']
        base_model_view = gpu.matrix.get_model_view_matrix().copy()
        load_matrix = gpu.matrix.load_matrix
        uniform = shader.uniform_float
        line_width_set = gpu.state.line_width_set
        current_width = width
        last_color = None
        # One shader bind for all proxies; per-item only matrix load + draw.
        shader.bind()
        try:
            for item in items:
                _positions, _edges, _triangles, color, selected, geometry_key, matrix = item
                identity = geometry_key[0]
                dynamic_batches = dynamic_ready.get(identity)
                if identity in dynamic_ids:
                    if dynamic_batches is None:
                        continue
                    matrix = packet[3][identity][1]
                live_matrix = live_matrices.get(identity) if live_matrices is not None else None
                if live_matrix is not None:
                    # Read-only live pose preview; author data stays untouched.
                    matrix = live_matrix
                elif epoch is not None and identity in _frame_known_targets.get(scene_key, ()):
                    if not current or identity not in publication[3]:
                        continue
                    # A confirmed resize deliberately bridges this exact old
                    # geometry key while the current pose publication remains valid.
                    # Without a bridge an unconfirmed/outdated key is never drawn.
                    if handoff is None or geometry_key not in handoff:
                        cached = _geometry_snapshots.get(key, {}).get(identity)
                        if cached is None or cached[2] != geometry_key[1]:
                            continue
                        token = cached[0]
                        if (token[6] != _mesh_revisions.get(token[3], 0)
                                or token[7] != _object_revisions.get(token[0], 0)):
                            continue
                    matrix = publication[3][identity]
                cached_model = model_cache.get(identity)
                if cached_model is None or cached_model[0] != matrix:
                    model = Matrix(tuple(matrix[i:i+4] for i in range(0, 16, 4)))
                    model_cache[identity] = (matrix, model)
                else:
                    model = cached_model[1]
                if scale_preview or handoff:
                    model = _scale_draw_model(model, geometry_key, scale_preview, handoff)
                # Replacing the model-view top matrix is equivalent to
                # push_pop + multiply_matrix, with one C call instead of three.
                load_matrix(base_model_view @ model)
                face_batch, edge_batch, source_edges = dynamic_batches or batches[geometry_key]
                if faces and face_batch is not None:
                    face_color = (*color, opacity)
                    if face_color != last_color:
                        uniform('color', face_color)
                        last_color = face_color
                    face_batch.draw(shader)
                if edge_batch is not None and ((edges_enabled and source_edges) or (selected and faces)):
                    desired_width = 2.0 if selected else 1.0
                    if desired_width != current_width:
                        line_width_set(desired_width)
                        current_width = desired_width
                    edge_color = (1.0, 0.65, 0.12, 0.95) if selected else (*color, 0.65)
                    if edge_color != last_color:
                        uniform('color', edge_color)
                        last_color = edge_color
                    edge_batch.draw(shader)
        finally:
            # Restore the incoming model-view matrix for links and callers.
            load_matrix(base_model_view)

        # Anchors often lie inside opaque proxy/character surfaces. Only links
        # get this independent depth policy; proxy faces/wires retain theirs.
        gpu.state.depth_test_set('NONE' if link_in_front or in_front else 'LESS_EQUAL')
        for selected, color, batch in view['link_batches']:
            link_shader.bind()
            link_shader.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
            if selected:
                link_shader.uniform_float('lineWidth', link_width + min(1.5, link_width * 0.5))
                link_shader.uniform_float('color', (1.0, 0.85, 0.2, 1.0))
                batch.draw(link_shader)
            link_shader.uniform_float('lineWidth', link_width)
            link_shader.uniform_float('color', color)
            batch.draw(link_shader)

    finally:
        gpu.state.line_width_set(width)
        gpu.state.depth_mask_set(mask)
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)
        _gpu_stats['draw_ms'].append((perf_counter()-started)*1000.)


def _invalidate_snapshots(*, geometry=True):
    _dynamic_plans.clear()
    _dynamic_packets.clear()
    _dynamic_reuse.clear()
    _fast_views.clear()
    _pose_offset_diagnostics.clear()
    _frame_epochs.clear()
    _native_consumed.clear()
    _frame_publications.clear()
    _frame_known_targets.clear()
    _frame_plans.clear()
    _frame_link_plans.clear()
    global _generation, _snapshots, _snapshot_dirty, _ui_signature
    global _ui_check_pending, _live_preview_dirty, _live_preview_active
    global _live_preview_confirm_pending, _pose_transform_deferred, _bridge_entry_serial
    global _bridge_follow_pending, _bridge_wait_refresh
    _generation += 1
    _snapshots = {}
    _live_preview.clear()
    _live_preview_plans.clear()
    _live_preview_dirty = False
    _live_preview_active = False
    _live_preview_confirm_pending = False
    _pose_transform_deferred = False
    _bridge_entry_serial = -1
    _bridge_follow_pending = False
    _bridge_wait_refresh = False
    if geometry:
        from ..core.bone_scale_preview import clear_handoffs
        clear_handoffs()  # The corresponding GPU geometry keys are being retired.
        _geometry_snapshots.clear()
        _geometry_stable_keys.clear()
        _mesh_pointer_to_stable.clear()
        _mesh_name_to_stable.clear()
        _known_proxy_meshes.clear()
        _gpu_views.clear()
        _mesh_revisions.clear()
        _object_revisions.clear()
        _view_publications.clear()
    else:
        # Retain geometry snapshots, shaders and batches, but retire every
        # retained view's current display so the restored pose republish
        # cannot keep rendering a retained pre-undo frame. Batches/identities
        # stay intact for incremental reuse on the next upload.
        for view in _gpu_views.values():
            view['display'] = None
            view['latest'] = None
            view['inflight'] = None
            view['display_items'] = ()
            view['model_cache'] = {}
            view['display_revision'] = 0
            view['display_birth'] = 0.
            view['latest_birth'] = 0.
            view['inflight_birth'] = 0.
    _snapshot_dirty = True
    _ui_signature = None
    _ui_check_pending = True
    _display_scene_cache.clear()
    if _registered and not _rebuilding:
        try:
            if idle_guard.gpu_display_enabled():
                _ensure_producer()
        except Exception:
            pass


_layer_signatures = {}
_layer_pending = set()
_full_layer_sync_pending = True
_layer_msgbus_owner = object()


def _layer_window_changed():
    global _full_layer_sync_pending, _ui_check_pending
    if _registered:
        _full_layer_sync_pending = True
        _ui_check_pending = True
        _ensure_producer()


def _subscribe_layer_window():
    bpy.msgbus.clear_by_owner(_layer_msgbus_owner)
    bpy.msgbus.subscribe_rna(key=(bpy.types.Window, 'view_layer'),
                             owner=_layer_msgbus_owner, args=(),
                             notify=_layer_window_changed)


def _playback_active():
    wm = getattr(bpy.context, 'window_manager', None)
    if wm is None:
        return False
    try:
        return any(bool(getattr(getattr(w, 'screen', None), 'is_animation_playing', False))
                   for w in wm.windows)
    except Exception:
        return False


def _background_silence():
    """True while timeline sampling or viewport playback makes rebuilds wasteful."""
    try:
        from ..core.capture_origin import is_timeline_batch_active
        if is_timeline_batch_active():
            return True
    except Exception:
        pass
    return _playback_active()


@persistent
def _depsgraph_changed(_scene, depsgraph):
    """Primitive dirtiness only; mesh reads remain in the stable producer."""
    global _snapshot_dirty, _dynamic_graph_serial, _ui_check_pending, _live_preview_dirty
    global _live_preview_confirm_pending, _pose_transform_deferred
    # Invalidation is deliberately broader than the overlay's own object
    # dirtiness: dependencies may be arbitrary external driver inputs.
    _dynamic_graph_serial += 1
    if not _registered:
        return
    # GPU master off: the overlay is not drawn and the producer is asleep.
    # Skip the update walk and layer dirtiness; the property callback or
    # a future depsgraph update re-arms everything when the switch returns.
    if not idle_guard.gpu_display_enabled():
        return
    if not _identity_ready():
        # Never clear the retained geometry/GPU caches on a transient identity
        # barrier (Undo/Redo restores the same proxies). Still record real mesh
        # edits so a retained cache cannot show stale geometry after Undo S/T.
        try:
            for update in depsgraph.updates:
                item = update.id.original
                if isinstance(item, bpy.types.Mesh):
                    stable = _known_mesh_key(item)
                    if stable and stable in _known_proxy_meshes:
                        _mesh_revisions[stable] = _mesh_revisions.get(stable, 0) + 1
                        _snapshot_dirty = True
                elif isinstance(item, bpy.types.Object) and item.type == 'MESH' and item.get('s1_bone_proxy_owned'):
                    if item.mode == 'EDIT' and item.get('s1_bone_proxy_visibility_editing'):
                        continue
                    stable_obj = _stable_proxy_key(item)
                    if update.is_updated_geometry:
                        _object_revisions[stable_obj] = _object_revisions.get(stable_obj, 0) + 1
                    elif update.is_updated_transform:
                        _snapshot_dirty = True
                    if update.is_updated_geometry:
                        _snapshot_dirty = True
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        return
    if _background_silence():
        return
    scene_key = _scene.as_pointer()
    signature = tuple(layer.name for layer in _scene.view_layers)
    if _layer_signatures.get(scene_key) != signature:
        _layer_signatures[scene_key] = signature
        _layer_pending.add(scene_key)
        _snapshot_dirty = True
        _ui_check_pending = True
    if _handler is None:
        return
    try:
        transform_active = idle_guard.transform_active()
    except Exception:
        transform_active = False
    ctx_mode = getattr(bpy.context, 'mode', '')
    pose_transform_active = transform_active and ctx_mode in {'POSE', 'EDIT_ARMATURE'}
    live_wanted = _live_preview_enabled(_scene)
    live_update = False
    for update in depsgraph.updates:
        item = update.id.original
        # Preserve copied local geometry for unrelated proxies. Epochs are not
        # consumed, so every viewport independently observes the same update.
        if isinstance(item, bpy.types.Mesh):
            stable = _known_mesh_key(item)
            if stable and stable in _known_proxy_meshes:
                _mesh_revisions[stable] = _mesh_revisions.get(stable, 0) + 1
                _snapshot_dirty = True
        elif isinstance(item, bpy.types.Object):
            if item.type == 'MESH' and item.get('s1_bone_proxy_owned'):
                # The leased Edit mesh is rendered by Blender, and bindings()
                # excludes it. Its vertices cannot change any overlay row.
                if item.mode == 'EDIT' and item.get('s1_bone_proxy_visibility_editing'):
                    continue
                if update.is_updated_geometry:
                    stable_obj = _stable_proxy_key(item)
                    _object_revisions[stable_obj] = _object_revisions.get(stable_obj, 0) + 1
                    _snapshot_dirty = True
                if update.is_updated_transform:
                    if pose_transform_active:
                        # Pose/Edit bone drags move child proxies on every mouse
                        # move. Defer the full snapshot refresh until release
                        # so unchecked live_refresh stays static and fast.
                        _pose_transform_deferred = True
                    else:
                        _snapshot_dirty = True
            elif item.type == 'ARMATURE':
                if item.mode == 'EDIT' and (update.is_updated_geometry or update.is_updated_transform):
                    if pose_transform_active:
                        if live_wanted:
                            live_update = True
                        else:
                            _pose_transform_deferred = True
                    else:
                        _snapshot_dirty = True
                elif item.mode == 'POSE' and (update.is_updated_geometry or update.is_updated_transform):
                    if live_wanted:
                        live_update = True
                    elif pose_transform_active:
                        _pose_transform_deferred = True
        elif isinstance(item, bpy.types.Collection):
            _snapshot_dirty = True
        elif (isinstance(item, bpy.types.Armature) and update.is_updated_geometry
              and ctx_mode == 'EDIT_ARMATURE'):
            if pose_transform_active:
                if live_wanted:
                    live_update = True
                else:
                    _pose_transform_deferred = True
            else:
                _snapshot_dirty = True
    if _snapshot_dirty:
        _display_scene_cache.clear()
    if live_update:
        _live_preview_dirty = True
        if transform_active:
            _live_preview_confirm_pending = True
    if pose_transform_active and not live_wanted and not _snapshot_dirty:
        if _pose_transform_deferred:
            _ensure_producer()
        return
    if _snapshot_dirty or live_update:
        _ensure_producer()
    elif transform_active:
        # Static overlay during pose transform: bone motion alone does not
        # change the cached proxy snapshot, so do not arm the producer on
        # every mouse-move depsgraph update.
        return
    else:
        _ui_check_pending = True
        # Re-arm the one-shot producer for this event; it sleeps again once its
        # bounded pass finds nothing pending (no 30 Hz idle loop).
        _ensure_producer()


def _display_interval():
    rates = [getattr(scene.s1_bone_display, 'refresh_fps', 30)
             for scene in bpy.data.scenes
             if getattr(scene, 's1_bone_display', None) and scene.s1_bone_display.enabled]
    return 1. / max(rates) if rates else _REFRESH_INTERVAL


def _proxy_display_row(arm, bone, settings):
    proxy = settings.proxy
    pose_bone = arm.pose.bones.get(bone.name) if arm.pose is not None else None
    return (arm.as_pointer(), bone.name,
            pose_bone_hidden(pose_bone) if pose_bone is not None else bool(bone.hide),
            bool(settings.enabled), settings.physical_model,
            bool(settings.preview_color_custom), tuple(settings.preview_color),
            bool(settings.collision_filter_enabled), tuple(settings.collision_group_layers),
            bool(proxy.hide_viewport) if proxy is not None else False)


def _edit_display_row(arm, bone):
    return (arm.as_pointer(), bone.name, bool(bone.hide),
            tuple(bone.head), tuple(bone.tail), float(bone.roll),
            bool(bone.select or bone.select_head or bone.select_tail))


def _scene_arms(scene):
    return tuple(arm for arm in scene.objects if arm.type == 'ARMATURE')


def _structure_stamp(scene, arms):
    return (scene.session_uid, _generation, len(scene.objects),
            tuple((arm.as_pointer(), arm.data.as_pointer(), len(arm.data.bones), arm.mode)
                  for arm in arms))


def _scene_display_rows(context):
    """UI scalar signature for one scene, scanned in bounded per-tick slices.

    A full scan over 756 bones x 10 RNA fields took ~21 ms and ran once per
    second during viewport orbit, producing a periodic hitch.  The cached row
    list is rescanned 24 items per 30 Hz tick (<1 ms) so edits are noticed
    within about 0.8 s without ever running a full scan on a frame.
    """
    scene = context.scene
    scene_key = scene.as_pointer()
    arms = _scene_arms(scene)
    stamp = _structure_stamp(scene, arms)
    cached = _display_scene_cache.get(scene_key)
    if cached is None or cached['stamp'] != stamp:
        context = bpy.context
        current_edit_obj = context.object if context.mode == 'EDIT_ARMATURE' else None
        proxy_items = [(arm, bone, bone.s1_bone_physics)
                       for arm in arms if arm.mode != 'EDIT' or arm == current_edit_obj
                       for bone in arm.data.bones if bone.s1_bone_physics.proxy is not None]
        edit_items = [(arm, bone)
                      for arm in arms if arm.mode == 'EDIT'
                      for bone in arm.data.edit_bones]
        cached = {
            'stamp': stamp,
            'arms': arms,
            'proxy_items': proxy_items,
            'proxy_values': [_proxy_display_row(*item) for item in proxy_items],
            'edit_items': edit_items,
            'cursor': 0,
        }
        if len(_display_scene_cache) >= 8:
            _display_scene_cache.clear()
        _display_scene_cache[scene_key] = cached
    items = cached['proxy_items']
    if items:
        values = cached['proxy_values']
        count = len(items)
        cursor = cached['cursor']
        budget = min(24, count)
        try:
            for _ in range(budget):
                index = cursor % count
                cursor += 1
                fresh = _proxy_display_row(*items[index])
                if fresh != values[index]:
                    values[index] = fresh
        except (ReferenceError, AttributeError, TypeError):
            _display_scene_cache.pop(scene_key, None)
            return _scene_display_rows(context)
        cached['cursor'] = cursor % count
    edit_rows = tuple(_edit_display_row(arm, bone) for arm, bone in cached['edit_items'])
    link_rows = tuple((arm.as_pointer(), tuple((r.link_uuid, r.enabled, r.selected,
        r.bone_a_uuid, r.bone_b_uuid, tuple(r.anchor_a_bone), tuple(r.anchor_b_bone),
        r.tension_enabled, r.compression_enabled,
        r.preview_color_custom, tuple(r.preview_color)) for r in arm.s1_cross_links))
        for arm in cached['arms'])
    return (tuple(cached['proxy_values']) + edit_rows, link_rows)


def _display_signature():
    """Cheap UI state that can change without a depsgraph geometry update."""
    rows = []
    scene_rows = {}
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is None:
                continue
            with bpy.context.temp_override(window=window, area=area, region=region):
                context = bpy.context
                obj = context.object
                scene_key = context.scene.as_pointer()
                if scene_key not in scene_rows:
                    scene_rows[scene_key] = _scene_display_rows(context)
                bones = (getattr(context, 'selected_pose_bones', None) or
                         getattr(context, 'selected_bones', None) or ())
                viewport = _viewport_key(context)
                frame = None if _fast_views.get(viewport) == _generation else float(context.scene.frame_current_final)
                arm_visibility = tuple(
                    (arm.as_pointer(), arm.visible_get(view_layer=context.view_layer, viewport=context.space_data))
                    for arm in context.view_layer.objects if arm.type == 'ARMATURE'
                )
                layer_visibility = []
                layers = [context.view_layer.layer_collection]
                while layers:
                    layer = layers.pop()
                    layer_visibility.append((layer.as_pointer(), layer.exclude, layer.hide_viewport,
                                             layer.collection.hide_viewport))
                    layers.extend(layer.children)
                rows.append((viewport, context.mode, frame,
                             obj.as_pointer() if obj else 0,
                             tuple(item.as_pointer() for item in context.selected_objects),
                             tuple(bone.name for bone in bones),
                             bool(context.space_data.local_view), arm_visibility, tuple(layer_visibility),
                             scene_rows[scene_key]))
    return tuple(rows)


def _display_context_key():
    """Cheap identities and frame state that must bypass signature throttling."""
    rows = []
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is None:
                continue
            with bpy.context.temp_override(window=window, area=area, region=region):
                context = bpy.context
                viewport = _viewport_key(context)
                frame = None if _fast_views.get(viewport) == _generation else context.scene.frame_current_final
                obj = context.object
                bones = (getattr(context, 'selected_pose_bones', None) or
                         getattr(context, 'selected_bones', None) or ())
                rows.append((viewport, context.scene.as_pointer(), getattr(context.view_layer, 'name', ''), context.mode, frame,
                             obj.as_pointer() if obj else 0,
                             tuple(item.as_pointer() for item in context.selected_objects),
                             tuple(bone.name for bone in bones),
                             bool(context.space_data.local_view)))
    return tuple(rows)


@persistent
def _identity_pre(*_args, geometry=True):
    global _rebuilding
    _rebuilding = True
    _layer_signatures.clear()
    _layer_pending.clear()
    _invalidate_snapshots(geometry=geometry)
    _cancel_startup()


@persistent
def _undo_redo_pre(*_args):
    # Undo/redo restore transforms only: proxy mesh topology, copied geometry
    # and GPU batches do not change. Keep those caches and only republish the
    # restored pose matrices; a full geometry/GPU rebuild per Ctrl+Z is wasted.
    _identity_pre(geometry=False)


@persistent
def _identity_post(*_args):
    global _rebuilding, _ui_check_pending
    _rebuilding = False
    if _registered:
        _ui_check_pending = True
        _ensure_producer()


@persistent
def _load_pre(*_args):
    global _draw_stamp
    _draw_stamp = None
    _identity_pre(geometry=True)
    _remove_handler()


@persistent
def _load_post(*_args):
    global _visibility_pending, _full_layer_sync_pending
    _subscribe_layer_window()
    _visibility_pending = True
    _full_layer_sync_pending = True
    _identity_post()  # No Scene/Object/mesh reads before the future stable producer.


def _cancel_startup():
    if bpy.app.timers.is_registered(_startup_sync):
        bpy.app.timers.unregister(_startup_sync)


def _ensure_producer():
    if not bpy.app.timers.is_registered(_startup_sync):
        bpy.app.timers.register(_startup_sync, first_interval=0.0)


def wake_overlay(*, force=False):
    """Event-driven wake for the overlay producer (no resident timer).

    Called from edits/property callbacks/frame changes. The producer runs one
    bounded pass, keeps ticking only while work is pending, then returns None
    so an idle viewport has zero overlay timer callbacks and zero redraws.
    """
    global _snapshot_dirty, _ui_signature, _ui_check_pending
    if not _registered or _rebuilding:
        return
    try:
        if not idle_guard.gpu_display_enabled():
            return
    except Exception:
        return
    if force:
        _snapshot_dirty = True
    _ui_signature = None
    _ui_check_pending = True
    _display_scene_cache.clear()
    _ensure_producer()


def _sync_visibility():
    from ..core.bone_proxy_visibility import sync_scene
    for scene in bpy.data.scenes:
        sync_scene(scene)


def _startup_sync():
    global _producer_running, _visibility_pending, _snapshot_dirty, _ui_signature, _full_layer_sync_pending
    global _signature_checked_at, _signature_context, _ui_check_pending
    global _live_preview_dirty, _live_preview_active, _live_preview_confirm_pending
    global _pose_transform_deferred
    global _bridge_entry_serial, _bridge_follow_pending, _bridge_wait_refresh
    if not _registered:
        return None
    if _producer_running or not _identity_ready():
        return _REFRESH_INTERVAL
    if getattr(bpy.data, 'scenes', None) is None:
        return _REFRESH_INTERVAL
    generation = _generation
    producer_started = perf_counter()
    _producer_running = True
    try:
        layer = getattr(bpy.context, 'view_layer', None)
        if layer is None:
            return _REFRESH_INTERVAL
        if not idle_guard.gpu_display_enabled():
            # GPU master off: drop the draw handler and go to sleep without
            # the view-layer update / visibility scene scan. The property
            # callback _update_display -> _ensure_producer wakes this timer
            # again when the switch is turned on.
            _sync_handler()
            if _handler is None:
                _snapshots.clear()
                _gpu_views.clear()
                _live_preview.clear()
                _live_preview_plans.clear()
                _live_preview_active = False
                _live_preview_confirm_pending = False
                _pose_transform_deferred = False
                _bridge_entry_serial = -1
                _bridge_follow_pending = False
                _bridge_wait_refresh = False
                return None
        if _visibility_pending:
            layer.update()
            _sync_visibility()
            if generation != _generation or not _identity_ready():
                return _REFRESH_INTERVAL
            _visibility_pending = False
        if _layer_pending or _full_layer_sync_pending:
            from ..core.bone_proxy_visibility import protect_scene_layers
            scenes = tuple(bpy.data.scenes)
            live = {scene.as_pointer() for scene in scenes}
            if _full_layer_sync_pending:
                _layer_pending.update(live)
                _full_layer_sync_pending = False
            _layer_pending.intersection_update(live)
            for scene in scenes:
                key = scene.as_pointer()
                if key in _layer_pending:
                    protect_scene_layers(scene)
                    _layer_pending.discard(key)
        _sync_handler()
        if _handler is None:
            _snapshots.clear()
            _gpu_views.clear()
            _live_preview.clear()
            _live_preview_plans.clear()
            _live_preview_active = False
            _live_preview_confirm_pending = False
            _pose_transform_deferred = False
            _bridge_entry_serial = -1
            _bridge_follow_pending = False
            _bridge_wait_refresh = False
            return None  # Disabled displays sleep until their property callback wakes us.
        try:
            from ..core.capture_origin import is_timeline_batch_active
            if is_timeline_batch_active():
                return _display_interval()
        except Exception:
            pass
        if _playback_active() and not _snapshot_dirty:
            # Playback only animates pose/object transforms; static proxy
            # geometry snapshots stay valid, so skip the per-tick RNA scan.
            return _display_interval()
        if _live_preview_dirty or _live_preview_active or _live_preview_confirm_pending:
            changed, live_mode = _refresh_live_preview(generation)
            _live_preview_dirty = False
            if changed:
                _redraw()
            try:
                transform_active = idle_guard.transform_active()
            except Exception:
                transform_active = False
            if live_mode and transform_active:
                # One coalesced live-preview pass per display interval while
                # the modal transform remains active. No RNA signature scan.
                _live_preview_active = True
                _live_preview_confirm_pending = True
                if any(view.get('inflight') is not None for view in _gpu_views.values()):
                    _redraw_pending_views()
                return _display_interval()
            if _live_preview_active:
                # Transform just ended: enter the post-confirm bridge. Snapshot
                # entries may still carry pre-confirm proxy placements until the
                # frame-pump follow write-back lands and a fresh snapshot
                # refresh runs; keep the live matrices as the bridge display.
                _live_preview_active = False
                _bridge_entry_serial = _snapshot_serial
                _bridge_follow_pending = not _confirm_bridge_drained()
                _bridge_wait_refresh = False
                # Wake the existing frame-pump / follow confirm path once at end.
                _wake_author_confirm()
            if _live_preview_confirm_pending:
                if not _confirm_bridge_drained():
                    # Follow writes are still pending; keep bridging until the
                    # existing frame-pump confirm path settles them.
                    return _display_interval()
                if _bridge_follow_pending:
                    # The follow write-back has drained; the next snapshot
                    # refresh must publish those placements before the bridge
                    # releases. A refresh captured before drain is still stale.
                    if not _bridge_wait_refresh:
                        _bridge_wait_refresh = True
                        _bridge_entry_serial = _snapshot_serial
                    elif _snapshot_serial > _bridge_entry_serial:
                        _live_preview_confirm_pending = False
                        _bridge_wait_refresh = False
                    else:
                        return _display_interval()
                else:
                    _live_preview_confirm_pending = False
        try:
            transform_now = idle_guard.transform_active()
        except Exception:
            transform_now = False
        if (transform_now and getattr(bpy.context, 'mode', '') in {'POSE', 'EDIT_ARMATURE'}
                and not _live_preview_enabled(getattr(bpy.context, 'scene', None))):
            # Keep GPU proxies static while dragging pose/edit bones with
            # live_refresh unchecked; flush one snapshot pass once released.
            if _snapshot_dirty:
                _pose_transform_deferred = True
                _snapshot_dirty = False
            return idle_guard.ACTIVE_INTERVAL
        if not transform_now and _pose_transform_deferred:
            _pose_transform_deferred = False
            _wake_author_confirm()
            _snapshot_dirty = True
        needs_signature = _snapshot_dirty or _ui_check_pending or _ui_signature is None
        refreshed = False
        if needs_signature:
            context_key = _display_context_key()
            now = perf_counter()
            # Incremental scene row scan advances a 24-row slice only when a
            # real event / dirty snapshot requests it, never on pose drags.
            signature = _display_signature()
            _signature_checked_at = now
            _signature_context = context_key
            if _snapshot_dirty or signature != _ui_signature:
                # Clear before sampling so a new event during evaluation survives.
                _snapshot_dirty = False
                _refresh_snapshots(generation)
                refreshed = True
                if generation == _generation:
                    _ui_signature = signature
                    _ui_check_pending = False
                    try:
                        transform_active = idle_guard.transform_active()
                    except Exception:
                        transform_active = False
                    if not transform_active and not _live_preview_confirm_pending:
                        # A completed snapshot now carries the authoritative
                        # proxy placements and supersedes live preview matrices.
                        _live_preview.clear()
                _redraw()
            else:
                _ui_check_pending = False
        if (not refreshed
                and any(view.get('inflight') is not None for view in _gpu_views.values())):
            # A redraw requested from inside a draw callback can be coalesced
            # by Blender. Keep bounded uploads moving without recapturing RNA.
            _redraw_pending_views()
    except Exception as exc:
        _snapshots.clear()
        _snapshot_dirty = True
        message = str(exc)
        if message not in _reported_errors:
            _reported_errors.add(message)
            import traceback
            print('[PPF bone overlay] Snapshot rebuild failed:', message)
            traceback.print_exc()
    finally:
        _producer_running = False
        _cpu_stats['producer_ms'].append((perf_counter()-producer_started)*1000.)
    # Event-driven: keep ticking only while real work remains (visibility /
    # layer sync, dirty snapshots, pending GPU uploads, live preview, playback).
    pending = (_visibility_pending or _layer_pending or _full_layer_sync_pending
               or _snapshot_dirty or _ui_check_pending
               or _live_preview_dirty or _live_preview_active
               or _live_preview_confirm_pending or _pose_transform_deferred
               or any(view.get('inflight') is not None for view in _gpu_views.values()))
    if pending or _playback_active():
        return _display_interval()
    return None


def _lifecycle_handlers():
    return ((bpy.app.handlers.frame_change_pre, _frame_placement_pre),
            (bpy.app.handlers.frame_change_post, _frame_placement_post),
            (bpy.app.handlers.animation_playback_post, _playback_stopped),
            (bpy.app.handlers.depsgraph_update_post, _depsgraph_changed),
            (bpy.app.handlers.load_pre, _load_pre),
            (bpy.app.handlers.load_post, _load_post),
            (bpy.app.handlers.undo_pre, _undo_redo_pre),
            (bpy.app.handlers.undo_post, _identity_post),
            (bpy.app.handlers.redo_pre, _undo_redo_pre),
            (bpy.app.handlers.redo_post, _identity_post))


def register():
    global _registered, _rebuilding, _visibility_pending, _draw_stamp
    _draw_stamp = None
    if _registered:
        return
    _ppf_i18n.register_class(PPF_PG_BoneDisplay)
    bpy.types.Scene.s1_bone_display = PointerProperty(type=PPF_PG_BoneDisplay)
    for collection, callback in _lifecycle_handlers():
        if callback not in collection:
            collection.append(callback)
    _registered = True
    _subscribe_layer_window()
    _rebuilding = False
    _visibility_pending = True
    _invalidate_snapshots()
    _reported_errors.clear()
    _ensure_producer()
    from . import joint_axes_overlay
    joint_axes_overlay.register()


def unregister():
    from . import joint_axes_overlay
    joint_axes_overlay.unregister()
    _pose_offset_diagnostics.clear()
    global _registered, _rebuilding
    _registered = False
    bpy.msgbus.clear_by_owner(_layer_msgbus_owner)
    _rebuilding = True
    _invalidate_snapshots()
    _cancel_startup()
    _remove_handler()
    for collection, callback in _lifecycle_handlers():
        if callback in collection:
            collection.remove(callback)
    del bpy.types.Scene.s1_bone_display
    try:
        bpy.utils.unregister_class(PPF_PG_BoneDisplay)
    except RuntimeError:
        pass
    _redraw()


