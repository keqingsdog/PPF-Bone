"""A single sampled world clock for authored transforms and legacy overrides."""
from contextlib import contextmanager

import numpy as np

NAMES = ("PPF Drive Base", "PPF Drive Left", "PPF Drive Right")
SLOTS = ("base", "left", "right")
STEPS = 2


@contextmanager
def at_start(context):
    scene = context.scene
    frame, sub = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(scene.frame_start)
        yield
    finally:
        scene.frame_set(frame, subframe=sub)


def _group(obj, name):
    g = obj.vertex_groups.get(name)
    if g is None:
        return np.empty(0, dtype=np.int64)
    return np.array([v.index for v in obj.data.vertices
                     if any(a.group == g.index and a.weight >= .999 for a in v.groups)],
                    dtype=np.int64)


def _check_matrix(m):
    if not np.isfinite(m).all():
        raise ValueError("物体或驱动位置无效")
    a = m[:, :3, :3]
    if np.linalg.cond(a[0]) > 1e6 or np.linalg.det(a[0]) <= 1e-14:
        raise ValueError("物体或驱动缩放不可逆、镜像或比例过大")
    axes = a[0] / np.linalg.norm(a[0], axis=0)
    if not np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1e-5):
        raise ValueError("不支持带剪切的物体或父级变换")
    delta = a @ np.linalg.inv(a[0])
    if (not np.allclose(delta.transpose(0, 2, 1) @ delta, np.eye(3), rtol=0, atol=1e-5)
            or not np.allclose(np.linalg.det(delta), 1., rtol=0, atol=1e-5)):
        raise ValueError("Static 驱动只支持刚性平移和旋转，不能改变缩放或产生剪切")
    return delta


def snapshot(context, obj):
    """Capture evaluated source, display and assigned Empty matrices at half frames."""
    from .integration import settings, source_of, integrated
    scene = context.scene
    cfg = settings(context)
    src = source_of(obj)
    fps = scene.render.fps / scene.render.fps_base
    if (not np.isfinite(fps) or fps < 1 or not 1 <= scene.frame_end - scene.frame_start < 400
            or abs(fps - round(fps)) > 1e-6):
        raise ValueError("须使用整数帧率，范围为 2 至 400 帧")
    if src.name not in scene.objects or obj.name not in scene.objects:
        raise ValueError("场景中找不到导出时的原网格或解算表面")
    if any(o.modifiers or o.data.shape_keys or o.data.animation_data for o in (obj, src)):
        raise ValueError("随心配只支持刚性物体变换，请先移除修改器、形态键与网格动画")
    result = {"clock": np.asarray([scene.frame_start, scene.frame_end, round(fps), STEPS]),
              "source": np.asarray(""), "display_parent": np.asarray(obj.parent == src)}
    if integrated():
        from ..core.uuid_registry import get_object_uuid
        result["source"] = np.asarray(get_object_uuid(src))
    nodes = {"owner": src, "display": obj}
    for i, name in enumerate((*NAMES, "PPF Static", "PPF Fixed")):
        result[f"source_group_{i}"] = _group(src, name)
        result[f"group_{i}"] = _group(obj, name)
    if np.intersect1d(result["group_3"], result["group_4"]).size:
        raise ValueError("同一点不能同时标记为 PPF Static 和 PPF Fixed")
    for i, (name, key) in enumerate(zip(NAMES, SLOTS)):
        driver = getattr(cfg, "ppfmix_drive_" + key)
        if not driver:
            if result[f"source_group_{i}"].size:
                raise ValueError(f"{name} 缺少绑定，请在高级中恢复驱动或移除旧驱动组")
            continue
        if driver.type != "EMPTY" or driver.name not in scene.objects or driver.name not in context.view_layer.objects:
            raise ValueError(f"{name} 必须绑定当前场景中可求值的独立 Empty")
        if not result[f"group_{i}"].size:
            raise ValueError(f"缺少顶点组 {name} 或组内没有有效顶点")
        nodes[key] = driver
        result["name_" + key] = np.asarray(driver.name_full)
    n = (scene.frame_end - scene.frame_start) * STEPS + 1
    if any(o.rigid_body for o in nodes.values()):
        raise ValueError("不支持 Blender 刚体模拟作为输入，请改用物体变换关键帧")
    moving = any(o.animation_data or o.parent or o.constraints
                 for o in nodes.values() if o != obj or obj == src or obj.parent != src)
    if obj != src and (obj.animation_data or obj.constraints):
        raise ValueError("请在原网格上设置动画，不要对解算表面单独设关键帧")
    with at_start(context):
        for key in nodes:
            result[key] = np.empty((n, 4, 4))
        for k in range(n if moving else 1):
            if k:
                frame, part = divmod(k, STEPS)
                scene.frame_set(scene.frame_start + frame, subframe=part / STEPS)
            deps = context.evaluated_depsgraph_get()
            for key, node in nodes.items():
                result[key][k] = np.asarray(node.evaluated_get(deps).matrix_world)
    for key in nodes:
        if not moving:
            result[key][1:] = result[key][0]
        _check_matrix(result[key])
    if obj != src and not np.allclose(result["owner"], result["display"], atol=2e-6, rtol=0):
        raise ValueError("解算表面与原网格的变换不一致，请从原网格重新传输")
    return result


def sample_rigid_drives(topology, surface_ids, capture, file_drives=()):
    """Only Static rows follow K frames. Fixed is held in world space.

    Preserve the explicit Empty binding on its complete connected component.
    Reuse the existing native TransformKeyframes path and accepted-time retarget;
    do not decompose a rotating rigid volume into independently lerped points.
    """
    from .static_anchors import StaticTrack
    active = []
    selected = set()
    fixed = set(surface_ids[capture["group_4"]].tolist())
    static = set(map(int, topology.static_vertices))
    for i, (key, name) in enumerate(zip(SLOTS, NAMES)):
        if key not in capture:
            continue
        ids = set(surface_ids[capture[f"group_{i}"]].tolist())
        if not ids or not ids <= static or ids & fixed:
            raise ValueError(f"{name} 只能包含已固定的 Static 顶点，不能覆盖 Fixed")
        active.append((key, ids))
    if file_drives and active:
        raise ValueError("Blender 驱动与 NPZ 驱动不能同时使用")
    parent = {}
    def root(i):
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for row in topology.static_tets:
        first = int(row[0])
        for v in row[1:]:
            parent[root(int(v))] = root(first)
    components = {}
    for v in parent:
        components.setdefault(root(v), set()).add(v)
    surf = set(map(int, surface_ids))
    owner = capture["owner"]
    animated = not np.array_equal(owner[1:], np.broadcast_to(owner[0], owner[1:].shape))
    for component in components.values():
        owners = [i for i, (_, ids) in enumerate(active) if ids & component]
        if animated and fixed & component:
            raise ValueError("移动的 Static 体不能与 Fixed 世界固定点重叠")
        if not owners:
            continue
        if len(owners) != 1 or not (component & surf) <= active[owners[0]][1] or component & fixed:
            raise ValueError("带体积的 Static 分区必须整块绑定同一个驱动对象")
        active[owners[0]][1].update(component)
    for _, ids in active:
        if selected & ids:
            raise ValueError("同一个 Static 顶点不能绑定多个驱动")
        selected.update(ids)
    auto = static - fixed - selected
    if animated and auto:
        if file_drives:
            raise ValueError("物体动画与 NPZ 逐点驱动存在冲突，请只保留一套目标")
        active.append(("owner", auto))
    times = np.arange(len(owner)) / (float(capture["clock"][2]) * STEPS)
    drives = list(file_drives)
    for key, ids in active:
        m = capture[key]
        delta = _check_matrix(m)
        dot = np.einsum("tij,tij->t", delta[:-1], delta[1:])
        if np.any(dot < 1 + 2*np.cos(np.deg2rad(12))):
            raise ValueError("Static 驱动半帧内转动超过 12°，请提高场景帧率或放慢转动")
        # Blender matrices are f32. Only remove numerical error after validating rigidity.
        u, _, vt = np.linalg.svd(delta)
        proper = u @ vt
        proper[0] = np.eye(3)
        drives.append(StaticTrack(np.asarray(sorted(ids), dtype=np.int64), times, m[:, :3, 3], proper))
    return drives
