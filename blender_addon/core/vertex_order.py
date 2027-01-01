"""Use the solver's base vertex IDs when an evaluated modifier keeps the count but reorders points.
A POINT Sort Elements in the geometry output path is a display-topology boundary, like a generative
modifier that changes the count. Never infer IDs by matching positions."""
from contextlib import contextmanager


def _sig(socket):
    return getattr(socket, "identifier", "") or socket.name


def _matching(sockets, ref):
    key = _sig(ref)
    return next((s for s in sockets if _sig(s) == key), None)


def _outputs(group):
    candidates = [n for n in group.nodes if n.bl_idname == "NodeGroupOutput"]
    node = next((n for n in candidates if getattr(n, "is_active_output",False)), candidates[0] if candidates else None)
    return node.inputs if node is not None else ()


def _walk_geometry(mod, wanted):
    if mod.type != "NODES" or not mod.show_viewport or mod.node_group is None:
        return False
    seen = set()
    def via(input_socket, parents):
        return input_socket is not None and any(
            from_socket(l.from_socket, parents) for l in input_socket.links
            if getattr(l, "is_valid", True) and not getattr(l, "is_muted", False))
    def from_socket(s, parents):
        n = s.node
        identity = (s.as_pointer(), tuple(i.as_pointer() for i in parents))
        if identity in seen:
            return False
        seen.add(identity)
        if n.mute:
            return any(via(l.from_socket, parents) for l in n.internal_links if l.to_socket == s)
        tag = n.bl_idname
        if tag == "NodeReroute":
            return via(n.inputs[0],parents)
        if wanted(n):
            return True
        if tag == "NodeGroupInput":
            return bool(parents) and via(_matching(parents[-1].inputs,s),parents[:-1])
        if tag == "GeometryNodeGroup" and n.node_tree is not None:
            return via(_matching(_outputs(n.node_tree),s), parents + (n,))
        if tag == "GeometryNodeSwitch" and n.input_type == "GEOMETRY" and not n.inputs["Switch"].is_linked:
            return via(n.inputs["True" if n.inputs["Switch"].default_value else "False"], parents)
        return any(via(i, parents) for i in n.inputs if i.type == "GEOMETRY")
    return any(via(i, ()) for i in _outputs(mod.node_group) if i.type == "GEOMETRY")


def _has_sort(mod):
    return _walk_geometry(mod, lambda n: n.bl_idname == "GeometryNodeSortElements" and n.domain == "POINT")


def _mixed_geometry(n):
    # A whole Blender modifier can be hidden, but a connected internal Set Position
    # or similarly meaningful geometry operation cannot be split without modifying
    # the artist's tree. Do not silently drop it. Field nodes aren't geometry paths.
    if n.bl_idname == "GeometryNodeStoreNamedAttribute":
        key = n.inputs.get("Name")
        return key is None or key.is_linked or key.default_value == "position"
    return n.bl_idname not in {"NodeGroupInput", "NodeReroute", "GeometryNodeGroup",
                               "GeometryNodeSwitch", "GeometryNodeSortElements",
                               "GeometryNodeSetShadeSmooth", "GeometryNodeSetMaterial"}


def point_boundary(obj):
    for i, mod in enumerate(obj.modifiers):
        if _has_sort(mod):
            if _walk_geometry(mod, _mixed_geometry):
                raise ValueError(f"PPF_POINT_SORT_UNSPLIT: {obj.name} / {mod.name} 在同一几何输出内既有顶点排序，"
                                 "又有其他会改变几何的节点。请把排序拆为单独的后置修改器，保留上游形变、Pin 和权重的原编号。")
            return i
    return None


@contextmanager
def before_point_sort(obj, *, attribute_name=None):
    index = point_boundary(obj)
    if index is not None and attribute_name is not None:
        def writes_name(node):
            if node.bl_idname not in {"GeometryNodeStoreNamedAttribute","GeometryNodeRemoveAttribute"}:
                return False
            key = node.inputs.get("Name")
            # A linked name might be the selected physics attribute. Refuse rather
            # than silently exporting the older value that happened to exist.
            if key is None or key.is_linked:
                return True
            if node.bl_idname == "GeometryNodeRemoveAttribute":
                # A patterned removal is not locally proven disjoint from the requested name.
                value = key.default_value
                return value == attribute_name or any(c in value for c in "*?[]")
            return key.default_value == attribute_name
        for m in list(obj.modifiers)[index:]:
            if _walk_geometry(m, writes_name):
                raise ValueError(f"PPF_POINT_ATTRIBUTE_AFTER_SORT: {obj.name} / {m.name} 在顶点排序边界或其下游"
                                 f"写入或移除点属性 {attribute_name}。请把该点属性写在顶点排序之前，"
                                 "或使用基础网格顶点组；不会改用上游同名旧值。")
    changed=[]
    try:
        if index is not None:
            for m in list(obj.modifiers)[index:]:
                if m.show_viewport:
                    m.show_viewport=False
                    changed.append(m)
        yield index is not None
    finally:
        for m in reversed(changed):
            m.show_viewport=True


