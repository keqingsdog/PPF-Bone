"""Small capability adapters shared by the supported Blender API generations."""


def pose_bone_selected(pose_bone):
    target=pose_bone if hasattr(pose_bone,'select') else pose_bone.bone
    return bool(target.select)


def set_pose_bone_selected(pose_bone,selected):
    target=pose_bone if hasattr(pose_bone,'select') else pose_bone.bone
    target.select=bool(selected)


def pose_bone_hidden(pose_bone) -> bool:
    """Return whether *pose_bone* is hidden in Blender 4.x (Bone) or 5.0+ (PoseBone)."""
    if pose_bone is None:
        return False
    target = pose_bone if hasattr(pose_bone, 'hide') else pose_bone.bone
    return bool(target.hide)


def set_pose_bone_hidden(pose_bone, hidden: bool) -> None:
    """Set pose bone hidden state in Blender 4.x (Bone) or 5.0+ (PoseBone)."""
    if pose_bone is None:
        return
    target = pose_bone if hasattr(pose_bone, 'hide') else pose_bone.bone
    target.hide = bool(hidden)
