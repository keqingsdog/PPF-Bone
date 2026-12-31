"""Persist the upload confirmed for a Blender Scene."""

_RECEIPT = "s1_confirmed_solver_upload"
_FOREIGN = ("当前求解结果不属于这个 Blender 场景的上次传输。"
            "请打开产生该结果的文件，或为当前场景重新传输并运行。")


def remember_upload(scene, project_name, upload_id):
    if project_name and isinstance(upload_id, str) and upload_id:
        scene[_RECEIPT] = {"project": project_name, "upload_id": upload_id}


def remember_completed_upload(scene, project_name, state, previous_upload):
    upload = state.pipeline_upload_id
    if upload and upload != previous_upload and upload == state.server_upload_id:
        remember_upload(scene, project_name, upload)


def recorded_upload(scene, project_name):
    record = scene.get(_RECEIPT)
    if record is None:
        return None
    if not hasattr(record, "get") or record.get("project") != project_name:
        raise ValueError(_FOREIGN)
    upload_id = record.get("upload_id")
    return upload_id if isinstance(upload_id, str) and upload_id else None


def require_remote_upload(expected, remote):
    if expected != remote:
        raise ValueError(_FOREIGN)


def require_scene_upload(scene, project_name, upload_id):
    expected = recorded_upload(scene, project_name)
    if expected is None:
        raise ValueError("当前 Blender 场景没有已确认的传输记录。请重新传输并运行后再拉取。")
    require_remote_upload(expected, upload_id)
