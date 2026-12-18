"""Load the add-on's shared NumPy kernels without importing bpy or UI code.

The runtime packager stages the four original files at the same relative
location. No code is copied into the frontend source tree.
"""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[2] / "blender_addon" / "mixed_mesh")]
