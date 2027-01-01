"""Exercise force indicator draw pairing and deformation capture poll."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import bpy

root = Path(__file__).resolve().parents[1] / 'blender_addon'
spec = importlib.util.spec_from_file_location(
    'shower1_contact_solver', root / '__init__.py', submodule_search_locations=[str(root)])
addon = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = addon
spec.loader.exec_module(addon)
addon.register()
from shower1_contact_solver.ui import solver
from shower1_contact_solver.ui.dynamics import pdrd_force as force, static_deform_ops as static, pin_capture_ops as pins

saved = {}
def replace(obj, name, value):
    saved[(obj, name)] = getattr(obj, name)
    setattr(obj, name, value)

try:
    for name in ('is_bake_running', 'is_capture_running', 'is_pin_capture_running',
                 'bone_capture_active'):
        replace(solver, name, lambda: False)
    replace(solver, 'active_joint_capture', lambda: None)
    state = {'bone': True, 'pdrd': False, 'static': False, 'pin': False}
    calls = []
    replace(solver, 'SOLVER_OT_CaptureBoneMotion',
            SimpleNamespace(poll=lambda _context: state['bone']))
    replace(solver, '_pdrd_capture_groups',
            lambda _context: calls.append('pdrd') or state['pdrd'])
    replace(static, 'scene_has_capturable_static',
            lambda _context: calls.append('static') or state['static'])
    replace(pins, 'collect_capturable_pins',
            lambda _context, cheap=False: calls.append('pin') or state['pin'])
    context = SimpleNamespace(window_manager=SimpleNamespace(s1_capture_bones_in_batch=True))
    poll = solver.SOLVER_OT_RecaptureAllDeformations.poll
    assert poll(context) and not calls
    context.window_manager.s1_capture_bones_in_batch = False
    for selected in ('pdrd', 'static', 'pin'):
        state.update(pdrd=False, static=False, pin=False)
        state[selected] = True
        calls.clear()
        assert poll(context) and selected in calls
    state.update(pdrd=False, static=False, pin=False)
    assert not poll(context)

    # Real window/region context, with drawing calls replaced by local probes.
    window = bpy.context.window
    area = next(a for a in window.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    readings = []
    rendered = []
    replace(force, '_indicators', lambda: (
        readings.append(bpy.context.scene.frame_current) or [], [],
        [(None, str(bpy.context.scene.frame_current), (1, 1, 1, 1))], [[], [], []]))
    replace(force, 'location_3d_to_region_2d',
            lambda *_args: SimpleNamespace(x=0, y=0))
    replace(force.blf, 'size', lambda *_args: None)
    replace(force.blf, 'color', lambda *_args: None)
    replace(force.blf, 'position', lambda *_args: None)
    replace(force.blf, 'draw', lambda _font, text: rendered.append(text))
    with bpy.context.temp_override(window=window, area=area, region=region):
        assert bpy.context.region_data is not None
        force._draw()
        force._draw_labels()
        assert len(readings) == 1 and rendered[-1] == str(bpy.context.scene.frame_current)
        # A new frame without a matching POST_VIEW must read fresh values.
        force._draw()
        bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
        force._draw_labels()
        assert len(readings) == 3 and rendered[-1] == str(bpy.context.scene.frame_current)
        # A pixel pass cannot consume the same result twice.
        force._draw_labels()
        assert len(readings) == 4
        # An incomplete draw cannot leak labels into a later event-loop turn.
        force._draw()
        force._clear_pending_labels()
        force._draw_labels()
        assert len(readings) == 6
    print('PASS capture poll branches and force label draw freshness', flush=True)
finally:
    for (obj, name), value in reversed(tuple(saved.items())):
        setattr(obj, name, value)
    addon.unregister()
