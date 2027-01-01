"""Targeted mass-density transport and legacy upload checks."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]

def load(relative):
    spec = importlib.util.spec_from_file_location('mass_density_test_' + Path(relative).stem, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

producer = load('blender_addon/core/encoder/bone_mass_transport.py')
backend = load('frontend/_bone_mass_authority_.py')

class MassDensityTest(unittest.TestCase):
    def setUp(self):
        arm, bone, body = (str(uuid.uuid4()) for _ in range(3))
        self.body = body
        self.directive = dict(armature_uuid=arm, bone_uuid=bone, body_uuid=body,
                              proxy_object_uuid=body, target_mass_kg=1.0,
                              physical_model='PDRD_UNIFORM_POINTS_V1', source='AUTHOR_TARGET_KG')
        self.row = dict(armature_uuid=arm, bone_uuid=bone, body_uuid=body, enabled=True,
                        physics={'density_kg_per_m3': 246.45115661621094})
        self.document = {'bindings': [self.row], 'bone_mass_intent_v1': {
            'kind': 'ppf.bone_mass_intent', 'version': 1, 'directives': [self.directive]}}
        self.groups = [({'model':'pdrd','density':246.45118713378906}, [], [body])]
    def test_small_drift_reconciles_copy_and_validated_transaction(self):
        out = producer.reconcile_mass_densities(self.document, self.groups)
        self.assertIsNot(out, self.document)
        self.assertEqual(out['bindings'][0]['physics']['density_kg_per_m3'], self.groups[0][0]['density'])
        self.assertEqual(self.row['physics']['density_kg_per_m3'], 246.45115661621094)
        fixed = SimpleNamespace(_bone_mass_transaction_active=True, _bone_mass_density_bodies={self.body})
        self.assertTrue(backend.density_matches(fixed, self.body, self.groups[0][0]['density'], self.row['physics']['density_kg_per_m3']))
    def test_unvalidated_or_large_disagreement_refused(self):
        fixed = SimpleNamespace(_bone_mass_transaction_active=True, _bone_mass_density_bodies={self.body})
        self.assertFalse(backend.density_matches(fixed, self.body, 260., 246.))
        self.assertFalse(backend.density_matches(SimpleNamespace(), self.body, self.groups[0][0]['density'], self.row['physics']['density_kg_per_m3']))
        self.assertFalse(backend.density_matches(fixed, str(uuid.uuid4()), self.groups[0][0]['density'], self.row['physics']['density_kg_per_m3']))
        self.assertFalse(backend.density_matches(fixed, self.body, float('nan'), 1.))
        self.assertFalse(backend.density_matches(fixed, self.body, 0., 0.))
        for value in (True, '1.0'):
            self.assertFalse(backend.density_matches(fixed, self.body, value, 1.0))
            self.assertIsNone(producer._positive_f32(value))
        self.groups[0][0]['density'] = 260.
        self.assertIs(producer.reconcile_mass_densities(self.document, self.groups), self.document)
    def test_invalid_mass_group_or_identity_does_not_reconcile(self):
        self.directive['target_mass_kg'] = -1
        self.assertIs(producer.reconcile_mass_densities(self.document, self.groups), self.document)
        self.directive['target_mass_kg'] = 1
        self.groups.append(self.groups[0])
        self.assertIs(producer.reconcile_mass_densities(self.document, self.groups), self.document)
        self.groups.pop()
        self.groups[0][0]['model'] = 'snhk'
        self.assertIs(producer.reconcile_mass_densities(self.document, self.groups), self.document)
        self.groups[0][0]['model'] = 'pdrd'
        self.directive['bone_uuid'] = str(uuid.uuid4())
        self.assertIs(producer.reconcile_mass_densities(self.document, self.groups), self.document)
    def test_mixed_installer_rejects_unconverted_boolean_and_string(self):
        # Run the real mixed installer up to its density gate with minimal
        # scene stubs, so a future float(...) before the gate cannot regress.
        import sys
        import types
        package = types.ModuleType('mass_density_mixed_test')
        package.__path__ = []
        sys.modules[package.__name__] = package
        def register(name, **attrs):
            module = types.ModuleType(package.__name__ + '.' + name)
            module.__dict__.update(attrs)
            sys.modules[module.__name__] = module
            return module
        def fail(field, *_args):
            raise ValueError(field)
        def reached_matrix(*_args):
            raise RuntimeError('past density gate')
        bb = register('_blender_bones_', SCHEMA='test', fail=fail,
                      validate_environment=lambda *_: None,
                      _verify_installed_collision_filters=lambda *_: None,
                      positive_similarity_matrix=lambda *_: None,
                      canonical_uuid=lambda *_: None, matrix=reached_matrix, S=None)
        register('_root_emitter_', emit_roots=lambda *_: None)
        register('_pdrd_native_frames_', native_body_frames=lambda *_: {},
                 _matrix_quat=None, _rotation=None)
        register('_scene_', _validate_r1_payload=None)
        register('_fem_material_precision_', native_rest_positions=lambda *_: [],
                 material_anchor_bary=None)
        register('_bone_mass_authority_', density_matches=backend.density_matches)
        path = ROOT / 'frontend/_fem_bone_joints_.py'
        spec = importlib.util.spec_from_file_location(package.__name__ + '.mixed', path)
        mixed = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mixed)
        arm = self.directive['armature_uuid']
        row = dict(self.row, joint_uuid=str(uuid.uuid4()), parent_body_uuid=None,
                   parent_bone_uuid=None, root_mode='FREE',
                   root_boundary={'is_root': True, 'nonphysical_parent_bone': None},
                   bone_world_matrix_blender=None)
        row['physics'] = {'density_kg_per_m3': 1.0, 'collide_connected': False}
        doc = {'schema': 'test', 'armatures': [{'armature_uuid': arm, 'matrix_world_blender': None}],
               'bindings': [row], 'start_frame': 1, 'fps': 30, 'world_scaling': 1}
        params = {'scene': {'fps': 30}, 'group': [({'model': 'pdrd', 'density': 1.0}, [], [self.body])]}
        fixed = SimpleNamespace(_statistics_objects=[], _tet=[], vertex=lambda: [])
        for bad in (True, '1.0'):
            row['physics']['density_kg_per_m3'] = bad
            with self.assertRaisesRegex(ValueError, '^density_kg_per_m3$'):
                mixed._install_mixed(fixed, doc, params)
        row['physics']['density_kg_per_m3'] = 1.0
        with self.assertRaisesRegex(RuntimeError, '^past density gate$'):
            mixed._install_mixed(fixed, doc, params)

    def test_ordinary_exact_f32_still_works(self):
        self.assertTrue(backend.density_matches(SimpleNamespace(), self.body, 246.45115661621094, 246.45115661621094))

if __name__ == '__main__':
    unittest.main()
