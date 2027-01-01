"""Exercise the Blender author request and frontend sidecar without a solver."""

import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FinishPriorityTest(unittest.TestCase):
    def setUp(self):
        source = ROOT / "frontend" / "_ppf_escape_.py"
        self.frontend = load_module("escape_test_frontend", source)
        self.addon = load_module("escape_test_addon.escape_capability", ROOT / "blender_addon" / "core" / "escape_capability.py")
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.session = root / "session"
        self.session.mkdir()
        (root / "frontend").mkdir()
        (root / "frontend" / "_ppf_escape_.py").touch()
        target = root / "target"
        self.exe = target / "release" / "ppf-contact-solver.exe"
        self.exe.parent.mkdir(parents=True)
        self.exe.touch()  # Capability fixture only.
        self.backend = SimpleNamespace(backend_type="win_native", current_directory=str(root),
                                       _device="CPU", _gpu_backend="AUTO")
        self.response = {"root": str(root), "solver_target_dir": str(target)}
        self.legacy = {"version": 1, "enabled": True}
        self.priority = dict(self.legacy, finish_priority=True)

    def test_single_switch_ignores_retired_limits_and_keeps_protection(self):
        first = "12345678-1234-4234-8234-123456789abc"
        second = "12345678-1234-4234-8234-123456789abd"
        pair = SimpleNamespace(body_a_uuid=first, body_b_uuid=second)
        state = SimpleNamespace(escape_scope="SELECTED", escape_allow_pairs=[pair],
                                escape_protect_pairs=[pair], escape_allow_self_contact=False,
                                escape_max_seconds=0.0, escape_max_pairs=3, escape_allow_unresolved_end=False)
        bindings = {"bindings": [{"body_uuid": first, "runtime_body_index": 4},
                                 {"body_uuid": second, "runtime_body_index": 2}]}

        options = self.addon.author_options(state, bindings)
        # The current single switch covers the whole scene. Retired allowlist,
        # self-contact and budget settings in old .blend files must not silently
        # narrow it. Deliberate still-valid protective pairs remain effective.
        self.assertEqual(options, dict(self.priority, protect_body_pairs=[[first, second]]))
        parsed = self.frontend.parse_request({self.frontend.FIELD: options})
        resolved = self.frontend.resolve_request(parsed, bindings)
        self.assertEqual(resolved, dict(self.priority, protect_pairs=[[2, 4]]))

        # No protection, stale/missing owners, and a self-pair all leave the
        # new single-switch request scene-wide with no artificial limits.
        self.assertEqual(self.addon.author_options(SimpleNamespace(), bindings), self.priority)
        removed = SimpleNamespace(escape_protect_pairs=[pair])
        incomplete = {"bindings": [{"body_uuid": first, "runtime_body_index": 4}]}
        self.assertEqual(self.addon.author_options(removed, incomplete), self.priority)
        same = SimpleNamespace(escape_protect_pairs=[SimpleNamespace(body_a_uuid=first, body_b_uuid=first)])
        self.assertEqual(self.addon.author_options(same, bindings), self.priority)

        # An explicitly transmitted legacy request keeps its old controls.
        legacy = dict(self.legacy, allow_body_pairs=[[first, second]],
                      protect_body_pairs=[[first, second]], allow_self_contact=False,
                      max_seconds=9.0, max_pairs=3, allow_unresolved_end=False)
        explicit = self.frontend.resolve_request(
            self.frontend.parse_request({self.frontend.FIELD: legacy}), bindings)
        self.assertEqual(explicit, dict(self.legacy, allow_pairs=[[2, 4]],
                                       protect_pairs=[[2, 4]], allow_self_contact=False,
                                       max_seconds=9.0, max_pairs=3, allow_unresolved_end=False))

        # When disabled, parsing and applying an absent request removes the
        # sidecar, so a previous enabled request cannot continue unnoticed.
        self.frontend.configure_session(self.session, resolved)
        self.assertTrue((self.session / self.frontend.SIDECAR).is_file())
        self.frontend.configure_session(self.session, self.frontend.parse_request({}))
        self.assertFalse((self.session / self.frontend.SIDECAR).exists())

    def test_strict_unlinks_and_legacy_controls_keep_their_meaning(self):
        legacy = dict(self.legacy, max_seconds=9.0, max_pairs=16, allow_unresolved_end=True)
        self.assertEqual(self.frontend.parse_request({self.frontend.FIELD: legacy}), legacy)
        self.assertEqual(self.frontend.parse_request({self.frontend.FIELD: dict(legacy, finish_priority=False)}), legacy)
        with self.assertRaisesRegex(ValueError, "PPF_ESCAPE_CONFIG_INVALID"):
            self.frontend.parse_request({self.frontend.FIELD: dict(self.legacy, finish_priority=1)})
        self.frontend.configure_session(self.session, legacy)
        self.assertTrue(self.addon.local_session_enabled(self.backend, self.response))
        self.assertFalse(self.addon.local_session_matches_switch(self.backend, self.response, True))
        self.assertFalse(self.addon.local_session_matches_switch(self.backend, self.response, False))
        parsed = self.frontend.parse_request({})
        self.frontend.configure_session(self.session, parsed)
        self.assertTrue(self.addon.local_session_matches_switch(self.backend, self.response, False))
        self.assertFalse((self.session / self.frontend.SIDECAR).exists())

    def test_v2_gates_legacy_while_v3_gates_finish_priority(self):
        connection = ModuleType("escape_test_addon.connection")
        connection.selected_product_profile = lambda *_args: None
        v2 = self.exe.with_name("ppf_escape_v2.supported")
        v3 = self.exe.with_name("ppf_escape_v3.supported")
        v2.write_text("2\n", encoding="ascii")
        with patch.dict(sys.modules, {connection.__name__: connection}):
            self.frontend.require_solver(self.exe)
            for marker in (None, "2\n"):
                if marker is not None:
                    v3.write_text(marker, encoding="ascii")
                self.assertIsNotNone(self.addon.unavailable_reason(self.backend, self.response))
                with self.assertRaisesRegex(ValueError, "PPF_ESCAPE_CAPABILITY_UNAVAILABLE"):
                    self.frontend.require_solver(self.exe, finish_priority=True)
            v3.write_text("3\n", encoding="ascii")
            self.frontend.require_solver(self.exe, finish_priority=True)
            self.assertIsNone(self.addon.unavailable_reason(self.backend, self.response))

    def test_terminal_summary_with_multiple_warnings_and_large_remaining(self):
        self.frontend.configure_session(self.session, self.priority)
        self.assertTrue(self.addon.local_session_matches_switch(self.backend, self.response, True))
        output = self.session / "output"
        output.mkdir()
        remaining = [{"zone": index, "points": [1, 2, 3]} for index in range(1200)]
        event = {"event": "end", "opened": 1201, "restored": 1, "remaining": remaining,
                 "accepted_overlap": True, "finish_priority": True,
                 "duration_warning": True, "simultaneous_warning": True}
        rows = [{"event": "budget_warning", "kind": "duration"},
                {"event": "held"}, {"event": "restore"}, event,
                {"event": "budget_warning", "kind": "simultaneous"}]
        log = output / "ppf_escape_events.jsonl"
        log.write_text("\n".join(map(json.dumps, rows)) + '\n{"event":"end"', encoding="ascii")
        self.assertEqual(self.addon.finished_summary(self.backend, self.response), (1201, 1))
        self.assertEqual(self.addon.finished_event(self.backend, self.response), event)


if __name__ == "__main__":
    unittest.main()
