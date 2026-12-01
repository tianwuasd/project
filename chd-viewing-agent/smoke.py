# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 无产物真实依赖与协议检查
from pathlib import Path
import ast
import json
import time
import unittest

from pydantic import ValidationError

from chd_viewing_agent.backends import RemoteBackend
from chd_viewing_agent.cli import check_dependencies, parser
from chd_viewing_agent.contracts import BackendConfig, Budget, CaseInput, DATASET_LABELS
from chd_viewing_agent.knowledge import textbook
from chd_viewing_agent.toolbox import argument_model, tool_schemas
from chd_viewing_agent.diagnosis import diagnosis_summary
from chd_viewing_agent.knowledge import baseline_judgments
from chd_viewing_agent.stopping import InformationGainTracker
from chd_viewing_agent.knowledge import DISEASE_REQUIREMENTS, unmet_requirements
from chd_viewing_agent.diagnosis import PrototypeSubmission
from chd_viewing_agent.prototype_rules import CONTACT_THRESHOLDS_MM2


class ContractChecks(unittest.TestCase):
    def test_real_tool_contracts(self):
        schemas = tool_schemas()
        self.assertEqual(len(schemas), 5)
        self.assertEqual({row["function"]["name"] for row in schemas}, {"look_whole_heart", "check_connection", "check_vessel", "view_slice", "finish_diagnosis"})
        self.assertGreater(len(tool_schemas(True)), 5)
        self.assertEqual(len(textbook()), 18)
        for tool in schemas:
            self.assertEqual(json.loads(json.dumps(tool)), tool)
        self.assertEqual(DATASET_LABELS["imagechd"][5:8], ("Myo", "AO", "PA"))
        self.assertEqual(DATASET_LABELS["chd1282"][5:8], ("AO", "PA", "Myo"))

    def test_inference_and_numeric_boundaries(self):
        self.assertNotIn("truth", CaseInput.model_fields)
        self.assertNotIn("canonical_gt_codes", CaseInput.model_fields)
        with self.assertRaises(ValidationError):
            Budget(ram_gb=101)
        self.assertEqual(Budget(ram_gb=16, available_fraction=.95).available_fraction, .95)
        self.assertEqual(Budget().available_fraction, .8)
        self.assertEqual(BackendConfig(timeout_sec=300).timeout_sec, 300)
        arguments = parser().parse_args(["--ram-gb", "16", "--available-fraction", ".95", "--max-seconds", "3600", "check"])
        self.assertEqual((arguments.ram_gb, arguments.available_fraction, arguments.max_seconds), (16, .95, 3600))
        with self.assertRaises(ValidationError):
            Budget(available_fraction=.951)
        with self.assertRaises(ValidationError):
            BackendConfig(timeout_sec=301)
        with self.assertRaises(ValidationError):
            argument_model("check_connection").model_validate({"struct_a": "AO", "struct_b": "PA", "truth": "PDA"})
        with self.assertRaises(ValidationError):
            argument_model("render_slice_view", True).model_validate({"plane": "axial", "slice_index": 2, "window_width": float("nan")})
        with self.assertRaises(ValueError):
            argument_model("inspect_interface_contact")

    def test_real_openai_payload(self):
        backend = RemoteBackend(BackendConfig(backend_type="openai_compat", model="configured-local-model"), Budget())
        backend.reset("研究核查", json.dumps(textbook()), [], tool_schemas())
        url, _, payload = backend.request_spec()
        self.assertTrue(url.endswith("/chat/completions"))
        self.assertFalse(payload["parallel_tool_calls"])
        self.assertEqual(len(payload["tools"]), 5)
        self.assertEqual(backend.request_count, 0)
        backend.prepare_finalization({"termination_reason": "max_rounds_reached"})
        _, _, final_payload = backend.request_spec()
        self.assertEqual([tool["function"]["name"] for tool in final_payload["tools"]], ["finish_diagnosis"])
        self.assertEqual(backend.request_count, 0)

    def test_stopping_and_indeterminate_report(self):
        budget = Budget(max_tool_calls=6)
        tracker = InformationGainTracker(budget)
        self.assertEqual(tracker.observe("inventory"), 1)
        self.assertEqual(tracker.observe("inventory", cache_hit=True), 0)
        self.assertIsNone(tracker.reason(2))
        self.assertEqual(tracker.observe("inventory", cache_hit=True), 0)
        self.assertEqual(tracker.reason(3), "no_new_evidence")
        restored = InformationGainTracker(budget, json.loads(json.dumps(tracker.state)))
        self.assertEqual(restored.state, tracker.state)
        self.assertEqual(restored.reason(3, 15, True), "final_request_reserved")
        summary = diagnosis_summary(baseline_judgments("imagechd", set(DATASET_LABELS["imagechd"])), "max_rounds_reached", {})
        self.assertEqual(summary["overall_status"], "indeterminate")
        self.assertFalse(summary["diagnoses"])

    def test_source_and_dependencies(self):
        root = Path(__file__).resolve().parent
        for path in root.rglob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        deps = check_dependencies()["dependencies"]
        self.assertTrue(all(value for name, value in deps.items() if "optional" not in name))

    def test_prototype_policy_and_budget(self):
        self.assertEqual(Budget().max_tool_calls, 32)
        self.assertEqual(Budget().max_rounds, 12)
        self.assertEqual([code for code, policy in DISEASE_REQUIREMENTS.items() if policy["needs_orientation"]], ["RAA"])
        self.assertFalse(any(row["needs_absolute_hu"] for row in DISEASE_REQUIREMENTS.values()))
        self.assertFalse(unmet_requirements("ASD", {"hu_verified": False, "patient_orientation_verified": False}))
        self.assertTrue(unmet_requirements("RAA", {"patient_orientation_verified": False}))
        self.assertEqual(CONTACT_THRESHOLDS_MM2, {"VSD": 20., "ASD": 20., "PDA": 15., "APVC_ABNORMAL": 12.})
        self.assertIn("diagnoses", PrototypeSubmission.model_json_schema()["properties"])
        from chd_viewing_agent.rules.registry import RuleEngine
        engine = RuleEngine()
        self.assertEqual(len(engine.rules), 18)
        self.assertEqual(len({rule.code for rule in engine.rules} | {"VSD", "ASD", "PDA", "APVC"}), 18)
        self.assertEqual(engine.thresholds["sa_surface_fraction"], .35)
        self.assertEqual(engine.thresholds["ps_diameter_ratio"], .55)
        from chd_viewing_agent.backends import create_backend
        codex = create_backend(BackendConfig(backend_type="codex"), Budget())
        with self.assertRaises(PermissionError):
            codex.next_action()
        self.assertEqual(codex.request_count, 0)
        from chd_viewing_agent.workspace_cleanup import observation_image_limit
        self.assertEqual(observation_image_limit(32), 3 + 2*31)
        self.assertEqual(observation_image_limit(32, True), 3*32)


if __name__ == "__main__":
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractChecks))
    print(json.dumps({"elapsed_sec": time.monotonic() - started, "checks": result.testsRun,
                      "clinical_cases": 0, "model_calls": 0, "generated_files": 0}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
