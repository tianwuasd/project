# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 无产物真实依赖与协议检查
from pathlib import Path
import ast
import json
import time
import unittest

from pydantic import ValidationError

from chd_viewing_agent.backends import RemoteBackend
from chd_viewing_agent.cli import check_dependencies
from chd_viewing_agent.contracts import BackendConfig, Budget, CaseInput, DATASET_LABELS
from chd_viewing_agent.knowledge import textbook
from chd_viewing_agent.toolbox import argument_model, tool_schemas


class ContractChecks(unittest.TestCase):
    def test_real_tool_contracts(self):
        schemas = tool_schemas()
        self.assertEqual(len(schemas), 9)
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
        with self.assertRaises(ValidationError):
            argument_model("inspect_interface_contact").model_validate({"struct_a": "AO", "struct_b": "PA", "truth": "PDA"})
        with self.assertRaises(ValidationError):
            argument_model("render_slice_view").model_validate({"plane": "axial", "slice_index": 2, "window_width": float("nan")})

    def test_real_openai_payload(self):
        backend = RemoteBackend(BackendConfig(backend_type="openai_compat", model="configured-local-model"), Budget())
        backend.reset("研究核查", json.dumps(textbook()), [], tool_schemas())
        url, _, payload = backend.request_spec()
        self.assertTrue(url.endswith("/chat/completions"))
        self.assertFalse(payload["parallel_tool_calls"])
        self.assertEqual(len(payload["tools"]), 9)
        self.assertEqual(backend.request_count, 0)

    def test_source_and_dependencies(self):
        root = Path(__file__).resolve().parent
        for path in root.rglob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        deps = check_dependencies()["dependencies"]
        self.assertTrue(all(value for name, value in deps.items() if "optional" not in name))


if __name__ == "__main__":
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractChecks))
    print(json.dumps({"elapsed_sec": time.monotonic() - started, "checks": result.testsRun,
                      "clinical_cases": 0, "model_calls": 0, "generated_files": 0}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
