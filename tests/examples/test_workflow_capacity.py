"""Exercise operator byte budgets before starting any scripted work."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from examples.workflow_review import generate as example
from invarlock import workflows


class TestScriptBudgets(TestCase):
    def test_budget_includes_first_tool_turn(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            options = {
                "full": True,
                "scenarios": 1,
                "selection": ["identification"],
                "answer_bytes": 8192,
            }
            with self.assertRaisesRegex(ValueError, "baseline .* needs 8222"):
                example.generate(root, session_bytes=8221, **options)
            self.assertFalse((root / "signing.pem").exists())
            config = example.generate(root, session_bytes=8222, **options)
            result = workflows.collect(*config, root / "journal", "baseline")
            self.assertTrue(result["complete"])

    def test_script_reader_limit_includes_json_overhead(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            options = {"scenarios": 16, "selection": ["intake"], "answer_bytes": 8192}
            example.generate(root / "large", **options)
            size = (root / "large" / "baseline.json").stat().st_size
            with patch.object(example, "PLAN_LIMIT", size - 1, create=True):
                with self.assertRaisesRegex(ValueError, "baseline.json needs"):
                    example.generate(root / "rejected", **options)
            self.assertFalse((root / "rejected" / "signing.pem").exists())
            with patch.object(example, "PLAN_LIMIT", size, create=True):
                example.generate(root / "boundary", **options)
            self.assertEqual(
                json.loads((root / "large" / "baseline.json").read_bytes()),
                json.loads((root / "boundary" / "baseline.json").read_bytes()),
            )

    def test_typed_actions_include_subject_only_read(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            options = {"scenarios": 1, "selection": ["actions"], "typed_actions": True}
            example.generate(root / "probe", **options)
            baseline = json.loads((root / "probe" / "baseline.json").read_bytes())
            cap = max(sum(len(r.encode()) for r in row) for row in baseline.values())
            with self.assertRaisesRegex(ValueError, "subject .* needs"):
                example.generate(root / "rejected", session_bytes=cap, **options)
            self.assertFalse((root / "rejected" / "signing.pem").exists())

    def test_oversized_plan_rejected_before_signer_creation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.object(example, "PLAN_LIMIT", 1024, create=True):
                with self.assertRaisesRegex(ValueError, "plan.json needs"):
                    example.generate(root, scenarios=1, selection=["intake"])
            self.assertFalse((root / "signing.pem").exists())

    def test_script_budget_counts_utf8_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            original = example.fixture

            def multibyte(*args):
                variant, _ = original(*args)
                return variant, ["é" * 33]

            with patch.object(example, "fixture", multibyte):
                with self.assertRaisesRegex(ValueError, "baseline .* needs 66"):
                    example.generate(root, selection=["intake"], session_bytes=65)
                example.generate(root, selection=["intake"], session_bytes=66)
