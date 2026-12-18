from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.agents.generation import GenerationModelConfig
from src.config import DATRConfig, PROJECT_ROOT
from src.data import (
    check_supplements,
    load_evaluation_dataset,
    load_evaluation_task,
    load_generation_dataset,
)
from src.llm import LLMResponse
from src.pipeline import run_clear_task
from src.prepare import prepare_public_tests


class PublicTestSuiteTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "sample.json"
        self.rows = [
            {
                "id": count,
                "raw_problem": "def base(x):\n    # Return x.",
                "new_problem": "def extended(x):\n    # Return base(x).",
                "test_code": "; ".join(f"assert extended({i}) == {i}" for i in range(count)),
            }
            for count in (1, 2, 3)
        ]
        self.path.write_text(json.dumps(self.rows), encoding="utf-8")
        self.llm = Mock(side_effect=[
            LLMResponse('["assert extended(7) == 7", "assert extended(8) == 8"]', 1, 1),
            LLMResponse('["assert extended(9) == 9"]', 1, 1),
        ])
        self.config = GenerationModelConfig("mock", 0.0, 1.0, 4096)

    def test_prepare_only_uses_specs_and_signatures_and_keeps_drafts_inactive(self) -> None:
        draft = prepare_public_tests(self.path, "sample", self.llm, self.config)
        self.assertEqual(self.llm.call_count, 2)
        for call in self.llm.call_args_list:
            prompt = call.args[0]
            self.assertNotIn("extended(0)", prompt)
            self.assertNotIn("extended(1)", prompt)
            self.assertIn("extended(x)", prompt)
            self.assertIn("base(x)", prompt)
        suite = json.loads(draft.read_text(encoding="utf-8"))
        self.assertEqual([len(entry["tests"]) for entry in suite["tasks"]], [2, 1])
        self.assertTrue(all(entry["reviewed"] is False for entry in suite["tasks"]))
        draft.rename(self.path.with_suffix(".public.json"))
        tasks = load_generation_dataset(self.path, "sample").tasks
        self.assertEqual([len(t.public_tests) for t in tasks], [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "exactly two"):
            run_clear_task(tasks[1], DATRConfig(), self.llm)
        self.assertEqual(self.llm.call_count, 2)

    def test_reviewed_suite_is_reused_without_moving_held_out_tests(self) -> None:
        before = load_evaluation_dataset(self.path, "sample")
        draft = prepare_public_tests(self.path, "sample", self.llm, self.config)
        suite = json.loads(draft.read_text(encoding="utf-8"))
        for entry in suite["tasks"]:
            entry["reviewed"] = True
        self.path.with_suffix(".public.json").write_text(json.dumps(suite), encoding="utf-8")
        loaded = load_generation_dataset(self.path, "sample")
        self.assertEqual(loaded, load_generation_dataset(self.path, "sample"))
        self.assertEqual(loaded.report.public_tests, 6)
        self.assertEqual(loaded.report.held_out_tests, 3)
        for task in loaded.tasks:
            self.assertEqual([t.ordinal for t in task.public_tests], [1, 2])
        self.assertEqual(before, load_evaluation_dataset(self.path, "sample"))
        for task in before.tasks:
            self.assertEqual(load_evaluation_task(self.path, "sample", task.task_id), task)
            self.assertEqual(len(task.held_out_tests), 1)
            self.assertEqual(task.held_out_tests[0].ordinal, task.task_id)
        self.path.write_text(json.dumps(self.rows[:2]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_generation_dataset(self.path, "sample")

    def test_reject_wrong_count_invalid_or_repeated_calls(self) -> None:
        task = load_generation_dataset(self.path, "sample").tasks[1]
        held_out = load_evaluation_task(self.path, "sample", 2).held_out_tests
        for tests in ([], ["assert True"], ["assert base(3) == 3"],
                      ["assert extended(2) == 2; pass"], ["assert extended(0) != 9"],
                      ["assert (extended(1)) == 1"]):
            with self.subTest(tests=tests), self.assertRaises(ValueError):
                check_supplements(task, tests, held_out)

    def test_repeated_original_cases_do_not_cross_the_split(self) -> None:
        self.rows[0]["test_code"] = (
            "assert extended(7) == 7\nassert extended(8) == 8\nassert (extended(7)) == 7"
        )
        self.path.write_text(json.dumps(self.rows), encoding="utf-8")
        public = load_generation_dataset(self.path, "sample").tasks[0].public_tests
        self.assertEqual([test.source for test in public], ["assert extended(8) == 8"])
        held_out = load_evaluation_task(self.path, "sample", 1).held_out_tests
        self.assertEqual([test.ordinal for test in held_out], [1, 3])

    def test_bundled_drafts_cover_every_gap_and_avoid_benchmark_calls(self) -> None:
        for name, total in (("humaneval_pro", 164), ("mbpp_pro", 378)):
            path = PROJECT_ROOT / "data" / f"{name}.json"
            suite = json.loads(path.with_suffix(".public.json").read_text(encoding="utf-8"))
            entries = {entry["id"]: entry for entry in suite["tasks"]}
            tasks = load_generation_dataset(path, name).tasks
            evaluation = load_evaluation_dataset(path, name).tasks
            self.assertEqual(len(tasks), total)
            for task, final in zip(tasks, evaluation, strict=True):
                with self.subTest(dataset=name, task=task.task_id):
                    self.assertTrue(final.held_out_tests)
                    if len(task.public_tests) < 2:
                        draft = entries[task.task_id]
                        self.assertIs(draft["reviewed"], False)
                        additions = check_supplements(task, draft["tests"], final.held_out_tests)
                        self.assertEqual(len(task.public_tests) + len(additions), 2)
                        for test in additions:
                            compile(test.script(), "<supplement>", "exec")
