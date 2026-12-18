from __future__ import annotations

import json
import unittest
from dataclasses import replace

from src.agents.diagnosis import (
    CallAssessment, DiagnosisModelConfig, DiagnosisRecord, FaultCategory, run_llm_diagnosis,
)
from src.analysis.contract import build_dependency_contract
from src.analysis.trace import FunctionCallRecord, PublicTestOutcome, TestExecutionStatus, TraceResult
from src.config import DATRConfig
from src.evaluation import calculate_pass_at_1, evaluate_sealed_candidate, missing_candidate_result
from src.llm import LLMResponse
from src.models import EvaluationTask, TestCase
from src.pipeline import run_clear_task
from src.repair.targeting import build_constraints, unchanged_functions, update_frozen_functions
from src.reuse import SandboxResult
from src.tests.test_clear_core import task


BAD = "def base(x): return 0\ndef extended(xs): return [base(x) for x in xs]"
GOOD = BAD.replace("return 0", "return x * 2")
FAILURE = TraceResult(
    TestExecutionStatus.FAIL,
    (PublicTestOutcome(1, "fail", "AssertionError", "return 0"),),
    (
        FunctionCallRecord(1, "base", "[1]", "{}", "ok", "first-value", None, None, 1),
        FunctionCallRecord(2, "base", "[2]", "{}", "fail", None, "ValueError", "second-value", 2),
    ),
)


def payload(prompt, name):
    return json.loads(prompt.split(f"BEGIN_{name}\n")[1].split(f"\nEND_{name}")[0])


def simulate(*, codes=(BAD, BAD, BAD, GOOD), trace=FAILURE, **options):
    candidates = iter(codes)
    config = DATRConfig(model_name="mock", **options)
    requests = []

    def llm(prompt, model):
        requests.append((prompt, model.temperature))
        if "BEGIN_EVIDENCE" in prompt:
            visible = payload(prompt, "EVIDENCE").get("call_level_evidence", [])
            answer = {
                "fault_category": "BASE",
                "supporting_call_ids": [call["call_id"] for call in visible[:1]],
                "call_assessments": {"1": "INCONSISTENT", "2": "CONSISTENT"},
                "explanation": f"round-{len(requests)}: return 0",
            }
            return LLMResponse(json.dumps(answer), 1, 1)
        return LLMResponse(f"```python\n{next(candidates)}\n```", 1, 1)

    def collect(task, contract, code, **kwargs):
        if code == GOOD:
            return TraceResult(TestExecutionStatus.PASS, (), ())
        return trace

    result = run_clear_task(task(), config, llm, trace_collector=collect)
    return result.record, requests


class PaperProtocolTests(unittest.TestCase):
    def test_reset_excludes_source_in_exception_names_and_messages(self):
        trace = replace(
            FAILURE, test_outcomes=(PublicTestOutcome(1, "fail", BAD, BAD),),
            calls=(replace(FAILURE.calls[1], error_type=BAD, error_summary=BAD),),
        )
        record, _ = simulate(trace=trace)
        prompt = record.iterations[2].generation.prompt
        self.assertNotIn("return 0", prompt)
        self.assertIn('"Exception": 1', prompt)

    def test_selected_evidence_drops_unfiltered_program_output(self):
        trace = replace(FAILURE, sandbox_stdout="first-value", sandbox_stderr="first-value")
        for mode in ("single", "test"):
            record, _ = simulate(trace=trace, evidence_mode=mode)
            self.assertNotIn("first-value", json.dumps(record.as_dict()))

    def test_unobserved_base_is_preserved_for_ext_only_in_current_round(self):
        contract = build_dependency_contract(task()).contract
        diagnosis = DiagnosisRecord(FaultCategory.EXT, (), "processing error")
        frozen = update_frozen_functions(set(), diagnosis, contract)
        self.assertEqual(build_constraints(diagnosis, contract, frozen).preservation_targets, ("base",))
        next_diagnosis = replace(diagnosis, fault_category=FaultCategory.UNDETERMINED)
        self.assertEqual(build_constraints(next_diagnosis, contract, frozen).preservation_targets, ())

    def test_malformed_or_filtered_support_is_rejected(self):
        config = DiagnosisModelConfig.from_datr_config(DATRConfig())
        trace = FAILURE.select_evidence("single")
        for ids in ([True], [1], [2, 1], [2.0], ["2"], "2", None):
            with self.subTest(ids=ids):
                answer = json.dumps({
                    "fault_category": "CALL", "supporting_call_ids": ids, "explanation": "wrong args",
                })
                result = run_llm_diagnosis(
                    task(), build_dependency_contract(task()).contract, BAD, trace,
                    lambda *_: LLMResponse(answer, 1, 1), config,
                )
                self.assertEqual(result.diagnosis.fault_category, FaultCategory.UNDETERMINED)
                self.assertFalse(result.diagnosis.supporting_call_ids)

    def test_only_held_out_success_counts_and_failed_rounds_consume_tokens(self):
        record, requests = simulate()
        failed, failed_requests = simulate(codes=[BAD] * 4)
        for run, calls in ((record, requests), (failed, failed_requests)):
            self.assertEqual(run.usage.total_tokens, 2 * len(calls))
        final = EvaluationTask("test", 1, (TestCase(3, "assert hidden_marker"),))
        self.assertNotIn("hidden_marker", json.dumps(requests))
        outcome = evaluate_sealed_candidate(
            record.sealed_candidate, final,
            executor=lambda *a, **kw: SandboxResult(False, "", "AssertionError", 1),
        )
        self.assertEqual(record.sealed_candidate.public_test_status, "pass")
        self.assertFalse(outcome.passed)
        passed = evaluate_sealed_candidate(
            record.sealed_candidate, final,
            executor=lambda *a, **kw: SandboxResult(True, "", "", 0),
        )
        summary = calculate_pass_at_1([passed, outcome, missing_candidate_result(final)])
        self.assertEqual(summary.total_tasks, 3)
        self.assertAlmostEqual(summary.pass_at_1_percent, 100 / 3)

    def test_initial_success_spends_no_refinement_budget(self):
        record, requests = simulate(codes=(GOOD,))
        self.assertEqual(record.sealed_candidate.refinement_iterations, 0)
        self.assertEqual(len(requests), 1)
        self.assertEqual(record.iterations[0].action, "pass")

    def test_missing_verdict_and_invalid_support_do_not_create_evidence(self):
        sample = task()
        contract = build_dependency_contract(sample).contract
        config = DiagnosisModelConfig.from_datr_config(DATRConfig(model_name="mock"))
        for raw in ("invalid", "[]", json.dumps({
            "fault_category": "BASE", "supporting_call_ids": [77],
            "explanation": "unobserved", "call_assessments": {"1": "EXCEPTION"},
        })):
            result = run_llm_diagnosis(
                sample, contract, BAD, FAILURE, lambda *_: LLMResponse(raw, 1, 1), config
            )
            self.assertEqual(result.diagnosis.fault_category, FaultCategory.UNDETERMINED)
            self.assertEqual(result.diagnosis.supporting_call_ids, ())
            self.assertEqual(result.assessments, (
                CallAssessment(1, "UNCERTAIN"), CallAssessment(2, "EXCEPTION"),
            ))

    def test_equation_4_and_history_across_rounds(self):
        record, requests = simulate()
        first, second, reset, final = record.iterations
        self.assertEqual(first.diagnosis.assessments, (
            CallAssessment(1, "INCONSISTENT"), CallAssessment(2, "EXCEPTION"),
        ))
        self.assertEqual(first.constraints.historical_feedback, ())
        feedback = payload(second.generation.prompt, "REFINEMENT")
        prior, = feedback["modification_constraints"]["historical_feedback"]
        self.assertEqual(prior["guidance"], "round-2: return 0")
        self.assertEqual(prior["failed_tests"], [{"test": 1, "error": "AssertionError"}])
        self.assertEqual(prior["supporting_calls"][0]["output_summary"], "first-value")
        self.assertNotIn("second-value", second.generation.prompt)
        self.assertIsNone(reset.constraints)
        summary = payload(reset.generation.prompt, "TASK")["summarized_execution_feedback"]
        self.assertEqual([item["iteration"] for item in summary], [0, 1, 2])
        self.assertEqual(summary[-1]["call_exceptions"], {"ValueError": 1})
        for text in ("return 0", "first-value", "second-value", "current_candidate"):
            self.assertNotIn(text, reset.generation.prompt)
        self.assertEqual(requests[-1][1], 0.6)
        self.assertEqual(final.action, "pass")
        self.assertEqual(len(requests), 7)

    def test_evidence_is_filtered_before_diagnosis_history_and_reset(self):
        for mode, expected in (("test", []), ("single", [2]), ("full", [1, 2])):
            with self.subTest(mode=mode):
                record, requests = simulate(evidence_mode=mode)
                for step in record.iterations[:-1]:
                    self.assertEqual([c.call_id for c in step.trace.calls], expected)
                    self.assertEqual(step.diagnosis.diagnosis.fault_category, FaultCategory.BASE)
                prompts = "\n".join(p for p, _ in requests)
                if mode != "full":
                    self.assertNotIn("first-value", prompts)
                if mode == "test":
                    for token in ("call_level_evidence", "second-value", "ValueError", "call_assessments"):
                        self.assertNotIn(token, prompts)

    def test_single_call_entry_order_and_empty_evidence(self):
        outer = FAILURE.calls[0]
        inner = replace(outer, call_id=2)
        trace = replace(FAILURE, calls=(inner, outer))
        self.assertEqual(trace.select_evidence("single").calls, (outer,))
        empty = replace(trace, calls=())
        for mode in ("single", "full", "test"):
            self.assertEqual(simulate(evidence_mode=mode, trace=empty)[1],
                             simulate(evidence_mode="test", trace=empty)[1])

    def test_history_ablation_keeps_reset(self):
        record, _ = simulate(history_and_freezing=False)
        for step in record.iterations[:2]:
            self.assertEqual(step.constraints.modification_targets, ("base",))
            self.assertEqual(step.constraints.preservation_targets, ())
            self.assertEqual(step.constraints.historical_feedback, ())
        self.assertNotIn("round-2:", record.iterations[1].generation.prompt)
        reset = record.iterations[2]
        self.assertEqual(len(payload(reset.generation.prompt, "TASK")["summarized_execution_feedback"]), 3)

    def test_budget_and_reset_ablation(self):
        for budget in (1, 3, 5, 7, 10):
            for reset in (True, False):
                with self.subTest(budget=budget, reset=reset):
                    record, requests = simulate(
                        refinement_budget=budget, codes=[BAD] * budget + [GOOD],
                        context_reset=reset, temperature=0.2,
                    )
                    self.assertEqual(record.sealed_candidate.refinement_iterations, budget)
                    actions = [item.action for item in record.iterations]
                    self.assertEqual(actions.count("context_reset"), int(reset))
                    self.assertEqual(actions.count("constrained_refinement"), budget - int(reset))
                    self.assertEqual(requests[-1][1], 0.6 if reset else 0.2)

    def test_structural_failure_history_and_last_candidate(self):
        record, _ = simulate(codes=("def base(x): return x", BAD, BAD, BAD))
        first, second, reset, last = record.iterations
        self.assertEqual(first.action, "structural_regeneration")
        self.assertIsNone(first.diagnosis)
        self.assertIn("missing_extended_function", second.generation.prompt)
        self.assertIn("missing_extended_function", reset.generation.prompt)
        self.assertEqual(last.action, "budget_exhausted")
        self.assertIsNotNone(last.diagnosis)
        self.assertIsNone(last.constraints)
        self.assertEqual(record.sealed_candidate.code.strip(), BAD)

    def test_evidence_can_revoke_or_reassign_preservation(self):
        contract = build_dependency_contract(task()).contract
        unknown = DiagnosisRecord(FaultCategory.UNDETERMINED, (), "insufficient evidence")
        frozen = update_frozen_functions(set(), unknown, contract, (CallAssessment(1, "CONSISTENT"),))
        self.assertEqual(frozen, {"base"})
        constraints = build_constraints(unknown, contract, frozen)
        self.assertEqual(constraints.modification_targets, ("extended",))
        self.assertEqual(constraints.preservation_targets, ("base",))
        self.assertEqual(update_frozen_functions(frozen, unknown, contract), frozen)
        for verdict in ("EXCEPTION", "UNCERTAIN"):
            self.assertFalse(update_frozen_functions(set(), unknown, contract, (CallAssessment(1, verdict),)))
        self.assertFalse(update_frozen_functions(frozen, unknown, contract, (CallAssessment(1, "INCONSISTENT"),)))
        changed = replace(unknown, fault_category=FaultCategory.BASE)
        self.assertEqual(update_frozen_functions(frozen, changed, contract), {"extended"})
        self.assertFalse(update_frozen_functions(frozen, replace(unknown, fault_category=FaultCategory.CALL), contract))
        self.assertEqual(unchanged_functions(BAD, GOOD, {"base", "extended"}), {"extended"})
        self.assertEqual(unchanged_functions(BAD, "# comment\n" + BAD, frozen), frozen)
        self.assertFalse(unchanged_functions(BAD, "def base(:", frozen))
