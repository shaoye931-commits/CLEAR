from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Protocol

from src.analysis.contract import DependencyContract
from src.analysis.trace import TraceResult
from src.config import DIAGNOSIS_PROMPT_VERSION, DATRConfig
from src.models import GenerationTask


class FaultCategory(str, Enum):
    BASE = "BASE"
    CALL = "CALL"
    EXT = "EXT"
    UNDETERMINED = "UNDETERMINED"


@dataclass(frozen=True)
class DiagnosisRecord:
    fault_category: FaultCategory
    supporting_call_ids: tuple[int, ...]
    explanation: str


@dataclass(frozen=True)
class DiagnosisModelConfig:
    model_name: str
    temperature: float
    top_p: float
    max_tokens: int

    @classmethod
    def from_datr_config(cls, config: DATRConfig) -> "DiagnosisModelConfig":
        return cls(config.model_name, config.temperature, config.top_p, config.max_tokens)


@dataclass(frozen=True)
class DiagnosisLLMResponse:
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost: float | None = None
    request_attempts: int = 1
    reasoning_tokens: int | None = None


class DiagnosisLLM(Protocol):
    def __call__(
        self, prompt: str, config: DiagnosisModelConfig
    ) -> DiagnosisLLMResponse: ...


@dataclass(frozen=True)
class CallAssessment:
    call_id: int
    verdict: str


@dataclass(frozen=True)
class DiagnosisRun:
    prompt: str
    raw_response: str
    diagnosis: DiagnosisRecord
    prompt_tokens: int | None
    completion_tokens: int | None
    estimated_cost: float | None
    elapsed_seconds: float
    call_count: int
    reasoning_tokens: int | None = None
    assessments: tuple[CallAssessment, ...] = ()


def build_diagnosis_prompt(
    task: GenerationTask,
    contract: DependencyContract,
    candidate_code: str,
    trace: TraceResult,
) -> str:
    payload = {
        "base_function_specification": task.base_problem,
        "extended_function_specification": task.extended_problem,
        "required_dependency": f"{contract.extended_name}->{contract.base_name}",
        "candidate_program": candidate_code,
        "test_level_feedback": [asdict(item) for item in trace.test_outcomes],
    }
    schema = {
        "fault_category": "BASE|CALL|EXT|UNDETERMINED",
        "supporting_call_ids": [],
        "explanation": "evidence-grounded inconsistency",
    }
    if trace.calls:
        payload["call_level_evidence"] = [asdict(item) for item in trace.calls]
        schema["call_assessments"] = {"<call_id>": "CONSISTENT|INCONSISTENT|UNCERTAIN"}
        analysis = (
            "For each normal base return, compare the observed output for its positional and keyword "
            "arguments with the base specification. Report one call_assessments verdict keyed by ID. "
            "Use UNCERTAIN when the specification or observation is insufficient. "
            "Exceptional calls are marked EXCEPTION by the runtime and need no verdict. "
            "An exception alone does not establish a base implementation fault. "
            "Cite the IDs supporting your diagnosis when available. Never invent calls.\n"
        )
    else:
        analysis = (
            "Use the specifications, candidate and test feedback only. "
            "Leave supporting_call_ids empty. Do not infer unobserved values.\n"
        )
    return (
        f"Prompt-Version: {DIAGNOSIS_PROMPT_VERSION}\n"
        "You are CLEAR's fault diagnosis agent. Diagnose without modifying code.\n"
        f"{analysis}"
        "Inspect whether the extended function supplied appropriate arguments and processed returned "
        "values according to its specification.\n"
        "Choose BASE for an inconsistent base implementation, CALL for an invocation or interface "
        "inconsistency, EXT for incorrect extended-function result processing, and UNDETERMINED when the "
        "available evidence is insufficient. Do not claim correctness for unobserved inputs.\n"
        "Return exactly one JSON object and no markdown.\n"
        f"JSON schema: {json.dumps(schema)}\n"
        "BEGIN_EVIDENCE\n"
        f"{json.dumps(payload, ensure_ascii=False, default=str)}\n"
        "END_EVIDENCE"
    )


def _assess_calls(payload: dict, trace: TraceResult) -> tuple[CallAssessment, ...]:
    """Equation 4. A missing or invalid judgment never counts as evidence of consistency."""
    judgments = payload.get("call_assessments")
    if not isinstance(judgments, dict):
        judgments = {}
    result = []
    for call in trace.calls:
        verdict = judgments.get(str(call.call_id))
        if call.status == "fail":
            verdict = "EXCEPTION"
        elif verdict not in ("CONSISTENT", "INCONSISTENT", "UNCERTAIN"):
            verdict = "UNCERTAIN"
        result.append(CallAssessment(call.call_id, verdict))
    return tuple(result)


def _parse_diagnosis(payload: dict, trace: TraceResult) -> DiagnosisRecord:
    try:
        category = FaultCategory(payload["fault_category"])
        call_ids = payload.get("supporting_call_ids", [])
        explanation = payload["explanation"]
        known_ids = {item.call_id for item in trace.calls}
        if (
            not isinstance(call_ids, list)
            or not all(isinstance(item, int) and not isinstance(item, bool) for item in call_ids)
            or any(item not in known_ids for item in call_ids)
            or not isinstance(explanation, str)
            or not explanation.strip()
        ):
            raise ValueError("invalid diagnosis fields")
    except (KeyError, TypeError, ValueError):
        return DiagnosisRecord(
            FaultCategory.UNDETERMINED,
            (),
            "The diagnosis response was invalid or unsupported by the recorded calls.",
        )
    return DiagnosisRecord(category, tuple(dict.fromkeys(call_ids)), explanation.strip())


def run_llm_diagnosis(
    task: GenerationTask,
    contract: DependencyContract,
    candidate_code: str,
    trace: TraceResult,
    llm: DiagnosisLLM,
    model_config: DiagnosisModelConfig,
) -> DiagnosisRun:
    prompt = build_diagnosis_prompt(task, contract, candidate_code, trace)
    started = time.perf_counter()
    try:
        response = llm(prompt, model_config)
    except Exception as error:
        elapsed = time.perf_counter() - started
        diagnosis = DiagnosisRecord(
            FaultCategory.UNDETERMINED,
            (),
            f"Diagnosis request failed: {type(error).__name__}: {error}",
        )
        return DiagnosisRun(
            prompt, "", diagnosis, None, None, None, elapsed,
            getattr(error, "attempts", 1), None, _assess_calls({}, trace),
        )
    try:
        payload = json.loads(response.content)
    except (ValueError, TypeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    diagnosis = _parse_diagnosis(payload, trace)
    return DiagnosisRun(
        prompt,
        response.content,
        diagnosis,
        response.prompt_tokens,
        response.completion_tokens,
        response.estimated_cost,
        time.perf_counter() - started,
        getattr(response, "request_attempts", 1),
        getattr(response, "reasoning_tokens", None),
        _assess_calls(payload, trace),
    )
