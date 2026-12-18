"""Evidence retained across CLEAR iterations, scoped to one task."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from src.agents.diagnosis import CallAssessment, DiagnosisRecord
from src.analysis.trace import FunctionCallRecord, PublicTestOutcome


@dataclass(frozen=True)
class HistoryEntry:
    iteration: int
    structural_violations: tuple[str, ...] = ()
    test_feedback: tuple[PublicTestOutcome, ...] = ()
    call_evidence: tuple[FunctionCallRecord, ...] = ()
    diagnosis: DiagnosisRecord | None = None
    assessments: tuple[CallAssessment, ...] = ()


def _exception_name(name: str | None) -> str | None:
    # A dynamically created exception class can have arbitrary source text as its name.
    if name is None or (name.isidentifier() and len(name) <= 100):
        return name
    return "Exception"


def summarize_history(
    history: list[HistoryEntry], *, reset: bool = True
) -> list[dict[str, object]]:
    """Summarize failures per round. Never copy candidate code or raw agent transcripts."""
    summaries = []
    for item in history:
        row: dict[str, object] = {"iteration": item.iteration}
        if item.structural_violations:
            row["structural_violations"] = [
                issue.partition(":")[0] for issue in item.structural_violations
            ]
        if item.test_feedback:
            row["failed_tests"] = [
                {"test": test.ordinal, "error": _exception_name(test.error_type)}
                for test in item.test_feedback if test.status == "fail"
            ]
        if item.diagnosis:
            row["fault_category"] = item.diagnosis.fault_category.value
            if not reset:
                row["guidance"] = item.diagnosis.explanation[:512]
        if item.call_evidence:
            row["call_assessments"] = dict(Counter(a.verdict for a in item.assessments))
            row["call_exceptions"] = dict(Counter(
                _exception_name(call.error_type) for call in item.call_evidence if call.error_type
            ))
            # IDs are local to a round. Reset omits free-form texts and values
            # which can echo earlier implementations.
            if not reset and item.diagnosis:
                ids = set(item.diagnosis.supporting_call_ids)
                row["supporting_calls"] = [
                    call for call in item.call_evidence if call.call_id in ids
                ]
        summaries.append(row)
    return summaries
