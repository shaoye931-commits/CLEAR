from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from src.models import (
    DatasetReport,
    EvaluationDataset,
    EvaluationTask,
    FunctionMetadata,
    GenerationDataset,
    GenerationTask,
    TaskId,
    TestCase,
)


_FUNCTION_RE = re.compile(
    r"(?ms)^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\((.*?)\)\s*(?:->\s*[^:\n]+)?\s*:"
)


@dataclass(frozen=True)
class _ParsedTask:
    task_id: TaskId
    base_problem: str | None
    extended_problem: str
    base_functions: tuple[FunctionMetadata, ...]
    extended_functions: tuple[FunctionMetadata, ...]
    public_tests: tuple[TestCase, ...]
    held_out_tests: tuple[TestCase, ...]


def _partition(tests: tuple[TestCase, ...]) -> tuple[tuple[TestCase, ...], tuple[TestCase, ...]]:
    # Repeated benchmark assertions stay together on the held-out side.
    keys = [ast.dump(ast.parse(test.script())) for test in tests]
    counts = Counter(keys)
    public = []
    held_out = []
    for case, key in zip(tests, keys):
        if counts[key] == 1 and len(public) < min(2, len(tests) - 1):
            public.append(replace(case, ordinal=len(public) + 1))
        else:
            held_out.append(case)
    return tuple(public), tuple(held_out)


def _source_for_node(source: str, node: ast.AST) -> str:
    return ast.get_source_segment(source, node) or ast.unparse(node)


def _is_test_statement(node: ast.stmt) -> bool:
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return False
    return any(isinstance(child, ast.Assert) for child in ast.walk(node))


def extract_tests(test_code: str) -> tuple[TestCase, ...]:
    """Extract complete top-level test statements in original source order."""
    tree = ast.parse(test_code)
    setup_nodes: list[ast.stmt] = []
    tests: list[TestCase] = []
    for node in tree.body:
        if _is_test_statement(node):
            setup = "\n\n".join(_source_for_node(test_code, item) for item in setup_nodes)
            tests.append(
                TestCase(
                    ordinal=len(tests) + 1,
                    source=_source_for_node(test_code, node),
                    setup_code=setup,
                )
            )
        else:
            setup_nodes.append(node)
    return tuple(tests)


def extract_function_metadata(problem: str | None) -> tuple[FunctionMetadata, ...]:
    if not problem:
        return ()
    functions: list[FunctionMetadata] = []
    for match in _FUNCTION_RE.finditer(problem):
        name, parameters = match.groups()
        raw_parameters = parameters.strip()
        positional: tuple[str, ...] = ()
        try:
            synthetic = ast.parse(f"def {name}({raw_parameters}):\n    pass\n")
            args = synthetic.body[0].args  # type: ignore[union-attr]
            positional = tuple(arg.arg for arg in (*args.posonlyargs, *args.args))
        except SyntaxError:
            pass
        functions.append(
            FunctionMetadata(
                name=name,
                signature=f"{name}({raw_parameters})",
                positional_parameters=positional,
            )
        )
    return tuple(functions)


def _read_rows(path: Path) -> list[object]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Dataset must be a JSON array: {path}")
    return data


def _parse_dataset(path: Path, dataset: str) -> tuple[DatasetReport, tuple[_ParsedTask, ...]]:
    rows = _read_rows(path)
    filtered: Counter[str] = Counter()
    issues: Counter[str] = Counter()
    parsed: list[_ParsedTask] = []
    seen_ids: set[TaskId] = set()

    for row in rows:
        if not isinstance(row, dict):
            filtered["row_not_object"] += 1
            continue
        task_id = row.get("id")
        if not isinstance(task_id, (int, str)) or isinstance(task_id, bool):
            filtered["missing_or_invalid_id"] += 1
            continue
        if task_id in seen_ids:
            filtered["duplicate_id"] += 1
            continue
        seen_ids.add(task_id)

        extended_problem = str(row.get("new_problem", "")).strip()
        if not extended_problem:
            filtered["missing_extended_problem"] += 1
            continue
        test_code = row.get("test_code")
        if not isinstance(test_code, str) or not test_code.strip():
            filtered["missing_test_code"] += 1
            continue
        try:
            tests = extract_tests(test_code)
        except SyntaxError:
            filtered["invalid_test_syntax"] += 1
            continue
        if not tests:
            filtered["no_recognized_tests"] += 1
            continue
        public, held_out = _partition(tests)
        if len(public) < 2:
            issues["insufficient_tests_for_two_public_and_held_out"] += 1

        base_problem_value = row.get("raw_problem")
        base_problem = str(base_problem_value).strip() if base_problem_value else None
        if base_problem is None:
            issues["missing_base_problem"] += 1
        base_functions = extract_function_metadata(base_problem)
        extended_functions = extract_function_metadata(extended_problem)
        if base_problem and not base_functions:
            issues["missing_base_function_declaration"] += 1
        if not extended_functions:
            issues["missing_extended_function_declaration"] += 1
        if len(base_functions) > 1:
            issues["multiple_base_function_declarations"] += 1
        if len(extended_functions) > 1:
            issues["multiple_extended_function_declarations"] += 1
        issues["structured_test_statements"] += sum(
            not test.source.lstrip().startswith("assert") for test in tests
        )
        issues["multiline_test_statements"] += sum("\n" in test.source for test in tests)

        parsed.append(
            _ParsedTask(
                task_id=task_id,
                base_problem=base_problem,
                extended_problem=extended_problem,
                base_functions=base_functions,
                extended_functions=extended_functions,
                public_tests=public,
                held_out_tests=held_out,
            )
        )

    public_test_count = sum(len(task.public_tests) for task in parsed)
    held_out_count = sum(len(task.held_out_tests) for task in parsed)
    report = DatasetReport(
        dataset=dataset,
        source_path=path.resolve(),
        original_count=len(rows),
        valid_count=len(parsed),
        filtered_reasons=dict(sorted(filtered.items())),
        issues={key: value for key, value in sorted(issues.items()) if value},
        total_tests=public_test_count + held_out_count,
        public_tests=public_test_count,
        held_out_tests=held_out_count,
    )
    return report, tuple(parsed)


def dataset_hash(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _calls(tree: ast.AST, target: str) -> set[str]:
    return {
        ast.dump(node) for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == target
    }


def check_supplements(
    task: GenerationTask, sources: list[str], held_out: tuple[TestCase, ...] = ()
) -> tuple[TestCase, ...]:
    if not isinstance(sources, list) or len(sources) != 2 - len(task.public_tests):
        raise ValueError(f"wrong supplement count for task {task.task_id}")
    if not task.extended_functions:
        raise ValueError(f"missing extended signature for task {task.task_id}")
    target = task.extended_functions[-1].name
    seen = set()
    for test in task.public_tests + held_out:
        seen.update(_calls(ast.parse(test.source), target))
    tests = []
    for source in sources:
        if not isinstance(source, str):
            raise ValueError(f"expected assertion text for task {task.task_id}")
        tree = ast.parse(source)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
            raise ValueError(f"expected one assertion for task {task.task_id}")
        calls = _calls(tree.body[0].test, target)
        if not calls or calls & seen:
            raise ValueError(f"expected a new call to {target} for task {task.task_id}")
        seen.update(calls)
        tests.append(TestCase(len(task.public_tests) + len(tests) + 1, source))
    return tuple(tests)


def load_generation_dataset(path: Path, dataset: str) -> GenerationDataset:
    """Expose only original public cases and manually approved supplements."""
    report, parsed = _parse_dataset(path, dataset)
    suite_path = path.with_suffix(".public.json")
    entries = {}
    if suite_path.exists():
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        if suite["dataset"] != dataset or suite["source_sha256"] != dataset_hash(path):
            raise ValueError(f"public suite does not match dataset: {suite_path}")
        for entry in suite["tasks"]:
            if entry["id"] in entries:
                raise ValueError(f"duplicate public suite id: {entry['id']}")
            entries[entry["id"]] = entry

    tasks = []
    added = 0
    for item in parsed:
        entry = entries.pop(item.task_id, {})
        problem = item.extended_problem
        functions = item.extended_functions
        if entry.get("signature"):
            # Some benchmark prompts end with the helper declaration or omit the target.
            problem += f"\nRequired extended function:\ndef {entry['signature']}:"
            functions = extract_function_metadata(problem)
        task = GenerationTask(
            dataset, item.task_id, item.base_problem, problem, item.base_functions,
            functions, item.public_tests,
        )
        if entry.get("reviewed") is True:
            supplements = check_supplements(task, entry["tests"], item.held_out_tests)
            task = replace(task, public_tests=task.public_tests + supplements)
            added += len(supplements)
        tasks.append(task)
    if entries:
        raise ValueError(f"unknown public suite ids: {list(entries)}")
    report = replace(
        report, public_tests=report.public_tests + added, total_tests=report.total_tests + added
    )
    return GenerationDataset(report=report, tasks=tuple(tasks))


def load_evaluation_dataset(path: Path, dataset: str) -> EvaluationDataset:
    """Explicit final-evaluation view containing only held-out tests."""
    report, parsed = _parse_dataset(path, dataset)
    tasks = tuple(
        EvaluationTask(
            dataset=dataset,
            task_id=task.task_id,
            held_out_tests=task.held_out_tests,
        )
        for task in parsed
    )
    return EvaluationDataset(report=report, tasks=tasks)


def load_evaluation_task(path: Path, dataset: str, task_id: TaskId) -> EvaluationTask:
    """Load the held-out view for one completed task only."""
    _, parsed = _parse_dataset(path, dataset)
    task = next((item for item in parsed if str(item.task_id) == str(task_id)), None)
    if task is None:
        raise ValueError(f"evaluation task not found: {task_id}")
    return EvaluationTask(dataset, task.task_id, task.held_out_tests)
