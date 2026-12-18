from __future__ import annotations

import json
from pathlib import Path

from src.agents.generation import GenerationLLM, GenerationModelConfig
from src.data import check_supplements, dataset_hash, load_generation_dataset
from src.models import GenerationTask


def supplement_prompt(task: GenerationTask) -> str:
    count = 2 - len(task.public_tests)
    return (
        f"Write exactly {count} distinct deterministic Python tests for the extended function. "
        "Use only these specifications and signatures. Compute the expected results independently. "
        "Return a JSON array of strings, each containing one standalone assert statement "
        "that calls the extended function with concrete arguments. No imports or Markdown.\n"
        + json.dumps({
            "base_specification": task.base_problem,
            "extended_specification": task.extended_problem,
            "base_signature": task.base_functions[-1].signature,
            "extended_signature": task.extended_functions[-1].signature,
        }, ensure_ascii=False)
    )


def prepare_public_tests(
    path: Path, dataset: str, llm: GenerationLLM, config: GenerationModelConfig
) -> Path:
    """Generate drafts offline. Only a human reviewer may approve them."""
    output = path.with_suffix(".draft.json")
    if output.exists():
        raise FileExistsError(output)
    loaded = load_generation_dataset(path, dataset)
    suite_path = path.with_suffix(".public.json")
    suite = {"dataset": dataset, "source_sha256": dataset_hash(path), "tasks": []}
    if suite_path.exists():
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in suite["tasks"]}
    for task in loaded.tasks:
        if len(task.public_tests) == 2:
            continue
        if not task.base_functions or not task.extended_functions:
            raise ValueError(f"missing function signature for task {task.task_id}")
        response = llm(supplement_prompt(task), config)
        tests = json.loads(response.content)
        check_supplements(task, tests)
        entry = entries.setdefault(task.task_id, {"id": task.task_id})
        entry.update(reviewed=False, tests=tests)
    suite["tasks"] = list(entries.values())
    with output.open("x", encoding="utf-8") as handle:
        json.dump(suite, handle, indent=2, ensure_ascii=False)
    return output
