"""Zero-shot Italian multiple-choice benchmarks for MiniPLE checkpoints (Track F).

Reuses the course harness in ``scripts/evaluate.py`` (``MiniPLEHarness``: same tokenizer, BOS
handling, truncation and likelihood scoring) and only adds Italian task definitions from the
pinned lm-evaluation-harness revision in ``requirements-eval.txt``. The course evaluator itself
is not modified, so English benchmark scores stay comparable with the course references.

Dataset revisions are read from ``project/eval/italian_dataset_revisions.json``, written once by
``scripts/pin_eval_datasets.py``. A task without a pinned revision is refused, so every reported
score names the exact dataset snapshot it used.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
COURSE_EVALUATOR = SCRIPTS / "evaluate.py"
DEFAULT_REVISIONS = ROOT / "project/eval/italian_dataset_revisions.json"
sys.path.insert(0, str(ROOT))
from validation_reference import sha256_file  # noqa: E402


def load_course_evaluator():
    """Import scripts/evaluate.py under a private name.

    A plain ``import evaluate`` with scripts/ on sys.path would shadow the Hugging Face
    ``evaluate`` package, which the Evalita task utilities import (``from evaluate import load``).
    """
    spec = importlib.util.spec_from_file_location("miniple_course_evaluate", COURSE_EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def linux_paths_loadable():
    """Let torch.load read checkpoints that were saved on Linux when running on Windows.

    Course checkpoints pickle their run arguments, including ``pathlib.PosixPath`` values, which
    Windows refuses to create. They are read as ``PurePosixPath`` instead; weights are not affected.
    """
    if os.name != "nt":
        yield
        return
    original = pathlib.PosixPath
    pathlib.PosixPath = pathlib.PurePosixPath
    try:
        yield
    finally:
        pathlib.PosixPath = original


def load_harness(checkpoint: Path, data_dir: Path, batch_size: int):
    """The unchanged course harness, also for Linux checkpoints on Windows."""
    harness_class = load_course_evaluator().MiniPLEHarness
    with linux_paths_loadable():
        return harness_class(checkpoint, data_dir, batch_size)


@contextlib.contextmanager
def hf_evaluate_unshadowed():
    """Hide a course ``evaluate`` module (e.g. imported by a test) while lm_eval loads task code."""
    saved_module = sys.modules.get("evaluate")
    shadowed = saved_module is not None and Path(getattr(saved_module, "__file__", "") or "").resolve() \
        == COURSE_EVALUATOR.resolve()
    saved_path = list(sys.path)
    if shadowed:
        del sys.modules["evaluate"]
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != SCRIPTS.resolve()]
    try:
        yield
    finally:
        sys.path[:] = saved_path
        if shadowed:
            sys.modules["evaluate"] = saved_module

# Task name -> (primary metric, chance level, short description). See DECISIONS.md D-301.
ITALIAN_TASKS: dict[str, tuple[str, float, str]] = {
    "xcopa_it": ("acc", 1 / 2, "XCOPA Italian: causal commonsense, human-translated COPA, 2 choices"),
    "hellaswag_it": ("acc_norm", 1 / 4, "Okapi HellaSwag Italian: sentence completion, machine-translated"),
    "arc_it": ("acc_norm", 1 / 4, "Okapi ARC Italian: science questions, machine-translated"),
}
EVALITA_FAQ_PROMPTS = [f"evalita-mp_faq_prompt-{i}" for i in range(1, 7)]
for _task in EVALITA_FAQ_PROMPTS:
    ITALIAN_TASKS[_task] = ("acc", 1 / 4, "Evalita-LLM FAQ (native Italian), one of six prompts")


def load_revisions(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: run `python scripts/pin_eval_datasets.py` once (needs internet) "
            "and commit the JSON it writes")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "datasets" not in data:
        raise ValueError(f"{path} has no 'datasets' section")
    return data


def revision_for(dataset_path: str, revisions: dict[str, Any]) -> str:
    entry = revisions["datasets"].get(dataset_path)
    if not entry or not entry.get("revision"):
        raise ValueError(f"No pinned revision for dataset {dataset_path!r}: rerun scripts/pin_eval_datasets.py")
    return entry["revision"]


def primary_scores(results: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """One row per task: primary metric, its standard error and the chance level."""
    table = {}
    for task, values in results.items():
        if task not in ITALIAN_TASKS:
            continue
        metric, chance, _ = ITALIAN_TASKS[task]
        table[task] = {
            "metric": metric,
            "value": values.get(f"{metric},none"),
            "stderr": values.get(f"{metric}_stderr,none"),
            "chance": chance,
        }
    return table


def evalita_faq_summary(scores: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Evalita-LLM reports both the mean over prompts and the best prompt; we report both."""
    values = {task: scores[task]["value"] for task in EVALITA_FAQ_PROMPTS
              if task in scores and scores[task]["value"] is not None}
    if not values:
        return None
    best = max(values, key=values.get)
    return {
        "prompts_scored": len(values),
        "mean_acc": sum(values.values()) / len(values),
        "max_acc": values[best],
        "best_prompt": best,
        "complete": len(values) == len(EVALITA_FAQ_PROMPTS),
        "chance": 1 / 4,
    }


def build_configs(tasks: list[str], revisions: dict[str, Any]):
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    manager = TaskManager()
    configs, used = [], {}
    for task in tasks:
        if task not in manager.task_index:
            raise ValueError(f"Task {task!r} is not defined in the installed lm_eval")
        with hf_evaluate_unshadowed():
            config = load_yaml(manager.task_index[task].yaml_path, resolve_func=True)
        dataset_path = config["dataset_path"]
        revision = revision_for(dataset_path, revisions)
        config["dataset_kwargs"] = {**config.get("dataset_kwargs", {}), "revision": revision}
        used[dataset_path] = revision
        configs.append(config)
    return manager, configs, used


def provenance(checkpoint: Path, data_dir: Path, model) -> dict[str, Any]:
    """Hashes, precision and versions that docs/PROTOCOL.md asks to keep with every result."""
    import torch

    direct_url = json.loads(importlib.metadata.distribution("lm_eval").read_text("direct_url.json") or "{}")
    return {
        "checkpoint_sha256": sha256_file(checkpoint),
        "tokenizer_sha256": sha256_file(data_dir / "tokenizer.json"),
        # The course harness scores under BF16 autocast on CUDA and in the stored dtype on CPU.
        "dtype": str(torch.bfloat16 if model.device.type == "cuda"
                     else next(model.model.parameters()).dtype),
        "attention_backend": model.model.cfg.attn_backend,
        "torch_version": torch.__version__,
        "datasets_version": importlib.metadata.version("datasets"),
        "lm_eval_version": importlib.metadata.version("lm_eval"),
        "lm_eval_commit": direct_url.get("vcs_info", {}).get("commit_id"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "baselines/validation",
                        help="Directory with the frozen tokenizer (as for scripts/evaluate.py)")
    parser.add_argument("--out", type=Path, default=Path("runs/eval/italian_benchmarks.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Quick check only; omit for reported scores")
    parser.add_argument("--tasks", nargs="+", choices=list(ITALIAN_TASKS), default=list(ITALIAN_TASKS))
    parser.add_argument("--revisions", type=Path, default=DEFAULT_REVISIONS)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    import torch
    from lm_eval import simple_evaluate

    revisions = load_revisions(args.revisions)
    torch.set_float32_matmul_precision("high")
    model = load_harness(args.checkpoint, args.data_dir, args.batch_size)
    manager, configs, used = build_configs(args.tasks, revisions)
    with hf_evaluate_unshadowed():
        result = simple_evaluate(
            model=model, tasks=configs, task_manager=manager, num_fewshot=0,
            batch_size=args.batch_size, limit=args.limit,
            random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
            fewshot_random_seed=1234,
        )
    scores = primary_scores(result["results"])
    report = {
        "checkpoint": str(args.checkpoint),
        **provenance(args.checkpoint, args.data_dir, model),
        "step": model.step,
        "suite": "italian",
        "zero_shot": True,
        "limit": args.limit,
        "device": str(model.device),
        "batch_size": args.batch_size,
        "dataset_revisions": used,
        "revisions_file": str(args.revisions),
        "truncated_requests": model.truncated,
        "primary": scores,
        "evalita_faq": evalita_faq_summary(scores),
        "n_samples": result.get("n-samples"),
        "results": result["results"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"primary": scores, "evalita_faq": report["evalita_faq"],
                      "truncated_requests": model.truncated}, indent=2, default=str))


if __name__ == "__main__":
    main()
