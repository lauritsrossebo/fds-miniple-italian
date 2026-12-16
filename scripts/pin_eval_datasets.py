"""Pin the Hugging Face dataset snapshots used by the Italian benchmarks (run once, needs internet).

For every task in ``scripts/evaluate_italian_benchmarks.py`` this reads the task definition from the
installed (pinned) lm-evaluation-harness, resolves the dataset's current commit SHA on the Hub,
loads the evaluation split once at that SHA to check that it works with the installed
``datasets`` version, and records the number of documents. Datasets that still use a loading
script (no longer supported by ``datasets`` >= 4) are pinned to the Hub's automatic parquet
conversion (``refs/convert/parquet``) instead, and the JSON says so.

Commit the JSON it writes. Rerunning it later may pick up newer snapshots: do that only on purpose,
and record it in project/DECISIONS.md, because scores from different snapshots are not comparable.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_italian_benchmarks import (  # noqa: E402
    DEFAULT_REVISIONS, ITALIAN_TASKS, hf_evaluate_unshadowed)


def eval_split(config: dict) -> str:
    for key in ("test_split", "validation_split"):
        if config.get(key):
            return config[key]
    raise ValueError(f"Task {config.get('task')} has no test or validation split")


def parquet_revision(api, path: str) -> str | None:
    refs = api.list_repo_refs(path, repo_type="dataset")
    for ref in getattr(refs, "converts", []) or []:
        if ref.name == "parquet":
            return ref.target_commit
    return None


def try_load(path: str, name: str | None, revision: str, split: str):
    from datasets import load_dataset

    with hf_evaluate_unshadowed():
        return load_dataset(path, name, revision=revision, split=split)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_REVISIONS)
    parser.add_argument("--no-load", action="store_true",
                        help="Only resolve SHAs; skip the test load and document counts")
    args = parser.parse_args()

    import datasets
    import huggingface_hub
    import lm_eval
    from huggingface_hub import HfApi
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml

    api = HfApi()
    with hf_evaluate_unshadowed():
        manager = TaskManager()
    pinned: dict[str, dict] = {}
    tasks: dict[str, dict] = {}
    for task in ITALIAN_TASKS:
        with hf_evaluate_unshadowed():
            config = load_yaml(manager.task_index[task].yaml_path, resolve_func=False)
        path, name, split = config["dataset_path"], config.get("dataset_name"), eval_split(config)
        tasks[task] = {"dataset": path, "name": name, "split": split}
        if path not in pinned:
            main_sha = api.dataset_info(path).sha
            pinned[path] = {"revision": main_sha, "source": "main", "main_sha": main_sha}
        entry = pinned[path]
        if args.no_load:
            continue
        try:
            dataset = try_load(path, name, entry["revision"], split)
        except Exception as error:  # noqa: BLE001 - report and try the parquet export
            if entry["source"] != "main":
                raise
            converted = parquet_revision(api, path)
            if converted is None:
                raise RuntimeError(f"{path} does not load at {entry['revision']} and has no parquet export") from error
            print(f"{path}: main revision failed ({type(error).__name__}: {error}); "
                  f"using refs/convert/parquet {converted}", file=sys.stderr)
            entry.update(revision=converted, source="refs/convert/parquet",
                         main_error=f"{type(error).__name__}: {error}"[:500])
            dataset = try_load(path, name, entry["revision"], split)
        tasks[task]["documents"] = len(dataset)
        print(f"{task:28s} {path} [{name}] {split}: {len(dataset)} docs @ {entry['revision'][:12]} "
              f"({entry['source']})")

    report = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "lm_eval_version": getattr(lm_eval, "__version__", "unknown"),
        "datasets_version": datasets.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "note": "Written by scripts/pin_eval_datasets.py; read by scripts/evaluate_italian_benchmarks.py",
        "datasets": pinned,
        "tasks": tasks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
