# 2026-12-15: Italian benchmarks and qualitative-sample protocol

**Who:** Angelo, assisted by Claude

## What

- `scripts/evaluate_italian_benchmarks.py`: zero-shot `xcopa_it`, `hellaswag_it`, `arc_it` and the six Evalita-LLM FAQ prompts through the unchanged course harness (D-301). Report: per-task primary metric with standard error and chance level, Evalita mean/best prompt, dataset revisions used.
- `scripts/pin_eval_datasets.py`: resolves and test-loads the dataset snapshots once and writes `project/eval/italian_dataset_revisions.json` (not run yet: needs internet access to the Hugging Face Hub).
- `project/eval/italian_prompts.json`, `scripts/generate_italian_samples.py`, `project/eval/README.md`: 23 fixed prompts, greedy and seeded sampling, side-by-side file, blind scoring sheet and key, heuristic indicators (D-302).
- `tests/test_italian_eval.py` (12 tests, 3 skipped without `lm_eval`).

## Evidence

- `python -m unittest tests.test_italian_eval -v`: 12 passed with `lm_eval` at `d6de8164` installed (CPU, Python 3.13, torch 2.15 CPU).
- The end-to-end test runs `xcopa_it` on a tiny model through `simple_evaluate` and the course harness, using a local JSON copy, and checks every choice's log-likelihood against a plain forward pass (3 decimals).
- Found and fixed while testing: running from `scripts/` makes `import evaluate` resolve to the course `scripts/evaluate.py`, which breaks the Evalita task code (`from evaluate import load`, Hugging Face `evaluate`). The runner imports the course harness under a private name and hides the course module while lm_eval loads task code.
- Greedy decoding in the generator matches step-by-step argmax of the full forward pass (test).

## Not done

- Dataset revisions not pinned and no real benchmark score yet (no Hub access in the environment where this was written).
- No samples from the real 50B checkpoint yet.

## Next

1. `python scripts/pin_eval_datasets.py` on a machine with internet; commit the JSON.
2. Base-model run: `--limit 20` smoke, then the full benchmarks on the GPU used for evaluation; base-model samples on CPU.
3. Team confirms D-301/D-302 in issue #8.
