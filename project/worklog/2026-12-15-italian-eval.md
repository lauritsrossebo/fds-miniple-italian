# 2026-12-15: Italian benchmarks and qualitative-sample protocol

**Who:** Angelo, assisted by Claude

## What

- `scripts/evaluate_italian_benchmarks.py`: zero-shot `xcopa_it`, `hellaswag_it`, `arc_it` and the six Evalita-LLM FAQ prompts through the unchanged course harness (D-301). Report: per-task primary metric with standard error and chance level, Evalita mean/best prompt, dataset revisions used.
- `scripts/pin_eval_datasets.py`: resolves and test-loads the dataset snapshots once and writes `project/eval/italian_dataset_revisions.json`.
- `project/eval/italian_prompts.json`, `scripts/generate_italian_samples.py`, `project/eval/README.md`: 23 fixed prompts, greedy and seeded sampling, side-by-side file, blind scoring sheet and key, heuristic indicators (D-302).
- `tests/test_italian_eval.py` (15 tests, 4 skipped without `lm_eval`).

## Evidence

- `python -m unittest tests.test_italian_eval -v`: 12 passed with `lm_eval` at `d6de8164` installed (CPU, Python 3.13, torch 2.15 CPU).
- The end-to-end test runs `xcopa_it` on a tiny model through `simple_evaluate` and the course harness, using a local JSON copy, and checks every choice's log-likelihood against a plain forward pass (3 decimals).
- Found and fixed while testing: running from `scripts/` makes `import evaluate` resolve to the course `scripts/evaluate.py`, which breaks the Evalita task code (`from evaluate import load`, Hugging Face `evaluate`). The runner imports the course harness under a private name and hides the course module while lm_eval loads task code.
- Greedy decoding in the generator matches step-by-step argmax of the full forward pass (test).

## Later the same day, on a Windows laptop (CPU, Python 3.12.10, torch 2.8.0)

- All four datasets load from `main` with `datasets` 5.0.1 and are pinned.
- Fixed: a rerun could overwrite a scored sheet; the sheet had no BOM, so Excel could misread accents; `--only` changed the sampling seeds; the benchmark report had no hashes, precision or versions; Linux checkpoints did not load on Windows.
- Found and documented in `project/eval/README.md`: FAQ prompts 3 and 4 exceed the context for 4 of 401 documents, and two tasks keep some English in their prompts.
- Base model: samples, 20-document smoke test and full `xcopa_it` (0.496 ± 0.022, chance 0.50). See EVAL-1 to EVAL-3 in `project/LEDGER.md`.
- Installing `lm_eval` on Windows needs `LongPathsEnabled` = 1.

## 2026-12-16: CI failure in `cpu-checks`

- Cause: `tokenizers` 1.0.0 was released at 02:15 UTC. It removed `encode`, `get_vocab_size`, `get_vocab` and `token_to_id` from `Tokenizer`, and `requirements.txt` had no upper bound. Every fresh install was affected, including `scripts/install.sh` on a GPU box.
- Fix: `tokenizers>=0.20,<1` in `requirements.txt`. No test changed. The file now differs on purpose from the course's `source_manifest.json`, which is left as the record of the original release.
- Evidence, in a clean environment built with the CI install steps (Windows, torch 2.15.0 CPU): with 1.0.0 the 13 CI errors appear, plus the 3 known Windows ones; with the fix pip installs 0.23.3 and only the 3 known Windows errors remain.

## Not done

- Full `hellaswag_it`, `arc_it` and FAQ scores for the base model: too slow on this CPU.
- Nothing has run on CUDA with the new scripts.

## Next

1. Full benchmarks of the base model on the GPU used for the adapted arms, with the same batch size.
2. Team decides whether to add a length-normalised secondary score for FAQ prompts 1, 2, 5 and 6: `acc` there seems to follow answer length (20 documents, EVAL-2).
3. Team confirms D-301/D-302 in issue #8.
