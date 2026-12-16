# Experiment ledger

Every run, pilot and measurement goes here, **including failures and aborted runs**. Never delete a
row: mark it `aborted` or `superseded` and explain why. Add GPU-hours for every GPU job.

| ID | Date | Change / hypothesis | Start (ckpt SHA or seed) | Data | Tokens | GPU / host | GPU-h | Result / status | Commit | Next decision |
|---|---|---|---|---|---:|---|---:|---|---|---|
| — | — | No runs yet | — | — | — | — | — | — | — | — |
| DATA-1 | 2026-12-08 | Measure frozen tokenizer on Italian vs English (CPU) | tokenizer `78025606…2272` | 2,000 FineWeb2 `ita_Latn` test docs (rev `af9c1333`, seed 1337) vs 2,000 docs from `val_l2.bin` | 2.45M IT / 1.59M EN | Windows laptop, CPU | 0 | done: IT 0.3643 vs EN 0.2135 tokens/byte (1.71x); IT median doc 699 tokens; 1.75% byte-split tokens; 50 s. See `project/data/TOKENIZER_STATS.md` | PR #4 | keep frozen tokenizer (D-002); report bpb |
| DATA-2 | 2026-12-08 | Sample Italian corpus preparation, timing and determinism (CPU) | seed 1337 | FineWeb2 `ita_Latn` rev `af9c1333`: test parquet → dev/test, 8 train row groups → train | 2.0M dev / 2.0M test / 5.0M train | Windows laptop, CPU, 16 threads | 0 | done: 82 s, rerun 69 s with byte-identical SHA256s; removed 4 near-dup test and 23 near-dup train docs, 0 exact; ~1.15M dedup tokens per row group. See `project/data/ITALIAN_DATA.md` | PR #4 | full prep (500M train) on the GPU box: est. 25–35 min, ~2 GB download |
| EVAL-1 | 2026-12-15 | Base-model samples before any training (D-302): `python scripts/generate_italian_samples.py --checkpoint base=baselines/50b/final_l3_mix.pt --out-dir runs/samples/base` | 50B base `957249a4…7898`; seed 1337 + prompt position | 23 fixed prompts (`project/eval/italian_prompts.json`), greedy + sampled | 3,680 generated | Windows laptop, CPU (Ryzen 5 5500U, 6 cores, 9.9 GB RAM), FP32, SDPA, torch 2.8.0+cpu | 0 | done: 46 samples, 1,301 s. Mean `en_share` / `rep4`: IT greedy 0.06 (17 of 20 texts) / 0.82, IT sampled 0.36 / 0.14, EN greedy 1.00 / 0.32, EN sampled 1.00 / 0.01. In greedy mode the low IT `en_share` comes with loops, not with fluent Italian. `samples.jsonl` SHA256 `66d2fdeb…0f9a`. A first attempt at `a4d795d` failed after 19 s without output (Linux paths in the checkpoint on Windows), fixed in `285128f` | branch `feat/eval-italian-benchmarks` @ `285128f` | prompts are frozen; generate base, R0 and R20 together for the blind sheet, without it05, it17 and en02 in the averages |
| EVAL-2 | 2026-12-15 | Italian benchmark smoke test, **not reportable** (D-301): `python scripts/evaluate_italian_benchmarks.py --checkpoint baselines/50b/final_l3_mix.pt --limit 20 --out runs/eval/base_it_bench_smoke.json` | 50B base `957249a4…7898` | 9 tasks × 20 docs, revisions in `project/eval/italian_dataset_revisions.json` | 222,976 scored (with padding) | Windows laptop, CPU (Ryzen 5 5500U, 6 cores, 9.9 GB RAM), FP32, SDPA, torch 2.8.0+cpu, batch 16 | 0 | done: 1,495 s (985 s scoring), 0 truncated requests, all values in [0, 1]. FAQ prompts 1, 2, 5, 6 all give 0.65, but always choosing the shortest answer gives 0.60 on the same 20 docs (0.24 on all 401) | branch `feat/eval-italian-benchmarks` @ `285128f` | full runs on a GPU: estimated CPU time is about 6.5 h for `hellaswag_it`, 25 min for `arc_it` and 5.2 h for the six FAQ prompts |
| EVAL-3 | 2026-12-15 | Full `xcopa_it` on the base model (D-301): `python scripts/evaluate_italian_benchmarks.py --checkpoint baselines/50b/final_l3_mix.pt --tasks xcopa_it --out runs/eval/base_it_xcopa.json` | 50B base `957249a4…7898` | `cambridgeltl/xcopa` `it` test, 500 docs, rev `042f7895` | 30,336 scored (with padding) | Windows laptop, CPU (Ryzen 5 5500U, 6 cores, 9.9 GB RAM), FP32, SDPA, torch 2.8.0+cpu, batch 16 | 0 | done: `acc` 0.496 ± 0.022 (chance 0.50), 469 s (148 s scoring), 0 truncated requests. JSON SHA256 `0d49d484…633a` | branch `feat/eval-italian-benchmarks` @ `285128f` | at chance, as expected before adaptation; repeat on the GPU with the same settings as the adapted arms |

## Totals

| Item | Value |
|---|---|
| GPU-hours, all attempts | 0 |
| Preprocessing CPU time | ~3.4 min wall-clock (82 s + 69 s + 50 s) on a laptop (DATA-1, DATA-2 samples) |
| Evaluation CPU time | ~54 min wall-clock (1,301 s + 1,495 s + 469 s) on a laptop (EVAL-1 to EVAL-3) |
| Rental cost | $0 |
