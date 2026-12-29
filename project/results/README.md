# MiniPLE Track F: evidence bundle

Raw evidence for the report "MiniPLE Track F: teaching the 50B English model Italian, with and without
English replay" (Betza, Rossebø, Savić; FDS, Sapienza, December 2026).

Arms: R0 = 100% Italian, R20 = 80% Italian + 20% English replay (16 of 80 rows per update).
LR 1.0x = AdamW 6e-4 / Muon 8e-4 peak; LR 0.5x = half. Every main run: 2,442 updates x 163,840 tokens
= 400,097,280 tokens, seed 1337, from `baselines/50b/final_l3_mix.pt`
(SHA256 957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898).

## Contents

| Path | What it is |
|---|---|
| `logs/*.jsonl` | `metrics.jsonl` of all 8 training runs: 4 pilots (`pilot_*_mb4`, 305 updates) and 4 main runs. The first line is the start record: every argument, data/code SHA256, environment, GPU. |
| `console_logs/*.log.txt` | Console output of three main runs. The R0 LR 1.0x console log was not kept; its `metrics.jsonl` is complete. |
| `eval/` | Every evaluation JSON (see naming below). |
| `summary/runs.csv` | One row per model with every number used in the report tables. |
| `summary/validation_curves.csv` | Every in-run validation record (data behind Figure 1). |
| `summary/summary.json` | The rows above plus environment, code hashes, sources and derived hypothesis checks. |
| `plots/` | Report figures `fig1`-`fig4` and `slides_*` (figures used in the presentation). `fig1`-`fig3` come from `scripts/report_plots.py`; `fig4` and `slides_*` from the team's `make_plots.py` on the same files. |
| `results/*_result.json` | The course `templates/result.json`, filled for each main run. |
| `scripts/` | `summarize.py`, `report_plots.py`, `fill_results.py`: rebuild `summary/`, `plots/`, `results/`. |

## Evaluation file names

For each main run `main_<arm>_lr<x>`:

- `_italian_dev.json`, `_italian_test.json`: full Italian split (976 x 2048 tokens): CE, perplexity, bits per byte.
  `main_r20_lr1.0_italian_dev.json` was delivered as `main_r20_lr1.0_italian.json`; only the name changed.
- `_english.json`: frozen English L2 validation CE (128 x 2048 targets).
- `_benchmarks.json`: Italian benchmarks (XCOPA-it, HellaSwag-it, ARC-it, Evalita-LLM FAQ x 6 prompts).
- `_english_benchmarks.json`: course English suite (HellaSwag, PIQA, ARC-Easy, ARC-Challenge), no `--limit`.

Pilots use `pilot_<arm>_lr<x>_mb4_{dev,test,en_l2,it_bench}.json`. Base model: `base_it_dev.json`,
`base_it_test.json`, `base_en_l2_smoke.json` (despite the name, a full 262,144-target evaluation, batch 20),
`base_it_bench_full.json`. Files `base_*_bench_smoke.json` and `test_run.json` are pipeline checks on a few
items and are not used. Base English benchmark scores come from the course's `docs/BASELINE.md`
(Historical 50B), not from this bundle.

## Rebuild

```bash
python -I scripts/summarize.py .      # from inside this folder; writes summary/
python -I scripts/report_plots.py .   # writes plots/ (needs matplotlib)
python -I scripts/fill_results.py .   # writes results/
```

`summarize.py` asserts the consistency checks used in the report: full splits, no `--limit`, the same
checkpoint SHA256 in every evaluation of a run, one start event per log, and agreement between the final
in-run English CE and the separate evaluation of `final.pt`.

## Model checkpoints (not included in the repository because of their size)

| Run | SHA256 of `final.pt` |
|---|---|
| R20, LR 1.0x | 4894692a95583beada48d7548747c75a96e6a4b057965ca833df262f11ef6d87 |
| R0, LR 1.0x | 321daef9d1725ea6048ef304c243935b27de583b4e3decf46124d3d51b7765f6 |
| R20, LR 0.5x | 2b310077359ca4eece93626e4729199ce83e0162f03ee1d0789004cdb758d86d |
| R0, LR 0.5x | 72f3dbb98624af372e350ca0d90a972f03d3f3061ba89f82b5131b5dc04c561b |
