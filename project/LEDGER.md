# Experiment ledger

Every run, pilot and measurement goes here, **including failures and aborted runs**. Never delete a
row: mark it `aborted` or `superseded` and explain why. Add GPU-hours for every GPU job.

| ID | Date | Change / hypothesis | Start (ckpt SHA or seed) | Data | Tokens | GPU / host | GPU-h | Result / status | Commit | Next decision |
|---|---|---|---|---|---:|---|---:|---|---|---|
| — | — | No runs yet | — | — | — | — | — | — | — | — |
| DATA-1 | 2026-12-08 | Measure frozen tokenizer on Italian vs English (CPU) | tokenizer `78025606…2272` | 2,000 FineWeb2 `ita_Latn` test docs (rev `af9c1333`, seed 1337) vs 2,000 docs from `val_l2.bin` | 2.45M IT / 1.59M EN | Windows laptop, CPU | 0 | done: IT 0.3643 vs EN 0.2135 tokens/byte (1.71x); IT median doc 699 tokens; 1.75% byte-split tokens; 50 s. See `project/data/TOKENIZER_STATS.md` | feat/data-italian-corpus | keep frozen tokenizer (D-002); report bpb |
| DATA-2 | 2026-12-08 | Sample Italian corpus preparation, timing and determinism (CPU) | seed 1337 | FineWeb2 `ita_Latn` rev `af9c1333`: test parquet → dev/test, 8 train row groups → train | 2.0M dev / 2.0M test / 5.0M train | Windows laptop, CPU, 16 threads | 0 | done: 82 s, rerun 69 s with byte-identical SHA256s; removed 4 near-dup test and 23 near-dup train docs, 0 exact; ~1.15M dedup tokens per row group. See `project/data/ITALIAN_DATA.md` | feat/data-italian-corpus | full prep (500M train) on the GPU box: est. 25–35 min, ~2 GB download |

## Totals

| Item | Value |
|---|---|
| GPU-hours, all attempts | 0 |
| Preprocessing CPU time | ~3.4 min wall-clock (82 s + 69 s + 50 s) on a laptop (DATA-1, DATA-2 samples) |
| Rental cost | $0 |
