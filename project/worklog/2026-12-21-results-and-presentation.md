# 2026-12-21: Results, figures and presentation plan

**Who:** Relja ran the pilots, the main runs and the GPU evaluations. Laurits collected the files,
checked the numbers and planned the presentation, assisted by Claude.

## What

- `project/presentation/results/eval/`: the raw evaluation files Relja sent (base model, 4 pilots,
  3 of 4 main runs), unchanged.
- `project/presentation/results/logs/`: the training logs (`metrics.jsonl`) of the 4 pilots, renamed
  from the names they were sent under. The main-run logs have not arrived yet.
- `project/presentation/make_plots.py`: makes the three presentation figures in `figures/`. Files are
  recognised by their contents. The training-curve figure uses the main runs once both R0 and R20 logs
  at 1.0× are present and finished, and the pilots until then (labelled "PILOT RUNS" on the figure).
  It stops if the last English loss in a log differs from the separate evaluation of the same model.
- `project/presentation/INSTRUCTIONS.md`: steps for adding the main-run logs and swapping the graph
  into the Canva slides.
- `tests/test_make_plots.py`: 4 tests (main runs replace the pilots only when both are finished,
  duplicate logs, resumed runs, log against evaluation).
- `project/LEDGER.md`: EVAL-4, PILOT-1 to 4 and MAIN-1 to 4.
- `project/PRESENTATION.md`: the presentation plan (decisions, results, failure case, claims to avoid,
  slide plan, questions).

## Evidence

- Checked before using any number: every evaluation file of a run has the same checkpoint SHA256;
  R0 and R20 start from the 50B checkpoint `957249a4…7898` and use 400,097,280 tokens each; dev and test
  files match the base model's data SHA256 and row count; bits per byte recomputes from the nat sums.
- The pilot logs confirm seed 1337, the learning rates in the file names, an RTX 3090, about 39 minutes
  and 10.9 GB per pilot. Their final English loss matches the separate evaluation files.
- The pilots' training code has the same SHA256 as the repo at `4df9584`, except `scripts/train_adapt.sh`:
  they ran with micro-batch 4 × 20 (same 163,840 tokens per update), SDPA attention and no compilation,
  which explains about 21,500 tokens per second against about 78,800 in the course baseline.
- Main result (test bits per byte; English L2 CE): base 2.217; 2.800. R0 1.060; 4.054. R20 1.081; 3.062.
  R20 keeps 98.2% of R0's Italian gain with 20.9% of its English increase. All draft targets in
  `project/PROPOSAL.md` are met.
- `python -m unittest tests.test_make_plots -v`: 4 passed. The figure swap was also tested with made-up
  main-run logs outside the repo.

## Later the same day: main-run logs

- The training logs of all four main runs arrived and are in `results/logs/`. Each has one start
  event (no resume), 2,442 updates, seed 1337, the same Italian training file (`d61cac4d…`) and about
  5.2 h on the RTX 3090 (20.7 h in total). Ledger GPU-hours: 23.3 measured.
- The fourth run is R0 at 0.5× (`runs/main_r0_lr0.5_retry`). The name suggests a failed first
  attempt, not yet reported. It is not evaluated: its in-run Italian (first 128 dev rows) matches R20
  at 1.0× (1.080 vs 1.079 bpb) but its English is much worse (3.742 vs 3.062).
- `figures/2_training_curves.png` now uses the main runs. The last English loss in each log matches
  the separate evaluation. Without English, English L2 jumps from 2.80 to 4.16 after 41M tokens and
  peaks at 4.35; with 20% English it peaks at 3.26.

## Deviations

- The four pilots were also scored on the Italian test set, although the proposal said the test set is
  scored once per final model. The dev set gives the same ranking.
- The main comparison uses the 1.0× learning rate. The choice was made on the GPU box and is not yet
  recorded in `project/DECISIONS.md`.

## Not done

- The fourth main run's evaluation, GPU evaluation hours, the failed first attempt and rental cost.
- English benchmarks (HellaSwag, PIQA, ARC) and Italian text samples for the adapted models.
- Blind scoring (D-302), the report, and the final checkpoints' storage location.

## Next

1. Evaluate the fourth main run on the full dev and test sets.
2. Fill in evaluation hours and cost in the ledger, and record the learning-rate choice in `DECISIONS.md`.
3. Write the report from `project/PRESENTATION.md` and the ledger.
