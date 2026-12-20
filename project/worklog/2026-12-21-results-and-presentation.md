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

## Deviations

- The four pilots were also scored on the Italian test set, although the proposal said the test set is
  scored once per final model. The dev set gives the same ranking.
- The main comparison uses the 1.0× learning rate. The choice was made on the GPU box and is not yet
  recorded in `project/DECISIONS.md`.

## Not done

- Main-run training logs, the fourth main run, GPU hours and rental cost.
- English benchmarks (HellaSwag, PIQA, ARC) and Italian text samples for the adapted models.
- Blind scoring (D-302), the report, and the final checkpoints' storage location.

## Next

1. Add the main-run logs and regenerate `figures/2_training_curves.png`.
2. Fill in GPU hours and cost in the ledger, and record the learning-rate choice in `DECISIONS.md`.
3. Write the report from `project/PRESENTATION.md` and the ledger.
