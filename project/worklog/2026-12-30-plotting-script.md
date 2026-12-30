# 2026-12-30: Presentation plotting script

**Who:** Laurits

## What

- `project/results/scripts/make_plots.py`: draws `slides_1_main_result.png`, `slides_2_training_curves.png`
  and `fig4_italian_benchmarks.png` from `project/results/logs/` and `project/results/eval/`. It was used
  for the presentation figures but was only in PR #12, which is closed because `main` already has its
  results and ledger rows. The results README referred to it.
- `tests/test_make_plots.py`: 4 tests (main runs replace the pilots only when both are finished,
  duplicate logs, resumed runs, log against evaluation).

## Evidence

- On the files in `project/results/`, the script uses the main runs and confirms that the final English
  loss in the R0 and R20 logs matches their evaluations (4.0536 and 3.0618).
- Its output matches the committed figures except for font rendering, so the figures are unchanged.
- `python -m unittest tests.test_make_plots`: 4 passed.
