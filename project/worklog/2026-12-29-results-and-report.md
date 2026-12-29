# 2026-12-29: results, report and evidence

- Collected all training logs (4 pilots, 4 main runs) and every evaluation file from the GPU runs
  of 18-21 December into `project/results/`, with scripts that rebuild the summary tables and figures.
- Verified consistency: every evaluation of a run carries the same checkpoint SHA256; each log has one
  start and one completion event; final in-run English CE equals the separate evaluation of `final.pt`.
- Wrote the full-length report (`project/report/full_report.pdf`) and the two-page report.
- Updated `LEDGER.md` with every GPU run, the aborted first attempt of R0 at 0.5x, and the rental
  totals (72 hours, about $20).
- Known gap: `scripts/train_adapt.sh` and `scripts/evaluate_italian.py` were edited locally on the
  GPU box and those versions are not committed; the hashes and every argument used are in the logs.
