# 2026-12-08: Repository setup

**Who:** Coordinator (main Claude session)

- Created private repo `lauritsrossebo/fds-miniple-italian` from course `main` at `99aa2da`; course repo kept as remote `upstream`.
- Added `CONTRIBUTING.md` (Conventional Commits, PR and review flow), PR template, CPU CI (starter checks, artifact verification, unit tests, PR-title check), and the `project/` planning files.
- Drafted the Track F proposal: continued pretraining of the 50B base on FineWeb2 Italian with an English-replay comparison. Thresholds and budget marked tentative until the human team confirms them.
- Local environment: Python 3.12 venv with CPU PyTorch 2.15 and `datasets` 5.0.1 for correctness checks (outside the repo).
- Evidence: PR #1, reviewed by the reviewer agent (APPROVED; CI `pr-title` and `cpu-checks` passed, 44 tests OK on Ubuntu) and squash-merged as `e50ce21`.
- Next: data pipeline (data engineer) and adaptation trainer/evaluators (training engineer) in parallel; every PR reviewed by the reviewer agent.
