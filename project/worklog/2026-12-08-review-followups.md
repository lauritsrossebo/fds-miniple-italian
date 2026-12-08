# 2026-12-08: Follow-ups from the PR #1 review

**Who:** Coordinator (main Claude session)

- Split the work log into one file per entry under `project/worklog/`, so parallel PRs no longer conflict on a single append-only file. `project/WORKLOG.md` is now an index.
- `CONTRIBUTING.md`: added Windows notes (`PYTHONUTF8=1`; three course tests and the launcher check fail on Windows only, and Ubuntu CI is authoritative).
- CI: editing only a PR description now re-runs the title check but not the CPU checks.
- Proposal: whole-update token budget (2,442 updates = 400,097,280 tokens per arm); replay data wording (possible overlap with the 50B model's original Ultra-FineWeb data, unverified); H2 criterion given a floor so it stays defined when forgetting is near zero; checkpoint policy changed to model-only snapshots at evaluation points plus sparse full checkpoints.
- Evidence: reviewer's comment on PR #1 (suggestions 1–6).
- Next: review of the data pipeline and adaptation trainer PRs.
