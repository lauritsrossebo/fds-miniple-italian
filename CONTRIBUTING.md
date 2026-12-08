# Contributing to the Track F project

This repository is our team's private working copy of the course assignment
[spindro/miniple-challenge](https://github.com/spindro/miniple-challenge) (remote `upstream`).
The course rules in `README.md`, `AGENTS.md` and `docs/PROTOCOL.md` still apply in full.
Project-specific planning lives in [`project/`](project/README.md).

## Workflow

1. Branch from an up-to-date `main`: `git switch main && git pull && git switch -c <type>/<short-topic>`.
   Agents and parallel work use separate worktrees: `git worktree add ../worktrees/<topic> -b <type>/<topic>`.
2. Commit small, logically separate steps using **Conventional Commits** (below).
3. Run the CPU checks before pushing (see "Checks").
4. Open a pull request against `main` using the PR template. The **PR title must itself be a
   conventional commit header**, because PRs are squash-merged and the title becomes the commit on `main`.
5. Every PR is reviewed before merging. The reviewer either approves (comment starting with
   `APPROVED`) and squash-merges, or requests changes. Nobody merges their own unreviewed work.
6. Add a work-log entry as a new file `project/worklog/YYYY-MM-DD-<topic>.md` in the same PR
   (see [`project/WORKLOG.md`](project/WORKLOG.md)).
   Experiments go in [`project/LEDGER.md`](project/LEDGER.md); design decisions in
   [`project/DECISIONS.md`](project/DECISIONS.md).

Never push directly to `main`, rewrite `main`'s history, or merge with failing checks.

## Conventional Commits

```
<type>(<scope>): <imperative summary, lower case, no trailing period>

<optional body: what and why, wrapped at ~72 chars>

<optional footers, e.g. Refs: #12, BREAKING CHANGE: ...>
```

| Type | Use for |
|---|---|
| `feat` | New capability (pipeline stage, trainer feature, evaluator) |
| `fix` | Bug fix |
| `test` | Adding or correcting tests only |
| `docs` | Documentation, reports, proposal, logs |
| `refactor` | Code change without behaviour change |
| `perf` | Performance improvement |
| `build` | Dependencies, environment, install scripts |
| `ci` | GitHub Actions and other automation |
| `chore` | Repository housekeeping |
| `exp` | Recording an experiment run, config or result (ledger, run configs) |

Scopes: `data`, `tokenizer`, `adapt`, `eval`, `bench`, `project`, `ci`, `docs`, `deps`.

Examples: `feat(data): stream a pinned FineWeb2 ita_Latn subset`,
`test(adapt): check weight-only loading from a full checkpoint`,
`exp(adapt): record 50M-token pilot with 20% English replay`.

## Checks

Run from the repository root (CPU only, no data or GPU needed):

```bash
python scripts/check_starter.py
python scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
```

New code needs a small, meaningful correctness test in `tests/` (unittest-compatible).
CI runs the same checks on every PR, plus a PR-title check.

### On Windows

The course targets Linux. On Windows, set `PYTHONUTF8=1` before running Python, and expect these
known failures that do not occur on Linux:

- `scripts/check_starter.py` stops when it runs the bash launcher (exit 127).
- Three course tests error with `WinError 1314` (creating symlinks needs Developer Mode or admin
  rights) or `WinError 32` (a file lock).

Your own new tests must pass on Windows too. The Ubuntu CI run (or WSL) is authoritative for the
course checks.

## Things that must never be committed

Training data, prepared token files (`*.bin` other than the frozen validation file), checkpoints
(`*.pt`), Hugging Face caches, credentials or tokens. Keep `baselines/` (including the frozen
validation set and tokenizer) unchanged. Large artifacts go to course/cloud storage and are
referenced by SHA256 in the ledger.

## Attribution

Commits made with AI assistance end with a `Co-Authored-By:` trailer naming the assistant.
