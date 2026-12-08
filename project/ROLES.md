# Roles

## Human team

Savić, Betza and Rossebø own the project: they confirm the proposal, approve GPU spending, run or
supervise GPU jobs, and present the results. Individual responsibilities are to be agreed by the team.

## AI agent team (assistants)

| Role | Responsibilities | Typical branches |
|---|---|---|
| **Coordinator** (main Claude session) | Plans milestones, writes the proposal draft and logs, briefs the agents, resolves conflicts between PRs, reports to the human team | `chore/*`, `docs/*` |
| **Data engineer** (subagent) | Italian corpus pipeline: pinned FineWeb2 `ita_Latn` source, document-disjoint splits, deduplication, packing in the course token format, tokenizer statistics, data provenance | `feat/data-*` |
| **Training and evaluation engineer** (subagent) | Continued-pretraining trainer (weights-only load, fresh optimizer, re-warmed schedule, Italian/English replay mixture), Italian and English evaluators, CPU correctness tests | `feat/adapt-*`, `feat/eval-*` |
| **Reviewer** (subagent) | Reviews every PR against `docs/PROTOCOL.md`, `CONTRIBUTING.md` and the proposal; runs the checks; approves and squash-merges, or requests changes | — |

Agents never spend money, rent GPUs, invite collaborators or change course-scored files
(`baselines/`, frozen validation, tokenizer). Their claims about results must be backed by logged
commands and outputs; nothing is reported as measured unless it was run.
