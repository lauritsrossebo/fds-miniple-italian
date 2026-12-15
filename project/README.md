# Project: Italian continued pretraining of MiniPLE (Track F)

**Course:** Foundations of Data Science 2026/27, MiniPLE challenge
**Team:** Savić, Betza, Rossebø
**Track:** F (Italian model), starting condition 1: continued pretraining of the supplied 50B-token base
**Presentation:** Monday 21 December 2026, 10:00–13:00 session, slot 18 of 19, about 8 minutes

## Direction in one paragraph

We adapt the supplied English 50B-token checkpoint (146,496,016 parameters) to Italian by continued
pretraining on a pinned, bounded, document-disjoint subset of FineWeb2 `ita_Latn`, with a fresh
optimizer and a re-warmed learning-rate schedule. The main question is how much **English replay**
is needed to keep most of the Italian gain while limiting English forgetting. We keep the frozen
course tokenizer, so per-token Italian losses stay comparable across our arms; we also report
bits per byte. See the [proposal](PROPOSAL.md) for the exact plan.

## Where things are

| File | Purpose |
|---|---|
| [PROPOSAL.md](PROPOSAL.md) | Experiment proposal (course template, filled in for Track F) |
| [LEDGER.md](LEDGER.md) | Every run, pilot and measurement, including failures and GPU-hours |
| [WORKLOG.md](WORKLOG.md) | Chronological log of work, one entry per PR or work session |
| [DECISIONS.md](DECISIONS.md) | Design decisions with the reasons and alternatives considered |
| [ROLES.md](ROLES.md) | Who does what, including the AI agent team |
| [ADAPTATION.md](ADAPTATION.md) | How to run the pilot, the main arms and the evaluations on the GPU box |
| [data/ITALIAN_DATA.md](data/ITALIAN_DATA.md) | Italian corpus: source, license, splits, dedup, preparation commands |
| [data/TOKENIZER_STATS.md](data/TOKENIZER_STATS.md) | Measured Italian vs English tokenizer efficiency |
| [eval/README.md](eval/README.md) | Italian benchmarks, fixed prompts and blind scoring protocol |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Branching, Conventional Commits, PR and review rules |

## Milestones

| # | Milestone | Needs GPU? | Status |
|---|---|---|---|
| M0 | Repository, conventions, CI, proposal draft | No | Done (#1, #2) |
| M1 | Italian corpus pipeline (pinned source, splits, dedup, packing) and tokenizer statistics | No (CPU) | Done (#4); full 500M-token preparation runs on the GPU box |
| M2 | Continued-pretraining trainer (weights-only load, fresh optimizer, replay mixture) and Italian/English evaluators, with CPU correctness tests | No (CPU) | Done (#3); GPU paths untested until the pilot |
| M3 | Human team confirms proposal, budget and Italian benchmark choice | No | Open (issue #8) |
| M4 | Rent one RTX 3090, prepare data, run a short pilot | Yes | Planned |
| M5 | Main arms (0% and 20% English replay), evaluation, ablation | Yes | Planned |
| M6 | Italian benchmark evaluation, report, slides, artifacts | Partly | Planned |

## Upstream

`upstream` is the course repository. To pull course updates:

```bash
git fetch upstream
git switch -c chore/sync-upstream
git merge upstream/main
```

Then open a PR as usual.
