# Project: Italian continued pretraining of MiniPLE (Track F)

**Course:** Foundations of Data Science 2026/27, MiniPLE challenge
**Team:** Savić, Betza, Rossebø
**Track:** F (Italian model), starting condition 1: continued pretraining of the supplied 50B-token base
**Presentation:** given on Monday 21 December 2026 (slides in [presentation/](presentation/))
**Report:** [two-page report](report/report_2pages.pdf) · [full-length report](report/full_report.pdf) · [all logs and evaluations](results/)

## Direction in one paragraph

We adapt the supplied English 50B-token checkpoint (146,496,016 parameters) to Italian by continued
pretraining on a pinned, bounded, document-disjoint subset of FineWeb2 `ita_Latn`, with a fresh
optimizer and a re-warmed learning-rate schedule. The main question is how much **English replay**
is needed to keep most of the Italian gain while limiting English forgetting. We keep the frozen
course tokenizer, so per-token Italian losses stay comparable across our arms; we also report
bits per byte. See the [proposal](PROPOSAL.md) for the exact plan.

## Result in one paragraph

Both pre-registered hypotheses hold (single seed, so preliminary). Continued pretraining on 400M tokens halves
the Italian error: test bits per byte fall from 2.217 to 1.060 without replay (R0) and 1.081 with 20% English
replay (R20). Replay cuts English forgetting to about a fifth: English validation CE rises by +1.254 nats for R0
and +0.262 for R20, which keeps 98% of R0's Italian gain. On the English benchmarks R0 keeps 34% of the base
model's accuracy above chance and R20 keeps 73% (ARC-Easy: 58.4% base, 36.6% R0, 51.9% R20). A smaller learning
rate is not a substitute: R0 at half the learning rate reaches the same Italian CE as R20 but forgets 3.6 times
more. Failure case: the Italian multiple-choice benchmarks barely moved; only HellaSwag-it improved clearly
(+1.5 to +2.3 points). Training used 23.3 GPU-hours of a 72-hour RTX 3090 rental (about $20).

| Model | Italian test CE | Italian test BPB | English L2 CE | English ARC-Easy | HellaSwag-it |
|---|---:|---:|---:|---:|---:|
| Base 50B (control) | 4.226 | 2.217 | 2.799 | 58.4%* | 28.8% |
| R0, LR 1.0x | 2.020 | 1.060 | 4.054 | 36.6% | 30.4% |
| **R20, LR 1.0x** | 2.060 | 1.081 | 3.062 | 51.9% | 31.2% |
| R0, LR 0.5x | 2.064 | 1.083 | 3.742 | 40.7% | 30.9% |
| R20, LR 0.5x | 2.114 | 1.109 | 2.973 | 54.0% | 31.0% |

\* course reference value for the same checkpoint. Every number comes from the raw files in [results/](results/),
which also contains the scripts that rebuild the tables and figures.

## Where things are

| File | Purpose |
|---|---|
| [report/](report/) | Two-page report (LaTeX sources in `report/latex/`) and the full-length report |
| [results/](results/) | All training logs (`metrics.jsonl`), evaluation JSONs, summary CSVs, figures and filled `result.json` files |
| [presentation/](presentation/) | Slides used for the presentation on 21 December 2026 |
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
| M1 | Italian corpus pipeline (pinned source, splits, dedup, packing) and tokenizer statistics | No (CPU) | Done (#4); full 500M-token corpus prepared on the GPU box |
| M2 | Continued-pretraining trainer (weights-only load, fresh optimizer, replay mixture) and Italian/English evaluators, with CPU correctness tests | No (CPU) | Done (#3); used unchanged for every GPU run |
| M3 | Human team confirms proposal, budget and Italian benchmark choice | No | Done (issue #8) |
| M4 | Rent one RTX 3090, prepare data, run a short pilot | Yes | Done: 4 pilots on 18 Dec; peak LR 1.0x chosen |
| M5 | Main arms (0% and 20% English replay), evaluation, ablation | Yes | Done: 4 main runs (R0 and R20 at LR 1.0x and 0.5x), 18–20 Dec |
| M6 | Italian benchmark evaluation, report, slides, artifacts | Partly | Done: evaluations 18–21 Dec, presentation 21 Dec, report 29 Dec |

## Upstream

`upstream` is the course repository. To pull course updates:

```bash
git fetch upstream
git switch -c chore/sync-upstream
git merge upstream/main
```

Then open a PR as usual.
