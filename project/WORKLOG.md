# Work log

The work log is one file per entry in [`worklog/`](worklog/), named
`YYYY-MM-DD-<topic>.md`, so parallel pull requests never conflict. Each entry states the date,
who did the work, what was done, the evidence (commands, outputs, PR numbers) and what comes next.
Add your entry in the same PR as the work it describes. Entries are never edited after merging;
corrections go in a new entry.

## Entries

Sorted by file name. Regenerate the list with:

```bash
ls project/worklog/
```

- [2026-12-08 Repository setup](worklog/2026-12-08-repository-setup.md)
- [2026-12-08 Follow-ups from the PR #1 review](worklog/2026-12-08-review-followups.md)
- [2026-12-08 Continued-pretraining trainer and evaluators](worklog/2026-12-08-adapt-trainer.md)
- [2026-12-08 Italian corpus pipeline and tokenizer statistics](worklog/2026-12-08-data-pipeline.md)
- [2026-12-08 Status after milestones M0–M2](worklog/2026-12-08-status-m0-m2.md)

Only the coordinator updates this list, after the corresponding PRs are merged.
