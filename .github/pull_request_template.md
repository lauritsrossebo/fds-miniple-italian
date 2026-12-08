## Summary

<!-- What changed and why. The PR title must be a conventional commit header, e.g. feat(data): ... -->

## Type of change

- [ ] feat
- [ ] fix
- [ ] test
- [ ] docs
- [ ] refactor / perf
- [ ] build / ci / chore
- [ ] exp (experiment record)

## Protocol impact

<!-- Does this touch the scoring path, the tokenizer, the frozen validation, token accounting,
parameter counts, or data provenance? If yes, explain how docs/PROTOCOL.md is still respected. -->

## Checks run

- [ ] `python scripts/check_starter.py`
- [ ] `python scripts/verify_artifacts.py --checkpoints none`
- [ ] `python -m unittest discover -s tests -v`
- [ ] New correctness test(s) added for new behaviour

<!-- Paste the relevant output (test counts, failures fixed). -->

## Logging

- [ ] Work-log entry added in `project/worklog/`
- [ ] `project/LEDGER.md` updated (if a run, pilot or measurement was made)
- [ ] `project/DECISIONS.md` updated (if a design decision was made)

## Not done / known limitations

<!-- What is untested (e.g. needs a GPU), deferred, or uncertain. -->
