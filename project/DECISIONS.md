# Decision log

One entry per design decision. Newest last. Format: context, decision, alternatives, consequences.

## D-001 (2026-12-08): Track F, continued pretraining from the 50B base

- **Context:** The team registered for Track F (Italian model) in the course form. The track brief recommends adapting the 50B checkpoint; scratch Italian training is a separate condition.
- **Decision:** Starting condition 1, continued pretraining of `baselines/50b/final_l3_mix.pt`, weights only, fresh optimizer and schedule.
- **Alternatives:** Italian from scratch (3B cap): needs its own matched scratch control and far more GPU time for a weaker model. Italian SFT: a separate, later stage.
- **Consequences:** We must implement a weights-only adaptation path; the stock trainer is a pretraining script and `--resume` must not be used on the 50B checkpoint.

## D-002 (2026-12-08): Keep the frozen course tokenizer

- **Context:** A new Italian tokenizer would need embedding remapping and would break per-token comparability.
- **Decision:** Keep the frozen tokenizer; measure Italian tokens per byte/character and report bits per byte.
- **Alternatives:** Vocabulary extension (possible follow-up only).
- **Consequences:** Simple, comparable baseline; Italian sequences may be longer in tokens.

## D-003 (2026-12-08): Main variable is English replay share

- **Context:** Track F asks for Italian quality and English retention. Replay is a single, well-defined knob with prior evidence (Ibrahim et al., 2024).
- **Decision:** Arms R0 (no replay) and R20 (20% English replay), plus an unmodified-base control. Exact share and ablation confirmed after the pilot.
- **Consequences:** The data loader needs an exact, logged two-source mixture.

## D-004 (2026-12-08): Repository and process

- **Context:** Work is done by the human team assisted by an AI agent team; the course grades reproducibility and honest logging.
- **Decision:** Private GitHub repo `lauritsrossebo/fds-miniple-italian` seeded from the course repo (`upstream`). Conventional Commits, PR-only changes to `main`, squash merges with conventional PR titles, a reviewer for every PR, CPU CI, and the logs in `project/`.
- **Consequences:** Course updates are merged from `upstream` via PRs. Data and checkpoints stay out of Git.
