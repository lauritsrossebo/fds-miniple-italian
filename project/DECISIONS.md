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

## D-201 (2026-12-08): Replay mixture granularity: exact rows per update

- **Context:** An update is 20 × 2048 × 4 = 80 rows of 2048 tokens. Choosing the source per microbatch (as the course `DecayMixtureLoader` does) only gives multiples of 25%, so 20% replay cannot be exact that way.
- **Decision:** Choose the source per **row** (sequence). Every update has exactly `replay_share × 80` English rows (16 for R20, 0 for R0), spread evenly over the 4 microbatches (4 English and 16 Italian rows each); within a microbatch Italian rows come first. Each source is read strictly sequentially from token 0 with the course's one-token row overlap, and a source that runs out raises an error; streams are never wrapped. `--replay-share` must be a multiple of 1/80 (0.05, 0.1, 0.2, 0.25, …) or the run is refused. The budget is floored to whole updates (`--adapt-tokens 400097280` = 2,442 updates). Per-source consumed tokens are logged in every metrics record.
- **Alternatives:** A per-update microbatch pattern over 5 updates (exact only every 5 updates, and some updates would be 25% or 0% English); random per-row sampling (exact only in expectation).
- **Consequences:** The share is exact by consumed tokens at every update, not only on average, and the allocation is a pure function of the update index, so resume needs only the two stream positions. Because every row has 2048 targets, the mean loss weights both sources by tokens.

## D-202 (2026-12-08): Adaptation trains with full-vocabulary cross-entropy

- **Context:** The course recipe uses sampled softmax (10,240 to 14,336 candidates) early in pretraining for speed and switches to the full vocabulary for the cooldown. Every reported validation number is full-vocabulary CE.
- **Decision:** Adaptation always trains on the ordinary full-vocabulary next-token CE (no sampled softmax, no auxiliary losses). All validation (Italian dev, English L2) is full-vocabulary CE as well.
- **Alternatives:** Keep the PR #360 sampled-softmax schedule. It would add a second, arm-independent knob, its training loss would not be comparable to validation CE, and the 50B model already ended pretraining on the full softmax.
- **Consequences:** The training loss and the validation CE measure the same quantity (on different data). On GPU the cost is the Liger fused full-vocabulary loss, as in the course cooldown; throughput is untested until the GPU pilot.

## D-203 (2026-12-08): Checkpoint policy and evaluator compatibility

- **Context:** A full course checkpoint is about 1.4 GB (model + Muon/AdamW state); the model alone in FP32 is about 0.59 GB.
- **Decision:** At every evaluation point (every 250 updates and the final update) save a **model-only FP32** snapshot `snapshots/step_NNNNNN.pt`, so any number computed from a snapshot matches the in-run model exactly. Save a full resumable `latest.pt` every 1,000 updates (`--save-interval`) and a full `final.pt` at the end. `--resume` accepts only full checkpoints written by `adapt.py` (with optimizer, scaler, stream positions, RNG and counters); course checkpoints are refused as `--resume` and accepted only as `--init-from` (weights only, strict load, SHA256 and inherited tokens recorded). Snapshots and full checkpoints keep the course keys `model`, `model_config`, `step` (completed updates − 1) and `schedule.tokens_per_step`, so `scripts/evaluate_loss.py` and `scripts/evaluate.py` load them unchanged; their `training_tokens`/`step` then count **adaptation** updates only, and the inherited 50B budget is in the `adaptation` record.
- **Alternatives:** BF16 snapshots (about 0.3 GB, as the proposal draft said) would change the weights slightly, so evaluations of a snapshot would not reproduce in-run validation; a full checkpoint at every evaluation would cost about 14 GB per arm.
- **Consequences:** About 0.59 GB × 10 snapshots + 2 × 1.4 GB ≈ 9 GB of disk per 2,442-update arm. The proposal's BF16 wording is superseded by this entry.

## D-204 (2026-12-08): Bits per byte and BOS targets

- **Context:** Italian quality is reported as mean next-token CE (nats per token) and bits per byte (BPB), which normalises by text length. Every document is stored as `[BOS] + tokens`, so some targets are BOS (a document start), which represents no text.
- **Decision:** Mean CE and perplexity cover **every** target, including BOS targets, exactly like the course CE. BPB = (sum of CE in nats over non-special targets) / (ln 2 × UTF-8 bytes of those targets). Special tokens (BOS and the other eight added tokens) are excluded from **both** numerator and denominator. Bytes come from a table built from the frozen byte-level tokenizer (byte length of every vocabulary entry); the sum over a token sequence equals the length of its decoded bytes, so for whole documents it equals `len(text.encode("utf-8"))` (tested). Rows are the course layout: the first K rows of 2048 targets from position 0 (default K = 128 for the in-run dev metric; `scripts/evaluate_italian.py --rows 0` scores every complete row). Reports include the number of special targets and their nats, so the alternative convention can be recomputed.
- **Alternatives:** Counting BOS losses in the BPB numerator (charges the model for predicting document boundaries, which depends on our packing, not on the text); decoding each target token separately (wrong for tokens that split a multi-byte character).
- **Consequences:** BPB is comparable across our arms and the base because all use the same tokenizer, data and rows. It is not directly comparable with BPB figures from other papers unless their BOS handling matches.

## D-205 (2026-12-08): Re-warmed learning-rate schedule

- **Context:** The adaptation stage starts a fresh optimizer on pretrained weights, so the LR must warm up again; the proposal fixes the shape (2% warmup, linear decay to zero) and leaves the peak to the pilot.
- **Decision:** Reuse the course `train.wsd_lr` with a zero-length stable stage: W = ceil(warmup fraction × updates) warmup updates (49 of 2,442 at 2%), update s < W gets (s+1)/W of the peak, the peak is reached at updates W−1 and W, then the factor falls linearly to exactly 0 at the final update. Peaks are the course values times `--lr-mult` (Muon 8e-4 × m, AdamW 6e-4 × m; default m = 1.0); weight decay, betas, clipping and the Muon/AdamW parameter grouping are unchanged from `train.make_optimizer`.
- **Consequences:** The schedule has the same conventions as the course trainer, so the final update has LR 0 (as in the course run). The pilot compares m = 0.5 and m = 1.0.
