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

## D-101 (2026-12-08): Italian source snapshot and split sources

- **Context:** Track F needs a pinned, document-disjoint Italian train/dev/test. FineWeb2 `ita_Latn` has 87 train shards (357 GB) and one held-out `test` parquet (41,029 documents), which the card says should not be trained on.
- **Decision:** Pin `HuggingFaceFW/fineweb-2` at `af9c13333eb981300149d5ca60a8e9d659b276b9`. Dev and test (2M tokens each by default) come from the FineWeb2 `test` parquet in a seeded order, dev first. Train (at least 500M tokens) comes only from the `train` shards. No rehydration by `minhash_cluster_size`, and no extra language or quality filter beyond dropping empty documents and documents containing special-token strings (see `ITALIAN_DATA.md`).
- **Alternatives:** Carving dev/test out of train shards (this would give up the upstream held-out boundary); rehydration (this would introduce repeats, but we want none within the budget); our own quality filter (this would be a second variable alongside replay).
- **Consequences:** Train/test disjointness holds by construction upstream and is re-checked by our dedup. The corpus follows FineWeb2's deduplicated distribution. See `project/data/ITALIAN_DATA.md`.

## D-102 (2026-12-08): Stratified row-group sampling and a global shuffle for train

- **Context:** The train shards are grouped by duplicate-cluster size (`000_*` large clusters, `004_*` small ones), and row groups inside a shard are sorted by Common Crawl dump. The course trainer reads token files sequentially from offset 0.
- **Decision:** Draw row groups from every shard in proportion to shard size (stochastic rounding), uniformly within a shard, with the seed fixed. Deduplicate into a temporary pool, globally shuffle the pool with the seed, and write documents until the train target is reached.
- **Alternatives:** Reading one or two shards (biased by cluster size and dump era); `datasets` streaming shuffle (it reads shards one after another, so it has the same bias with a 10k-document buffer); reading footers of all shards first (1.1 GB before any data arrives).
- **Consequences:** Any prefix of `train_it.bin`, such as a pilot, is a random sample of the train split. Preparation must open about 87 parquet footers (~13 MB each) over the network; this is acceptable for a one-off ~30-minute job.

## D-103 (2026-12-08): Exact hash plus line-hash near-duplicate check

- **Context:** Leakage between train and dev/test must be checked (AGENTS.md). FineWeb2 is already globally MinHash-deduplicated per language, so a cheap safety net suffices.
- **Decision:** Exact dedup uses blake2b-128 of NFKC, case-folded, whitespace-collapsed text, applied within and across all splits. For near duplicates, normalized lines of at least 50 characters are hashed. A later document is dropped if shared lines cover at least 50% of its own line characters or of any earlier eval document. Checks run dev → test → train; train is checked against dev and test, and only the later split loses documents.
- **Alternatives:** MinHash LSH over word shingles (more general, but more code and CPU, and it duplicates FineWeb2's own step); no near-duplicate check.
- **Consequences:** The check is dependency-free and costs about 1 s of CPU per 1,000-document row group, including tokenization (measured on 3 row groups). On the sample it removed 4 of 1,761 test candidates and 23 of 8,000 train candidates. The removed train documents were site-template pages, not strict copies, so the check is conservative. Paraphrases and pages with only short lines are not caught.

## D-104 (2026-12-08): Whole-document packing for the Italian files

- **Context:** `prepare_data.py` truncates the last document of each file at the token target. Its packer also reports no per-split document or byte counts.
- **Decision:** Reuse the course conventions: the frozen tokenizer via `tokenizer_utils`, a SHA256 check, `[BOS] + tokens` per document, flat `uint16`, and no document crossing files. The packing loop is new and writes whole documents only, stopping at the first document that reaches the target. The course packer is left unchanged.
- **Alternatives:** Calling `pack_stream_across_targets` (truncated last document, so inexact bytes; no counts); changing it (would alter the course pipeline's behaviour).
- **Consequences:** `utf8_bytes` matches each file exactly, so dev/test bits per byte is exact. Files overshoot their targets by less than one document. There is no extra trailing label token: a loader needs `tokens >= batch*seq + 1`.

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

## D-301 (2026-12-15): Italian multiple-choice benchmarks (proposed, to confirm in issue #8)

- **Context:** Track F asks for "a fixed set of suitable Italian benchmarks, such as tasks from ItaEval or Evalita-LLM", and warns that translated English benchmarks alone do not establish Italian ability. The course harness (`scripts/evaluate.py`) only implements likelihood-based multiple choice, and a 146M base model scores near chance on most generative or instruction-style Italian tasks.
- **Decision:** A new runner, `scripts/evaluate_italian_benchmarks.py`, scores zero-shot `xcopa_it` (`acc`), `hellaswag_it` and `arc_it` (Okapi, `acc_norm`), and the six prompts of the native Evalita-LLM FAQ task (`acc`, reported per prompt plus mean and best, as Evalita does), all from the lm-evaluation-harness revision pinned in `requirements-eval.txt`. It imports the course `MiniPLEHarness` unchanged, so scoring is identical to the English benchmarks. Dataset snapshots are pinned once by `scripts/pin_eval_datasets.py` into `project/eval/italian_dataset_revisions.json` (parquet export if a dataset still uses a loading script); a task without a pinned revision is refused.
- **Alternatives:** Belebele `ita_Latn` and Global-MMLU/m-MMLU Italian (letter-answer formats, near chance at this size); the other Evalita tasks (TE, SA, WIC, HS, AT: binary or letter-answer prompts, expected at chance; generative ones need a generation evaluator); ITA-Bench and the ItaEval suite (separate harness forks, more integration work for the same task types).
- **Consequences:** The scores add a downstream signal next to Italian dev/test loss; small differences must be read with their standard errors. `scripts/evaluate.py` is not modified, so English results stay comparable with the course references. The runner needs an Ampere-or-newer GPU for FlashAttention on CUDA, or runs on CPU (slow for full HellaSwag).

## D-302 (2026-12-15): Fixed prompts, two decoding modes and blind human scoring (proposed)

- **Context:** The brief asks for representative errors and a demonstration that discusses one failure case, with fixed, disclosed prompts and settings. Generated examples alone are cherry-pickable.
- **Decision:** 23 fixed prompts in `project/eval/italian_prompts.json` (20 Italian text openings across registers and two grammar probes, 3 English controls), generated by `scripts/generate_italian_samples.py` for every model with greedy decoding and with seeded sampling (course `generate.py` defaults: temperature 1.0, top-k 20, top-p 0.95; seed 1337 + prompt index), 80 new tokens. A shuffled sheet without model names (`rubric_blind.csv`) is scored on language, grammar and coherence (0–2) plus factuality on factual prompts before the key is opened. Two heuristic indicators are computed automatically: the share of English function words and the share of repeated 4-grams.
- **Alternatives:** An LLM judge (would need disclosure and human calibration, per the brief); hand-picked examples (not systematic).
- **Consequences:** The generator runs on CPU, so samples do not compete for GPU time. The scorer for Italian rows is a native speaker on the team; the indicators are heuristics and are reported as such.
