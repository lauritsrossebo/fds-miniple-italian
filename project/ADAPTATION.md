# Running the Track F adaptation (continued pretraining)

How to run `adapt.py` and the evaluators on the rented RTX 3090. Design choices are in
[DECISIONS.md](DECISIONS.md) D-201 to D-205. **Nothing here has run on a GPU yet**: the
GPU path (BF16, FlashAttention, Liger, `torch.compile`) is the course stack, but its speed and
memory with this trainer are unmeasured until the pilot.

## What the trainer does

- Loads **model weights only** from `INIT_CHECKPOINT` (default `baselines/50b/final_l3_mix.pt`),
  with a strict load. The checkpoint SHA256 and the inherited token count
  (49,999,872,000 for the 50B base) go into the run metadata. Optimizer, schedule, data streams
  and RNG start fresh. A course checkpoint passed as `--resume` is refused.
- Uses a fresh Muon + AdamW optimizer (the `train.make_optimizer` grouping) and linear warmup over
  2% of the updates to the course peaks × `LR_MULT`, then linear decay to 0 at the final update.
- Each update has exactly 80 rows of 2048 tokens. `REPLAY_SHARE × 80` of them come from English
  `decay_l2.bin`, the rest from Italian `train_it.bin`. Neither stream wraps: if one runs out, the
  run fails at preflight.
- Validates at update 0 (the unmodified weights), every 250 updates and at the final update. It
  reports Italian dev CE, perplexity and bits per byte on the first 128 × 2048 dev targets, and
  English L2 CE with the course protocol (first 128 × 2048 targets of the frozen
  `val_l2.bin`). All of these are full-vocabulary CE.
- Writes to `OUT_DIR`: `metrics.jsonl` (start event with config, data/code SHA256s, git revision
  and package versions; train, validation, checkpoint and complete events, each with per-source
  token counts), `train.log`, `console.log`, `prepare.log`, `status`,
  `snapshots/step_NNNNNN.pt` (FP32, model only, about 0.59 GB each), `latest.pt` (full, every
  1,000 updates) and `final.pt` (full). Budget about 9 GB of disk per 2,442-update arm.

## Setup on the GPU box (once)

```bash
bash scripts/install.sh && source .venv/bin/activate
python -m unittest discover -s tests -v          # CPU checks, including tests/test_adapt*.py
python scripts/download_checkpoints.py --checkpoint 50b
python scripts/verify_artifacts.py --checkpoints 50b
python scripts/download_data.py                  # English replay source: data/ultrafineweb_3b/
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
# Italian splits: data/italian_fw2/{train,dev,test}_it.bin + metadata.json from the data pipeline.
```

The trainer checks the tokenizer hash, the Italian split sizes and SHA256s against
`metadata.json`, the replay file against the canonical SHA256 in `baselines/3b/data.sha256`, and
the frozen English validation hash before using the GPU.

## Pilot (choose the peak LR; check throughput and memory)

About 50M tokens: `ADAPT_TOKENS=49971200` gives 305 updates. Run R20 at two peak multipliers:

```bash
GPU_ID=0 OUT_DIR=runs/pilot_r20_lr1.0 REPLAY_SHARE=0.2 ADAPT_TOKENS=49971200 LR_MULT=1.0 \
  bash scripts/train_adapt.sh
GPU_ID=0 OUT_DIR=runs/pilot_r20_lr0.5 REPLAY_SHARE=0.2 ADAPT_TOKENS=49971200 LR_MULT=0.5 \
  bash scripts/train_adapt.sh
```

Check `tokens_per_second` and the `peak_allocated_bytes` in the complete event, and compare
`it_dev_ce`/`en_l2_ce` at the validation records. Record both pilots (including failures) in
`project/LEDGER.md` with their GPU-hours.

## Main arms (same budget, seed and data for every arm)

2,442 updates × 163,840 = 400,097,280 tokens per arm (proposal). Set `LR_MULT` to the pilot's choice.

```bash
GPU_ID=0 OUT_DIR=runs/adapt_r0  REPLAY_SHARE=0.0 ADAPT_TOKENS=400097280 LR_MULT=<chosen> \
  bash scripts/train_adapt.sh
GPU_ID=0 OUT_DIR=runs/adapt_r20 REPLAY_SHARE=0.2 ADAPT_TOKENS=400097280 LR_MULT=<chosen> \
  bash scripts/train_adapt.sh
```

Other launcher variables: `WARMUP_FRACTION` (0.02), `IT_DATA_DIR` (`data/italian_fw2`),
`REPLAY_DATA_DIR` (`data/ultrafineweb_3b`), `INIT_CHECKPOINT`, `EVAL_INTERVAL` (250),
`SAVE_INTERVAL` (1000), `PYTHON`. `OUT_DIR` must be fresh; the launcher and `adapt.py` both refuse
a directory that already holds a run.

**Resume an interrupted run** (only from this trainer's own full checkpoint; same settings):

```bash
GPU_ID=0 OUT_DIR=runs/adapt_r20 REPLAY_SHARE=0.2 ADAPT_TOKENS=400097280 LR_MULT=<chosen> \
  bash scripts/train_adapt.sh --resume runs/adapt_r20/latest.pt
```

Resume restores the optimizer, GradScaler, both stream positions and the RNG, and refuses a
changed schedule, peak LR or data hash. Updates replayed after the last `latest.pt` are real
token exposures: report them (the earlier segment's records stay in `metrics.jsonl`).

## Evaluation

Run every evaluator on the base and on each arm's `final.pt` (or a snapshot). On CUDA the
evaluators use BF16 by default; record precision and batch size with the result.

```bash
# Italian dev (decisions) and test (once per final arm): CE, perplexity, bits per byte
python scripts/evaluate_italian.py --checkpoint baselines/50b/final_l3_mix.pt --split dev \
  --rows 0 --batch-size 20 --out runs/eval/base_it_dev.json
python scripts/evaluate_italian.py --checkpoint runs/adapt_r20/final.pt --split test \
  --rows 0 --batch-size 20 --out runs/eval/r20_it_test.json

# English retention: frozen L2 CE with the course scorer (batch 20 as in the course target)
python scripts/evaluate_loss.py --checkpoint runs/adapt_r20/final.pt --batch-size 20 \
  --out runs/eval/r20_en_l2.json

# English zero-shot benchmarks (needs requirements-eval.txt), no --limit for reported scores
python scripts/evaluate.py --checkpoint runs/adapt_r20/final.pt \
  --data-dir baselines/validation --out runs/eval/r20_benchmarks.json
```

```bash
# Italian zero-shot benchmarks (D-301; pin the datasets once first, see project/eval/README.md)
python scripts/evaluate_italian_benchmarks.py --checkpoint runs/adapt_r20/final.pt \
  --out runs/eval/r20_it_bench.json

# Fixed-prompt samples for the blind qualitative scoring (D-302; CPU is fine)
python scripts/generate_italian_samples.py --checkpoint base=baselines/50b/final_l3_mix.pt \
  --checkpoint r0=runs/adapt_r0/final.pt --checkpoint r20=runs/adapt_r20/final.pt \
  --out-dir runs/samples/main
```

`--rows 0` scores every complete 2048-token row of the split; `--rows 128` reproduces the in-run
dev metric. In the JSON from `evaluate_loss.py` and `evaluate.py`, `step` and `training_tokens`
count **adaptation** updates only for adapted checkpoints. The inherited 50B budget is in the
checkpoint's `adaptation` record and in the run's start event. BOS handling for bits per byte
is described in D-204.

## Not yet verified

- Every GPU-only path: FlashAttention, Liger, BF16 autocast and `torch.compile` with the mixed
  microbatches, plus throughput, memory, checkpoint write times and the CUDA RNG restore on
  resume. The CPU tests cover the same code with SDPA, the chunked loss and FP32.
- Loading the real 50B checkpoint (1.4 GB) with `--init-from`. The tests use a tiny checkpoint
  written by the course `save_checkpoint`; run the launcher's preflight first.
- `scripts/evaluate.py` on an adapted snapshot: the snapshot has the keys it reads, but CI does
  not install `lm_eval`, so the harness test is skipped there.
