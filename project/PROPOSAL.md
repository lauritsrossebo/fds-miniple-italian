# Experiment proposal (DRAFT, to be confirmed by the human team)

> Status: **draft written by the AI coordinator on 2026-12-08.** Numbers marked *(tentative)* are
> starting proposals, not commitments. Thresholds must be frozen by the team **before** any main run,
> and every later change recorded in [DECISIONS.md](DECISIONS.md).

- **Team / authors:** Savić, Betza, Rossebø
- **Primary track:** F, starting condition 1: continued pretraining (adaptation) of the supplied 50B-token English base model.
- **One-sentence research question:** When adapting a 146.5M-parameter English base model to Italian by continued pretraining, how much English replay is needed to keep most of the Italian improvement while limiting English forgetting?
- **Hypothesis and mechanism:**
  - H1: Continued pretraining on Italian web text with a re-warmed LR schedule substantially lowers held-out Italian loss compared with the unmodified 50B base, because the base has seen little Italian.
  - H2: Mixing a small share of English replay into each update reduces forgetting (English frozen L2 CE and the four base benchmarks) at a small cost in Italian loss, because it keeps gradients for English features active (see Ibrahim et al., 2024, *Simple and Scalable Strategies to Continually Pre-train LLMs*).
- **Primary metric and exact success criterion:**
  - Italian: mean next-token CE (nats) and bits per byte on a frozen, document-disjoint Italian **test** split, with the frozen course tokenizer.
  - English retention: frozen L2 CE on the course validation protocol (128 × 2048 targets) and the four zero-shot benchmarks without `--limit`.
  - Success for H1 *(tentative)*: Italian test bits per byte improves by at least 10% relative over the base.
  - Success for H2 *(tentative)*: let ΔEN(arm) = English L2 CE(arm) − CE(base). H2 is supported if ΔEN(R20) ≤ 0.5 × ΔEN(R0) **and** ΔEN(R0) ≥ 0.02 nats, while R20 keeps at least 90% of R0's Italian bits-per-byte improvement. If ΔEN(R0) < 0.02 nats, forgetting is too small for replay to matter at this budget and H2 is reported as "not testable", not as supported.
- **Control and treatment:**
  - Control A (no training): unmodified 50B checkpoint, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
  - Arm R0: Italian-only continued pretraining.
  - Arm R20 *(tentative)*: 80% Italian / 20% English replay by consumed tokens.
  - Held fixed: architecture, tokenizer, context 2048, effective batch 163,840 tokens, optimizer family (Muon + AdamW), schedule shape, token budget, seed 1337, Italian splits, evaluation code.
- **Parameters:** total 146,496,016 / trainable 146,496,016 (full continued pretraining) / active 146,496,016 / auxiliary 0. Expected peak VRAM similar to the 3B baseline run (fits on 24 GB with micro-batch 20).
- **Starting checkpoint and inherited budget:** `baselines/50b/final_l3_mix.pt` (SHA256 above), inherited 49,999,872,000 pretraining tokens, reported separately from adaptation tokens. Weights only are loaded; optimizer, schedule and data-loader state start fresh.
- **Data sources/revisions, tokenizer, splits, mixture, planned repeats:**
  - Italian: Hugging Face `HuggingFaceFW/fineweb-2`, config `ita_Latn`, pinned revision (to be recorded by the data pipeline PR). Bounded subset, document-disjoint train/dev/test, exact and near-duplicate removal across splits, no repeats within the budget.
  - English replay: the course's prepared 3B corpus (`decay_l2.bin`, Ultra-FineWeb L2). The 50B model was also trained on Ultra-FineWeb, but with different, historical slices, so the replay documents may or may not overlap with what it saw. The overlap is unverified; we disclose the replay stream as drawn from the same source distribution, not as the model's original data.
  - Tokenizer: frozen course tokenizer (SHA256 `78025606…2272`). Italian tokens per byte and per character are measured before choosing the budget.
- **Training token budget, evaluation grid, LR schedule** *(tentative)*:
  - **2,442 updates of 163,840 tokens = 400,097,280 adaptation tokens per arm**, identical for every arm.
  - Validation on Italian dev and English L2 every 250 updates and at the final update.
  - Fresh optimizer; linear warmup over the first 2% of updates to a re-warmed peak, then linear decay to zero. Peak LR to be chosen in the pilot (candidates: 0.5× and 1× the original peaks, Muon 8e-4 / AdamW 6e-4).
- **GPU model/allocation, GPU-hours:** one rented RTX 3090 (Vast.ai). The baseline ran at about 78.8k tokens/s, so 400M tokens ≈ 1.4 h plus evaluation. Estimated total including pilots, two arms, one ablation and benchmark evaluation: **about 8 GPU-hours** *(tentative)*, roughly $2–4 at the illustrative course price.
- **Pilot, correctness check, and ablation:**
  - Correctness (CPU): weight-only loading reproduces the base model's logits exactly; fresh optimizer state; mixture ratio and token counters are exact; validation does not change model or loader state; target shift and document boundaries in packed Italian data.
  - Pilot: about 50M tokens, used only to choose the peak LR and to check throughput and memory.
  - Ablation *(tentative)*: peak LR (0.5× vs 1×) on the R20 arm, or a 5% replay arm, chosen after the pilot.
- **Stopping conditions and checkpoint saving:** stop a run early only if the loss diverges (NaN, or Italian dev CE rising for three consecutive evaluations). Save a model-only snapshot in FP32 (about 0.59 GB, so intermediate numbers match the in-run model; a full checkpoint is 1.4 GB) at every evaluation point, a full resumable checkpoint every 1,000 updates, and a full checkpoint at the final update.
- **Final evaluation / untouched test plan:** all decisions use the Italian **dev** split and the public English validation. The Italian **test** split is evaluated once per final arm. Italian downstream tasks: a fixed, documented subset of ItaEval / Evalita-LLM / ITA-Bench tasks (to be chosen in M3), with original prompts and metrics.
- **Primary references and code revisions:**
  - Course source: `spindro/miniple-challenge` at `99aa2da`.
  - Ibrahim et al. (2024), *Simple and Scalable Strategies to Continually Pre-train LLMs*, arXiv:2403.08763.
  - FineWeb2 dataset card; ItaEval (CLiC-it 2024); Evalita-LLM (arXiv:2502.02289).
- **Known risks or uncertainties:**
  - The frozen tokenizer may split Italian into many more tokens per byte than English, so per-token losses are only comparable within our own arms; bits per byte is reported for that reason.
  - Replay data differs from the 50B model's original data, so "forgetting" is measured against the course L2 distribution.
  - Single seed; results will be labelled preliminary unless budget allows more seeds.
  - GPU budget and deadline are set by the course, not by us.

## Experiment ledger

See [LEDGER.md](LEDGER.md).
