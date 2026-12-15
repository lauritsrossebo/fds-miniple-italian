# Italian evaluation: benchmarks and qualitative samples

Two additions to the evaluation plan in [`../ADAPTATION.md`](../ADAPTATION.md), chosen in
[DECISIONS.md](../DECISIONS.md) D-301 and D-302 (proposed, to be confirmed by the team in issue #8).
Both run on the base model and on every final arm, with the same settings.

## 1. Italian multiple-choice benchmarks (D-301)

`scripts/evaluate_italian_benchmarks.py` scores zero-shot multiple-choice tasks from the pinned
lm-evaluation-harness in `requirements-eval.txt`. It reuses the course harness (`MiniPLEHarness` in
`scripts/evaluate.py`, unchanged), so tokenization, BOS handling and likelihood scoring are exactly
those of the English benchmarks.

| Task | What it tests | Language of the data | Primary metric | Chance |
|---|---|---|---|---:|
| `xcopa_it` | Causal commonsense (cause/effect of a premise) | Human translation of COPA | `acc` | 50% |
| `hellaswag_it` | Choosing the plausible ending of a text | Machine translation (Okapi) | `acc_norm` | 25% |
| `arc_it` | Grade-school science questions | Machine translation (Okapi) | `acc_norm` | 25% |
| `evalita-mp_faq_prompt-1` … `-6` | Picking the right answer to a public-administration FAQ | **Native Italian** (Evalita-LLM) | `acc` | 25% |

- Why these: they are likelihood-based multiple choice, the only task type the course harness
  supports, and a 146M model can score above chance on at least some of them. The Track F brief
  warns that translated benchmarks alone do not show broad Italian ability, so the native Evalita
  FAQ task is included even if it stays near chance.
- Evalita-LLM evaluates every task with several prompts. We report each of the six FAQ prompts,
  their mean and the best one (`evalita_faq` in the JSON), as the Evalita authors do. Prompts 1, 2,
  5 and 6 score the answer text itself; prompts 3 and 4 ask for a letter (A–D), which small base
  models usually answer at chance.
- Expect small effects: report the standard errors next to every score and compare with the base.
- Known truncation: FAQ prompts 3 and 4 put all four answers in the context, and 4 of the 401
  documents are then longer than the 2048-token window. The course harness keeps the last tokens, so
  these documents lose the start of the prompt, where the question is. A full run must report
  `truncated_requests` = 32 (4 documents × 4 choices × 2 prompts); the other tasks have none. Any
  other number needs an explanation.
- Known limitation: the harness definitions keep some English in the prompts. `arc_it` wraps every
  question in `Question: … Answer:` and `hellaswag_it` starts with an English activity label. We keep
  them unchanged for comparability and say so when reporting the scores.

### Pin the dataset snapshots (once, needs internet)

```bash
pip install -r requirements-eval.txt
python scripts/pin_eval_datasets.py      # writes project/eval/italian_dataset_revisions.json
```

Commit the JSON. The evaluator refuses a task whose dataset has no pinned revision, and every
report names the snapshot it used. If a dataset still uses a loading script (not supported by
`datasets` 5), the pin script falls back to the Hub's parquet export and records that.

### Run

```bash
# Quick check (CPU is fine): 20 documents per task
python scripts/evaluate_italian_benchmarks.py --checkpoint baselines/50b/final_l3_mix.pt \
  --limit 20 --out runs/eval/base_it_bench_smoke.json

# Reported scores (GPU recommended): no --limit
python scripts/evaluate_italian_benchmarks.py --checkpoint baselines/50b/final_l3_mix.pt \
  --out runs/eval/base_it_bench.json
python scripts/evaluate_italian_benchmarks.py --checkpoint runs/adapt_r20/final.pt \
  --out runs/eval/r20_it_bench.json
```

Use the same `--batch-size` for every checkpoint, and record it with the device in the ledger.
On CUDA the course harness uses FlashAttention and BF16, so it needs an Ampere or newer GPU
(an RTX 30xx works; a Kaggle/Colab T4 does not). On CPU it uses SDPA in FP32.

## 2. Fixed-prompt samples and blind scoring (D-302)

The models are base language models, so the 23 prompts in
[`italian_prompts.json`](italian_prompts.json) are openings of texts to be continued, not questions:
20 Italian prompts across news, history, recipes, dialogue, a formal letter, science, idioms and two
grammar probes (subjunctive, agreement), plus 3 English control prompts that show forgetting.
Never edit a prompt after the first samples exist; add new ids instead.

### Generate

`scripts/generate_italian_samples.py` runs on CPU or any GPU (SDPA, no KV cache). On a laptop CPU
the 146M model needs a few minutes per checkpoint for all prompts in both modes.

```bash
# Before training: the base model only
python scripts/generate_italian_samples.py \
  --checkpoint base=baselines/50b/final_l3_mix.pt --out-dir runs/samples/base

# After the main runs: all models together, so the blind sheet mixes them
python scripts/generate_italian_samples.py \
  --checkpoint base=baselines/50b/final_l3_mix.pt \
  --checkpoint r0=runs/adapt_r0/final.pt --checkpoint r20=runs/adapt_r20/final.pt \
  --out-dir runs/samples/main
```

Decoding: `greedy` (deterministic) and `sampled` (temperature 1.0, top-k 20, top-p 0.95, the course
`generate.py` defaults; prompt *k* uses seed 1337 + *k* for every checkpoint), 80 new tokens, stop at
a document end (BOS). Outputs: `samples.jsonl`, `side_by_side.md`, `rubric_blind.csv`,
`blind_key.json`, `summary.json`. `--out-dir` must be new or empty, so a scored sheet is never
overwritten.

### Automatic indicators (heuristics, not metrics)

- `en_share`: share of English function words among the Italian and English function words found
  (0 = only Italian ones). On Italian prompts it shows drift into English; on the English controls a
  falling value shows the adapted model switching to Italian.
- `rep4`: share of repeated token 4-grams in the continuation (loops, copying).

### Blind human scoring

Score `rubric_blind.csv` **before** opening `blind_key.json`. The sheet is shuffled and has no model
names. Italian rows are scored by a native speaker; English rows by anyone fluent.

The base model's texts are the same in every run on the same machine, so a scorer who has read
`runs/samples/base` would recognise them in the final sheet. Scorers must not read those files
first. The base texts of it05, it17 and en02 were shown to a scorer on 2026-12-15: leave these three
prompts out of the averages, for every model.

| Column | 2 | 1 | 0 |
|---|---|---|---|
| `language_0_2` | Only the prompt's language | Mixed or switches language | Mostly another language, or not language |
| `grammar_0_2` | Grammatical | A few errors (agreement, auxiliary, invented words) | Mostly ungrammatical |
| `coherence_0_2` | Continues the prompt sensibly, on topic | Partly on topic | Unrelated, or a loop |

`facts_ok_wrong_na`: `ok` or `wrong` only for the factual prompts (it02, it03, it04, it12, it15,
it19, en01, en03), else `na`. `notes`: one short observation (e.g. "indicativo dopo penso che").

Then join scores and key, average per model and mode (without it05, it17 and en02), and pick for the
slides one prompt where the adapted model clearly improves and one meaningful **failure case** (the
brief's demonstration asks for one), each shown next to the base model's continuation.
