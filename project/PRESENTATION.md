# Presentation plan (working draft)

Status on Sunday 20 December 2026, about 18:00. The slide plan is at the end of
section 3. Design comes later, in Canva.

## 1. The situation

**We have the results for the main comparison.** Relja sent the evaluation files for the base model,
all four pilots and 3 of the 4 main runs, including R0 and R20 at the same learning rate. On 21
December the training logs of all four main runs arrived. All four finished. The fourth is R0 at 0.5×
learning rate, trained but not evaluated.

**Still missing:** the English benchmarks and text samples for the adapted models, the fourth run's
evaluation, and the GPU evaluation hours and cost. The results are in PR #12.

**Extra finding from the fourth run** (in-run numbers, first 128 dev rows): lowering the learning rate
is no substitute for English replay. R0 at 0.5× reaches the same Italian as R20 at 1.0× (1.080 vs 1.079
bits per byte) but much worse English (3.742 vs 3.062). Use it only if asked, and say it is not yet
evaluated on the full test set.

| Item | Detail |
|---|---|
| When | Monday 21 December, 10:00–13:00 session, slot 18 of 19 |
| Expected start | Not before about 12:15 (17 talks × 8 min, no changeovers). Be there from 10:00 |
| Length | About 8 minutes |
| Marked on | Presentation skills, slides, execution, contribution (columns in the schedule sheet) |
| Attendance | Everyone, unless excused by email to Siria Sannino. If someone is excused, at least one member presents and states the workload division |
| Course brief asks for | The hypothesis, one reproducible evaluation, one meaningful failure case |
| Report | Separate: 2 pages plus mandatory references, on the course template. Its deadline and the deliverables form are not in the emails we have |

## 2. Decisions we need to make

Each has a suggested answer, so the team can just confirm or object.

| # | Decision | Suggestion | Decided |
|---|---|---|---|
| 1 | What are the four models (English share, learning rate, tokens), and are all four finished? | Three are known (section 3). Ask Relja to confirm the fourth | R0 at 1.0×, R20 at 1.0× and R20 at 0.5× are finished, 400M tokens each |
| 2 | How do we get the results out? | Small files only (section 4) | Evaluation files received; logs still to come |
| 3 | Who checks the numbers? | Laurits or Angelo, since Relja ran the training | |
| 4 | Which models go in the talk? | Base, R0 and R20 at 1.0× learning rate as the main comparison; R20 at 0.5× and the pilots as supporting results | |
| 5 | Which success thresholds do we use? (issue #8) | The ones in the proposal, unchanged. They were committed on 8 December, before the training, but still marked tentative. Say so | |
| 6 | Who says what? | Laurits: title, overview and slides 2–3. Relja: slides 4–6. Angelo: slides 7–8 (section 3) | |
| 7 | Live demo or prepared output? | Prepared output. A live run is a risk we don't need in 8 minutes | |
| 8 | When do we rehearse? | Once tonight, once tomorrow before 10:00, both timed | |

## 3. What the talk says

**Question:** when we continue training an English model on Italian, how much English do we need to
keep in the mix so that it learns Italian without forgetting English?

**Comparison:** the untouched 50B-token model, R0 (100% Italian) and R20 (80% Italian, 20% English).

**Main message:** both models learned Italian about equally well, but keeping 20% English in the mix
prevented most of the forgetting.

### Main results

Full evaluations, final models, 400,097,280 training tokens per run. Lower is better for the first
two columns. "1.0×" and "0.5×" are the peak learning rate relative to the original training.

| Model | Italian test, bits per byte | English validation, CE | English CE increase |
|---|---|---|---|
| Base (untouched) | 2.217 | 2.800 | |
| R0, 1.0× (100% Italian) | **1.060** (−52.2%) | 4.054 | +1.254 |
| R20, 1.0× (80% Italian, 20% English) | **1.081** (−51.3%) | 3.062 | +0.262 |
| R20, 0.5× | 1.109 (−50.0%) | 2.973 | +0.173 |

| Target from the proposal (tentative) | Needed | Result | Met |
|---|---|---|---|
| H1: Italian test improves over base | at least 10% | 52.2% (R0), 51.3% (R20) | Yes |
| H2: forgetting is large enough to test | at least 0.02 | 1.254 | Yes |
| H2: R20's English loss increase compared with R0's | at most 50% | 20.9% | Yes |
| H2: share of R0's Italian gain that R20 keeps | at least 90% | 98.2% | Yes |

The pilots (50M tokens each) show the same pattern at both learning rates: R20 kept 96% of R0's
Italian gain, with 22–25% of its English loss increase.

### The failure case

**The models predict Italian text far better, but still can't answer questions in Italian.**

| Accuracy, % | Chance | Base | R0, 1.0× | R20, 1.0× |
|---|---|---|---|---|
| XCOPA-it | 50 | 49.8 ± 2.2 | 54.2 ± 2.2 | 54.2 ± 2.2 |
| HellaSwag-it | 25 | 28.8 ± 0.5 | 30.4 ± 0.5 | 31.2 ± 0.5 |
| ARC-it | 25 | 24.3 ± 1.3 | 22.9 ± 1.2 | 24.9 ± 1.3 |
| Evalita FAQ, mean of 6 prompts | 25 | 26.1 | 26.4 | 27.0 |

Only HellaSwag-it moves clearly, and by about 2 points. The rest is within the noise or at chance.

### Figures

Made by `python project/presentation/make_plots.py` and saved in `project/presentation/figures/`.

| Figure | Shows | Data |
|---|---|---|
| `1_main_result.png` | Italian and English error for base, R0 and R20 | Main runs, final |
| `2_training_curves.png` | Learning Italian and forgetting English during training | Main runs (since 21 December) |
| `3_italian_benchmarks.png` | The failure case: Italian benchmarks against guessing | Main runs, final |

To swap in the main runs, put their `metrics.jsonl` files in `project/presentation/results/logs/` (any
file name) and run the script again.

### Other numbers we can use

| Fact | Value | Source |
|---|---|---|
| Model size | 146,496,016 parameters | `docs/BASELINE.md` |
| Base model, Italian dev set | 2.213 bits per byte (CE 4.214) | `base_it_dev.json` |
| Base model, English validation | CE 2.800 | `docs/BASELINE.md` |
| Base model, English benchmarks | HellaSwag 39.23%, PIQA 67.95%, ARC-Easy 58.38%, ARC-Challenge 27.65% | `docs/BASELINE.md` |
| Tokenizer cost | Italian needs 1.71× as many tokens per byte as English | `project/data/TOKENIZER_STATS.md` |
| Base model's Italian text, greedy | 82% repeated 4-grams: it loops | Ledger, EVAL-1 |

### Claims to avoid

- **Comparing CE 4.214 (Italian) with 2.800 (English) as if they were the same scale.** The
  tokenizer splits the two languages differently. Compare each language only with itself.
- **Comparing the trainer's Italian dev score with 2.213.** The trainer scores the first 128 rows
  of the dev set; 2.213 covers all 976. Use the trainer's own step 0 as the starting point, or
  rescore the final models on all rows.
- **Saying the test set was untouched.** The four pilots were also scored on it, although the proposal
  said once per final model. The dev set gives the same ranking, so say so if asked.
- **Saying English was fully kept.** R20 still got worse at English, only much less than R0.
- **Claims about English benchmarks after training.** We only have the base model's scores.
- **Crediting R20's lower English loss at 0.5× to replay.** Its learning rate differs from R0's.
- **Using the 20-document benchmark check (EVAL-2).** It was only a smoke test.
- **"Significant" or "proves".** We have one seed, so results are preliminary.

### Slide plan

First draft in Canva, with speaker notes: https://canva.link/bq9bfdq0vlopvc3

Ten slides in about 8:05. If we run over, drop slide 6 ("Forgetting starts early"). Each person presents what they worked on,
and there are only two handovers.

| # | Slide title | Speaker | Time | Figure |
|---|---|---|---|---|
| 1 | Teaching an English model Italian | Laurits | 0:20 | None |
| 1b | Overview: the five parts of the talk | Laurits | 0:15 | None |
| 2 | Research question | Laurits | 0:50 | None |
| 3 | Experimental setup | Laurits | 1:00 | Simple diagram, made in Canva |
| 3b | Data preparation | Laurits | 0:35 | Four-step flow, made in Canva |
| 4 | How we trained them | Relja | 0:40 | None |
| 5 | 20% English prevents most of the forgetting | Relja | 1:10 | `1_main_result.png` |
| 6 | Forgetting starts early | Relja | 0:45 | `2_training_curves.png` |
| 7 | Better at Italian text, barely at Italian questions | Angelo | 1:15 | `3_italian_benchmarks.png` |
| 8 | What we learned | Angelo | 1:15 | None |

Totals: Laurits 3:00, Relja 2:35, Angelo 2:30.

**1. Teaching an English model Italian** (Laurits)
- On the slide: title, Track F, and our three names with one line each on what we did.
- Say: who we are, and that each of us presents our own part.

**1b. Overview** (Laurits)
- On the slide: the five parts in order.
- Say: the order of the talk and who presents what. This also shows the workload division.

**2. Research question** (Laurits)
- On the slide: a flow diagram (English model → keep training on Italian → Italian improves, English
  forgotten?), then H1 and H2 as short bullets.
  - More training on Italian makes the model at least 10% better at Italian.
  - With 20% English mixed in, it loses at most half as much English and keeps at least 90% of the
    Italian gain.
- Say: a model that keeps training on new text can lose what it knew. We wrote these draft targets before the
  training.

**3. Experimental setup** (Laurits)
- On the slide: one starting model with two arrows, to "100% Italian" and "80% Italian, 20% English".
  Below it, four number boxes: 146M parameters, 400M tokens per run, held-out Italian test set, 1.71×
  more tokens for Italian.
- Say: both get the same amount of training, so the model with English sees less Italian. The tokenizer
  was made for English, so Italian needs 1.71 times as many tokens per byte.

**3b. Data preparation** (Laurits, added 21 December)
- On the slide: FineWeb-2 Italian → hold out a separate test file → remove exact and near copies →
  course tokenizer. Below: 500M training tokens, 2M + 2M held-out dev and test, identical on every rebuild.
- Say: the data was already filtered by FineWeb-2; we only removed copies, so no dev or test text is in
  training.
- Handover: "Now Relja will show how we trained the models and what happened."

**4. How we trained them** (Relja)
- On the slide: 4 short pilots (50M tokens), then the main runs (400M tokens). One RTX 3090, total hours
  and cost.
- Say: the pilots tested two learning rates with and without English. The higher one learned more
  Italian, but also forgot more English.
- Needs from Relja: total hours and cost.

**5. 20% English prevents most of the forgetting** (Relja)
- On the slide: the figure, and one line: "98% of the Italian gain, a fifth of the English damage".
- Say: lower is better. Italian error halved in both models. English error rose by 1.25 without English
  in the mix, and by 0.26 with it. All our targets were met.
- This is the main slide: pause after the key line.

**6. Forgetting starts early** (Relja)
- On the slide: the figure, now from the main runs.
- Say: the two Italian curves stay close together. Without English, English error jumps from 2.80 to
  4.16 in the first 41M tokens (10% of training), peaks at 4.35 and partly recovers to 4.05 as the
  learning rate decays. With 20% English it only reaches 3.26 and ends at 3.06.
- Drop this slide if we run over time.
- Handover: "So it predicts Italian text better. Angelo tested whether it can use it."

**7. Better at Italian text, barely at Italian questions** (Angelo)
- On the slide: the figure, and one line: "Italian error halved, but answers are still close to guessing".
- Say: this is our failure case. Zero means guessing. Only HellaSwag improves clearly, by about 2 points.
  Predicting text well is not the same as answering questions.
- Optional: one short Italian text from the trained model, if the samples are ready in time.

**8. What we learned** (Angelo)
- On the slide, three points: mixing in 20% English works; it doesn't remove forgetting completely;
  much better prediction gave only slightly better answers.
- Limits, in smaller text: one run per setup, one share of English tested, translated benchmarks.
- Say: next we would repeat the runs with more seeds and try 5% and 10% English. Then thank them and
  take questions.

**Backup slides, only for questions**
- The table of targets and results.
- R20 at 0.5× learning rate, the pilots, and the fourth run if it finishes.
- Full Italian benchmark table.

## 4. Getting the remaining files today

**Don't download the model files.** Each full model is 1.4 GB and each snapshot about 0.6 GB. The
talk only needs the logs and evaluation files, which are small.

On the GPU machine, from the repo folder (change `runs` if the outputs are somewhere else):

```bash
tar czf results.tar.gz --exclude='*.pt' runs data/italian_fw2/metadata.json
ls -lh results.tar.gz
```

| Priority | File | Gives us |
|---|---|---|
| 1 | `metrics.jsonl` for each run | Italian and English loss during training, the settings used, time and memory |
| 2 | English benchmarks for R0 and R20 | Whether forgetting also shows in English tasks |
| 3 | Text samples for base, R0 and R20 | The failure case |
| 4 | `final.pt` for each model | Needed for the hand-in, not for the talk |

- The trainer logs both losses at the start, every 250 updates and at the end, so `metrics.jsonl`
  gives us the forgetting curve.
- **Don't destroy the GPU machine until `final.pt` is safe for every model.** Copy those files
  straight from the machine to cloud storage, so they don't depend on anyone's home internet.
  Stopping the machine keeps the files, but storage is still billed.
- Commands for the missing evaluations are in [ADAPTATION.md](ADAPTATION.md).

**Only Relja can tell us**

- [ ] GPU price per hour, total cost and total hours, including evaluations and failed runs
- [ ] Any run that crashed, restarted or was thrown away
- [x] What the fourth run is: R0 at 0.5×, finished on 20 December, not yet evaluated
- [ ] Why the runs used micro-batches of 4 without compilation (the repo's launcher uses 20 with it). The
      batch per update is the same, but training ran at about 21,500 tokens per second
- [ ] Whether any code was changed. The pilots' training code matches the repo, except the launcher
- [ ] Where the final models are backed up

**Already known from the pilot logs:** RTX 3090, seed 1337, peak learning rates at 1.0× of 6e-4 (AdamW)
and 8e-4 (Muon), 163,840 tokens per update, 10.9 GB peak memory, about 39 minutes per pilot and 2.6
GPU-hours for all four. The main logs will give the same for the main runs.

**Cut-offs**

- **23:00:** results freeze. If the fourth run isn't finished, we present three.

**Check when the files arrive**

- [x] Same number of tokens, starting checkpoint (SHA256) and evaluation data for R0 and R20
- [x] The three runs reached the end (2,442 updates)
- [x] Same learning rate and seed: confirmed in the main-run logs (seed 1337, 1.0× for R0 and R20)
- [ ] Failed or restarted runs are noted, with the total GPU time

## 5. Who did what

Contribution is marked, so each of us should be able to explain our own part. This is what
Git and the group chat show; **please correct it and add work done outside the repo.**

| Person | Done so far | To add |
|---|---|---|
| Laurits Rossebø | Repo setup, draft proposal, data pipeline and trainer (built with AI agents), merging PR #11 | |
| Angelo Betza | Italian benchmarks, fixed prompts and blind-scoring method, first base-model evaluations (PR #11) | |
| Relja Savić (`reljou` on GitHub) | Base model's Italian score on GPU (`base_it_dev.json`); ran the model training on GPU (from the chat, not in Git yet) | Pilots and Italian evaluations on GPU; add the GPU used, hours and cost |

Still to assign: checking the numbers, scoring the Italian samples, building the slides
(Canva was suggested in the chat).

Italian samples must be scored by a native speaker who has **not** read the base model's earlier
texts. Follow the blind-scoring steps in [eval/README.md](eval/README.md).

## 6. Questions to prepare for

Agree on an answer to each. The name is who answers first.

1. Why mix in English at all, and why 20%? **Relja**
2. Is the English we mix in the same text the model was first trained on? (Unknown: same source,
   overlap not checked.) **Laurits**
3. Why keep an English tokenizer for Italian, and what does that cost? **Laurits**
4. Why bits per byte instead of perplexity? **Angelo**
5. How do you know the test set wasn't in the training data? **Laurits**
6. Is one seed enough to believe the difference? **Relja**
7. Translated benchmarks don't prove Italian ability. What else do you have? **Angelo**
8. What went wrong, and what would you do next? **Relja**

## 7. Repo loose ends that affect the talk

- [ ] The result files are not in the repo.
- [ ] The pilots, the main runs and `base_it_dev.json` have no ledger rows. Add the GPU, time used,
      cost and command for each. The ledger still says 0 GPU-hours.
- [ ] The proposal is still marked as a draft, and issue #8 is open.
- [ ] D-301 and D-302 (benchmarks, blind scoring) are still marked as proposed.
- [ ] Check Classroom for presentation instructions or a deliverables form. Only the email
      notifications have been checked.

## 8. Next steps

1. Get `metrics.jsonl` from Relja, and the English benchmarks for R0 and R20 if there is time.
2. Agree on the main message and the failure case in section 3.
3. Fill in sections 2 and 5 together.
4. Agree on the slide plan, then build the slides in Canva.
