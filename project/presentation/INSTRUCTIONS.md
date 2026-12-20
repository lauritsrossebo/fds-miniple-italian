# Updating the presentation graphs with the main runs

This takes about 5 minutes. Everything we already have is in this folder: the plotting script, all
evaluation files, and the four pilot logs. You only need to add the training logs from the main runs.

The figure that changes is `figures/2_training_curves.png` (slide 7, "Forgetting starts early"). It
shows the pilots now and switches to the main runs by itself once their logs are here.

## 1. Set up

Unzip this folder anywhere: your laptop or the GPU machine. You need Python 3 with matplotlib:

```bash
pip install matplotlib
```

## 2. Add the main-run logs

Copy the `metrics.jsonl` of each main run into `results/logs/`. The file names don't matter, but each
file needs its own name, so they don't overwrite each other.

On the GPU machine, from the repo folder (change `PLOTS` to where you unzipped this folder):

```bash
PLOTS=~/plots_for_relja
for d in runs/main_*; do cp "$d/metrics.jsonl" "$PLOTS/results/logs/$(basename "$d").jsonl"; done
ls "$PLOTS/results/logs"
```

The two that matter are `main_r0_lr1.0` and `main_r20_lr1.0`. The others are fine to include.

**Optional:** if the fourth run has finished and been evaluated, copy its evaluation `.json` files into
`results/eval/` as well.

Don't copy any `.pt` files. They aren't needed and are far too big to send.

## 3. Make the graphs

From inside this folder:

```bash
python make_plots.py
```

It worked if you see these lines:

```
ok: main_r0_lr1.0 log and evaluation agree on English loss (4.0536)
ok: main_r20_lr1.0 log and evaluation agree on English loss (3.0618)
...
training curves use the MAIN runs
```

Then open `figures/2_training_curves.png`. The top right should say "Main runs, 400M tokens", not
"PILOT RUNS".

## 4. Send back

In the group chat, send:

1. `figures/2_training_curves.png`
2. The main-run `metrics.jsonl` files from `results/logs/`. They are small, and we need them for the
   report.
3. Short answers to:
   - GPU price per hour, total hours and total cost (training plus evaluation, including failed runs)
   - Did any run crash, restart or get thrown away?
   - What is the fourth run, and has it finished?
   - Why micro-batch 4 and no compile? Was it memory or an error?
   - Did you change any code?
   - Are the `final.pt` files backed up somewhere?

## 5. Put the new graph in the slides

The slides are in Canva: https://canva.link/bq9bfdq0vlopvc3 (you have edit access).

1. Open the link and go to **slide 7, "Forgetting starts early"** (title, overview, research question,
   setup, how we trained them, main result, then this one). It's one of your slides. Right now it shows
   two line charts, with "PILOT RUNS, 50M tokens" in the top right corner.
2. In the left panel, click **Uploads**, then **Upload files**, and choose your new
   `figures/2_training_curves.png`. You can also drag the file into the Canva window.
3. When the upload has finished, drag the picture from the Uploads panel and **drop it onto the old
   graph on slide 7**. When the old graph is highlighted, let go. Canva swaps the image and keeps its
   size and position.
   - If it lands as a second picture instead, press Ctrl+Z (Cmd+Z on a Mac) and try again, dropping it
     right in the middle of the old graph.
   - Or delete the old graph, then place the new one in the same spot and resize it to the same width.
4. Check the slide: the top right of the graph should say **"Main runs, 400M tokens"**, and nothing
   should cover the title.
5. Open the **speaker notes** (Notes button at the bottom of the editor) and delete the sentence that
   starts "These are the short pilots".

Don't change the other graphs. Slides 6 and 8 already use the final results.

Before you present, look at the new curves. If English no longer clearly gets worse early in
training, tell Laurits, because then the slide title needs to change.

## If something goes wrong

| Message | What it means | What to do |
|---|---|---|
| `training curves use the PILOT runs` | The main R0 or R20 log is missing, or the run didn't finish (no `complete` line at the end) | Check that both files are in `results/logs/` and that the runs finished |
| `two logs for the same run` | Two different files for the same setting, for example an old aborted run | Keep only the log of the finished run |
| `log says English loss …, evaluation says …` | The log and the evaluation file belong to different models | Don't use the graph. Tell Laurits which files you used |
| `No module named matplotlib` | matplotlib is missing | `pip install matplotlib` |
