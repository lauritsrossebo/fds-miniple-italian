"""Make the presentation figures from the result files.

    python project/results/scripts/make_plots.py

Reads the training logs in project/results/logs/ and the evaluation files in project/results/eval/
and writes slides_1_main_result.png, slides_2_training_curves.png and fig4_italian_benchmarks.png to
project/results/plots/. Files are recognised by their contents, not their names. The training-curve
figure uses the main runs when both R0 and R20 logs at 1.0x are there and finished, otherwise the
pilots (labelled on the figure).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MAIN_STEPS, PILOT_STEPS = 2442, 305
DEV_ROWS = 976  # full Italian dev/test evaluation; smaller files are smoke tests

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {  # colour and marker follow the model in every figure
    "base": {"color": "#8c8c8c", "marker": "D", "name": "Base model"},
    "R0": {"color": "#f47230", "marker": "s", "name": "100% Italian"},
    "R20": {"color": "#257de0", "marker": "o", "name": "80% Italian, 20% English"},
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 13, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 14, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def load_logs(folder):
    """{(arm, lr_mult, total_steps): {"val": [...], "complete": event or None}}"""
    runs = {}
    for path in sorted(folder.glob("*.jsonl")):
        events = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        start = next((e for e in events if e["event"] == "start"), None)
        if start is None:
            print(f"skipped {path.name}: no start event")
            continue
        arm = {0.0: "R0", 0.2: "R20"}.get(start["args"]["replay_share"])
        key = (arm, start["args"]["lr_mult"], start["total_steps"])
        if arm is None or start["total_steps"] not in (MAIN_STEPS, PILOT_STEPS):
            print(f"skipped {path.name}: unexpected run {key}")
            continue
        if key in runs and runs[key]["start"]["time_unix"] == start["time_unix"]:
            print(f"skipped {path.name}: same run as {runs[key]['file']}")
            continue
        if key in runs:
            raise SystemExit(f"two logs for the same run {key}: {path.name} and {runs[key]['file']}")
        # A resumed run can log a step twice: keep the last one.
        val = {e["step"]: e for e in events if e["event"] == "validation"}
        runs[key] = {
            "file": path.name, "val": [val[s] for s in sorted(val)], "start": start,
            "complete": next((e for e in events if e["event"] == "complete"), None),
        }
    return runs


def load_evals(folder):
    """{run name: {"dev" | "test" | "english" | "bench": json}}; smoke tests are left out."""
    out = {}
    for path in sorted(folder.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        ckpt = d.get("checkpoint", "")
        run = "base" if ckpt.startswith("baselines/") else Path(ckpt).parent.name
        if "primary" in d and d.get("suite") == "italian":
            kind, full = "bench", d["limit"] is None
        elif d.get("split") in ("dev", "test"):
            kind, full = d["split"], d["rows"] == DEV_ROWS
        elif "loss" in d and "validation_tokens" in d:
            kind, full = "english", d["validation_tokens"] == 262144
        else:
            continue
        if full:
            out.setdefault(run, {})[kind] = d
    return out


def pick_curves(logs):
    for steps, label in ((MAIN_STEPS, "main"), (PILOT_STEPS, "pilot")):
        pair = {arm: logs.get((arm, 1.0, steps)) for arm in ("R0", "R20")}
        if all(r and r["complete"] for r in pair.values()):
            same = ("seed", "micro_batch", "grad_accum", "lr_mult", "adapt_tokens", "warmup_fraction")
            for k in same:
                if len({r["start"]["args"][k] for r in pair.values()}) != 1:
                    raise SystemExit(f"R0 and R20 {label} runs differ in {k}")
            if len({r["start"]["sources"]["italian_train"]["sha256"] for r in pair.values()}) != 1:
                raise SystemExit(f"R0 and R20 {label} runs used different Italian data")
            return pair, label
    raise SystemExit("need finished R0 and R20 logs at learning rate 1.0")


def check_against_evals(pair, label, evals):
    """The last English loss in the log must match the separate evaluation of the final model."""
    for arm, run in pair.items():
        name = Path(run["start"]["args"]["out_dir"]).name
        ev = evals.get(name, {}).get("english")
        if ev is None:
            print(f"note: no English evaluation file for {name}, not cross-checked")
            continue
        a, b = run["val"][-1]["en_l2_ce"], ev["loss"]
        if abs(a - b) > 0.005:
            raise SystemExit(f"{name}: log says English loss {a:.4f}, evaluation says {b:.4f}")
        print(f"ok: {name} log and evaluation agree on English loss ({b:.4f})")


def save(fig, out, name):
    fig.savefig(out / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", out / name)


def fig_main(evals, out):
    rows = [("base", "base"), ("R0", "main_r0_lr1.0"), ("R20", "main_r20_lr1.0")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    panels = [
        ("Italian error", "bits per byte on the test set, lower is better",
         lambda r: evals[r]["test"]["bpb"]),
        ("English error", "cross-entropy on the validation set, lower is better",
         lambda r: evals[r]["english"]["loss"]),
    ]
    for ax, (title, unit, get) in zip(axes, panels):
        for i, (arm, run) in enumerate(rows):
            v = get(run)
            ax.barh(i, v, height=0.42, color=STYLE[arm]["color"])
            ax.annotate(f"{v:.2f}", (v, i), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=15, fontweight="semibold")
        ax.set_title(title, pad=10)
        ax.set_xlabel(unit)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(0, max(get(r) for _, r in rows) * 1.14)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(3), [STYLE[a]["name"] for a, _ in rows], color=INK)
    axes[0].set_ylim(2.5, -0.5)
    fig.tight_layout(w_pad=3)
    save(fig, out, "slides_1_main_result.png")


def fig_curves(pair, label, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    panels = [("it_dev_bpb", "Learning Italian", "Italian error (bits per byte)"),
              ("en_l2_ce", "Forgetting English", "English error (cross-entropy)")]
    for ax, (key, title, ylabel) in zip(axes, panels):
        for arm, run in pair.items():
            s = STYLE[arm]
            x = [e["tokens"] / 1e6 for e in run["val"]]
            y = [e[key] for e in run["val"]]
            ax.plot(x, y, color=s["color"], lw=2.2, marker=s["marker"], ms=8, mec="white", mew=1.5,
                    label=s["name"], clip_on=False, zorder=3)
        ends = sorted(((r["val"][-1][key], r["val"][-1]["tokens"] / 1e6) for r in pair.values()))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
        close = (ends[1][0] - ends[0][0]) < 0.08 * (hi - lo)
        for (yv, xv), dy in zip(ends, (-9, 9) if close else (0, 0)):
            ax.annotate(f"{yv:.2f}", (xv, yv), xytext=(10, dy), textcoords="offset points",
                        va="center", fontsize=13, fontweight="semibold", annotation_clip=False)
        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Training tokens (millions)")
        ax.set_xlim(0, max(ends[0][1], 50))
        ax.grid(axis="y")
        ax.tick_params(length=0, pad=8)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.055, 0.995), ncol=2, frameon=False)
    tokens = next(iter(pair.values()))["start"]["total_steps"] * 163840 / 1e6
    note = f"{'PILOT RUNS' if label == 'pilot' else 'Main runs'}, {tokens:.0f}M tokens"
    fig.text(0.985, 0.955, note, ha="right", va="center",
             color=INK if label == "pilot" else INK2,
             fontweight="bold" if label == "pilot" else "normal")
    fig.tight_layout(rect=(0, 0, 0.985, 0.92), w_pad=4)
    save(fig, out, "slides_2_training_curves.png")


def fig_benchmarks(evals, out):
    tasks = [("xcopa_it", "XCOPA\n(cause and effect)"), ("hellaswag_it", "HellaSwag\n(finish the text)"),
             ("arc_it", "ARC\n(science questions)"), ("faq", "Evalita FAQ\n(match the answer)")]
    rows = [("base", "base"), ("R0", "main_r0_lr1.0"), ("R20", "main_r20_lr1.0")]

    def score(run, task):
        b = evals[run]["bench"]
        if task != "faq":
            p = b["primary"][task]
            return 100 * (p["value"] - p["chance"]), 196 * p["stderr"]
        # Mean of six prompts on the same 401 questions: the average standard error is an upper bound.
        ps = [p for k, p in b["primary"].items() if "faq" in k]
        n = len(ps)
        return (100 * sum(p["value"] - p["chance"] for p in ps) / n,
                196 * sum(p["stderr"] for p in ps) / n)

    fig, ax = plt.subplots(figsize=(11, 4.9))
    ax.axhline(0, color=INK2, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    for j, (arm, run) in enumerate(rows):
        s = STYLE[arm]
        x = [i + (j - 1) * 0.2 for i in range(len(tasks))]
        y, e = zip(*(score(run, t) for t, _ in tasks))
        ax.errorbar(x, y, yerr=e, fmt=s["marker"], color=s["color"], ms=10, mec="white", mew=1.5,
                    elinewidth=2, capsize=0, label=s["name"], zorder=3)
    ax.set_xticks(range(len(tasks)), [n for _, n in tasks], color=INK)
    ax.set_xlim(-0.5, len(tasks) - 0.35)
    ax.annotate("guessing", (len(tasks) - 0.37, 0), xytext=(0, 5), textcoords="offset points",
                ha="right", va="bottom", color=INK2)
    ax.set_ylabel("Accuracy above guessing\n(percentage points)")
    ax.grid(axis="y")
    ax.tick_params(length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.08, 0.995),
               ncol=3, frameon=False)
    fig.text(0.985, 0.955, "Lines show 95% intervals", ha="right", va="center", color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, "fig4_italian_benchmarks.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=HERE.parent)
    ap.add_argument("--out", type=Path, default=HERE.parent / "plots")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evals = load_evals(args.results / "eval")
    logs = load_logs(args.results / "logs")
    pair, label = pick_curves(logs)
    check_against_evals(pair, label, evals)
    fig_main(evals, args.out)
    fig_curves(pair, label, args.out)
    fig_benchmarks(evals, args.out)
    print(f"training curves use the {label.upper()} runs")


if __name__ == "__main__":
    main()
