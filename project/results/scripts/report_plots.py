"""Report figures from evidence/summary/*.csv. Run: python -I scripts/report_plots.py evidence"""
import csv
import glob
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in glob.glob(os.path.join(os.environ.get("REPORT_FONT_DIR", ""), "*.ttf")) if os.environ.get("REPORT_FONT_DIR") else []:
    fm.fontManager.addfont(f)

ROOT = Path(sys.argv[1])
OUT = ROOT / "plots"
OUT.mkdir(exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ORANGE, BLUE, GREY = "#f47230", "#257de0", "#8c8c8c"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Selawik", "DejaVu Sans"], "axes.unicode_minus": False,
    "font.size": 12, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})
STYLE = {
    "main_r0_lr1.0": dict(color=ORANGE, ls="-", marker="s", label="100% Italian (R0), LR 1.0x"),
    "main_r0_lr0.5": dict(color=ORANGE, ls="--", marker="s", mfc="white", label="100% Italian (R0), LR 0.5x"),
    "main_r20_lr1.0": dict(color=BLUE, ls="-", marker="o", label="80% Italian + 20% English (R20), LR 1.0x"),
    "main_r20_lr0.5": dict(color=BLUE, ls="--", marker="o", mfc="white", label="80% Italian + 20% English (R20), LR 0.5x"),
}
runs = {r["run"]: r for r in csv.DictReader(open(ROOT / "summary" / "runs.csv"))}
curves = list(csv.DictReader(open(ROOT / "summary" / "validation_curves.csv")))
num = lambda r, k: float(r[k])


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# Figure 1: validation CE versus consumed adaptation tokens, all four main runs.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, key, title, ylab in [
    (axes[0], "it_dev128_ce", "Italian dev CE (128 rows)", "cross-entropy, nats per token"),
    (axes[1], "en_l2_ce", "English frozen L2 validation CE", "cross-entropy, nats per token"),
]:
    for run, st in STYLE.items():
        pts = [c for c in curves if c["run"] == run]
        x = [num(c, "tokens") / 1e6 for c in pts]
        y = [num(c, key) for c in pts]
        ax.plot(x, y, color=st["color"], ls=st["ls"], lw=2, marker=st["marker"], ms=6,
                mfc=st.get("mfc", st["color"]), mec=st["color"], label=st["label"], clip_on=False)
    ax.axvline(8.03, color=INK2, lw=0.8, ls=":")
    ax.text(10, ax.get_ylim()[1], "warm-up ends (49 updates)", color=INK2, fontsize=9, va="top")
    ax.set_title(title, pad=8)
    ax.set_ylabel(ylab)
    ax.set_xlabel("consumed adaptation tokens (millions); LR decays linearly to 0 at 400M")
    ax.set_xlim(0, 410)
    ax.grid(axis="y")
axes[1].axhline(num(runs["base"], "en_l2_ce"), color=GREY, lw=1.2, ls="-.")
axes[1].text(405, num(runs["base"], "en_l2_ce") + 0.03, "base 2.80", color=GREY, ha="right", fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
save(fig, "fig1_validation_ce_vs_tokens.png")

# Figure 2: Italian gain versus English damage for every trained model.
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.scatter(num(runs["base"], "it_test_bpb"), num(runs["base"], "en_l2_ce"), s=90, color=GREY, marker="D", zorder=3)
ax.annotate("base 50B", (num(runs["base"], "it_test_bpb"), num(runs["base"], "en_l2_ce")),
            xytext=(-8, 10), textcoords="offset points", ha="right", color=INK2)
for run, st in STYLE.items():
    r = runs[run]
    ax.scatter(num(r, "it_test_bpb"), num(r, "en_l2_ce"), s=90, color=st.get("mfc", st["color"]),
               edgecolor=st["color"], linewidth=2, marker=st["marker"], zorder=3, label=st["label"])
for p, c in [("pilot_r0_lr1.0", ORANGE), ("pilot_r0_lr0.5", ORANGE), ("pilot_r20_lr1.0", BLUE), ("pilot_r20_lr0.5", BLUE)]:
    r = runs[p]
    ax.scatter(num(r, "it_test_bpb"), num(r, "en_l2_ce"), s=35, color=c, alpha=0.35, marker="x", zorder=2)
ax.scatter([], [], s=35, color=INK2, alpha=0.5, marker="x", label="50M-token pilots")
ax.set_xlabel("Italian test error, bits per byte (lower is better)")
ax.set_ylabel("English L2 validation CE (lower is better)")
ax.set_title("Italian gain versus English forgetting", pad=8)
ax.grid(True)
ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
save(fig, "fig2_italian_vs_english_tradeoff.png")

# Figure 3: English benchmarks, base versus the four adapted models.
tasks = [("hellaswag", "HellaSwag\nacc_norm", 0.25), ("piqa", "PIQA\nacc", 0.5),
         ("arc_easy", "ARC-Easy\nacc", 0.25), ("arc_challenge", "ARC-Challenge\nacc_norm", 0.25)]
order = [("base", GREY, None, "Base 50B (course reference)")] + [
    (k, STYLE[k]["color"], STYLE[k]["ls"], STYLE[k]["label"]) for k in
    ("main_r0_lr1.0", "main_r0_lr0.5", "main_r20_lr1.0", "main_r20_lr0.5")]
fig, ax = plt.subplots(figsize=(12, 4.6))
w = 0.16
for j, (run, color, ls, label) in enumerate(order):
    xs = [i + (j - 2) * w for i in range(len(tasks))]
    ys = [100 * num(runs[run], f"en_{t}") for t, _, _ in tasks]
    es = [196 * num(runs[run], f"en_{t}_se") if runs[run][f"en_{t}_se"] else 0 for t, _, _ in tasks]
    hatch = "//" if ls == "--" else None
    ax.bar(xs, ys, w, color="white" if hatch else color, edgecolor=color, hatch=hatch, linewidth=1.5,
           yerr=es, error_kw=dict(ecolor=INK2, lw=1), label=label)
for i, (_, _, ch) in enumerate(tasks):
    ax.plot([i - 2.6 * w, i + 2.6 * w], [100 * ch] * 2, color=INK, lw=1, ls=(0, (4, 2)))
ax.text(-2.6 * w, 26, "guessing", color=INK2, fontsize=9, ha="left")
ax.set_xticks(range(len(tasks)), [n for _, n, _ in tasks], color=INK)
ax.set_ylabel("accuracy, %")
ax.set_ylim(0, 75)
ax.grid(axis="y")
ax.set_title("English zero-shot benchmarks (no --limit); error bars are 95% intervals", pad=8)
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.tight_layout()
save(fig, "fig3_english_benchmarks.png")
