"""Two-panel figure for the 2-page report. Run: python -I scripts/fig_compact.py evidence out.pdf"""
import csv, glob, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(os.path.join(os.environ.get("REPORT_FONT_DIR", ""), "*.ttf")) if os.environ.get("REPORT_FONT_DIR") else []:
    fm.fontManager.addfont(f)
ROOT, OUT = Path(sys.argv[1]), sys.argv[2]
ORANGE, BLUE, GREY, INK2 = "#f47230", "#257de0", "#8c8c8c", "#555555"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Selawik", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.6})
ST = {"main_r0_lr1.0": (ORANGE, "-", "s", ORANGE, "R0, LR 1.0x"),
      "main_r0_lr0.5": (ORANGE, "--", "s", "white", "R0, LR 0.5x"),
      "main_r20_lr1.0": (BLUE, "-", "o", BLUE, "R20, LR 1.0x"),
      "main_r20_lr0.5": (BLUE, "--", "o", "white", "R20, LR 0.5x")}
runs = {r["run"]: r for r in csv.DictReader(open(ROOT / "summary/runs.csv"))}
cur = list(csv.DictReader(open(ROOT / "summary/validation_curves.csv")))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.1))
for k, (c, ls, m, mfc, lab) in ST.items():
    p = [x for x in cur if x["run"] == k]
    a.plot([int(x["tokens"]) / 1e6 for x in p], [float(x["en_l2_ce"]) for x in p], color=c, ls=ls, lw=1.4,
           marker=m, ms=3.5, mfc=mfc, mec=c, label=lab)
    r = runs[k]
    b.scatter(float(r["it_test_bpb"]), float(r["en_l2_ce"]), s=34, marker=m, color=mfc, edgecolor=c, lw=1.4, zorder=3)
a.axhline(float(runs["base"]["en_l2_ce"]), color=GREY, lw=0.8, ls="-.")
a.text(400, 2.83, "base", color=GREY, ha="right", va="bottom", fontsize=7)
a.set_xlabel("adaptation tokens (millions)"); a.set_ylabel("English L2 validation CE")
a.set_title("(a) English forgetting during training", loc="left", fontsize=8.5, fontweight="semibold")
a.grid(axis="y"); a.set_xlim(0, 410)
a.legend(frameon=False, fontsize=7, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.38))
b.scatter(float(runs["base"]["it_test_bpb"]), float(runs["base"]["en_l2_ce"]), s=34, marker="D", color=GREY, zorder=3)
b.annotate("base", (float(runs["base"]["it_test_bpb"]), float(runs["base"]["en_l2_ce"])), xytext=(-4, 5),
           textcoords="offset points", ha="right", fontsize=7, color=INK2)
for p, c in [("pilot_r0_lr1.0", ORANGE), ("pilot_r0_lr0.5", ORANGE), ("pilot_r20_lr1.0", BLUE), ("pilot_r20_lr0.5", BLUE)]:
    b.scatter(float(runs[p]["it_test_bpb"]), float(runs[p]["en_l2_ce"]), s=14, marker="x", color=c, alpha=0.45, lw=1)
b.text(1.27, 3.55, "50M-token\npilots (x)", fontsize=6.5, color=INK2)
b.set_xlabel("Italian test bits per byte"); b.set_ylabel("English L2 validation CE")
b.set_title("(b) Italian gain vs English forgetting (final models)", loc="left", fontsize=8.5, fontweight="semibold")
b.grid(True)
fig.tight_layout(w_pad=2.5)
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
