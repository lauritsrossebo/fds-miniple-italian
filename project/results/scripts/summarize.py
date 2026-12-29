"""Collect every number the report uses from the raw logs and evaluation files.

Writes evidence/summary/runs.csv, evidence/summary/validation_curves.csv and
evidence/summary/summary.json. Run: python -I scripts/summarize.py evidence
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
EVAL, LOGS, OUT = ROOT / "eval", ROOT / "logs", ROOT / "summary"
OUT.mkdir(exist_ok=True)

# Course reference for the unmodified 50B checkpoint (docs/BASELINE.md, "Historical 50B").
BASE_EN_BENCH = {"hellaswag": 0.3923, "piqa": 0.6795, "arc_easy": 0.5838, "arc_challenge": 0.2765}
EN_METRIC = {"hellaswag": "acc_norm", "piqa": "acc", "arc_easy": "acc", "arc_challenge": "acc_norm"}
EN_CHANCE = {"hellaswag": 0.25, "piqa": 0.5, "arc_easy": 0.25, "arc_challenge": 0.25}
IT_TASKS = ["xcopa_it", "hellaswag_it", "arc_it"]

RUNS = {
    "base": {"label": "Base 50B (no adaptation)", "eval": "base", "log": None},
    "main_r0_lr1.0": {"label": "R0, LR 1.0x", "eval": "main_r0_lr1.0", "log": "main_r0_lr1.0"},
    "main_r20_lr1.0": {"label": "R20, LR 1.0x", "eval": "main_r20_lr1.0", "log": "main_r20_lr1.0"},
    "main_r0_lr0.5": {"label": "R0, LR 0.5x", "eval": "main_r0_lr0.5", "log": "main_r0_lr0.5_retry"},
    "main_r20_lr0.5": {"label": "R20, LR 0.5x", "eval": "main_r20_lr0.5", "log": "main_r20_lr0.5"},
    "pilot_r0_lr1.0": {"label": "Pilot R0, LR 1.0x", "eval": "pilot_r0_lr1.0_mb4", "log": "pilot_r0_lr1.0_mb4"},
    "pilot_r20_lr1.0": {"label": "Pilot R20, LR 1.0x", "eval": "pilot_r20_lr1.0_mb4", "log": "pilot_r20_lr1.0_mb4"},
    "pilot_r0_lr0.5": {"label": "Pilot R0, LR 0.5x", "eval": "pilot_r0_lr0.5_mb4", "log": "pilot_r0_lr0.5_mb4"},
    "pilot_r20_lr0.5": {"label": "Pilot R20, LR 0.5x", "eval": "pilot_r20_lr0.5_mb4", "log": "pilot_r20_lr0.5_mb4"},
}


def load(name):
    p = EVAL / name
    return json.loads(p.read_text()) if p.exists() else None


def eval_files(prefix):
    if prefix == "base":
        return {"dev": load("base_it_dev.json"), "test": load("base_it_test.json"),
                "en": load("base_en_l2_smoke.json"), "it_bench": load("base_it_bench_full.json"),
                "en_bench": None}
    if prefix.startswith("pilot"):
        return {"dev": load(f"{prefix}_dev.json"), "test": load(f"{prefix}_test.json"),
                "en": load(f"{prefix}_en_l2.json"), "it_bench": load(f"{prefix}_it_bench.json"),
                "en_bench": None}
    return {"dev": load(f"{prefix}_italian_dev.json"), "test": load(f"{prefix}_italian_test.json"),
            "en": load(f"{prefix}_english.json"), "it_bench": load(f"{prefix}_benchmarks.json"),
            "en_bench": load(f"{prefix}_english_benchmarks.json")}


rows, curves, summary = [], [], {}
for key, spec in RUNS.items():
    e = eval_files(spec["eval"])
    r = {"run": key, "label": spec["label"]}
    for split in ("dev", "test"):
        d = e[split]
        assert d["rows"] == 976, (key, split)
        r[f"it_{split}_ce"], r[f"it_{split}_bpb"], r[f"it_{split}_ppl"] = d["ce"], d["bpb"], d["perplexity"]
    assert e["en"]["validation_tokens"] == 262144
    r["en_l2_ce"] = e["en"]["loss"]
    r["checkpoint"] = e["dev"]["checkpoint"]
    r["checkpoint_sha256"] = e["dev"]["checkpoint_sha256"]
    for f in ("test", "en", "it_bench"):
        assert e[f]["checkpoint_sha256"] == r["checkpoint_sha256"], (key, f)
    b = e["it_bench"]
    assert b["limit"] is None
    for t in IT_TASKS:
        p = b["primary"][t]
        r[f"{t}"], r[f"{t}_se"], r[f"{t}_metric"] = p["value"], p["stderr"], p["metric"]
    faq = [p for k, p in b["primary"].items() if "faq" in k]
    assert len(faq) == 6
    r["evalita_faq_mean"] = sum(p["value"] for p in faq) / 6
    r["evalita_faq_mean_se"] = sum(p["stderr"] for p in faq) / 6
    r["evalita_faq_best"] = b["evalita_faq"]["max_acc"]
    r["it_bench_truncated_requests"] = b["truncated_requests"]
    if key == "base":
        for t, v in BASE_EN_BENCH.items():
            r[f"en_{t}"], r[f"en_{t}_se"] = v, None
        r["en_bench_source"] = "course docs/BASELINE.md (Historical 50B)"
    elif e["en_bench"]:
        eb = e["en_bench"]
        assert eb["limit"] is None and eb["truncated_requests"] == 0
        assert Path(eb["checkpoint"]).parent.name == Path(r["checkpoint"]).parent.name
        for t, m in EN_METRIC.items():
            r[f"en_{t}"] = eb["results"][t][f"{m},none"]
            r[f"en_{t}_se"] = eb["results"][t][f"{m}_stderr,none"]
        r["en_bench_source"] = "own measurement"
    if spec["log"]:
        ev = [json.loads(x) for x in (LOGS / f"{spec['log']}.jsonl").read_text().splitlines() if x.strip()]
        start = next(x for x in ev if x["event"] == "start")
        done = next(x for x in ev if x["event"] == "complete")
        assert sum(x["event"] == "start" for x in ev) == 1
        a = start["args"]
        r.update(replay_share=a["replay_share"], lr_mult=a["lr_mult"], updates=start["total_steps"],
                 tokens=done["tokens"], tokens_italian=done["tokens_by_source"]["italian"],
                 tokens_english_replay=done["tokens_by_source"]["english_replay"],
                 process_hours=done["process_seconds"] / 3600,
                 wall_hours=(done["time_unix"] - start["time_unix"]) / 3600,
                 peak_alloc_gib=done["peak_allocated_bytes"] / 2**30,
                 peak_reserved_gib=done["peak_reserved_bytes"] / 2**30,
                 start_unix=start["time_unix"], end_unix=done["time_unix"],
                 micro_batch=a["micro_batch"], grad_accum=a["grad_accum"], compile=a["compile"],
                 seed=a["seed"], out_dir=a["out_dir"],
                 mean_tokens_per_second=sum(x["tokens_per_second"] for x in ev if x["event"] == "train")
                 / sum(1 for x in ev if x["event"] == "train"))
        # in-run final English validation must agree with the separate evaluation of final.pt
        last = [x for x in ev if x["event"] == "validation"][-1]
        r["inrun_final_en_l2_ce"] = last["en_l2_ce"]
        assert abs(last["en_l2_ce"] - r["en_l2_ce"]) < 0.005, key
        for x in ev:
            if x["event"] == "validation":
                curves.append({"run": key, "step": x["step"], "tokens": x["tokens"],
                               "tokens_italian": x["tokens_by_source"]["italian"],
                               "tokens_english_replay": x["tokens_by_source"]["english_replay"],
                               "it_dev128_ce": x["it_dev_ce"], "it_dev128_bpb": x["it_dev_bpb"],
                               "en_l2_ce": x["en_l2_ce"]})
        summary.setdefault("environment", start["environment"])
        summary.setdefault("code_sha256", start["code_sha256"])
        summary.setdefault("sources", {k: v for k, v in start["sources"].items() if k != "italian_metadata"})
        summary.setdefault("italian_metadata_source", start["sources"]["italian_metadata"]["source"]["dataset"])
        summary.setdefault("schedule_main" if key.startswith("main") else "schedule_pilot", start["schedule"])
        summary.setdefault("model_config", start["model_config"])
        summary.setdefault("lineage", start["lineage"])
        summary.setdefault("args_by_run", {})[key] = a
    rows.append(r)

base = rows[0]
by = {r["run"]: r for r in rows}
derived = {}
for k in ("main_r0_lr1.0", "main_r20_lr1.0", "main_r0_lr0.5", "main_r20_lr0.5"):
    r = by[k]
    derived[k] = {
        "it_test_bpb_rel_drop": 1 - r["it_test_bpb"] / base["it_test_bpb"],
        "it_test_ce_gain": base["it_test_ce"] - r["it_test_ce"],
        "en_ce_damage": r["en_l2_ce"] - base["en_l2_ce"],
        "en_bench_above_chance_kept": sum(r[f"en_{t}"] - EN_CHANCE[t] for t in EN_METRIC)
        / sum(base[f"en_{t}"] - EN_CHANCE[t] for t in EN_METRIC),
        "en_bench_mean_drop_points": 100 * sum(r[f"en_{t}"] - base[f"en_{t}"] for t in EN_METRIC) / 4,
    }
for lr in ("1.0", "0.5"):
    r0, r20 = derived[f"main_r0_lr{lr}"], derived[f"main_r20_lr{lr}"]
    derived[f"H2_lr{lr}"] = {
        "damage_ratio_r20_over_r0": r20["en_ce_damage"] / r0["en_ce_damage"],
        "bpb_gain_kept": (base["it_test_bpb"] - by[f"main_r20_lr{lr}"]["it_test_bpb"])
        / (base["it_test_bpb"] - by[f"main_r0_lr{lr}"]["it_test_bpb"]),
        "ce_gain_kept": r20["it_test_ce_gain"] / r0["it_test_ce_gain"],
    }
summary["derived"] = derived
summary["gpu_hours_training_all_logged_runs"] = sum(r.get("process_hours", 0) for r in rows)
summary["first_start_unix"] = min(r["start_unix"] for r in rows if "start_unix" in r)
summary["last_end_unix"] = max(r["end_unix"] for r in rows if "end_unix" in r)

fields = list(dict.fromkeys(k for r in rows for k in r))
with open(OUT / "runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
with open(OUT / "validation_curves.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(curves[0]))
    w.writeheader()
    w.writerows(curves)
summary["runs"] = rows
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(derived, indent=1))
print("training GPU-h", round(summary["gpu_hours_training_all_logged_runs"], 2))
for r in rows:
    print(r["run"], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                     if k in ("it_dev_ce", "it_test_ce", "it_test_bpb", "en_l2_ce", "xcopa_it", "hellaswag_it",
                              "arc_it", "evalita_faq_mean", "en_hellaswag", "en_piqa", "en_arc_easy",
                              "en_arc_challenge", "process_hours", "peak_alloc_gib")})
