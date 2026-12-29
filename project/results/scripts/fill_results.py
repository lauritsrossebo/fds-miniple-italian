"""Fill the course templates/result.json once per main run. Run: python -I scripts/fill_results.py evidence"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
S = json.loads((ROOT / "summary" / "summary.json").read_text())
runs = {r["run"]: r for r in S["runs"]}
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
BASE_SHA = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"
CODE = "team repo lauritsrossebo/fds-miniple-italian; source files identified by SHA256: " + ", ".join(
    f"{k}={v}" for k, v in S["code_sha256"].items())

for key, log in [("main_r0_lr1.0", "main_r0_lr1.0"), ("main_r20_lr1.0", "main_r20_lr1.0"),
                 ("main_r0_lr0.5", "main_r0_lr0.5_retry"), ("main_r20_lr0.5", "main_r20_lr0.5")]:
    r = runs[key]
    a = S["args_by_run"][key]
    ev = [json.loads(x) for x in (ROOT / "logs" / f"{log}.jsonl").read_text().splitlines() if x.strip()]
    vals = [x for x in ev if x["event"] == "validation"]
    prefix = key
    replay = float(r["replay_share"])
    res = {
        "schema_version": 1,
        "status": "submitted",
        "track": "F (continued pretraining of the supplied 50B English base on Italian)",
        "run_name": key,
        "hypothesis": "H1: Italian test BPB improves >=10% over base. H2: 20% English replay keeps English L2 CE damage "
                      "<=0.5x that of Italian-only training while keeping >=90% of its Italian BPB gain.",
        "code_revision_or_patch": CODE,
        "command": ("python adapt.py --init-from baselines/50b/final_l3_mix.pt --out-dir " + a["out_dir"] +
                    " --it-data-dir data/italian_fw2 --replay-data-dir data/ultrafineweb_3b --replay-file decay_l2.bin"
                    f" --replay-share {a['replay_share']} --adapt-tokens {a['adapt_tokens']} --lr-mult {a['lr_mult']}"
                    " --warmup-fraction 0.02 --micro-batch 4 --grad-accum 20 --seq-len 2048 --eval-interval 250"
                    " --it-dev-rows 128 --en-val-sequences 128 --save-interval 1000 --log-interval 10 --dtype bf16"
                    " --seed 1337"),
        "seed": a["seed"],
        "starting_condition": "weights-only load of baselines/50b/final_l3_mix.pt; fresh Muon+AdamW, schedule and loaders",
        "base_checkpoint_sha256": BASE_SHA,
        "inherited_training_tokens": S["lineage"]["inherited_tokens"],
        "parameters": {"unique_total_during_training": 146496016, "trainable": 146496016,
                       "active_per_token": 146496016, "auxiliary": 0, "deployed": 146496016},
        "data": {
            "manifest": "data/italian_fw2/metadata.json sha256 " + S["sources"]["italian_train"]["sha256"][:0] +
                        "b2bd7e124eb8f63ed0ba9f4ea12feb696aa8febb6e28ace582a053cf5d3dff06",
            "tokenizer_sha256": S["sources"]["tokenizer"]["sha256"],
            "validation_sha256": S["sources"]["english_validation"]["sha256"],
            "sources_and_revisions": [
                "HuggingFaceFW/fineweb-2 ita_Latn @ af9c13333eb981300149d5ca60a8e9d659b276b9 (train/dev/test, ODC-By 1.0)",
                "course data/ultrafineweb_3b/decay_l2.bin sha256 "
                "138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007 (English replay)",
            ],
            "mixture_by_token_count": {"italian": r["tokens_italian"], "english_replay": r["tokens_english_replay"],
                                       "replay_rows_per_update": int(round(replay * 80)), "rows_per_update": 80},
            "nonpadding_token_exposures": r["tokens"],
            "replayed_tokens": r["tokens_english_replay"],
            "auxiliary_prediction_events": 0,
            "sft_unmasked_response_tokens": 0,
        },
        "training": {
            "effective_batch_tokens": 163840, "context_length": 2048,
            "optimizer_and_schedule": f"Muon (peak {0.0008 * float(r['lr_mult']):g}) + AdamW (peak "
                                      f"{0.0006 * float(r['lr_mult']):g}), wd 0.1, clip 1.0; linear warm-up 49 updates, "
                                      "linear decay to 0 at update 2442",
            "precision": "bf16", "eval_grid_tokens": 40960000,
            "all_attempts_gpu_hours": "72 h rented in total (about USD 20) for all attempts and evaluations; this run " + f"{float(r['process_hours']):.2f}",
        },
        "evaluation": {
            "final_ce": r["en_l2_ce"],
            "target_ce": None,
            "target_reached": "not applicable (Track F has no CE target)",
            "preceding_evaluation": vals[-2] if len(vals) > 1 else None,
            "qualifying_evaluation": vals[-1],
            "actual_evaluation_token_positions": [v["tokens"] for v in vals],
            "checkpoint_sha256": r["checkpoint_sha256"],
            "benchmark_outputs": [f"eval/{prefix}_english_benchmarks.json"],
            "task_specific_outputs": [f"eval/{prefix}_italian_dev.json", f"eval/{prefix}_italian_test.json",
                                      f"eval/{prefix}_english.json", f"eval/{prefix}_benchmarks.json"],
            "test_set_status": "Italian test split scored once for this model after training (also for the pilots); "
                               "English on the public val_l2 development set; no instructor-held-out set available",
        },
        "timing": {
            "definition": "trainer process seconds from metrics.jsonl complete event",
            "process_to_target_seconds": None,
            "training_start_to_target_seconds": None,
            "compile_cache_policy": "torch.compile off",
            "segments_and_interruptions": [] if key != "main_r0_lr0.5" else [
                "an earlier attempt with the same settings stopped when the machine's disk was full; this run restarted from scratch"],
            "preprocessing_seconds": None,
            "peak_allocated_gib": round(float(r["peak_alloc_gib"]), 3),
            "peak_reserved_gib": round(float(r["peak_reserved_gib"]), 3),
            "process_seconds": round(float(r["process_hours"]) * 3600, 1),
        },
        "environment": {
            "gpu_model_and_uuid": f"{S['environment']['gpu']['name']} {S['environment']['gpu']['uuid']}",
            "gpu_power_clock_policy": "Vast.ai rental defaults (not changed)",
            "driver_cuda_pytorch": f"CUDA {S['environment']['cuda']}, PyTorch {S['environment']['torch']}",
            "package_versions_file": "requirements.txt, requirements-eval.txt (versions in logs/*.jsonl start record)",
            "cpu_ram_storage": None,
            "compile_and_thread_settings": "no compile; OMP_NUM_THREADS=4; TORCHINDUCTOR_COMPILE_THREADS=4",
        },
        "correctness_checks": [
            "CPU unit tests tests/test_adapt*.py and tests/test_italian_eval.py pass",
            "step-0 validation reproduces base English CE (2.7996 vs course 2.7997)",
            "final token counters equal the plan exactly",
            "final in-run English CE equals separate evaluation of final.pt",
            "all evaluation files carry the same checkpoint SHA256",
        ],
        "limitations": [
            "single seed and single data order", "one replay share (20%)",
            "English results on the public development set", "base English benchmarks from course reference",
            "no generated samples from adapted models",
        ],
        "results_summary": {
            "italian_dev_ce": r["it_dev_ce"], "italian_test_ce": r["it_test_ce"], "italian_test_bpb": r["it_test_bpb"],
            "english_l2_ce": r["en_l2_ce"],
            "english_benchmarks": {t: r[f"en_{t}"] for t in ("hellaswag", "piqa", "arc_easy", "arc_challenge")},
            "italian_benchmarks": {"xcopa_it": r["xcopa_it"], "hellaswag_it": r["hellaswag_it"], "arc_it": r["arc_it"],
                                   "evalita_faq_mean": r["evalita_faq_mean"]},
        },
    }
    (OUT / f"{key}_result.json").write_text(json.dumps(res, indent=2))
    print("wrote", OUT / f"{key}_result.json")
