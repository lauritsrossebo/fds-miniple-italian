"""Score a trusted MiniPLE checkpoint (base or adapted) on an Italian split.

Reports mean full-vocabulary next-token CE (nats), perplexity and bits per byte:
BPB = (sum of CE in nats over scored non-special targets) / (ln 2 * UTF-8 bytes of
those targets), with bytes taken from the frozen byte-level tokenizer. Targets
that are BOS (document starts) are included in the mean CE, like the course CE,
and excluded from both sides of BPB because they represent no text (D-204).
Rows are fixed: row r scores tokens[r*T+1 : r*T+T+1] given tokens[r*T : r*T+T].
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapt import (  # noqa: E402
    TokenByteTable, load_italian_metadata, load_trusted_checkpoint, open_italian_split, score_rows,
)
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from train import choose_device, choose_dtype, sha256_file  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Course full checkpoint, adapt.py full checkpoint, or adapt.py snapshot")
    p.add_argument("--data-dir", type=Path, default=Path("data/italian_fw2"))
    p.add_argument("--split", choices=["dev", "test", "train"], default="dev")
    p.add_argument("--rows", type=int, default=0,
                   help="Score the first N rows; 0 = every complete row of the split")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--tokenizer", type=Path, default=Path("baselines/validation/tokenizer.json"))
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--out", type=Path, default=None,
                   help="JSON output (default: runs/italian_<split>.json)")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.batch_size < 1 or args.rows < 0 or args.seq_len < 1:
        raise ValueError("--batch-size and --seq-len must be positive and --rows non-negative")
    table = TokenByteTable(args.tokenizer)
    meta = load_italian_metadata(args.data_dir, table)
    path, info = open_italian_split(args.data_dir, meta, args.split, table)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU evaluation supports --dtype auto or fp32")
    torch.set_float32_matmul_precision("high")

    checkpoint_sha = sha256_file(args.checkpoint)
    state = load_trusted_checkpoint(args.checkpoint)
    cfg = MiniPLEConfig.from_checkpoint(dict(state["model_config"]))
    if cfg.vocab_size != 32_768 or cfg.max_seq_len != args.seq_len:
        raise ValueError(f"Checkpoint vocabulary/context {cfg.vocab_size}/{cfg.max_seq_len} "
                         f"must be 32768/{args.seq_len}")
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    lineage = {"format": state.get("format", "course-full-checkpoint"),
               "completed_updates": int(state["step"]) + 1,
               "adaptation": state.get("adaptation")}
    if "adaptation" not in state:
        lineage["training_tokens"] = lineage["completed_updates"] * int(state["schedule"]["tokens_per_step"])
    del state
    model.to(device).eval()

    tokens = np.memmap(path, dtype=np.uint16, mode="r", shape=(info["tokens"],))
    rows = args.rows or (info["tokens"] - 1) // args.seq_len
    batch_size = min(args.batch_size, rows)
    result = score_rows(model, tokens, rows, args.seq_len, batch_size, device, dtype, table)
    if not math.isfinite(result["ce"]):
        raise ValueError("Non-finite Italian loss")
    whole_split_bytes = table.byte_count(tokens)
    del tokens
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_sha, "lineage": lineage,
        "split": args.split, "data_file": str(path), "data_sha256": info["sha256"],
        "data_metadata_sha256": sha256_file(args.data_dir / "metadata.json"),
        "split_tokens": info["tokens"], **result,
        "bos_handling": "BOS targets count in mean CE; excluded from BPB numerator and denominator",
        "split_utf8_bytes_metadata": info.get("utf8_bytes"),
        "split_utf8_bytes_token_table": whole_split_bytes,
        "tokenizer_sha256": table.sha256, "batch_size": batch_size, "device": str(device),
        "dtype": str(dtype), "attention_backend": cfg.attn_backend, "torch_version": torch.__version__,
    }
    out = args.out or Path(f"runs/italian_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
