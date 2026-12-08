"""Continued pretraining (Track F adaptation) of a supplied MiniPLE checkpoint.

Loads model weights only from a trusted course checkpoint, starts a fresh MuonAdamW
optimizer and a fresh warmup/linear-decay schedule, and trains on an exact,
deterministic mixture of an Italian token stream and an English replay stream.
See project/ADAPTATION.md for commands and project/DECISIONS.md (D-201 onwards)
for the design choices. train.py is imported, never modified.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from fractions import Fraction
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MiniPLE, MiniPLEConfig
from train import (
    MemmapTokenLoader, autocast_context, choose_device, choose_dtype, compile_training_model,
    evaluate, log_metrics, make_optimizer, sha256_file, wsd_lr,
)
from validation_reference import TOKENIZER_SHA256, VALIDATION_SHA256, VALIDATION_TOKENS

ROOT = Path(__file__).resolve().parent
FULL_FORMAT = "miniple-adapt-full-v1"
SNAPSHOT_FORMAT = "miniple-adapt-snapshot-v1"
COURSE_ADAMW_LR = 6e-4
COURSE_MUON_LR = 8e-4
BOS_TOKEN = "<|bos|>"
VOCAB_SIZE = 32_768
# The frozen English validation stream. Module-level so CPU tests can substitute a
# synthetic stream; the real run always checks the bundled course reference.
EN_VAL_SHA256 = VALIDATION_SHA256
EN_VAL_TOKENS = VALIDATION_TOKENS
CODE_FILES = ("adapt.py", "train.py", "model.py", "muon.py", "attention_sinks.py",
              "validation_reference.py", "scripts/train_adapt.sh", "scripts/evaluate_italian.py")


def canonical_replay_sha256(name: str = "decay_l2.bin") -> str | None:
    """Canonical SHA256 of a course training stream from baselines/3b/data.sha256."""
    manifest = ROOT / "baselines/3b/data.sha256"
    if not manifest.exists():
        return None
    for line in manifest.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == name:
            return parts[0]
    return None


# ---------------------------------------------------------------------------
# Data streams and the two-source mixture
# ---------------------------------------------------------------------------

class StreamExhausted(RuntimeError):
    """A source stream ran out. Streams are never wrapped or resampled."""


class TokenStream:
    """Strictly sequential packed uint16 stream: no wrapping, no random restarts.

    ``take(rows)`` returns rows of ``seq_len`` inputs and their next-token targets
    from one contiguous read; consecutive reads share one boundary token, exactly
    like the course MemmapTokenLoader, so every target is the true next token.
    ``pos`` equals the number of targets consumed from this stream.
    """

    def __init__(self, path: Path, name: str, seq_len: int):
        self.path = Path(path)
        self.name = name
        self.seq_len = int(seq_len)
        size = self.path.stat().st_size
        if size % 2:
            raise ValueError(f"{self.path} has an odd byte length; expected uint16 tokens")
        self.length = size // 2
        self.tokens = (np.memmap(self.path, dtype=np.uint16, mode="r", shape=(self.length,))
                       if self.length else np.empty(0, dtype=np.uint16))
        self.pos = 0

    def take(self, rows: int) -> tuple[np.ndarray, np.ndarray]:
        need = rows * self.seq_len + 1
        if self.pos + need > self.length:
            raise StreamExhausted(
                f"{self.name} stream {self.path} is exhausted: position {self.pos:,} needs "
                f"{need:,} more tokens but the file has {self.length:,}. Streams are never "
                "wrapped; reduce --adapt-tokens or prepare more data.")
        chunk = np.array(self.tokens[self.pos:self.pos + need], dtype=np.int64, copy=True)
        self.pos += rows * self.seq_len
        return chunk[:-1].reshape(rows, self.seq_len), chunk[1:].reshape(rows, self.seq_len)

    def state_dict(self) -> dict[str, Any]:
        return {"pos": self.pos, "length": self.length, "name": self.name}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["length"]) != self.length:
            raise ValueError(f"{self.name} stream length changed since the checkpoint")
        self.pos = int(state["pos"])


class ReplayMixture:
    """Exact per-update Italian/English row allocation (D-201).

    Every optimizer update has ``micro_batch * grad_accum`` rows, of which exactly
    ``replay_rows`` come from the English stream. They are spread over the
    microbatches as evenly as possible (the first ``replay_rows % grad_accum``
    microbatches get one extra). Within a microbatch Italian rows come first.
    The allocation is a pure function of the microbatch index, so the mixture
    has no state beyond the two stream positions.
    """

    def __init__(self, italian: TokenStream, english: TokenStream | None,
                 micro_batch: int, grad_accum: int, replay_rows: int):
        if replay_rows and english is None:
            raise ValueError("An English replay stream is required when replay_rows > 0")
        if not 0 <= replay_rows <= micro_batch * grad_accum:
            raise ValueError("replay_rows must be between 0 and the rows per update")
        self.italian = italian
        self.english = english
        self.micro_batch = micro_batch
        self.grad_accum = grad_accum
        self.replay_rows = replay_rows

    def rows_for_microbatch(self, micro_index: int) -> tuple[int, int]:
        base, extra = divmod(self.replay_rows, self.grad_accum)
        en_rows = base + (1 if micro_index < extra else 0)
        if en_rows > self.micro_batch:
            raise ValueError("replay rows per microbatch exceed --micro-batch")
        return self.micro_batch - en_rows, en_rows

    def next_microbatch_numpy(self, micro_index: int) -> tuple[np.ndarray, np.ndarray]:
        it_rows, en_rows = self.rows_for_microbatch(micro_index)
        parts = []
        if it_rows:
            parts.append(self.italian.take(it_rows))
        if en_rows:
            parts.append(self.english.take(en_rows))
        x = np.concatenate([p[0] for p in parts]) if len(parts) > 1 else parts[0][0]
        y = np.concatenate([p[1] for p in parts]) if len(parts) > 1 else parts[0][1]
        return x, y

    def next_microbatch(self, micro_index: int, device: torch.device):
        x, y = self.next_microbatch_numpy(micro_index)
        pair = torch.from_numpy(np.stack((x, y)))
        if device.type == "cuda":
            pair = pair.pin_memory()
        pair = pair.to(device, non_blocking=(device.type == "cuda"))
        return pair[0], pair[1]

    def consumed_tokens(self) -> dict[str, int]:
        return {"italian": self.italian.pos,
                "english_replay": self.english.pos if self.english is not None else 0}

    def state_dict(self) -> dict[str, Any]:
        return {"italian": self.italian.state_dict(),
                "english_replay": self.english.state_dict() if self.english is not None else None,
                "replay_rows": self.replay_rows}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["replay_rows"]) != self.replay_rows:
            raise ValueError("Replay rows per update changed since the checkpoint")
        self.italian.load_state_dict(state["italian"])
        if self.english is not None:
            self.english.load_state_dict(state["english_replay"])


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

def plan_schedule(adapt_tokens: int, micro_batch: int, grad_accum: int, seq_len: int,
                  replay_share: float, warmup_fraction: float) -> dict[str, Any]:
    """Convert a token budget into whole updates and exact per-source row counts."""
    for name, value in (("micro_batch", micro_batch), ("grad_accum", grad_accum),
                        ("seq_len", seq_len)):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError("--warmup-fraction must be in [0, 1)")
    rows_per_update = micro_batch * grad_accum
    tokens_per_step = rows_per_update * seq_len
    if adapt_tokens < tokens_per_step:
        raise ValueError(f"--adapt-tokens must cover at least one update ({tokens_per_step:,} tokens)")
    share = Fraction(str(replay_share))
    if not 0 <= share < 1:
        raise ValueError("--replay-share must be in [0, 1)")
    replay_rows = share * rows_per_update
    if replay_rows.denominator != 1:
        raise ValueError(
            f"--replay-share {replay_share} is not a whole number of the {rows_per_update} rows "
            f"per update; use a multiple of 1/{rows_per_update} (e.g. 0.05, 0.1, 0.2, 0.25)")
    replay_rows = int(replay_rows)
    # Floor like train.py so no source is over-consumed; the remainder is unused.
    total_steps = adapt_tokens // tokens_per_step
    warmup_steps = max(1, math.ceil(warmup_fraction * total_steps))
    if warmup_steps >= total_steps:
        raise ValueError(f"Warmup ({warmup_steps} updates) must end before the final update "
                         f"({total_steps}); increase --adapt-tokens or lower --warmup-fraction")
    it_rows = rows_per_update - replay_rows
    return {
        "micro_batch": micro_batch, "grad_accum": grad_accum, "seq_len": seq_len,
        "rows_per_update": rows_per_update, "tokens_per_step": tokens_per_step,
        "adapt_tokens_requested": int(adapt_tokens), "total_steps": total_steps,
        "total_scheduled_tokens": total_steps * tokens_per_step,
        "warmup_fraction": warmup_fraction, "warmup_steps": warmup_steps,
        "warmup_scheduled_tokens": warmup_steps * tokens_per_step,
        "replay_share": str(share), "replay_rows_per_update": replay_rows,
        "italian_rows_per_update": it_rows,
        "scheduled_tokens_by_source": {
            "italian": total_steps * it_rows * seq_len,
            "english_replay": total_steps * replay_rows * seq_len,
        },
        # +1 for the final next-token label of each stream.
        "required_file_tokens": {
            "italian": total_steps * it_rows * seq_len + 1,
            "english_replay": total_steps * replay_rows * seq_len + 1 if replay_rows else 0,
        },
        "lr_schedule": "linear warmup to peak, then linear decay to zero at the final update",
    }


def adaptation_lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Re-warmed schedule: WSD with no stable stage (train.wsd_lr conventions).

    Update ``step`` (0-indexed) gets (step+1)/W during warmup; the peak is reached
    at update W-1 and W, then decays linearly to exactly 0 at the final update.
    """
    return wsd_lr(step, total_steps, warmup_steps, 1.0, warmup_steps)


# ---------------------------------------------------------------------------
# Tokenizer byte table and Italian scoring (CE, perplexity, bits per byte)
# ---------------------------------------------------------------------------

def _byte_level_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte-to-unicode map used by the ByteLevel pre-tokenizer."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class TokenByteTable:
    """UTF-8 byte length of every token of the frozen byte-level BPE tokenizer.

    Special tokens (BOS and the other added tokens) represent no text: length 0,
    and they are excluded from bits per byte (D-204). For any token sequence the
    sum of lengths equals the length of the decoded byte string, so for documents
    encoded from text it equals ``len(text.encode('utf-8'))``.
    """

    def __init__(self, tokenizer_path: Path, verify_hash: bool = True):
        from tokenizers import Tokenizer

        self.path = Path(tokenizer_path)
        self.sha256 = sha256_file(self.path)
        if verify_hash and self.sha256 != TOKENIZER_SHA256:
            raise ValueError(f"Tokenizer SHA256 mismatch for {self.path}: {self.sha256}")
        self.tokenizer = Tokenizer.from_file(str(self.path))
        vocab = self.tokenizer.get_vocab_size(with_added_tokens=True)
        if vocab != VOCAB_SIZE:
            raise ValueError(f"Expected a {VOCAB_SIZE}-token vocabulary, got {vocab}")
        self.bos_id = self.tokenizer.token_to_id(BOS_TOKEN)
        if self.bos_id is None:
            raise ValueError(f"Tokenizer lacks {BOS_TOKEN}")
        special = {token.content for token in self.tokenizer.get_added_tokens_decoder().values()}
        decoder = _byte_level_decoder()
        lengths = np.zeros(vocab, dtype=np.int64)
        is_special = np.zeros(vocab, dtype=bool)
        for index in range(vocab):
            piece = self.tokenizer.id_to_token(index)
            if piece in special:
                is_special[index] = True
                continue
            try:
                lengths[index] = len(bytes(decoder[ch] for ch in piece))
            except KeyError as error:
                raise ValueError(f"Token {index} is not a byte-level token: {piece!r}") from error
        self.lengths = lengths
        self.is_special = is_special
        probe = "Perché l'università è così — città 🌍\nCiao!"
        ids = self.tokenizer.encode(probe, add_special_tokens=False).ids
        if int(self.lengths[ids].sum()) != len(probe.encode("utf-8")):
            raise ValueError("Token byte table does not reproduce UTF-8 byte counts")

    def byte_count(self, token_ids: np.ndarray) -> int:
        return int(self.lengths[np.asarray(token_ids, dtype=np.int64)].sum())


def bits_per_byte(nats: np.ndarray, targets: np.ndarray, table: TokenByteTable) -> dict[str, Any]:
    """BPB over non-special targets: sum(nats) / (ln 2 * UTF-8 bytes of those targets)."""
    nats = np.asarray(nats, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    special = table.is_special[targets]
    nats_text = float(nats[~special].sum())
    byte_count = int(table.lengths[targets].sum())
    return {"bpb": nats_text / (math.log(2) * byte_count) if byte_count else float("nan"),
            "bpb_nats_sum": nats_text, "utf8_bytes": byte_count,
            "special_targets": int(special.sum()), "special_nats_sum": float(nats[special].sum())}


@torch.no_grad()
def score_rows(model: MiniPLE, tokens: np.ndarray, rows: int, seq_len: int, batch_size: int,
               device: torch.device, dtype: torch.dtype, table: TokenByteTable,
               logits_chunk: int = 1024) -> dict[str, Any]:
    """Full-vocabulary next-token scoring of the first ``rows`` fixed rows of a stream.

    Row r has inputs tokens[r*T : r*T+T] and targets tokens[r*T+1 : r*T+T+1],
    the course validation layout. Mean CE covers every target (including targets
    that are BOS, as the course CE does); bits per byte excludes special-token
    targets from both numerator and denominator (D-204). Reads nothing but
    ``tokens`` and restores the model's train/eval mode.
    """
    if rows <= 0 or batch_size <= 0:
        raise ValueError("rows and batch_size must be positive")
    if rows * seq_len + 1 > len(tokens):
        raise ValueError(f"Stream has {len(tokens):,} tokens; {rows} rows of {seq_len} need "
                         f"{rows * seq_len + 1:,}")
    was_training = model.training
    model.eval()
    weight = model.token_embedding.weight
    lengths = torch.from_numpy(table.lengths).to(device)
    special = torch.from_numpy(table.is_special).to(device)
    total = torch.zeros((), dtype=torch.float64, device=device)
    text_nats = torch.zeros((), dtype=torch.float64, device=device)
    special_nats = torch.zeros((), dtype=torch.float64, device=device)
    byte_count = torch.zeros((), dtype=torch.int64, device=device)
    special_count = torch.zeros((), dtype=torch.int64, device=device)
    try:
        for start in range(0, rows, batch_size):
            take = min(batch_size, rows - start)
            chunk = torch.from_numpy(np.array(
                tokens[start * seq_len:(start + take) * seq_len + 1], dtype=np.int64))
            chunk = chunk.to(device)
            x = chunk[:-1].view(take, seq_len)
            y = chunk[1:].reshape(-1)
            with autocast_context(device, dtype):
                hidden = model._decoder(x).reshape(-1, model.cfg.d_model)
                for offset in range(0, y.numel(), logits_chunk):
                    target = y[offset:offset + logits_chunk]
                    logits = F.linear(hidden[offset:offset + logits_chunk], weight).float()
                    nll = F.cross_entropy(logits, target, reduction="none").double()
                    is_special = special[target]
                    total += nll.sum()
                    text_nats += nll[~is_special].sum()
                    special_nats += nll[is_special].sum()
                    special_count += is_special.sum()
                    byte_count += lengths[target].sum()
    finally:
        model.train(was_training)
    targets = rows * seq_len
    total_f = float(total)
    nbytes = int(byte_count)
    ce = total_f / targets
    return {
        "ce": ce, "perplexity": math.exp(min(ce, 50.0)), "nats_sum": total_f, "targets": targets,
        "rows": rows, "seq_len": seq_len,
        "bpb": float(text_nats) / (math.log(2) * nbytes) if nbytes else float("nan"),
        "bpb_nats_sum": float(text_nats), "utf8_bytes": nbytes,
        "special_targets": int(special_count), "special_nats_sum": float(special_nats),
        "full_vocabulary": True,
    }


# ---------------------------------------------------------------------------
# Data provenance checks
# ---------------------------------------------------------------------------

def load_italian_metadata(data_dir: Path, table: TokenByteTable) -> dict[str, Any]:
    """Validate the Data engineer's metadata contract (tokenizer hash, vocab, BOS)."""
    path = Path(data_dir) / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing Italian metadata: {path}")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if "format_version" not in meta:
        raise ValueError(f"{path} lacks format_version")
    if meta.get("tokenizer_sha256") != TOKENIZER_SHA256 or table.sha256 != TOKENIZER_SHA256:
        raise ValueError("Italian data was not tokenized with the frozen course tokenizer "
                         f"(metadata tokenizer_sha256={meta.get('tokenizer_sha256')})")
    if int(meta.get("vocab_size", -1)) != VOCAB_SIZE:
        raise ValueError(f"Italian metadata vocab_size must be {VOCAB_SIZE}")
    if int(meta.get("bos_token_id", -1)) != table.bos_id:
        raise ValueError(f"Italian metadata bos_token_id must be {table.bos_id}")
    if not isinstance(meta.get("splits"), dict):
        raise ValueError(f"{path} lacks a splits table")
    return meta


def open_italian_split(data_dir: Path, meta: dict[str, Any], split: str,
                       table: TokenByteTable) -> tuple[Path, dict[str, Any]]:
    """Check one split's file size, SHA256 and leading BOS against the metadata."""
    info = meta["splits"].get(split)
    if not info:
        raise ValueError(f"Italian metadata has no '{split}' split")
    path = Path(data_dir) / info["file"]
    if not path.exists():
        raise FileNotFoundError(f"Missing Italian {split} file: {path}")
    tokens = int(info["tokens"])
    if path.stat().st_size != tokens * 2:
        raise ValueError(f"Italian {split} size mismatch: metadata {tokens:,} tokens, "
                         f"file {path.stat().st_size // 2:,}")
    actual = sha256_file(path)
    if actual != info.get("sha256"):
        raise ValueError(f"Italian {split} SHA256 mismatch: metadata {info.get('sha256')}, file {actual}")
    first = np.memmap(path, dtype=np.uint16, mode="r", shape=(1,))
    if int(first[0]) != table.bos_id:
        raise ValueError(f"Italian {split} stream must start with BOS (documents are [BOS] + tokens)")
    del first
    return path, {"split": split, "path": str(path), "tokens": tokens, "sha256": actual,
                  "documents": info.get("documents"), "utf8_bytes": info.get("utf8_bytes")}


def open_replay_source(data_dir: Path, filename: str, expected_sha256: str | None) -> dict[str, Any]:
    path = Path(data_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing English replay file: {path}")
    meta_path = Path(data_dir) / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        declared = meta.get("files", {}).get(filename)
        if declared is not None and int(declared) * 2 != path.stat().st_size:
            raise ValueError(f"{path} size does not match metadata ({declared:,} tokens)")
        tok_sha = meta.get("tokenizer", {}).get("sha256")
        if tok_sha is not None and tok_sha != TOKENIZER_SHA256:
            raise ValueError("English replay data uses a different tokenizer")
    if expected_sha256 is None:
        raise ValueError("No expected SHA256 for the English replay file; pass --replay-sha256")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"English replay SHA256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    return {"path": str(path), "tokens": path.stat().st_size // 2, "sha256": actual}


def verify_english_validation(path: Path) -> dict[str, Any]:
    path = Path(path)
    if path.stat().st_size != EN_VAL_TOKENS * 2:
        raise ValueError(f"English validation must have {EN_VAL_TOKENS:,} tokens: {path}")
    actual = sha256_file(path)
    if actual != EN_VAL_SHA256:
        raise ValueError(f"English validation SHA256 mismatch for {path}: {actual}")
    return {"path": str(path), "tokens": EN_VAL_TOKENS, "sha256": actual}


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def load_trusted_checkpoint(path: Path) -> dict[str, Any]:
    # Only instructor or self-produced checkpoints: full training states use pickle.
    return torch.load(path, map_location="cpu", weights_only=False)


def lineage_of(payload: dict[str, Any], path: Path, sha256: str) -> dict[str, Any]:
    """Inherited token count of a checkpoint used as weights-only initialisation."""
    completed = int(payload["step"]) + 1
    if "adaptation" in payload:
        previous = payload["adaptation"]
        inherited = int(previous["inherited_tokens"]) + int(previous["adaptation_tokens"])
        kind = payload.get("format", "adaptation")
    else:
        inherited = completed * int(payload["schedule"]["tokens_per_step"])
        kind = "course-full-checkpoint"
    return {"init_checkpoint": str(path), "init_checkpoint_sha256": sha256,
            "init_checkpoint_kind": kind, "init_completed_updates": completed,
            "inherited_tokens": inherited}


def build_model(model_config: dict[str, Any], args) -> tuple[MiniPLE, MiniPLEConfig]:
    cfg = MiniPLEConfig.from_checkpoint(dict(model_config))
    if cfg.vocab_size != VOCAB_SIZE or cfg.max_seq_len != args.seq_len:
        raise ValueError(f"Checkpoint vocabulary/context ({cfg.vocab_size}/{cfg.max_seq_len}) "
                         f"must be {VOCAB_SIZE}/{args.seq_len}")
    cfg.attn_backend = args.attn
    cfg.loss_backend = args.loss_backend
    cfg.gradient_checkpointing = args.grad_checkpointing
    cfg.ce_chunk_size = args.ce_chunk_size
    return MiniPLE(cfg), cfg


def load_init_weights(path: Path, args) -> tuple[MiniPLE, MiniPLEConfig, dict[str, Any]]:
    """Weights-only initialisation: strict model load; optimizer/RNG/loader state ignored."""
    sha = sha256_file(path)
    payload = load_trusted_checkpoint(path)
    if "model" not in payload or "model_config" not in payload:
        raise ValueError(f"{path} has no model weights/config")
    model, cfg = build_model(payload["model_config"], args)
    model.load_state_dict(payload["model"], strict=True)
    lineage = lineage_of(payload, path, sha)
    del payload
    return model, cfg, lineage


def rng_state(device: torch.device) -> dict[str, Any]:
    state = {"torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
             "python_rng": random.getstate()}
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["torch_rng"].cpu())
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    if device.type == "cuda" and "cuda_rng" in state:
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def adaptation_record(lineage, mixture: ReplayMixture, completed: int, schedule) -> dict[str, Any]:
    consumed = mixture.consumed_tokens()
    return {**lineage, "adaptation_tokens": sum(consumed.values()),
            "adaptation_updates": completed, "tokens_by_source": consumed,
            "replay_share": schedule["replay_share"]}


def save_snapshot(path: Path, raw_model: MiniPLE, completed: int, schedule, lineage,
                  mixture: ReplayMixture) -> None:
    """Model-only FP32 snapshot, loadable by scripts/evaluate_loss.py and evaluate.py.

    ``step`` follows the course convention (completed updates - 1) and
    ``schedule.tokens_per_step`` is present, so course evaluators report
    adaptation tokens as their ``training_tokens``.
    """
    _atomic_save({
        "format": SNAPSHOT_FORMAT, "model": raw_model.state_dict(),
        "model_config": asdict(raw_model.cfg), "step": completed - 1,
        "schedule": {"tokens_per_step": schedule["tokens_per_step"],
                     "total_steps": schedule["total_steps"]},
        "adaptation": adaptation_record(lineage, mixture, completed, schedule),
    }, path)


def save_full(path: Path, raw_model, optimizer, scaler, completed: int, schedule, args,
              lineage, mixture: ReplayMixture, sources, device, counters) -> None:
    _atomic_save({
        "format": FULL_FORMAT, "model": raw_model.state_dict(),
        "model_config": asdict(raw_model.cfg), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(), "step": completed - 1, "schedule": schedule,
        "args": _jsonable_args(args), "mixture": mixture.state_dict(), "sources": sources,
        "adaptation": adaptation_record(lineage, mixture, completed, schedule),
        "counters": counters, **rng_state(device),
    }, path)


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------

def _jsonable_args(args) -> dict[str, Any]:
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def git_revision() -> dict[str, Any]:
    def run(*cmd):
        try:
            out = subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True, timeout=20)
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def environment_info(device: torch.device) -> dict[str, Any]:
    packages = {}
    for name in ("torch", "numpy", "tokenizers", "flash-attn", "flash_attn", "liger-kernel",
                 "liger_kernel", "triton"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "packages": packages, "torch_threads": torch.get_num_threads(),
            "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                                                   "TORCHINDUCTOR_COMPILE_THREADS")}}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu"] = {"name": props.name, "uuid": str(getattr(props, "uuid", "")),
                       "total_memory_bytes": props.total_memory}
    return info


def code_hashes() -> dict[str, str]:
    return {name: sha256_file(ROOT / name) for name in CODE_FILES if (ROOT / name).exists()}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def run_validation(raw_model: MiniPLE, it_dev_tokens: np.ndarray, en_loader: MemmapTokenLoader,
                   args, device, dtype, table: TokenByteTable) -> dict[str, Any]:
    """Italian dev (CE, BPB) and frozen English L2 CE; changes no model/loader/RNG state."""
    italian = score_rows(raw_model, it_dev_tokens, args.it_dev_rows, args.seq_len,
                         args.micro_batch, device, dtype, table)
    # The course routine (train.evaluate): full vocabulary, rows from position 0,
    # loader state restored afterwards.
    en_ce = evaluate(raw_model, en_loader, args.en_val_sequences, device, dtype)
    return {
        "it_dev_ce": italian["ce"], "it_dev_perplexity": italian["perplexity"],
        "it_dev_bpb": italian["bpb"], "it_dev_rows": italian["rows"],
        "it_dev_targets": italian["targets"], "it_dev_utf8_bytes": italian["utf8_bytes"],
        "it_dev_special_targets": italian["special_targets"],
        "en_l2_ce": en_ce, "en_l2_perplexity": math.exp(min(en_ce, 50.0)),
        "en_l2_sequences": args.en_val_sequences, "full_vocabulary": True,
    }


# ---------------------------------------------------------------------------
# Command line and training loop
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="MiniPLE continued pretraining with English replay")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--init-from", type=Path, default=None,
                   help="Course or adaptation checkpoint; MODEL WEIGHTS ONLY are loaded")
    p.add_argument("--resume", type=Path, default=None,
                   help="Resume an interrupted run of THIS script from its full checkpoint")
    p.add_argument("--preflight-only", action="store_true",
                   help="Validate data, hashes, plan and init checkpoint on CPU, then exit")

    p.add_argument("--it-data-dir", type=Path, default=Path("data/italian_fw2"))
    p.add_argument("--replay-data-dir", type=Path, default=Path("data/ultrafineweb_3b"))
    p.add_argument("--replay-file", default="decay_l2.bin")
    p.add_argument("--replay-sha256", default=None,
                   help="Expected replay SHA256 (default: canonical value in baselines/3b/data.sha256)")
    p.add_argument("--replay-share", type=float, required=True,
                   help="Exact English share of consumed tokens (0.0 = R0, 0.2 = R20)")
    p.add_argument("--en-val-file", type=Path, default=Path("baselines/validation/val_l2.bin"))
    p.add_argument("--tokenizer", type=Path, default=Path("baselines/validation/tokenizer.json"))

    p.add_argument("--adapt-tokens", type=int, required=True)
    p.add_argument("--warmup-fraction", type=float, default=0.02)
    p.add_argument("--lr-mult", type=float, default=1.0,
                   help="Peak LR multiplier relative to the course peaks (AdamW 6e-4, Muon 8e-4)")
    p.add_argument("--lr", type=float, default=COURSE_ADAMW_LR, help="Base AdamW peak before --lr-mult")
    p.add_argument("--muon-lr", type=float, default=COURSE_MUON_LR, help="Base Muon peak before --lr-mult")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)

    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-at-start", action=argparse.BooleanOptionalAction, default=True,
                   help="Validate the initial weights before the first update (fresh runs only)")
    p.add_argument("--it-dev-rows", type=int, default=128)
    p.add_argument("--en-val-sequences", type=int, default=128)
    p.add_argument("--save-interval", type=int, default=1000,
                   help="Overwrite the full resumable latest.pt every N updates (0 disables)")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--stop-after-updates", type=int, default=0,
                   help="Save latest.pt and stop after N updates in this process (0 = run to the end)")

    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument("--loss-backend", choices=["auto", "torch", "liger", "chunked"], default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", choices=["default", "max-autotune", "max-autotune-no-cudagraphs"],
                   default="max-autotune-no-cudagraphs")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args(argv)


class RunLog:
    """Print and append to <out_dir>/train.log."""

    def __init__(self, path: Path | None):
        self.path = path

    def __call__(self, message: str) -> None:
        print(message, flush=True)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(message + "\n")


def acquire_lock(out_dir: Path):
    """Advisory exclusive lock on <out_dir>/adapt.lock (POSIX; released on exit)."""
    try:
        import fcntl
    except ImportError:
        return None
    handle = (out_dir / "adapt.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(f"Another process owns {out_dir}")
    return handle


def main(argv=None) -> dict[str, Any]:
    process_start = time.monotonic()
    args = parse_args(argv)
    for name in ("micro_batch", "grad_accum", "seq_len", "it_dev_rows", "en_val_sequences",
                 "log_interval", "ce_chunk_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.eval_interval < 0 or args.save_interval < 0 or args.stop_after_updates < 0:
        raise ValueError("--eval-interval, --save-interval and --stop-after-updates must be >= 0")
    if args.lr_mult <= 0:
        raise ValueError("--lr-mult must be positive")
    if args.resume is None and args.init_from is None:
        raise ValueError("A fresh adaptation run needs --init-from (weights-only initialisation)")

    resume_payload = None
    if args.resume is not None:
        resume_payload = load_trusted_checkpoint(args.resume)
        if resume_payload.get("format") != FULL_FORMAT:
            raise ValueError(
                f"{args.resume} is not a full checkpoint written by adapt.py. A course checkpoint "
                "(e.g. baselines/50b/final_l3_mix.pt) is a weights-only starting point: pass it "
                "as --init-from to start a fresh adaptation stage, never as --resume.")

    log = RunLog(None)
    lock = None
    if not args.preflight_only:
        if args.resume is None and any((args.out_dir / n).exists()
                                       for n in ("metrics.jsonl", "latest.pt", "final.pt")):
            raise FileExistsError(f"{args.out_dir} already contains an adaptation run; use a fresh "
                                  "--out-dir or --resume <out-dir>/latest.pt")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        lock = acquire_lock(args.out_dir)
        log = RunLog(args.out_dir / "train.log")
    try:
        return _run(args, resume_payload, log, process_start)
    finally:
        if lock is not None:
            lock.close()


def _run(args, resume_payload, log: RunLog, process_start: float) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    # --- Plan, provenance and data checks (all before any GPU work) ---
    schedule = plan_schedule(args.adapt_tokens, args.micro_batch, args.grad_accum, args.seq_len,
                             args.replay_share, args.warmup_fraction)
    schedule.update(adamw_peak_lr=args.lr * args.lr_mult, muon_peak_lr=args.muon_lr * args.lr_mult,
                    lr_mult=args.lr_mult, dtype=str(dtype), training_loss="full-vocabulary next-token CE")
    table = TokenByteTable(args.tokenizer)
    it_meta = load_italian_metadata(args.it_data_dir, table)
    it_train_path, it_train_info = open_italian_split(args.it_data_dir, it_meta, "train", table)
    it_dev_path, it_dev_info = open_italian_split(args.it_data_dir, it_meta, "dev", table)
    sources: dict[str, Any] = {
        "tokenizer": {"path": str(args.tokenizer), "sha256": table.sha256},
        "italian_metadata": {"path": str(args.it_data_dir / "metadata.json"),
                             "sha256": sha256_file(args.it_data_dir / "metadata.json"),
                             "format_version": it_meta.get("format_version"),
                             "source": it_meta.get("source"), "seed": it_meta.get("seed")},
        "italian_train": it_train_info, "italian_dev": it_dev_info,
        "english_validation": verify_english_validation(args.en_val_file),
    }
    if schedule["replay_rows_per_update"]:
        expected = args.replay_sha256 or canonical_replay_sha256(args.replay_file)
        sources["english_replay"] = open_replay_source(args.replay_data_dir, args.replay_file, expected)
    need = schedule["required_file_tokens"]
    if need["italian"] > it_train_info["tokens"]:
        raise StreamExhausted(f"Italian train has {it_train_info['tokens']:,} tokens; the budget needs "
                              f"{need['italian']:,}. Reduce --adapt-tokens or prepare more data.")
    if need["english_replay"] and need["english_replay"] > sources["english_replay"]["tokens"]:
        raise StreamExhausted(f"English replay has {sources['english_replay']['tokens']:,} tokens; "
                              f"the budget needs {need['english_replay']:,}.")
    if args.it_dev_rows * args.seq_len + 1 > it_dev_info["tokens"]:
        raise ValueError("Italian dev split is too short for --it-dev-rows")
    if args.en_val_sequences * args.seq_len + 1 > EN_VAL_TOKENS:
        raise ValueError("English validation is too short for --en-val-sequences")
    schedule["en_l2_course_protocol"] = (args.en_val_sequences == 128 and args.seq_len == 2048
                                         and sources["english_validation"]["sha256"] == VALIDATION_SHA256)

    # --- Model: weights-only initialisation, or full resume of our own run ---
    if resume_payload is not None:
        raw_model, cfg = build_model(resume_payload["model_config"], args)
        raw_model.load_state_dict(resume_payload["model"], strict=True)
        lineage = {k: resume_payload["adaptation"][k] for k in (
            "init_checkpoint", "init_checkpoint_sha256", "init_checkpoint_kind",
            "init_completed_updates", "inherited_tokens")}
        if args.init_from is not None and sha256_file(args.init_from) != lineage["init_checkpoint_sha256"]:
            raise ValueError("--init-from differs from the checkpoint this run was initialised from")
    else:
        raw_model, cfg, lineage = load_init_weights(args.init_from, args)
    log(f"init: {lineage['init_checkpoint']} sha256={lineage['init_checkpoint_sha256']} "
        f"inherited_tokens={lineage['inherited_tokens']:,} (weights only)")
    log(f"plan: {schedule['total_steps']:,} updates x {schedule['tokens_per_step']:,} = "
        f"{schedule['total_scheduled_tokens']:,} tokens (requested {args.adapt_tokens:,}); "
        f"warmup {schedule['warmup_steps']} updates; replay {schedule['replay_rows_per_update']}/"
        f"{schedule['rows_per_update']} rows per update = {schedule['replay_share']}")
    if args.preflight_only:
        log("preflight passed: tokenizer, Italian splits, English replay/validation, plan and "
            "init weights verified")
        return {"schedule": schedule, "sources": sources, "lineage": lineage}

    raw_model.to(device)
    opt_args = SimpleNamespace(lr=args.lr * args.lr_mult, muon_lr=args.muon_lr * args.lr_mult,
                               weight_decay=args.weight_decay, beta1=args.beta1, beta2=args.beta2,
                               muon_momentum=args.muon_momentum, muon_ns_steps=args.muon_ns_steps,
                               compile=args.compile)
    optimizer = make_optimizer(raw_model, opt_args, device)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type in {"cuda", "mps"}
                                                         and dtype == torch.float16))
    italian = TokenStream(it_train_path, "italian", args.seq_len)
    english = (TokenStream(Path(sources["english_replay"]["path"]), "english_replay", args.seq_len)
               if schedule["replay_rows_per_update"] else None)
    mixture = ReplayMixture(italian, english, args.micro_batch, args.grad_accum,
                            schedule["replay_rows_per_update"])
    it_dev_tokens = np.memmap(it_dev_path, dtype=np.uint16, mode="r", shape=(it_dev_info["tokens"],))
    en_loader = MemmapTokenLoader(args.en_val_file, args.micro_batch, args.seq_len, device, args.seed + 50)

    counters = {"eval_seconds": 0.0, "checkpoint_seconds": 0.0, "peak_allocated_bytes": 0,
                "peak_reserved_bytes": 0}
    start_step = 0
    if resume_payload is not None:
        old = resume_payload["schedule"]
        for key in ("micro_batch", "grad_accum", "seq_len", "tokens_per_step", "total_steps",
                    "warmup_steps", "replay_share", "replay_rows_per_update", "adamw_peak_lr",
                    "muon_peak_lr", "dtype"):
            if old.get(key) != schedule[key]:
                raise ValueError(f"Resume schedule mismatch for {key}: checkpoint={old.get(key)}, "
                                 f"current={schedule[key]}")
        for name, info in resume_payload["sources"].items():
            if name in sources and info.get("sha256") != sources[name].get("sha256"):
                raise ValueError(f"Resume data mismatch for {name}: SHA256 differs from the checkpoint")
        for key in ("weight_decay", "beta1", "beta2", "grad_clip", "muon_momentum", "muon_ns_steps"):
            if resume_payload["args"].get(key) != getattr(args, key):
                raise ValueError(f"Resume optimizer mismatch for {key}")
        optimizer.load_state_dict(resume_payload["optimizer"])
        scaler.load_state_dict(resume_payload["scaler"])
        mixture.load_state_dict(resume_payload["mixture"])
        restore_rng_state(resume_payload, device)
        counters.update(resume_payload.get("counters", {}))
        start_step = int(resume_payload["step"]) + 1
        del resume_payload
        expected_positions = {
            "italian": start_step * schedule["italian_rows_per_update"] * args.seq_len,
            "english_replay": start_step * schedule["replay_rows_per_update"] * args.seq_len}
        if mixture.consumed_tokens() != expected_positions:
            raise ValueError("Checkpoint stream positions do not match its update count")
        log(f"resumed {args.resume} at update {start_step}")
    total_steps = schedule["total_steps"]
    if start_step >= total_steps:
        raise ValueError("Checkpoint is already at the final update")

    model = raw_model
    if args.compile:
        log(f"compiling model with torch.compile(mode={args.compile_mode!r})")
        model = compile_training_model(raw_model, args.compile_mode)

    log_metrics(args.out_dir, "start", step=start_step, total_steps=total_steps,
                resume=str(args.resume) if args.resume else None,
                args=_jsonable_args(args), model_config=asdict(cfg), schedule=schedule,
                sources=sources, lineage=lineage, code_sha256=code_hashes(), git=git_revision(),
                environment=environment_info(device),
                parameters=sum(p.numel() for p in raw_model.parameters()),
                trainable_parameters=raw_model.num_parameters(),
                tokens_by_source=mixture.consumed_tokens())
    log(f"device {device}; dtype {dtype}; parameters {raw_model.num_parameters():,}")

    def track_memory():
        if device.type == "cuda":
            counters["peak_allocated_bytes"] = max(counters["peak_allocated_bytes"],
                                                   torch.cuda.max_memory_allocated())
            counters["peak_reserved_bytes"] = max(counters["peak_reserved_bytes"],
                                                  torch.cuda.max_memory_reserved())

    def validate_and_log(completed: int):
        began = time.perf_counter()
        result = run_validation(raw_model, it_dev_tokens, en_loader, args, device, dtype, table)
        counters["eval_seconds"] += time.perf_counter() - began
        consumed = mixture.consumed_tokens()
        log(f"  validation @ {completed}: it_dev CE {result['it_dev_ce']:.4f} | "
            f"BPB {result['it_dev_bpb']:.4f} | en_l2 CE {result['en_l2_ce']:.4f}")
        return result, consumed

    if start_step == 0 and args.eval_at_start:
        result, consumed = validate_and_log(0)
        log_metrics(args.out_dir, "validation", step=0, tokens=0, tokens_by_source=consumed,
                    initial_weights=True, **result)

    raw_model.train()
    optimizer.zero_grad(set_to_none=True)
    tokens_per_step = schedule["tokens_per_step"]
    recent_loss = torch.zeros((), device=device, dtype=torch.float32)
    recent_steps = 0
    window_tokens = 0
    window_start = time.perf_counter()
    training_start = time.monotonic()
    run_updates = 0
    for step in range(start_step, total_steps):
        lr_factor = adaptation_lr_factor(step, total_steps, schedule["warmup_steps"])
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_factor
        optimizer.record_diagnostics = (step + 1) % args.log_interval == 0 or step == start_step

        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        for micro in range(args.grad_accum):
            x, y = mixture.next_microbatch(micro, device)
            with autocast_context(device, dtype):
                loss = model(x, y) / args.grad_accum
            loss_accum.add_(loss.detach().float())
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), args.grad_clip, foreach=(device.type == "cuda"),
            error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        recent_loss.add_(loss_accum)
        recent_steps += 1
        window_tokens += tokens_per_step
        run_updates += 1
        completed = step + 1
        consumed = mixture.consumed_tokens()

        if completed % args.log_interval == 0 or step == start_step:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - window_start
            avg_loss = float((recent_loss / max(1, recent_steps)).item())
            track_memory()
            mem = ""
            if device.type == "cuda":
                mem = f" | peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
                torch.cuda.reset_peak_memory_stats()
            log(f"step {completed:6d}/{total_steps} | tokens {completed * tokens_per_step / 1e6:8.2f}M "
                f"(it {consumed['italian']:,} / en {consumed['english_replay']:,}) | loss {avg_loss:.4f} | "
                f"lr x{lr_factor:.4f} | grad {float(grad_norm):.2f} | "
                f"{window_tokens / max(elapsed, 1e-9):,.0f} tok/s{mem}")
            log_metrics(args.out_dir, "train", step=completed, tokens=completed * tokens_per_step,
                        tokens_by_source=consumed, loss=avg_loss, averaged_steps=recent_steps,
                        lr_factor=lr_factor, lr=optimizer.param_groups[1]["lr"],
                        muon_lr=optimizer.param_groups[0]["lr"], grad_norm=float(grad_norm),
                        tokens_per_second=window_tokens / max(elapsed, 1e-9),
                        **optimizer.diagnostics())
            recent_loss.zero_()
            recent_steps = 0
            window_tokens = 0
            window_start = time.perf_counter()

        if (args.eval_interval > 0 and completed % args.eval_interval == 0) or completed == total_steps:
            result, consumed = validate_and_log(completed)
            snapshot = args.out_dir / "snapshots" / f"step_{completed:06d}.pt"
            began = time.perf_counter()
            save_snapshot(snapshot, raw_model, completed, schedule, lineage, mixture)
            counters["checkpoint_seconds"] += time.perf_counter() - began
            log_metrics(args.out_dir, "validation", step=completed, tokens=completed * tokens_per_step,
                        tokens_by_source=consumed, snapshot=str(snapshot), **result)

        stopping = (args.stop_after_updates and run_updates >= args.stop_after_updates
                    and completed < total_steps)
        if completed < total_steps and (stopping or (args.save_interval > 0
                                                     and completed % args.save_interval == 0)):
            began = time.perf_counter()
            track_memory()
            latest = args.out_dir / "latest.pt"
            save_full(latest, raw_model, optimizer, scaler, completed, schedule, args, lineage,
                      mixture, sources, device, counters)
            counters["checkpoint_seconds"] += time.perf_counter() - began
            log_metrics(args.out_dir, "checkpoint", step=completed, tokens=completed * tokens_per_step,
                        tokens_by_source=consumed, checkpoint=str(latest), kind="full")
        if stopping:
            log_metrics(args.out_dir, "stopped", step=completed, tokens=completed * tokens_per_step,
                        tokens_by_source=consumed, checkpoint=str(args.out_dir / "latest.pt"),
                        reason="--stop-after-updates")
            log(f"stopped after {run_updates} updates; resume with --resume {args.out_dir / 'latest.pt'}")
            return {"stopped_at": completed}

    if device.type == "cuda":
        torch.cuda.synchronize()
    track_memory()
    training_seconds = time.monotonic() - training_start
    final = args.out_dir / "final.pt"
    began = time.perf_counter()
    save_full(final, raw_model, optimizer, scaler, total_steps, schedule, args, lineage, mixture,
              sources, device, counters)
    counters["checkpoint_seconds"] += time.perf_counter() - began
    consumed = mixture.consumed_tokens()
    if consumed["italian"] + consumed["english_replay"] != schedule["total_scheduled_tokens"]:
        raise RuntimeError("Consumed tokens do not match the schedule")  # defensive invariant
    log_metrics(args.out_dir, "complete", step=total_steps, tokens=schedule["total_scheduled_tokens"],
                tokens_by_source=consumed, inherited_tokens=lineage["inherited_tokens"],
                checkpoint=str(final), process_seconds=time.monotonic() - process_start,
                training_loop_seconds_this_process=training_seconds, **counters)
    log(f"saved {final}; consumed {consumed}")
    return {"final": str(final), "tokens_by_source": consumed}


if __name__ == "__main__":
    try:
        main()
    except (StreamExhausted, ValueError, FileExistsError, FileNotFoundError) as error:
        print(f"adapt.py: error: {error}", file=sys.stderr)
        sys.exit(1)
