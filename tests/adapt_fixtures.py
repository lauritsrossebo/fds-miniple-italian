"""Synthetic fixtures for the adaptation tests: tiny models, temporary .bin streams.

Nothing is downloaded. The frozen course tokenizer bundled in baselines/validation
is used for byte counts; token streams are random ids in the course vocabulary.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from model import MiniPLE, MiniPLEConfig  # noqa: E402
from train import make_optimizer, save_checkpoint  # noqa: E402
from validation_reference import TOKENIZER_SHA256  # noqa: E402

TOKENIZER = ROOT / "baselines/validation/tokenizer.json"
BOS = 32759
SEQ_LEN = 16


def tiny_config(seq_len: int = SEQ_LEN) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=32_768, max_seq_len=seq_len, n_layers=2, d_model=16, d_ff=32,
        n_heads=2, n_kv_heads=1, head_dim=8, local_window=4, attention_pattern="GL",
        ple_dim=4, attn_backend="sdpa", loss_backend="chunked")


def tiny_model(seed: int = 0, seq_len: int = SEQ_LEN) -> MiniPLE:
    torch.manual_seed(seed)
    model = MiniPLE(tiny_config(seq_len))
    with torch.no_grad():  # move away from the zero-initialised residual projections
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_stream(path: Path, tokens: np.ndarray) -> str:
    data = np.asarray(tokens, dtype="<u2").tobytes()
    path.write_bytes(data)
    return sha256_bytes(data)


def documents(rng: np.random.Generator, total: int, low: int = 0, high: int = BOS) -> np.ndarray:
    """[BOS] + random ids, repeated until exactly ``total`` tokens."""
    out = []
    size = 0
    while size < total:
        n = int(rng.integers(5, 40))
        doc = np.concatenate(([BOS], rng.integers(low, high, n)))
        out.append(doc)
        size += len(doc)
    return np.concatenate(out)[:total].astype(np.uint16)


def write_course_checkpoint(path: Path, model: MiniPLE, step: int = 9, tokens_per_step: int = 320) -> None:
    """A full course-format checkpoint (model + used optimizer + RNG + loader state)."""
    args = type("A", (), dict(lr=6e-4, muon_lr=8e-4, weight_decay=0.1, beta1=0.9, beta2=0.95,
                              muon_momentum=0.95, muon_ns_steps=5, compile=False))()
    optimizer = make_optimizer(model, args, torch.device("cpu"))
    x = torch.randint(0, 32_768, (2, model.cfg.max_seq_len))
    model(x, x).backward()
    optimizer.step()  # non-empty optimizer state that must NOT be inherited
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    save_checkpoint(path, model, optimizer, step, {"stage1": {"pos": 123}}, args,
                    {"tokens_per_step": tokens_per_step, "total_steps": step + 1}, scaler)


def write_italian_dir(root: Path, train: int = 4000, dev: int = 600, test: int = 600,
                      seed: int = 1) -> Path:
    from adapt import TokenByteTable

    table = TokenByteTable(TOKENIZER)
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, total in (("train", train), ("dev", dev), ("test", test)):
        tokens = documents(rng, total, high=20_000)
        name = f"{split}_it.bin"
        sha = write_stream(root / name, tokens)
        splits[split] = {"file": name, "tokens": int(total),
                         "documents": int((tokens == BOS).sum()),
                         "utf8_bytes": table.byte_count(tokens), "sha256": sha}
    meta = {"format_version": 1, "tokenizer_sha256": TOKENIZER_SHA256, "bos_token_id": BOS,
            "vocab_size": 32_768, "seed": seed,
            "source": {"dataset": "synthetic", "config": "test", "revision": "none", "files": []},
            "splits": splits}
    (root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def write_replay_dir(root: Path, tokens: int = 3000, seed: int = 2) -> tuple[Path, str]:
    root.mkdir(parents=True, exist_ok=True)
    # English ids live in a disjoint id range so tests can tell the sources apart.
    stream = documents(np.random.default_rng(seed), tokens, low=20_000, high=30_000)
    sha = write_stream(root / "decay_l2.bin", stream)
    (root / "metadata.json").write_text(json.dumps({
        "files": {"decay_l2.bin": tokens}, "tokenizer": {"sha256": TOKENIZER_SHA256}}))
    return root, sha


def write_english_val(path: Path, tokens: int = 200, seed: int = 3) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_stream(path, documents(np.random.default_rng(seed), tokens))


class TinyRun:
    """Temporary inputs for an in-process adapt.main() run on a tiny model.

    micro-batch 5 x grad-accum 2 x seq 16 = 160 tokens per update; replay 0.2 = 2 of 10 rows.
    """

    def __init__(self, root: Path, updates: int = 8):
        import adapt

        self.adapt = adapt
        self.root = root
        self.updates = updates
        self.init = root / "base.pt"
        write_course_checkpoint(self.init, tiny_model())
        self.it_dir = write_italian_dir(root / "italian")
        self.replay_dir, self.replay_sha = write_replay_dir(root / "replay")
        self.en_val = root / "en_val" / "val_l2.bin"
        self.en_val_sha = write_english_val(self.en_val)
        self.en_val_tokens = self.en_val.stat().st_size // 2

    def argv(self, out_dir: Path, *extra: str, share: str = "0.2", init: bool = True) -> list[str]:
        argv = ["--out-dir", str(out_dir), "--it-data-dir", str(self.it_dir),
                "--replay-data-dir", str(self.replay_dir), "--replay-sha256", self.replay_sha,
                "--replay-share", share, "--en-val-file", str(self.en_val),
                "--tokenizer", str(TOKENIZER), "--adapt-tokens", str(self.updates * 160 + 50),
                "--warmup-fraction", "0.25", "--micro-batch", "5", "--grad-accum", "2",
                "--seq-len", str(SEQ_LEN), "--eval-interval", "4", "--it-dev-rows", "4",
                "--en-val-sequences", "4", "--save-interval", "3", "--log-interval", "1",
                "--attn", "sdpa", "--loss-backend", "chunked", "--device", "cpu", "--dtype", "fp32"]
        if init:
            argv += ["--init-from", str(self.init)]
        return argv + list(extra)

    def english_validation_patch(self):
        """Substitute the synthetic English validation for the frozen 5M-token stream."""
        import contextlib
        from unittest.mock import patch

        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(self.adapt, "EN_VAL_SHA256", self.en_val_sha))
        stack.enter_context(patch.object(self.adapt, "EN_VAL_TOKENS", self.en_val_tokens))
        return stack

    def main(self, out_dir: Path, *extra: str, **kwargs):
        with self.english_validation_patch():
            return self.adapt.main(self.argv(out_dir, *extra, **kwargs))


def read_metrics(out_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
