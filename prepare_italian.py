"""Prepare the Track F Italian corpus: pinned FineWeb2 ``ita_Latn`` in the course token format.

Output (default ``data/italian_fw2/``)::

    train_it.bin, dev_it.bin, test_it.bin   flat little-endian uint16 token streams
    {split}_it.docs.tsv                      per-document index (offset, tokens, bytes, source id)
    tokenizer.json                           copy of the frozen course tokenizer
    metadata.json                            provenance, counts, hashes, dedup statistics

Every document is ``[BOS] + tokens`` of the unmodified source text, exactly as in
``prepare_data.py``. Unlike the course packer, files contain *whole* documents only
(the last document is never truncated), so ``utf8_bytes`` is exact and bits per byte
can be computed from the token losses. Documents never cross files.

Sources and splits (see ``project/data/ITALIAN_DATA.md``):

* ``dev`` and ``test`` come from FineWeb2's own held-out ``test`` parquet for
  ``ita_Latn`` (seeded document permutation; dev is filled first, then test).
* ``train`` comes from row groups sampled across *all* FineWeb2 ``train`` shards,
  stratified by shard size, then globally shuffled with the seed. Shards are grouped by
  duplicate-cluster size and row groups are sorted by Common Crawl dump, so reading a
  single shard sequentially would give a biased sample.

Cleaning: empty documents and documents containing a literal special-token string of the
tokenizer (e.g. ``<|bos|>``, which would encode to the BOS id) are dropped; exact duplicates (hash of whitespace-collapsed,
NFKC, case-folded text) are removed within and across splits; near duplicates are
removed by hashing normalized long lines (paragraphs): a candidate is dropped if at
least ``--near-dup-threshold`` of its line characters, or of any earlier eval
document's line characters, are shared. Dev and test are checked against all earlier
eval documents; train is checked against dev and test. Removals always hit the later
split (test after dev, train after both), so evaluation documents are never altered.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
import unicodedata
from typing import Iterator, NamedTuple, Sequence

import numpy as np

from tokenizer_utils import BOS_TOKEN, EXPECTED_VOCAB_SIZE, load_fixed_nanochat_tokenizer
from validation_reference import sha256_file, verify_tokenizer_reference

ROOT = Path(__file__).resolve().parent
FORMAT_VERSION = 1
DATASET = "HuggingFaceFW/fineweb-2"
CONFIG = "ita_Latn"
# Resolved with HfApi().dataset_info("HuggingFaceFW/fineweb-2") on 2026-12-08 (v2.1.1, 2025-10-27).
REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
SPLITS = ("train", "dev", "test")
SPLIT_FILES = {name: f"{name}_it.bin" for name in SPLITS}
TEXT_COLUMN = "text"
ID_COLUMN = "id"
# Calibrated on the local sample (project/data/ITALIAN_DATA.md): 9,163,649 deduplicated
# tokens from 8 row groups (~1.15M per 1,000-document row group), so 520 row groups give
# ~20% margin over 500M tokens. Too few only triggers an automatic extra sampling round.
DEFAULT_TRAIN_ROW_GROUPS = 520


class Doc(NamedTuple):
    text: str
    source_id: str


# --------------------------------------------------------------------------- dedup

_WHITESPACE = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\s]+")
_DIGIT = re.compile(r"\d")
_INLINE_SPACE = re.compile(r"[^\S\n]+")


def normalize_text(text: str) -> str:
    """Exact-duplicate normal form: NFKC, case-folded, whitespace runs collapsed."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def exact_key(text: str) -> bytes:
    return hashlib.blake2b(normalize_text(text).encode("utf-8"), digest_size=16).digest()


def line_keys(text: str, min_chars: int) -> dict[bytes, int]:
    """Hashes of normalized lines with at least ``min_chars`` characters -> line length.

    Lines are trafilatura paragraphs in FineWeb2. Normalization removes case,
    punctuation/symbols and digit values so trivial edits still match.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = _DIGIT.sub("0", _NON_WORD.sub("", normalized))
    keys: dict[bytes, int] = {}
    for line in normalized.split("\n"):
        line = _INLINE_SPACE.sub(" ", line).strip()
        if len(line) >= min_chars:
            keys[hashlib.blake2b(line.encode("utf-8"), digest_size=8).digest()] = len(line)
    return keys


class NearDupIndex:
    """Line-hash index of reference documents for a cheap cross-split near-duplicate test."""

    def __init__(self, min_line_chars: int, threshold: float):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("near-duplicate threshold must be in (0, 1]")
        self.min_line_chars = min_line_chars
        self.threshold = threshold
        self.lines: dict[bytes, list[int]] = {}
        self.reference_chars: list[int] = []

    def __len__(self) -> int:
        return len(self.reference_chars)

    def add(self, text: str) -> None:
        keys = line_keys(text, self.min_line_chars)
        reference = len(self.reference_chars)
        self.reference_chars.append(sum(keys.values()))
        for key in keys:
            self.lines.setdefault(key, []).append(reference)

    def overlap(self, text: str) -> float:
        """Max of (shared share of the candidate) and (shared share of any reference)."""
        keys = line_keys(text, self.min_line_chars)
        total = sum(keys.values())
        if not total or not self.lines:
            return 0.0
        matched = 0
        per_reference: dict[int, int] = {}
        for key, chars in keys.items():
            references = self.lines.get(key)
            if references:
                matched += chars
                for reference in references:
                    per_reference[reference] = per_reference.get(reference, 0) + chars
        coverage = max((chars / self.reference_chars[ref] for ref, chars in per_reference.items()),
                       default=0.0)
        return max(matched / total, coverage)

    def is_near_duplicate(self, text: str) -> bool:
        return self.overlap(text) >= self.threshold


@dataclass
class FilterStats:
    considered: int = 0
    kept: int = 0
    removed_empty: int = 0
    removed_exact_duplicate: int = 0
    removed_near_duplicate: int = 0
    removed_special_token: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass
class Deduplicator:
    near: NearDupIndex
    seen: set[bytes] = field(default_factory=set)
    # Literal special-token strings in web text (e.g. "<|bos|>") are encoded to the special
    # ids even with add_special_tokens=False, which would forge document boundaries.
    special_tokens: tuple[str, ...] = ()

    def reason(self, text: str, key: bytes) -> str | None:
        """Why a document must be dropped, or None to keep it. Does not commit."""
        if not text.strip():
            return "empty"
        if any(token in text for token in self.special_tokens):
            return "special"
        if key in self.seen:
            return "exact"
        if self.near.is_near_duplicate(text):
            return "near"
        return None


def _count(stats: FilterStats, reason: str | None) -> None:
    stats.considered += 1
    if reason is None:
        stats.kept += 1
    elif reason == "empty":
        stats.removed_empty += 1
    elif reason == "exact":
        stats.removed_exact_duplicate += 1
    elif reason == "special":
        stats.removed_special_token += 1
    else:
        stats.removed_near_duplicate += 1


def special_token_strings(tok) -> tuple[str, ...]:
    """Contents of the tokenizer's added/special tokens (the nine nanochat specials)."""
    return tuple(sorted(added.content for added in tok.get_added_tokens_decoder().values()))


# ------------------------------------------------------------------------- packing

class TokenFileWriter:
    """Append whole ``[BOS] + tokens`` documents to a uint16 file and keep exact counts."""

    def __init__(self, path: Path, bos_id: int, vocab_size: int, index: bool = True):
        if not 0 <= bos_id < vocab_size <= 65_536:
            raise ValueError("token ids must fit uint16")
        self.path = path
        self.bos_id = bos_id
        self.vocab_size = vocab_size
        self.temporary = path.with_name(path.name + ".tmp")
        self.stream = open(self.temporary, "xb")
        self.index_path = path.with_name(path.name.replace(".bin", ".docs.tsv")) if index else None
        self.index_temporary = (self.index_path.with_name(self.index_path.name + ".tmp")
                                if index else None)
        self.index_stream = (open(self.index_temporary, "x", encoding="utf-8", newline="\n")
                             if index else None)
        if self.index_stream:
            self.index_stream.write("document\ttoken_offset\ttokens\tutf8_bytes\tcharacters\tsource_id\n")
        self.digest = hashlib.sha256()
        self.bos_tokens = 0
        self.tokens = 0
        self.documents = 0
        self.utf8_bytes = 0
        self.characters = 0

    def add_tokens(self, tokens: np.ndarray, utf8_bytes: int, characters: int, source_id: str) -> None:
        """Append a document that already starts with BOS (used to copy from the train pool)."""
        if tokens.dtype != np.dtype("<u2") or len(tokens) < 1 or int(tokens[0]) != self.bos_id:
            raise ValueError("document must be little-endian uint16 and start with BOS")
        bos_tokens = int(np.count_nonzero(tokens == self.bos_id))
        if bos_tokens != 1:
            raise ValueError(f"document {source_id!r} contains {bos_tokens - 1} BOS token(s) after its start")
        self.bos_tokens += bos_tokens
        data = tokens.tobytes()
        self.stream.write(data)
        self.digest.update(data)
        if self.index_stream:
            self.index_stream.write(f"{self.documents}\t{self.tokens}\t{len(tokens)}\t"
                                    f"{utf8_bytes}\t{characters}\t{source_id}\n")
        self.tokens += len(tokens)
        self.documents += 1
        self.utf8_bytes += utf8_bytes
        self.characters += characters

    def add(self, ids: Sequence[int], text: str, source_id: str) -> int:
        tokens = encode_document(ids, self.bos_id, self.vocab_size)
        self.add_tokens(tokens, len(text.encode("utf-8")), len(text), source_id)
        return len(tokens)

    def close(self) -> dict:
        if self.bos_tokens != self.documents:  # every file: one BOS per document, nothing else
            self.abort()
            raise ValueError(f"{self.path.name}: {self.bos_tokens} BOS tokens for {self.documents} documents")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        os.replace(self.temporary, self.path)
        result = {"file": self.path.name, "tokens": self.tokens, "documents": self.documents,
                  "utf8_bytes": self.utf8_bytes, "characters": self.characters,
                  "sha256": self.digest.hexdigest()}
        if self.index_stream:
            self.index_stream.close()
            os.replace(self.index_temporary, self.index_path)
            result["document_index"] = self.index_path.name
            result["document_index_sha256"] = sha256_file(self.index_path)
        return result

    def abort(self) -> None:
        for stream, path in ((self.stream, self.temporary), (self.index_stream, self.index_temporary)):
            if stream is not None:
                stream.close()
                if path is not None and path.exists():
                    path.unlink()


def encode_document(ids: Sequence[int], bos_id: int, vocab_size: int) -> np.ndarray:
    body = np.asarray(ids, dtype=np.int64)
    if body.size and (body.min() < 0 or body.max() >= vocab_size):
        raise ValueError(f"token id outside [0, {vocab_size})")
    tokens = np.empty(body.size + 1, dtype="<u2")
    tokens[0] = bos_id
    tokens[1:] = body
    return tokens


def _batches(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def fill_split(docs: Sequence[Doc], start: int, writer: TokenFileWriter, target_tokens: int,
               dedup: Deduplicator, stats: FilterStats, tok, encode_batch_size: int) -> int:
    """Write whole documents from ``docs[start:]`` until ``target_tokens`` is reached.

    Returns the position of the first unconsumed document. Kept documents are committed
    to the exact-hash set and the near-duplicate index, so later splits are checked
    against them. Statistics count only documents up to the stopping point.
    """
    position = start
    while writer.tokens < target_tokens:
        if position >= len(docs):
            raise RuntimeError(f"{writer.path.name}: source exhausted at {writer.tokens:,}/"
                               f"{target_tokens:,} tokens")
        batch = docs[position:position + encode_batch_size]
        encodings = tok.encode_batch([doc.text for doc in batch], add_special_tokens=False)
        for doc, encoding in zip(batch, encodings):
            position += 1
            key = exact_key(doc.text)
            reason = dedup.reason(doc.text, key)
            _count(stats, reason)
            if reason is None:
                writer.add(encoding.ids, doc.text, doc.source_id)
                dedup.seen.add(key)
                dedup.near.add(doc.text)
                if writer.tokens >= target_tokens:
                    break
    return position


# -------------------------------------------------------------------------- source

@dataclass
class SourceFile:
    path: str
    size: int
    lfs_sha256: str | None = None


class HubParquetSource:
    """Read the text/id columns of pinned FineWeb2 parquet files row group by row group."""

    def __init__(self, dataset: str, config: str, revision: str, retries: int = 5):
        from huggingface_hub import HfApi, HfFileSystem

        self.dataset, self.config, self.revision, self.retries = dataset, config, revision, retries
        self.api = HfApi()
        self.fs = HfFileSystem()

    def list_files(self, split: str) -> list[SourceFile]:
        entries = self.api.list_repo_tree(self.dataset, repo_type="dataset", revision=self.revision,
                                          path_in_repo=f"data/{self.config}/{split}", recursive=True,
                                          expand=True)
        files = [SourceFile(e.path, int(e.size), getattr(getattr(e, "lfs", None), "sha256", None))
                 for e in entries if e.path.endswith(".parquet")]
        if not files:
            raise RuntimeError(f"No parquet files for {self.dataset}/{self.config}/{split}")
        return sorted(files, key=lambda f: f.path)

    @contextmanager
    def open(self, path: str):
        import pyarrow.parquet as pq

        url = f"datasets/{self.dataset}@{self.revision}/{path}"
        handle = self._retry(lambda: self.fs.open(url, "rb", block_size=1 << 20, cache_type="none"))
        try:
            parquet = self._retry(lambda: pq.ParquetFile(handle, pre_buffer=False))
            yield _ParquetReader(parquet, self._retry)
        finally:
            handle.close()

    def _retry(self, action):
        for attempt in range(self.retries):
            try:
                return action()
            except (OSError, RuntimeError) as exc:  # network errors surface as OSError subclasses
                if attempt == self.retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"  retrying after {type(exc).__name__}: {exc} (wait {wait}s)", flush=True)
                time.sleep(wait)


class _ParquetReader:
    def __init__(self, parquet, retry):
        self.parquet = parquet
        self.retry = retry
        self.num_row_groups = parquet.metadata.num_row_groups

    def read(self, row_group: int) -> list[Doc]:
        table = self.retry(lambda: self.parquet.read_row_group(row_group, columns=[TEXT_COLUMN, ID_COLUMN]))
        return [Doc(text or "", source_id or "") for text, source_id in
                zip(table.column(TEXT_COLUMN).to_pylist(), table.column(ID_COLUMN).to_pylist())]


def read_all_documents(source, files: Sequence[SourceFile]) -> tuple[list[Doc], list[dict]]:
    docs: list[Doc] = []
    provenance = []
    for file in files:
        with source.open(file.path) as reader:
            for row_group in range(reader.num_row_groups):
                docs.extend(reader.read(row_group))
            provenance.append({"path": file.path, "size": file.size, "lfs_sha256": file.lfs_sha256,
                               "num_row_groups": reader.num_row_groups,
                               "row_groups_used": "all"})
    return docs, provenance


# ---------------------------------------------------------------- train sampling

def row_group_quotas(files: Sequence[SourceFile], row_groups: int, seed: int, round_index: int) -> list[int]:
    """Number of row groups to draw per file: proportional to file size, stochastic rounding."""
    total = sum(f.size for f in files)
    rng = np.random.default_rng([seed, 1, round_index])
    quotas = []
    for file in files:
        expected = row_groups * file.size / total
        whole = math.floor(expected)
        quotas.append(whole + int(rng.random() < expected - whole))
    return quotas


def file_row_group_order(num_row_groups: int, seed: int, file_index: int) -> np.ndarray:
    """Fixed seeded order of a file's row groups; sampling rounds consume prefixes of it."""
    return np.random.default_rng([seed, 2, file_index]).permutation(num_row_groups)


class TrainPool:
    """Deduplicated train documents in collection order, stored as BOS-prefixed tokens on disk."""

    def __init__(self, path: Path, bos_id: int, vocab_size: int):
        self.path = path
        self.bos_id = bos_id
        self.vocab_size = vocab_size
        self.stream = open(path, "xb")
        self.offsets: list[int] = []
        self.lengths: list[int] = []
        self.utf8_bytes: list[int] = []
        self.characters: list[int] = []
        self.source_ids: list[str] = []
        self.tokens = 0

    def add(self, ids: Sequence[int], text: str, source_id: str) -> None:
        tokens = encode_document(ids, self.bos_id, self.vocab_size)
        self.stream.write(tokens.tobytes())
        self.offsets.append(self.tokens)
        self.lengths.append(len(tokens))
        self.utf8_bytes.append(len(text.encode("utf-8")))
        self.characters.append(len(text))
        self.source_ids.append(source_id)
        self.tokens += len(tokens)

    def close(self) -> None:
        self.stream.close()


def collect_train_pool(source, files: Sequence[SourceFile], pool: TrainPool, target_tokens: int,
                       row_groups: int, seed: int, dedup: Deduplicator, stats: FilterStats, tok,
                       encode_batch_size: int, max_rounds: int, log=print) -> list[dict]:
    """Sample row groups until the deduplicated pool holds at least ``target_tokens``."""
    used = [0] * len(files)
    chosen: list[list[int]] = [[] for _ in files]
    num_row_groups: dict[int, int] = {}
    request = row_groups
    started = time.perf_counter()
    read = 0
    for round_index in range(max_rounds):
        quotas = row_group_quotas(files, request, seed, round_index)
        log(f"Train sampling round {round_index}: {sum(quotas)} row groups from "
            f"{sum(q > 0 for q in quotas)} files")
        for index, (file, quota) in enumerate(zip(files, quotas)):
            if quota == 0:
                continue
            with source.open(file.path) as reader:
                num_row_groups[index] = reader.num_row_groups
                order = file_row_group_order(reader.num_row_groups, seed, index)
                selected = sorted(int(i) for i in order[used[index]:used[index] + quota])
                used[index] += len(selected)
                for row_group in selected:
                    docs = reader.read(row_group)
                    chosen[index].append(row_group)
                    _add_to_pool(docs, pool, dedup, stats, tok, encode_batch_size)
                    read += 1
            log(f"  {file.path}: {len(selected)} row groups; pool {pool.tokens:,} tokens, "
                f"{len(pool.lengths):,} docs; {read} row groups in {time.perf_counter() - started:.0f}s")
        if pool.tokens >= target_tokens:
            break
        deficit = target_tokens - pool.tokens
        per_row_group = pool.tokens / max(read, 1)
        request = max(1, math.ceil(1.25 * deficit / max(per_row_group, 1.0)))
        log(f"Pool short by {deficit:,} tokens; sampling {request} more row groups")
    else:
        raise RuntimeError(f"Train pool has {pool.tokens:,}/{target_tokens:,} tokens after "
                           f"{max_rounds} rounds; increase --train-row-groups")
    return [{"path": file.path, "size": file.size, "lfs_sha256": file.lfs_sha256,
             "num_row_groups": num_row_groups[index], "row_groups_used": sorted(chosen[index])}
            for index, file in enumerate(files) if chosen[index]]


def _add_to_pool(docs: Sequence[Doc], pool: TrainPool, dedup: Deduplicator, stats: FilterStats,
                 tok, encode_batch_size: int) -> None:
    kept: list[Doc] = []
    for doc in docs:
        key = exact_key(doc.text)
        reason = dedup.reason(doc.text, key)
        _count(stats, reason)
        if reason is None:
            dedup.seen.add(key)  # within-train exact dedup; train docs never enter the near index
            kept.append(doc)
    for batch in _batches(kept, encode_batch_size):
        for doc, encoding in zip(batch, tok.encode_batch([d.text for d in batch], add_special_tokens=False)):
            pool.add(encoding.ids, doc.text, doc.source_id)


def write_shuffled_train(pool: TrainPool, writer: TokenFileWriter, target_tokens: int, seed: int) -> int:
    """Copy pool documents in a seeded global order until ``target_tokens``; return unused count."""
    tokens = np.memmap(pool.path, dtype="<u2", mode="r", shape=(pool.tokens,)) if pool.tokens else None
    order = np.random.default_rng([seed, 3]).permutation(len(pool.lengths))
    written = 0
    for written, index in enumerate(order, start=1):
        start = pool.offsets[index]
        writer.add_tokens(np.array(tokens[start:start + pool.lengths[index]]), pool.utf8_bytes[index],
                          pool.characters[index], pool.source_ids[index])
        if writer.tokens >= target_tokens:
            break
    del tokens
    if writer.tokens < target_tokens:
        raise RuntimeError(f"Train pool too small: {writer.tokens:,}/{target_tokens:,} tokens")
    return len(order) - written


# ------------------------------------------------------------------------ pipeline

@dataclass
class Config:
    out_dir: Path
    train_tokens: int = 500_000_000
    dev_tokens: int = 2_000_000
    test_tokens: int = 2_000_000
    train_row_groups: int = DEFAULT_TRAIN_ROW_GROUPS
    seed: int = 1337
    encode_batch_size: int = 256
    min_line_chars: int = 50
    near_dup_threshold: float = 0.5
    max_rounds: int = 4
    dataset: str = DATASET
    config: str = CONFIG
    revision: str = REVISION


def prepare_corpus(cfg: Config, source, tok, tokenizer_sha256: str, log=print) -> dict:
    """Build dev/test from the source's ``test`` files and train from its ``train`` files."""
    for name in ("train_tokens", "dev_tokens", "test_tokens", "train_row_groups", "encode_batch_size",
                 "min_line_chars", "max_rounds"):
        if getattr(cfg, name) <= 0:
            raise ValueError(f"{name} must be positive")
    bos_id = tok.token_to_id(BOS_TOKEN)
    vocab_size = tok.get_vocab_size()
    if bos_id is None:
        raise RuntimeError(f"Tokenizer has no {BOS_TOKEN} token")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    started = time.perf_counter()

    dedup = Deduplicator(NearDupIndex(cfg.min_line_chars, cfg.near_dup_threshold),
                         special_tokens=special_token_strings(tok))
    stats = {name: FilterStats() for name in ("dev", "test", "train_pool")}
    splits: dict[str, dict] = {}

    # 1) dev then test from the held-out FineWeb2 test parquet, seeded document order.
    eval_files = source.list_files("test")
    eval_docs, eval_provenance = read_all_documents(source, eval_files)
    order = np.random.default_rng([cfg.seed, 0]).permutation(len(eval_docs))
    eval_docs = [eval_docs[i] for i in order]
    log(f"Eval source: {len(eval_docs):,} documents in {len(eval_files)} file(s)")
    position = 0
    for name, target in (("dev", cfg.dev_tokens), ("test", cfg.test_tokens)):
        writer = TokenFileWriter(cfg.out_dir / SPLIT_FILES[name], bos_id, vocab_size)
        try:
            position = fill_split(eval_docs, position, writer, target, dedup, stats[name], tok,
                                  cfg.encode_batch_size)
        except BaseException:
            writer.abort()
            raise
        splits[name] = {**writer.close(), "source_split": "test",
                        "source_documents_considered": stats[name].considered}
        log(f"{name}: {splits[name]['tokens']:,} tokens, {splits[name]['documents']:,} documents")
    eval_unused = len(eval_docs) - position
    del eval_docs
    timings["eval_splits"] = time.perf_counter() - started

    # 2) train pool from row groups sampled across all train shards, checked against dev+test.
    phase = time.perf_counter()
    train_files = source.list_files("train")
    pool = TrainPool(cfg.out_dir / "train_pool.bin.tmp", bos_id, vocab_size)
    try:
        train_provenance = collect_train_pool(
            source, train_files, pool, cfg.train_tokens, cfg.train_row_groups, cfg.seed, dedup,
            stats["train_pool"], tok, cfg.encode_batch_size, cfg.max_rounds, log=log)
        pool.close()
        timings["train_collect"] = time.perf_counter() - phase
        phase = time.perf_counter()
        writer = TokenFileWriter(cfg.out_dir / SPLIT_FILES["train"], bos_id, vocab_size)
        try:
            unused = write_shuffled_train(pool, writer, cfg.train_tokens, cfg.seed)
        except BaseException:
            writer.abort()
            raise
        splits["train"] = {**writer.close(), "source_split": "train",
                           "pool_documents": len(pool.lengths), "pool_tokens": pool.tokens,
                           "pool_documents_unused": unused}
        timings["train_write"] = time.perf_counter() - phase
    finally:
        pool.close()
        if pool.path.exists():
            pool.path.unlink()
    log(f"train: {splits['train']['tokens']:,} tokens, {splits['train']['documents']:,} documents")
    timings["total"] = time.perf_counter() - started

    return {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "byte_order": "little",
        "tokenizer_sha256": tokenizer_sha256,
        "bos_token_id": bos_id,
        "document_delimiter": BOS_TOKEN,
        "vocab_size": vocab_size,
        "seed": cfg.seed,
        "packing": {
            "document": "[BOS] + tokenizer.encode(text, add_special_tokens=False)",
            "whole_documents_only": True,
            "split_documents_across_output_files": False,
            "extra_next_token_label": False,
            "note": "Each file holds whole documents; 'tokens' counts every uint16 entry including BOS. "
                    "Train is globally shuffled; dev/test follow a seeded permutation.",
        },
        "source": {
            "dataset": cfg.dataset,
            "config": cfg.config,
            "revision": cfg.revision,
            "license": "ODC-By 1.0 (and Common Crawl Terms of Use)",
            "text_column": TEXT_COLUMN,
            "id_column": ID_COLUMN,
            "eval_files": eval_provenance,
            "eval_documents_unused": eval_unused,
            "train_files_available": len(train_files),
            "train_files": train_provenance,
            "train_sampling": {
                "method": "row groups drawn per train file in proportion to file size (stochastic "
                          "rounding), uniformly without replacement within a file; extra rounds "
                          "only if the deduplicated pool is short; pool globally shuffled",
                "requested_row_groups": cfg.train_row_groups,
                "row_groups_read": sum(len(f["row_groups_used"]) for f in train_provenance),
                "max_rounds": cfg.max_rounds,
            },
        },
        "splits": splits,
        "dedup": {
            "exact": "blake2b-128 of NFKC + casefold + whitespace-collapsed text; within and across "
                     "all splits (dev -> test -> train)",
            "near": "normalized line hashing (NFKC, casefold, punctuation/symbols removed, digits -> 0); "
                    f"lines >= {cfg.min_line_chars} chars; drop if shared line chars >= "
                    f"{cfg.near_dup_threshold} of the candidate or of any earlier eval document; "
                    "eval docs checked against earlier eval docs, train against dev+test",
            "min_line_chars": cfg.min_line_chars,
            "near_dup_threshold": cfg.near_dup_threshold,
            "reference_documents": len(dedup.near),
            "stats": {name: value.as_dict() for name, value in stats.items()},
        },
        "special_token_strings": list(dedup.special_tokens),
        "filters": "Empty/whitespace-only documents and documents containing a literal special-token "
                   "string of the tokenizer (e.g. '<|bos|>') are dropped. No language or quality "
                   "filtering beyond FineWeb2's own; no rehydration (minhash_cluster_size ignored).",
        "timings_seconds": {name: round(value, 2) for name, value in timings.items()},
    }


def package_versions() -> dict[str, str]:
    packages = {}
    for name in ("numpy", "tokenizers", "huggingface_hub", "pyarrow", "fsspec", "datasets"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed"
    return packages


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/italian_fw2")
    p.add_argument("--train-tokens", type=int, default=500_000_000,
                   help="Minimum train tokens (incl. BOS); whole documents, no repeats")
    p.add_argument("--dev-tokens", type=int, default=2_000_000)
    p.add_argument("--test-tokens", type=int, default=2_000_000)
    p.add_argument("--train-row-groups", type=int, default=DEFAULT_TRAIN_ROW_GROUPS,
                   help="Row groups (~1,000 documents each) to sample in the first round")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--encode-batch-size", type=int, default=256)
    p.add_argument("--min-line-chars", type=int, default=50)
    p.add_argument("--near-dup-threshold", type=float, default=0.5)
    p.add_argument("--max-rounds", type=int, default=4)
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--revision", default=REVISION, help="Pinned dataset commit SHA")
    p.add_argument("--tokenizer-json", type=Path, default=ROOT / "baselines/validation/tokenizer.json")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if (args.out_dir / "metadata.json").exists():
        raise FileExistsError(f"{args.out_dir / 'metadata.json'} exists; use a fresh output directory")
    tokenizer_sha256 = verify_tokenizer_reference(args.tokenizer_json)
    from prepare_data import resolve_dataset_revision

    revision = resolve_dataset_revision(args.dataset, args.revision)
    if revision != args.revision:
        raise RuntimeError(f"Revision {args.revision} resolved to {revision}; pass a full commit SHA")
    packages = package_versions()
    print("Packages: " + json.dumps(packages, sort_keys=True), flush=True)
    tok, tokenizer_path = load_fixed_nanochat_tokenizer(args.out_dir, local_json=args.tokenizer_json)
    if tok.get_vocab_size() != EXPECTED_VOCAB_SIZE:
        raise RuntimeError("unexpected tokenizer vocabulary")
    print(f"Tokenizer {tokenizer_path} SHA256 {tokenizer_sha256}; {args.dataset}/{args.config}@{revision}",
          flush=True)

    cfg = Config(out_dir=args.out_dir, train_tokens=args.train_tokens, dev_tokens=args.dev_tokens,
                 test_tokens=args.test_tokens, train_row_groups=args.train_row_groups, seed=args.seed,
                 encode_batch_size=args.encode_batch_size, min_line_chars=args.min_line_chars,
                 near_dup_threshold=args.near_dup_threshold, max_rounds=args.max_rounds,
                 dataset=args.dataset, config=args.config, revision=revision)
    source = HubParquetSource(args.dataset, args.config, revision)
    metadata = prepare_corpus(cfg, source, tok, tokenizer_sha256,
                              log=lambda message: print(message, flush=True))
    metadata["tokenizer_file"] = tokenizer_path.name
    metadata["preparation"] = {
        "packages": packages,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "command": [Path(sys.argv[0]).name, *(sys.argv[1:] if argv is None else argv)],
        "cpu_count": os.cpu_count(),
    }
    temporary = args.out_dir / "metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.out_dir / "metadata.json")
    print(json.dumps({name: {k: v for k, v in split.items() if "sha256" not in k}
                      for name, split in metadata["splits"].items()}, indent=2))
    print(f"Wrote {args.out_dir / 'metadata.json'}", flush=True)


if __name__ == "__main__":
    main()
