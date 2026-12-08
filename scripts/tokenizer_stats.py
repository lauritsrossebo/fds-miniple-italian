"""Frozen-tokenizer statistics for Italian (FineWeb2) versus English (frozen course validation).

Italian: a seeded sample of documents from the pinned FineWeb2 ``ita_Latn`` held-out
``test`` parquet (the same distribution as the train shards). English: the first complete
documents of ``baselines/validation/val_l2.bin``, decoded with the course tokenizer.
Both are (re-)encoded here exactly like the data pipeline: ``encode(text, add_special_tokens=False)``;
BOS tokens are not counted.

Usage (from the repository root)::

    PYTHONUTF8=1 python scripts/tokenizer_stats.py --out project/data/tokenizer_stats.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare_italian import CONFIG, DATASET, REVISION, HubParquetSource, package_versions, read_all_documents  # noqa: E402
from tokenizer_utils import BOS_TOKEN  # noqa: E402
from validation_reference import verify_tokenizer_reference  # noqa: E402


def byte_level_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 ``bytes_to_unicode`` table used by ByteLevel pre-tokenization."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    codes = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codes.append(256 + extra)
            extra += 1
    return {chr(code): byte for byte, code in zip(printable, codes)}


def partial_utf8_tokens(tok) -> np.ndarray:
    """Boolean array: token id whose bytes are not valid UTF-8 on their own (split character)."""
    decoder = byte_level_decoder()
    vocab = tok.get_vocab(with_added_tokens=False)
    partial = np.zeros(tok.get_vocab_size(), dtype=bool)
    for token, index in vocab.items():
        try:
            bytes(decoder[c] for c in token).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            partial[index] = True
    return partial


def english_documents(path: Path, tok, count: int) -> list[str]:
    tokens = np.fromfile(path, dtype="<u2")
    bos = tok.token_to_id(BOS_TOKEN)
    starts = np.flatnonzero(tokens == bos)
    # Only documents followed by another BOS are complete.
    return [tok.decode(tokens[start + 1:end].tolist(), skip_special_tokens=False)
            for start, end in zip(starts[:count], starts[1:count + 1])]


def describe(texts: list[str], tok, partial: np.ndarray, unk_id: int | None) -> dict:
    encodings = tok.encode_batch(texts, add_special_tokens=False)
    lengths = np.array([len(e.ids) for e in encodings])
    ids = np.concatenate([np.asarray(e.ids, dtype=np.int64) for e in encodings])
    utf8 = sum(len(t.encode("utf-8")) for t in texts)
    chars = sum(len(t) for t in texts)
    words = sum(len(t.split()) for t in texts)
    tokens = int(lengths.sum())
    non_ascii = sum(sum(1 for c in t if ord(c) > 127) for t in texts)
    return {
        "documents": len(texts),
        "tokens": tokens,
        "utf8_bytes": utf8,
        "characters": chars,
        "whitespace_words": words,
        "tokens_per_utf8_byte": tokens / utf8,
        "tokens_per_character": tokens / chars,
        "tokens_per_word": tokens / words,
        "utf8_bytes_per_token": utf8 / tokens,
        "characters_per_token": chars / tokens,
        "non_ascii_character_share": non_ascii / chars,
        "document_tokens": {
            "mean": float(lengths.mean()),
            "p10": float(np.percentile(lengths, 10)),
            "median": float(np.median(lengths)),
            "p90": float(np.percentile(lengths, 90)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
        },
        "unk_token_share": float((ids == unk_id).mean()) if unk_id is not None else 0.0,
        "partial_utf8_token_share": float(partial[ids].mean()),
    }


def table(stats: dict) -> str:
    it, en = stats["italian"], stats["english"]
    rows = [
        ("Documents", "documents", "{:,}"),
        ("Tokens (excl. BOS)", "tokens", "{:,}"),
        ("UTF-8 bytes", "utf8_bytes", "{:,}"),
        ("Tokens per UTF-8 byte", "tokens_per_utf8_byte", "{:.4f}"),
        ("Tokens per character", "tokens_per_character", "{:.4f}"),
        ("Tokens per whitespace word", "tokens_per_word", "{:.3f}"),
        ("UTF-8 bytes per token", "utf8_bytes_per_token", "{:.3f}"),
        ("Characters per token", "characters_per_token", "{:.3f}"),
        ("Non-ASCII character share", "non_ascii_character_share", "{:.2%}"),
        ("Partial-UTF-8 (byte-split) token share", "partial_utf8_token_share", "{:.2%}"),
        ("[UNK] token share", "unk_token_share", "{:.2%}"),
    ]
    lines = ["| Metric | Italian (FineWeb2) | English (course val) | IT / EN |", "|---|---:|---:|---:|"]
    for label, key, fmt in rows:
        ratio = f"{it[key] / en[key]:.2f}" if isinstance(it[key], float) and en[key] else ""
        lines.append(f"| {label} | {fmt.format(it[key])} | {fmt.format(en[key])} | {ratio} |")
    for key in ("mean", "median", "p90"):
        a, b = it["document_tokens"][key], en["document_tokens"][key]
        lines.append(f"| Document length, {key} (tokens) | {a:,.0f} | {b:,.0f} | {a / b:.2f} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--italian-docs", type=int, default=2_000)
    p.add_argument("--english-docs", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--tokenizer-json", type=Path, default=ROOT / "baselines/validation/tokenizer.json")
    p.add_argument("--english-validation", type=Path, default=ROOT / "baselines/validation/val_l2.bin")
    p.add_argument("--out", type=Path, default=ROOT / "project/data/tokenizer_stats.json")
    args = p.parse_args(argv)

    from tokenizers import Tokenizer

    tokenizer_sha256 = verify_tokenizer_reference(args.tokenizer_json)
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    partial = partial_utf8_tokens(tok)
    model = json.loads(args.tokenizer_json.read_text(encoding="utf-8"))["model"]
    unk = model.get("unk_token")
    unk_id = tok.token_to_id(unk) if unk else None

    source = HubParquetSource(DATASET, CONFIG, args.revision)
    files = source.list_files("test")
    docs, provenance = read_all_documents(source, files)
    order = np.random.default_rng([args.seed, 10]).permutation(len(docs))
    italian = [docs[i].text for i in order[:args.italian_docs]]
    english = english_documents(args.english_validation, tok, args.english_docs)

    stats = {
        "tokenizer_sha256": tokenizer_sha256,
        "tokenizer_model": {"type": model["type"], "byte_fallback": model.get("byte_fallback"),
                            "unk_token": unk, "pre_tokenizer": "Split regex + ByteLevel"},
        "unk_note": "Byte-level BPE without an [UNK] token: every byte is representable, so the "
                    "[UNK] share is 0 by construction. The analogue reported is the share of tokens "
                    "whose bytes are an incomplete UTF-8 character (e.g. an accented letter split "
                    "into two byte tokens).",
        "italian_source": {"dataset": DATASET, "config": CONFIG, "revision": args.revision,
                           "files": provenance, "sample": f"seeded permutation default_rng([{args.seed}, 10]), "
                           f"first {args.italian_docs} documents of {len(docs)}"},
        "english_source": {"file": "baselines/validation/val_l2.bin",
                           "sample": f"first {args.english_docs} complete BOS-delimited documents, decoded"},
        "italian": describe(italian, tok, partial, unk_id),
        "english": describe(english, tok, partial, unk_id),
        "packages": package_versions(),
        "command": ["scripts/tokenizer_stats.py", *(sys.argv[1:] if argv is None else argv)],
    }
    stats["italian_over_english_tokens_per_byte"] = (stats["italian"]["tokens_per_utf8_byte"]
                                                     / stats["english"]["tokens_per_utf8_byte"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(table(stats))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
