# Frozen tokenizer on Italian vs English

Measured on 2026-12-08 (CPU, Windows 11, Python 3.12, `tokenizers` 0.23.3, `numpy` 2.5.5) with:

```bash
PYTHONUTF8=1 python scripts/tokenizer_stats.py --out project/data/tokenizer_stats.json
```

Full results, including the sources and package versions, are in [`tokenizer_stats.json`](tokenizer_stats.json).

- **Tokenizer:** frozen course tokenizer `baselines/validation/tokenizer.json`, SHA256
  `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` (checked by the script).
- **Italian sample:** 2,000 documents from the pinned FineWeb2 `ita_Latn` held-out `test` parquet
  (revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, 41,029 documents). The documents are a seeded
  permutation (`default_rng([1337, 10])`), first 2,000 taken. This is the same parquet that dev and test are
  drawn from (with a different permutation), so the sample overlaps those splits. That is fine for a
  tokenizer measurement, which trains nothing and makes no decision based on dev or test loss.
- **English sample:** the first 2,000 complete documents of the frozen `baselines/validation/val_l2.bin`
  (Ultra-FineWeb L2), decoded with the same tokenizer and re-encoded.
- Texts are encoded exactly like the data pipeline (`add_special_tokens=False`). BOS is not counted.

| Metric | Italian (FineWeb2) | English (course val) | IT / EN |
|---|---:|---:|---:|
| Documents | 2,000 | 2,000 |  |
| Tokens (excl. BOS) | 2,453,136 | 1,585,772 |  |
| UTF-8 bytes | 6,733,493 | 7,425,910 |  |
| Tokens per UTF-8 byte | 0.3643 | 0.2135 | 1.71 |
| Tokens per character | 0.3691 | 0.2147 | 1.72 |
| Tokens per whitespace word | 2.382 | 1.335 | 1.78 |
| UTF-8 bytes per token | 2.745 | 4.683 | 0.59 |
| Characters per token | 2.710 | 4.658 | 0.58 |
| Non-ASCII character share | 0.94% | 0.30% | 3.12 |
| Partial-UTF-8 (byte-split) token share | 1.75% | 0.54% | 3.22 |
| [UNK] token share | 0.00% | 0.00% |  |
| Document length, mean (tokens) | 1,227 | 793 | 1.55 |
| Document length, median (tokens) | 699 | 439 | 1.59 |
| Document length, p90 (tokens) | 2,401 | 1,528 | 1.57 |

Italian document lengths: p10 204, p99 7,485, max 163,853 tokens. English: p10 139, p99 6,202, max 29,428 tokens.

## What this means for Track F

- The frozen tokenizer needs **1.71x as many tokens per byte** for Italian as for English
  (2.75 vs 4.68 bytes per token). A 400M-token Italian budget therefore covers about 1.1 GB of Italian text.
  It would take about 1.9 GB of English text to fill the same token count.
- **Bits per byte** is the comparable metric across languages: `bpb = CE_nats_per_token × tokens / (bytes × ln 2)`.
  On these samples, `tokens / bytes` is 0.3643 for Italian and 0.2135 for English. The exact per-split values are
  `tokens / utf8_bytes` in the prepared corpus's `metadata.json`. There, `tokens` includes one BOS per document
  while `utf8_bytes` covers only the document texts, so the evaluator must state which predictions it sums.
- **There is no `[UNK]`:** the tokenizer is a byte-level BPE (`byte_fallback: false`, no `unk_token`), so every
  byte is representable and the `[UNK]` share is 0 by construction. The relevant analogue is the share of
  tokens that are an incomplete UTF-8 character, for example a space-prefixed `è` encoded as two byte tokens.
  That share is 1.75% of Italian tokens (3.2x English). Which characters cause these splits was not broken down.
  It is a modest cost and supports keeping the frozen tokenizer (D-002).
- Italian documents are longer in tokens: median 699 against 439 for English. That is still well under the
  2,048-token context, but the p90 of 2,401 means roughly the longest 10% of documents span more than one
  training sequence.
