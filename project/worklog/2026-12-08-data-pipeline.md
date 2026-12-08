# 2026-12-08: Italian corpus pipeline and tokenizer statistics (M1)

**Who:** Data engineer agent

## What

- `prepare_italian.py`: pinned FineWeb2 `ita_Latn` (`af9c13333eb981300149d5ca60a8e9d659b276b9`) → `data/italian_fw2/{train,dev,test}_it.bin` + `metadata.json` in the course token format (`[BOS] + tokens`, uint16, whole documents, no cross-file documents). Dev/test from FineWeb2's held-out `test` parquet; train from row groups sampled across all 87 train shards and globally shuffled. Exact dedup across all splits, line-hash near-dup check of later splits against eval documents (D-101 to D-104).
- `scripts/tokenizer_stats.py` and `project/data/TOKENIZER_STATS.md` + `tokenizer_stats.json`: real measurements on 2,000 + 2,000 documents.
- `project/data/ITALIAN_DATA.md`: source, ODC-By attribution, method, output contract, sample results, GPU-box commands and estimates.
- Tests: `tests/test_prepare_italian.py` (16), `tests/test_tokenizer_stats.py` (3), offline with a fake parquet source and the frozen tokenizer.

## Evidence

- Revision: `HfApi().dataset_info("HuggingFaceFW/fineweb-2").sha` → `af9c1333…`; files listed with `list_repo_tree(..., repo_type="dataset")`.
- Tokenizer stats: `PYTHONUTF8=1 python scripts/tokenizer_stats.py --out project/data/tokenizer_stats.json` (50 s). Italian 0.3643 vs English 0.2135 tokens per UTF-8 byte (1.71x); median document 699 vs 439 tokens.
- Sample preparation: `PYTHONUTF8=1 python prepare_italian.py --out-dir <scratch>/it_sample --train-tokens 5000000 --train-row-groups 6` (82 s). It produced dev 2,000,872 / test 2,000,868 / train 5,001,569 tokens. A rerun into a second directory (69 s) gave identical SHA256s:
  - dev `1b4cc8004d167c81f5ad4998a3f21293c794a509f54dbf120d168a4aa161c4b1`
  - test `125ad253b27a5f0e1f9a34ed7bf8e505220f8cef49853f32055ebdf29962a490`
  - train `34a991bfc646efaa836471e80ca06809987733b95dbf825fbff5fb95972a1d99`
- Integrity check on the sample: sha256, token count, BOS at offset 0, BOS count = documents, max id < 32,768, all as recorded in `metadata.json`.
- Local downloads stayed around 0.3 GB (test parquet twice, ~10 train footers and row groups).
- Ledger rows DATA-1, DATA-2.

## Review follow-up (PR #4)

- Rebased on `5bc918f` (trainer PR #3). `DECISIONS.md` now keeps D-101 to D-104 and D-201 to D-205 in numeric order.
- Fix: documents containing a special-token string (e.g. a literal `<|bos|>`, which the tokenizer maps to the BOS id even with `add_special_tokens=False`) are dropped and counted as `removed_special_token`. The packer rejects a second BOS inside a document and checks BOS count = document count per file.
- The local sample files contain exactly one special id per document (dev 1,586/1,586, test 1,757/1,757, train 4,274/4,274), so the fix does not change the recorded sample outputs or hashes.

## Next

- Run the full preparation on the GPU box (commands in `project/data/ITALIAN_DATA.md`, est. 25–35 min) and record the three SHA256s in the ledger.
- Training engineer: build the Italian loader against the output contract. Files have no trailing label token, and `tokens` includes BOS.
- Possible follow-up: check the Italian benchmark items against train for contamination, once they are chosen (M3).
