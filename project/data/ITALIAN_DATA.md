# Italian corpus (Track F): source, attribution, preparation

`prepare_italian.py` builds the Italian continued-pretraining corpus from a pinned FineWeb2 snapshot. It
uses the frozen course tokenizer and the course token format. The prepared files are not committed; this
page records where they come from, how they were made, and how to rebuild them.

## Source

| Item | Value |
|---|---|
| Dataset | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9), config `ita_Latn` |
| Pinned revision | `af9c13333eb981300149d5ca60a8e9d659b276b9` (FineWeb2 v2.1.1, last modified 2025-10-27), resolved with `HfApi().dataset_info(...)` on 2026-12-08 |
| Files at that revision | `data/ita_Latn/test/000_00000.parquet` (63.8 MB, 41,029 documents, 42 row groups); 87 `data/ita_Latn/train/*.parquet` shards (357.0 GB total, ~1,000 documents per row group) |
| Columns read | `text` (document) and `id` (provenance only) |
| License | [Open Data Commons Attribution License (ODC-By) v1.0](https://opendatacommons.org/licenses/by/1-0/); use is also subject to [Common Crawl's Terms of Use](https://commoncrawl.org/terms-of-use) |

The exact files, their LFS SHA256s, and every row group used are written to `metadata.json`
(`source.eval_files`, `source.train_files`).

## Attribution

This corpus is a processed subset of **FineWeb2** by Hugging Face. Credit goes to Guilherme Penedo, Hynek Kydlíček,
Vinko Sabolčec, Bettina Messmer, Negar Foroutan, Amir Hossein Kargaran, Colin Raffel, Martin Jaggi,
Leandro von Werra and Thomas Wolf. FineWeb2 is built from 96 [Common Crawl](https://commoncrawl.org/) snapshots
(2013 to April 2024) with [`datatrove`](https://github.com/huggingface/datatrove). See the
[pinned dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/af9c13333eb981300149d5ca60a8e9d659b276b9/README.md)
and the paper:

```bibtex
@misc{penedo2025fineweb2pipelinescale,
  title={FineWeb2: One Pipeline to Scale Them All -- Adapting Pre-Training Data Processing to Every Language},
  author={Guilherme Penedo and Hynek Kydlíček and Vinko Sabolčec and Bettina Messmer and Negar Foroutan and Amir Hossein Kargaran and Colin Raffel and Martin Jaggi and Leandro Von Werra and Thomas Wolf},
  year={2025}, eprint={2506.20920}, archivePrefix={arXiv}, primaryClass={cs.CL},
  url={https://arxiv.org/abs/2506.20920},
}
```

According to the card, emails and IP addresses were anonymized, but other personal information is likely still present.
Removal requests go through the PII opt-out form linked in the card. We do not redistribute the prepared files.
Anyone who shares them must keep this ODC-By attribution and the Common Crawl terms with them. Tokenizer
attribution is unchanged from [`docs/DATA_ATTRIBUTION.md`](../../docs/DATA_ATTRIBUTION.md#frozen-tokenizer).

## How the corpus is made

The design decisions are D-101 to D-104 in [`../DECISIONS.md`](../DECISIONS.md).

1. **Dev and test** come from FineWeb2's held-out `test` parquet for `ita_Latn`. The card says the test split
   "should not be trained on". Documents are put in a seeded order (`default_rng([seed, 0])`), then
   dev is filled to `--dev-tokens`, then test to `--test-tokens`. The rest of that file is unused for training and evaluation.
   The tokenizer-statistics sample ([`TOKENIZER_STATS.md`](TOKENIZER_STATS.md)) also comes from this parquet,
   via a different seeded permutation, so it overlaps dev/test. It is a measurement only and is never trained on.
2. **Train** comes from the `train` shards. The shards are grouped by duplicate-cluster size: the `000_*`
   shards hold documents from large duplicate clusters, and the `004_*` shards hold small clusters. Within a shard, row
   groups are sorted by Common Crawl dump. Reading one shard from the start would therefore give a biased sample. Instead:
   - each shard gets a quota of row groups proportional to its byte size (stochastic rounding);
   - those row groups are drawn uniformly without replacement inside the shard;
   - all draws are seeded, and a second sampling round runs only if the deduplicated pool is short of `--train-tokens`.
   The pool is then **globally shuffled** (`default_rng([seed, 3])`). The course trainer reads token files
   sequentially, so any prefix (for example a 50M-token pilot) is a random sample of the whole train split.
3. **Cleaning** (counts are written to `metadata.json` → `dedup.stats`):
   - Empty documents are dropped, and so is any document whose text contains one of the tokenizer's nine
     special-token strings (e.g. `<|bos|>`). Such a string encodes to the special id even with
     `add_special_tokens=False` and would forge a document boundary. These count as `removed_special_token`,
     and the packer refuses to publish a file whose BOS count differs from its document count. None
     occurred in the local sample.
     There is no other language or quality filter: FineWeb2 is already filtered,
     language-identified and MinHash-deduplicated per language. We do not "rehydrate" (upsample by
     `minhash_cluster_size`), so no document repeats.
   - **Exact duplicates:** a blake2b-128 hash of the NFKC, case-folded, whitespace-collapsed text. They are
     removed within and across all splits, in the order dev → test → train.
   - **Near duplicates across splits:** normalized line (paragraph) hashing. Normalization is NFKC, case-folding,
     punctuation and symbols removed, digits replaced by 0; only lines of at least 50 characters count. A
     document is dropped if the lines it shares with the reference set cover at least 50% of its own line
     characters, or of any single reference document. Dev and test documents are checked against earlier eval
     documents. Train documents are checked against all of dev and test. Removals always hit the later split, so
     evaluation documents are never altered. Within train there is only exact dedup, because FineWeb2 already
     MinHash-deduplicated it.
4. **Tokenization and packing** work like `prepare_data.py`. The frozen tokenizer is loaded through
   `tokenizer_utils.load_fixed_nanochat_tokenizer` after its SHA256 is checked; each document becomes
   `[BOS] + encode(text, add_special_tokens=False)`; the result is written as flat little-endian `uint16`. One
   difference: files hold **whole documents only**. The last document is never truncated, so each split's
   `utf8_bytes` matches its tokens exactly and bits per byte is well defined. Documents never cross files.

## Output contract (`data/italian_fw2/`, git-ignored)

| File | Content |
|---|---|
| `train_it.bin`, `dev_it.bin`, `test_it.bin` | Flat little-endian `uint16` tokens. Every document is `[BOS] + tokens`; documents never cross files. There is no extra trailing label token, so a loader needs `tokens >= batch*seq + 1` |
| `{split}_it.docs.tsv` | One row per document: index, token offset, tokens (incl. BOS), UTF-8 bytes, characters, FineWeb2 `id` |
| `tokenizer.json` | Copy of the frozen course tokenizer |
| `metadata.json` | `format_version` (1), `tokenizer_sha256`, `bos_token_id` (32759), `vocab_size` (32768), `seed`, `source` (dataset, config, revision, files and row groups used), `splits.{train,dev,test}` → `file`, `tokens`, `documents`, `utf8_bytes`, `characters`, `sha256`, document-index file and hash; `dedup` (method and counts), `filters`, `timings_seconds`, `preparation` (package versions, Python, platform, command line) |

`tokens` counts every `uint16` entry, including one BOS per document; `utf8_bytes` counts only the
original document texts.

## Local sample run (2026-12-08, Windows laptop, 16 logical CPUs)

```bash
PYTHONUTF8=1 python prepare_italian.py --out-dir <scratch>/it_sample --train-tokens 5000000 --train-row-groups 6
```

| Split | Tokens | Documents | UTF-8 bytes | Tokens / byte | Dedup (considered → removed) |
|---|---:|---:|---:|---:|---|
| dev | 2,000,872 | 1,586 | 5,492,538 | 0.3643 | 1,586 → 0 |
| test | 2,000,868 | 1,757 | 5,497,024 | 0.3640 | 1,761 → 4 near-duplicates |
| train | 5,001,569 | 4,274 | 13,772,270 | 0.3632 | pool: 8,000 → 23 near-duplicates, 0 exact; 3,703 deduplicated pool documents unused |

- **Row groups and timing:** with `--train-row-groups 6`, stochastic rounding drew 8 row groups from 8 shards in
  a single round; no extra round was needed. The run took 82 s wall-clock (eval splits 47 s, train
  collection 33 s, shuffle and write 0.1 s).
- **Pool yield:** 9,163,649 deduplicated pool tokens from 8 row groups, or about 1.15M tokens per row group.
- **Rerun:** a rerun of the same command into a second directory produced byte-identical files (69 s). SHA256s:
  dev `1b4cc800…61c4b1`, test `125ad253…a2a490`, train `34a991bf…2a1d99` (full hashes in the work log).
- **What the near-duplicates were:** I inspected the removed train documents. They share site templates with
  an eval document: pages from the same thesis-portal template (about half their paragraphs are
  shared boilerplate), and short pages where one cookie-banner paragraph makes up half the long-line
  text. The check is therefore conservative: it drops about 0.3% of train documents that are not
  strict copies. That only costs train data, never eval data.

## Preparing the full corpus on the GPU box

Run this from the repository root in the course environment (`pip install -r requirements.txt`). Setting `HF_TOKEN` is
optional; it only raises Hub rate limits. Never commit it.

```bash
export PYTHONUTF8=1
python -m unittest tests.test_prepare_italian -v          # offline sanity check, a few seconds
python prepare_italian.py --out-dir data/italian_fw2 2>&1 | tee data/italian_fw2_prepare.log
python -c "import json; m = json.load(open('data/italian_fw2/metadata.json')); \
print({k: (v['tokens'], v['documents'], v['sha256']) for k, v in m['splits'].items()})"
```

The defaults are `--train-tokens 500000000 --dev-tokens 2000000 --test-tokens 2000000 --seed 1337
--train-row-groups 520`. The script refuses to overwrite an existing `metadata.json`, so use a fresh
directory. Record the three SHA256s in `project/LEDGER.md` and keep `metadata.json` with the files.

**Estimate, not measured at full size.** These figures extrapolate from the sample above and from a probe of
three row groups (network read 1.3 s, dedup and tokenization 1.0 s of CPU per row group on 16 logical
CPUs).

| Resource | Estimate |
|---|---|
| Download | 520 row groups × ~1.4 MB (`text` + `id` columns) + ~87 parquet footers × ~13 MB + 64 MB test file ≈ **2 GB** |
| Wall-clock | footers ~87 × 4 s ≈ 6 min; row groups 520 × ~2.3 s ≈ 20 min; eval splits ~1 min. Roughly **25–35 min**, dominated by network latency to the Hub |
| Disk | `train_it.bin` ~1.0 GB, plus a temporary pool of ~1.2 GB that is deleted at the end; dev/test 4 MB each; document indexes ~35 MB. Peak ≈ **2.3 GB** |
| RAM | Under ~1 GB (the 41k eval documents plus per-document pool bookkeeping) |

If the deduplicated pool is short of the train target, the script logs it and samples another round
automatically; this costs time, not correctness.

## Known limitations

- The near-duplicate check is line-based. It does not catch paraphrases or documents whose paragraphs are
  all shorter than 50 characters. Exact dedup still applies to those.
- Train is a random sample of FineWeb2 Italian, not a quality-selected subset. It also keeps FineWeb2's
  deduplicated (not rehydrated) distribution.
- The near-duplicate check covers train against dev/test. It does not check against the English replay
  data or the Italian benchmarks; that check belongs with the evaluation PR.
