"""CPU tests for the Italian corpus pipeline: in-memory fake parquet source, no network."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prepare_italian as pi
from validation_reference import TOKENIZER_SHA256

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))
BOS = TOKENIZER.token_to_id(pi.BOS_TOKEN)
WORDS = ("casa città perché già acqua sole mare montagna libro scuola lavoro tempo amico "
         "strada piazza treno pane vino storia musica giorno notte lingua paese").split()


def make_text(rng: random.Random, lines: int = 3, words: int = 12) -> str:
    return "\n".join(" ".join(rng.choice(WORDS) for _ in range(words)).capitalize() + "."
                     for _ in range(lines))


class FakeReader:
    def __init__(self, row_groups):
        self.row_groups = row_groups
        self.num_row_groups = len(row_groups)

    def read(self, row_group):
        return list(self.row_groups[row_group])


class FakeSource:
    """Same interface as HubParquetSource: {split: {path: [row group: [Doc]]}}."""

    def __init__(self, splits):
        self.splits = splits
        self.opened = []

    def list_files(self, split):
        return [pi.SourceFile(path, 1000 * len(groups), "0" * 64)
                for path, groups in sorted(self.splits[split].items())]

    @contextmanager
    def open(self, path):
        self.opened.append(path)
        for files in self.splits.values():
            if path in files:
                yield FakeReader(files[path])
                return
        raise FileNotFoundError(path)


def toy_corpus(seed: int = 0, eval_docs: int = 120, train_files: int = 4, groups: int = 5,
               per_group: int = 20):
    rng = random.Random(seed)
    test_docs = [pi.Doc(make_text(rng), f"eval-{i}") for i in range(eval_docs)]
    train = {}
    count = 0
    for f in range(train_files):
        row_groups = []
        for _ in range(groups):
            row_groups.append([pi.Doc(make_text(rng), f"train-{(count := count + 1)}")
                               for _ in range(per_group)])
        train[f"data/ita_Latn/train/{f:03d}.parquet"] = row_groups
    test_groups = [test_docs[i:i + 30] for i in range(0, eval_docs, 30)]
    return {"test": {"data/ita_Latn/test/000.parquet": test_groups}, "train": train}


def run(directory, splits, **overrides):
    settings = dict(train_tokens=4_000, dev_tokens=1_000, test_tokens=1_000, train_row_groups=20,
                    encode_batch_size=16)
    settings.update(overrides)
    cfg = pi.Config(out_dir=Path(directory), **settings)
    return pi.prepare_corpus(cfg, FakeSource(splits), TOKENIZER, TOKENIZER_SHA256, log=lambda *_: None)


def segments(path):
    tokens = np.fromfile(path, dtype="<u2")
    starts = np.flatnonzero(tokens == BOS).tolist() + [len(tokens)]
    return tokens, [tokens[a:b] for a, b in zip(starts[:-1], starts[1:])]


def all_texts(splits):
    return {doc.source_id: doc.text for files in splits.values() for groups in files.values()
            for group in groups for doc in group}


class PackingTests(unittest.TestCase):
    def test_every_document_is_bos_plus_whole_source_text(self):
        splits = toy_corpus()
        texts = all_texts(splits)
        with tempfile.TemporaryDirectory() as directory:
            metadata = run(directory, splits)
            for name in pi.SPLITS:
                info = metadata["splits"][name]
                tokens, docs = segments(Path(directory) / info["file"])
                self.assertEqual(tokens.dtype, np.dtype("<u2"))
                self.assertEqual(int(tokens[0]), BOS)
                self.assertLess(int(tokens.max()), metadata["vocab_size"])
                self.assertEqual(len(docs), info["documents"])
                index = (Path(directory) / info["document_index"]).read_text(encoding="utf-8").splitlines()[1:]
                self.assertEqual(len(index), len(docs))
                for row, doc in zip(index, docs):
                    _, offset, length, utf8, chars, source_id = row.split("\t")
                    self.assertEqual(int(length), len(doc))
                    # Whole documents: decoding gives back the exact original text, so no
                    # document is truncated or continued in another file.
                    text = TOKENIZER.decode(doc[1:].tolist(), skip_special_tokens=False)
                    self.assertEqual(text, texts[source_id])
                    self.assertEqual(int(utf8), len(text.encode("utf-8")))
                    self.assertEqual(int(chars), len(text))

    def test_targets_are_met_with_whole_documents(self):
        splits = toy_corpus()
        with tempfile.TemporaryDirectory() as directory:
            metadata = run(directory, splits)
            for name, target in (("train", 4_000), ("dev", 1_000), ("test", 1_000)):
                _, docs = segments(Path(directory) / metadata["splits"][name]["file"])
                total = sum(len(d) for d in docs)
                self.assertGreaterEqual(total, target)
                self.assertLess(total - len(docs[-1]), target, "one document too many")

    def test_out_of_range_token_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            pi.encode_document([1, 2, 40_000], BOS, 32_768)
        with tempfile.TemporaryDirectory() as directory:
            writer = pi.TokenFileWriter(Path(directory) / "x_it.bin", BOS, 32_768)
            with self.assertRaises(ValueError):
                writer.add_tokens(np.array([1, 2], dtype="<u2"), 2, 2, "no-bos")
            writer.abort()
            self.assertEqual(list(Path(directory).iterdir()), [])


class SplitTests(unittest.TestCase):
    def test_splits_are_document_disjoint_and_come_from_the_right_source_split(self):
        splits = toy_corpus()
        texts = all_texts(splits)
        with tempfile.TemporaryDirectory() as directory:
            metadata = run(directory, splits)
            ids = {}
            for name in pi.SPLITS:
                index = Path(directory) / metadata["splits"][name]["document_index"]
                ids[name] = [row.split("\t")[5] for row in index.read_text(encoding="utf-8").splitlines()[1:]]
                self.assertEqual(len(ids[name]), len(set(ids[name])), f"repeat inside {name}")
            self.assertFalse(set(ids["dev"]) & set(ids["test"]))
            self.assertFalse(set(ids["train"]) & (set(ids["dev"]) | set(ids["test"])))
            self.assertTrue(all(i.startswith("eval-") for i in ids["dev"] + ids["test"]))
            self.assertTrue(all(i.startswith("train-") for i in ids["train"]))
            keys = {name: {pi.exact_key(texts[i]) for i in ids[name]} for name in pi.SPLITS}
            self.assertFalse(keys["dev"] & keys["test"] or keys["train"] & (keys["dev"] | keys["test"]))

    def test_sampling_rounds_never_reuse_a_row_group(self):
        splits = toy_corpus(train_files=3, groups=6, per_group=5)
        with tempfile.TemporaryDirectory() as directory:
            # One row group is far too little: the pipeline must sample extra rounds.
            metadata = run(directory, splits, train_tokens=2_500, train_row_groups=1, max_rounds=10)
            used = [(f["path"], g) for f in metadata["source"]["train_files"] for g in f["row_groups_used"]]
            self.assertEqual(len(used), len(set(used)))
            self.assertGreater(len(used), 1)
            self.assertGreaterEqual(metadata["splits"]["train"]["tokens"], 2_500)

    def test_too_small_source_fails_loudly(self):
        splits = toy_corpus(eval_docs=10)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                run(directory, splits, dev_tokens=100_000)
            self.assertFalse(any(p.suffix == ".tmp" for p in Path(directory).iterdir()))


class DedupTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.base = [make_text(rng, lines=4) for _ in range(6)]

    def test_exact_key_ignores_case_and_whitespace_only(self):
        text = "Ciao  mondo,\nperché no?"
        self.assertEqual(pi.exact_key(text), pi.exact_key("  ciao mondo, perché\tno? "))
        self.assertNotEqual(pi.exact_key(text), pi.exact_key("Ciao mondo, perche no?"))

    def test_near_duplicate_index(self):
        index = pi.NearDupIndex(min_line_chars=50, threshold=0.5)
        index.add(self.base[0])
        lines = self.base[0].split("\n")
        edited = "\n".join(lines[:3] + [self.base[1].split("\n")[0]])  # 3 of 4 lines shared
        self.assertTrue(index.is_near_duplicate(edited.upper().replace(".", "!")))
        one_line = "\n".join([lines[0]] + self.base[2].split("\n"))  # 1 of 5 lines shared
        self.assertFalse(index.is_near_duplicate(one_line))
        # A long document containing the whole reference is caught by reference coverage.
        superset = "\n".join(self.base[3].split("\n") * 1 + self.base[4].split("\n") + lines)
        self.assertTrue(index.is_near_duplicate(superset))
        self.assertFalse(index.is_near_duplicate(self.base[5]))
        self.assertFalse(index.is_near_duplicate("riga corta"))

    def test_crafted_corpus_counts(self):
        b = self.base
        eval_docs = [pi.Doc(b[0], "e0"), pi.Doc("  " + b[0].upper() + "  ", "e0-exact"),
                     pi.Doc("\n \t", "e-empty"), pi.Doc(b[1], "e1"),
                     pi.Doc("\n".join(b[1].split("\n")[:3] + ["Una riga nuova abbastanza lunga da contare come paragrafo vero."]), "e1-near"),
                     pi.Doc(b[2], "e2")]
        train_groups = [[pi.Doc(b[0].lower(), "t-exact-of-eval"),
                         pi.Doc("\n".join(b[2].split("\n")[1:]), "t-near-of-eval"),
                         pi.Doc(b[3], "t3"), pi.Doc(b[3] + " ", "t3-exact"), pi.Doc("", "t-empty"),
                         pi.Doc(b[4], "t4"), pi.Doc(b[5], "t5")]]
        target = sum(len(TOKENIZER.encode(t, add_special_tokens=False).ids) + 1 for t in (b[3], b[4], b[5]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dedup = pi.Deduplicator(pi.NearDupIndex(50, 0.5))
            stats = pi.FilterStats()
            writer = pi.TokenFileWriter(root / "dev_it.bin", BOS, 32_768)
            dev_target = sum(len(TOKENIZER.encode(t, add_special_tokens=False).ids) + 1 for t in b[:3])
            position = pi.fill_split(eval_docs, 0, writer, dev_target, dedup, stats, TOKENIZER, 4)
            dev = writer.close()
            self.assertEqual(position, len(eval_docs))
            self.assertEqual(dev["documents"], 3)
            self.assertEqual(stats.as_dict(), {"considered": 6, "kept": 3, "removed_empty": 1,
                                               "removed_exact_duplicate": 1, "removed_near_duplicate": 1,
                                               "removed_special_token": 0})

            pool = pi.TrainPool(root / "pool.tmp", BOS, 32_768)
            train_stats = pi.FilterStats()
            source = FakeSource({"train": {"t.parquet": train_groups}})
            pi.collect_train_pool(source, source.list_files("train"), pool, target, 1, 1337, dedup,
                                  train_stats, TOKENIZER, 4, max_rounds=1, log=lambda *_: None)
            pool.close()
            self.assertEqual(sorted(pool.source_ids), ["t3", "t4", "t5"])
            self.assertEqual(train_stats.as_dict(), {"considered": 7, "kept": 3, "removed_empty": 1,
                                                     "removed_exact_duplicate": 2, "removed_near_duplicate": 1,
                                                     "removed_special_token": 0})
            self.assertEqual(len(dedup.near), 3, "train documents must not enter the eval index")


class SpecialTokenTests(unittest.TestCase):
    def test_literal_bos_string_in_text_would_forge_a_document_boundary(self):
        ids = TOKENIZER.encode("prima <|bos|> dopo", add_special_tokens=False).ids
        self.assertIn(BOS, ids)  # why such documents must be dropped
        self.assertIn("<|bos|>", pi.special_token_strings(TOKENIZER))
        self.assertEqual(len(pi.special_token_strings(TOKENIZER)), 9)

    def test_eval_documents_with_special_token_strings_are_dropped_and_counted(self):
        rng = random.Random(3)
        clean = [make_text(rng) for _ in range(3)]
        docs = [pi.Doc(clean[0], "e0"), pi.Doc(make_text(rng) + "\n<|bos|>" + make_text(rng), "forged-bos"),
                pi.Doc(clean[1], "e1"), pi.Doc("Testo con <|user_start|> dentro.\n" + make_text(rng), "forged-user"),
                pi.Doc(clean[2], "e2")]
        target = sum(len(TOKENIZER.encode(text, add_special_tokens=False).ids) + 1 for text in clean)
        with tempfile.TemporaryDirectory() as directory:
            dedup = pi.Deduplicator(pi.NearDupIndex(50, 0.5), special_tokens=pi.special_token_strings(TOKENIZER))
            stats = pi.FilterStats()
            writer = pi.TokenFileWriter(Path(directory) / "dev_it.bin", BOS, 32_768)
            self.assertEqual(pi.fill_split(docs, 0, writer, target, dedup, stats, TOKENIZER, 2), len(docs))
            info = writer.close()
            self.assertEqual((stats.considered, stats.kept, stats.removed_special_token), (5, 3, 2))
            tokens, segs = segments(Path(directory) / info["file"])
            self.assertEqual(int(np.count_nonzero(tokens == BOS)), info["documents"])
            self.assertEqual(info["documents"], 3)

    def test_train_documents_with_special_token_strings_are_dropped_and_counted(self):
        splits = toy_corpus()
        rng = random.Random(4)
        forged = pi.Doc(make_text(rng) + " <|bos|> " + make_text(rng), "train-forged")
        for group in splits["train"][sorted(splits["train"])[0]]:
            group.insert(0, forged)
        with tempfile.TemporaryDirectory() as directory:
            # train_row_groups equals the 20 available row groups, so every forged copy is read.
            metadata = run(directory, splits, train_tokens=20_000)
            self.assertEqual(metadata["dedup"]["stats"]["train_pool"]["removed_special_token"], 5)
            self.assertIn("<|bos|>", metadata["special_token_strings"])
            for name in pi.SPLITS:
                info = metadata["splits"][name]
                tokens, _ = segments(Path(directory) / info["file"])
                self.assertEqual(int(np.count_nonzero(tokens == BOS)), info["documents"])
                index = (Path(directory) / info["document_index"]).read_text(encoding="utf-8")
                self.assertNotIn("forged", index)

    def test_writer_rejects_a_second_bos_inside_a_document(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = pi.TokenFileWriter(Path(directory) / "dev_it.bin", BOS, 32_768)
            with self.assertRaisesRegex(ValueError, "BOS"):
                writer.add_tokens(np.array([BOS, 5, BOS, 6], dtype="<u2"), 4, 4, "forged")
            writer.add([5, 6], "ab", "ok")
            writer.bos_tokens += 1  # simulate a corrupted count: close must refuse to publish
            with self.assertRaisesRegex(ValueError, "BOS tokens for 1 documents"):
                writer.close()
            self.assertEqual(list(Path(directory).iterdir()), [])


class MetadataTests(unittest.TestCase):
    REQUIRED = ("format_version", "tokenizer_sha256", "bos_token_id", "vocab_size", "seed", "source",
                "splits", "dedup")

    def test_metadata_is_complete_and_hashes_match(self):
        splits = toy_corpus()
        texts = all_texts(splits)
        with tempfile.TemporaryDirectory() as directory:
            metadata = run(directory, splits)
            json.dumps(metadata)  # serializable
            for key in self.REQUIRED:
                self.assertIn(key, metadata)
            self.assertEqual(metadata["tokenizer_sha256"], TOKENIZER_SHA256)
            self.assertEqual(metadata["bos_token_id"], BOS)
            self.assertEqual(metadata["vocab_size"], 32_768)
            self.assertEqual(metadata["source"]["revision"], pi.REVISION)
            self.assertTrue(metadata["source"]["train_files"] and metadata["source"]["eval_files"])
            for name in pi.SPLITS:
                info = metadata["splits"][name]
                path = Path(directory) / info["file"]
                self.assertEqual(info["file"], f"{name}_it.bin")
                self.assertEqual(info["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(info["tokens"] * 2, path.stat().st_size)
                tokens, docs = segments(path)
                self.assertEqual(info["documents"], len(docs))
                ids = [r.split("\t")[5] for r in (Path(directory) / info["document_index"]).read_text(
                    encoding="utf-8").splitlines()[1:]]
                self.assertEqual(info["utf8_bytes"], sum(len(texts[i].encode("utf-8")) for i in ids))
                stats = metadata["dedup"]["stats"]["train_pool" if name == "train" else name]
                self.assertGreaterEqual(stats["kept"], info["documents"])
            self.assertFalse(any(p.name.endswith(".tmp") for p in Path(directory).iterdir()))


class DeterminismTests(unittest.TestCase):
    def test_same_seed_same_bytes_and_other_seed_differs(self):
        splits = toy_corpus()
        hashes = []
        for seed in (1337, 1337, 7):
            with tempfile.TemporaryDirectory() as directory:
                metadata = run(directory, splits, seed=seed)
                hashes.append({name: metadata["splits"][name]["sha256"] for name in pi.SPLITS})
                metadata.pop("timings_seconds")
                hashes[-1]["metadata"] = json.dumps(metadata, sort_keys=True)
        self.assertEqual(hashes[0], hashes[1])
        self.assertNotEqual(hashes[0]["train"], hashes[2]["train"])
        self.assertNotEqual(hashes[0]["dev"], hashes[2]["dev"])

    def test_row_group_plan_is_seeded_and_proportional(self):
        files = [pi.SourceFile(f"f{i}", size) for i, size in enumerate((4_800, 4_800, 1_300, 80))]
        a = pi.row_group_quotas(files, 500, 1337, 0)
        self.assertEqual(a, pi.row_group_quotas(files, 500, 1337, 0))
        self.assertLessEqual(abs(sum(a) - 500), len(files))
        self.assertEqual(a[0] // 10, 4_800 * 500 // 10_980 // 10)
        order = pi.file_row_group_order(50, 1337, 3)
        self.assertEqual(sorted(order.tolist()), list(range(50)))
        self.assertTrue(np.array_equal(order, pi.file_row_group_order(50, 1337, 3)))
        self.assertFalse(np.array_equal(order, pi.file_row_group_order(50, 1337, 4)))


if __name__ == "__main__":
    unittest.main()
