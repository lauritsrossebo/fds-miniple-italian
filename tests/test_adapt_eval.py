"""CPU checks for Italian scoring (bits per byte) and evaluator compatibility of adapt.py outputs."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt_fixtures import BOS, TOKENIZER, TinyRun, read_metrics, tiny_model  # noqa: E402
import adapt  # noqa: E402
import evaluate_italian  # noqa: E402
import evaluate_loss  # noqa: E402


def temp_dir():
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


class BitsPerByteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = adapt.TokenByteTable(TOKENIZER)

    def test_hand_computed_bits_per_byte(self):
        tok = self.table.tokenizer
        per, e_acute, space_l = tok.token_to_id("Per"), tok.token_to_id("Ã©"), tok.token_to_id("Ġl")
        # "Per" = 3 bytes, "é" = 2 bytes (0xC3 0xA9), " l" = 2 bytes; BOS represents no text.
        self.assertEqual([int(self.table.lengths[i]) for i in (per, e_acute, space_l, BOS)], [3, 2, 2, 0])
        result = adapt.bits_per_byte([1.0, 2.0, 0.5, 3.0], [per, e_acute, BOS, space_l], self.table)
        self.assertEqual(result["utf8_bytes"], 7)
        self.assertEqual(result["special_targets"], 1)
        self.assertAlmostEqual(result["special_nats_sum"], 0.5)
        self.assertAlmostEqual(result["bpb"], 6.0 / (math.log(2) * 7))

    def test_byte_table_matches_utf8_of_italian_text(self):
        for text in ("Perché l'università è così — città 🌍", "Ciao!\nCome stai? Più però già.",
                     "àèéìòù ÀÈÉÌÒÙ «virgolette» 1.234,56 €"):
            ids = self.table.tokenizer.encode(text, add_special_tokens=False).ids
            self.assertEqual(self.table.byte_count(ids), len(text.encode("utf-8")))
            self.assertEqual(self.table.byte_count(ids),
                             len(self.table.tokenizer.decode(ids).encode("utf-8")))

    def test_score_rows_bpb_matches_hand_computation_on_documents(self):
        texts = ["Il gatto è sul tavolo.", "Perché no? È già così, città!"]
        ids = []
        for text in texts:
            ids += [BOS] + self.table.tokenizer.encode(text, add_special_tokens=False).ids
        stream = np.asarray(ids, dtype=np.uint16)
        seq_len = len(stream) - 1  # one row: every token after the first BOS is a target
        model = tiny_model(seed=7, seq_len=seq_len)
        result = adapt.score_rows(model, stream, 1, seq_len, 1, torch.device("cpu"), torch.float32,
                                  self.table)
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(stream[:-1], dtype=torch.long)[None], return_logits=True)["logits"][0]
            nll = torch.nn.functional.cross_entropy(logits.double(), torch.tensor(stream[1:], dtype=torch.long),
                                                    reduction="none").numpy()
        targets = stream[1:]
        is_bos = targets == BOS
        self.assertEqual(int(is_bos.sum()), 1)  # the second document's BOS
        expected_bytes = sum(len(t.encode("utf-8")) for t in texts)
        self.assertEqual(result["utf8_bytes"], expected_bytes)
        self.assertEqual(result["special_targets"], 1)
        self.assertAlmostEqual(result["ce"], float(nll.mean()), places=5)
        self.assertAlmostEqual(result["bpb"], float(nll[~is_bos].sum()) / (math.log(2) * expected_bytes),
                               places=5)


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = temp_dir()
        cls.root = Path(cls._tmp.name)
        cls.tiny = TinyRun(cls.root, updates=4)
        cls.out = cls.root / "run"
        cls.tiny.main(cls.out)
        cls.records = read_metrics(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_evaluate_italian_scores_snapshots_and_base(self):
        snapshot = self.out / "snapshots" / "step_000004.pt"
        report = evaluate_italian.main([
            "--checkpoint", str(snapshot), "--data-dir", str(self.tiny.it_dir), "--split", "dev",
            "--rows", "4", "--seq-len", "16", "--batch-size", "3", "--device", "cpu",
            "--tokenizer", str(TOKENIZER), "--out", str(self.root / "it_dev.json")])
        logged = next(r for r in self.records if r["event"] == "validation" and r["step"] == 4)
        self.assertAlmostEqual(report["ce"], logged["it_dev_ce"], places=6)
        self.assertAlmostEqual(report["bpb"], logged["it_dev_bpb"], places=6)
        self.assertEqual(report["checkpoint_sha256"], adapt.sha256_file(snapshot))
        self.assertEqual(report["data_sha256"], adapt.sha256_file(self.tiny.it_dir / "dev_it.bin"))
        self.assertEqual((report["rows"], report["batch_size"], report["dtype"]), (4, 3, "torch.float32"))
        self.assertEqual(report["lineage"]["adaptation"]["adaptation_tokens"], 4 * 160)
        self.assertEqual(report["split_utf8_bytes_token_table"], report["split_utf8_bytes_metadata"])
        self.assertEqual(json.loads((self.root / "it_dev.json").read_text())["ce"], report["ce"])
        base = evaluate_italian.main([
            "--checkpoint", str(self.tiny.init), "--data-dir", str(self.tiny.it_dir), "--split", "test",
            "--seq-len", "16", "--device", "cpu", "--tokenizer", str(TOKENIZER),
            "--out", str(self.root / "it_test.json")])
        self.assertEqual(base["rows"], (600 - 1) // 16)  # default: every complete row
        self.assertEqual(base["lineage"]["training_tokens"], 3200)
        logged0 = next(r for r in self.records if r["event"] == "validation" and r["step"] == 0)
        self.assertNotEqual(logged0["it_dev_ce"], logged["it_dev_ce"])

    def test_course_loss_evaluator_loads_snapshot_and_final_checkpoint(self):
        data = self.root / "en_eval"
        data.mkdir(exist_ok=True)
        shutil.copy2(TOKENIZER, data / "tokenizer.json")
        shutil.copy2(self.tiny.en_val, data / "val_l2.bin")
        (data / "metadata.json").write_text(json.dumps({
            "format_version": 2, "vocab_size": 32768,
            "tokenizer": {"sha256": adapt.TOKENIZER_SHA256},
            "files": {"val_l2.bin": self.tiny.en_val_tokens}}))
        # Update 4 is the final update: its snapshot and final.pt hold the same weights.
        logged = next(r for r in self.records if r["event"] == "validation" and r["step"] == 4)
        for checkpoint in (self.out / "snapshots" / "step_000004.pt", self.out / "final.pt"):
            out = self.root / f"en_{checkpoint.stem}.json"
            argv = ["evaluate_loss.py", "--checkpoint", str(checkpoint), "--data-dir", str(data),
                    "--out", str(out), "--batch-size", "2", "--device", "cpu"]
            with patch.object(evaluate_loss, "SEQUENCES", 4), patch.object(evaluate_loss, "SEQ_LEN", 16), \
                    patch.object(evaluate_loss, "VALIDATION_SHA256", self.tiny.en_val_sha), \
                    patch.object(sys, "argv", argv):
                evaluate_loss.main()
            report = json.loads(out.read_text())
            self.assertEqual(report["step"], 4)
            self.assertEqual(report["training_tokens"], 4 * 160)  # adaptation tokens only
            self.assertAlmostEqual(report["loss"], logged["en_l2_ce"], places=5)

    @unittest.skipUnless(importlib.util.find_spec("lm_eval"), "lm_eval (requirements-eval.txt) not installed")
    def test_course_benchmark_harness_loads_snapshot(self):
        sys.path.insert(0, str(Path(adapt.ROOT) / "scripts"))
        import evaluate as course_evaluate

        harness = course_evaluate.MiniPLEHarness(self.out / "snapshots" / "step_000004.pt",
                                                 adapt.ROOT / "baselines/validation", 2)
        self.assertEqual(harness.step, 4)


if __name__ == "__main__":
    unittest.main()
