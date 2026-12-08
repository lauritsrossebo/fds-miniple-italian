"""Offline checks for scripts/tokenizer_stats.py helpers (no network)."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import tokenizer_stats as ts

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))


class TokenizerStatsTests(unittest.TestCase):
    def test_partial_utf8_tokens_flag_split_characters_only(self):
        partial = ts.partial_utf8_tokens(TOKENIZER)
        ids = TOKENIZER.encode(" è", add_special_tokens=False).ids  # 'Ġ\xc3' + '\xa8': split letter
        self.assertEqual(len(ids), 2)
        self.assertTrue(all(partial[i] for i in ids))
        whole = TOKENIZER.encode("Ciao, come stai?", add_special_tokens=False).ids
        self.assertFalse(any(partial[i] for i in whole))
        self.assertFalse(partial[TOKENIZER.token_to_id(ts.BOS_TOKEN)])

    def test_english_documents_keeps_only_complete_documents(self):
        texts = ["The first document.", "A second one, longer than the first.", "Truncated tail"]
        bos = TOKENIZER.token_to_id(ts.BOS_TOKEN)
        stream = []
        for text in texts:
            stream += [bos] + TOKENIZER.encode(text, add_special_tokens=False).ids
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "val.bin"
            np.asarray(stream, dtype="<u2").tofile(path)
            self.assertEqual(ts.english_documents(path, TOKENIZER, 10), texts[:2])
            self.assertEqual(ts.english_documents(path, TOKENIZER, 1), texts[:1])

    def test_describe_counts(self):
        stats = ts.describe(["perché sì", "casa"], TOKENIZER, ts.partial_utf8_tokens(TOKENIZER), None)
        self.assertEqual(stats["documents"], 2)
        self.assertEqual(stats["utf8_bytes"], len("perché sì".encode()) + 4)
        self.assertEqual(stats["characters"], 13)
        self.assertAlmostEqual(stats["tokens_per_utf8_byte"], stats["tokens"] / stats["utf8_bytes"])
        self.assertEqual(stats["unk_token_share"], 0.0)


if __name__ == "__main__":
    unittest.main()
