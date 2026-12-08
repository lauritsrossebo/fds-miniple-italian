"""CPU correctness checks for the continued-pretraining trainer (adapt.py).

Tiny models and synthetic temporary token streams only; nothing is downloaded.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt_fixtures import (  # noqa: E402
    SEQ_LEN, TOKENIZER, TinyRun, read_metrics, tiny_model, write_course_checkpoint,
    write_english_val, write_stream,
)
import adapt  # noqa: E402
from train import MemmapTokenLoader, make_optimizer  # noqa: E402


def temp_dir():
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def tiny_args(*extra):
    return adapt.parse_args(["--out-dir", "unused", "--replay-share", "0", "--adapt-tokens", "1",
                             "--seq-len", str(SEQ_LEN), "--attn", "sdpa",
                             "--loss-backend", "chunked", *extra])


class WeightOnlyLoadTests(unittest.TestCase):
    def test_weights_only_load_reproduces_logits_and_starts_fresh(self):
        source = tiny_model(seed=11)
        with temp_dir() as directory:
            path = Path(directory) / "course.pt"
            write_course_checkpoint(path, source, step=9, tokens_per_step=320)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertTrue(payload["optimizer"]["state"], "fixture must carry optimizer state")
            loaded, cfg, lineage = adapt.load_init_weights(path, tiny_args())
            self.assertEqual(lineage["inherited_tokens"], 10 * 320)
            self.assertEqual(lineage["init_checkpoint_sha256"], adapt.sha256_file(path))
            self.assertEqual(lineage["init_checkpoint_kind"], "course-full-checkpoint")
        source.eval()
        loaded.eval()
        x = torch.randint(0, 32_768, (3, SEQ_LEN), generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            self.assertTrue(torch.equal(source(x, return_logits=True)["logits"],
                                        loaded(x, return_logits=True)["logits"]))
        for (name, a), (_, b) in zip(source.state_dict().items(), loaded.state_dict().items()):
            self.assertTrue(torch.equal(a, b), name)
        # Fresh optimizer with the course grouping and re-warmed peaks.
        opt_args = type("A", (), dict(lr=6e-4 * 0.5, muon_lr=8e-4 * 0.5, weight_decay=0.1, beta1=0.9,
                                      beta2=0.95, muon_momentum=0.95, muon_ns_steps=5, compile=False))()
        optimizer = make_optimizer(loaded, opt_args, torch.device("cpu"))
        self.assertEqual(len(optimizer.state), 0)
        self.assertEqual(len(optimizer.adamw.state), 0)
        self.assertEqual([g["kind"] for g in optimizer.param_groups], ["muon", "adamw"])
        self.assertAlmostEqual(optimizer.param_groups[0]["initial_lr"], 4e-4)
        self.assertAlmostEqual(optimizer.param_groups[1]["initial_lr"], 3e-4)
        self.assertEqual(adapt.adaptation_lr_factor(0, 100, 4), 0.25)

    def test_strict_load_rejects_missing_weights(self):
        model = tiny_model()
        with temp_dir() as directory:
            path = Path(directory) / "course.pt"
            write_course_checkpoint(path, model)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            del payload["model"]["final_norm.weight"]
            torch.save(payload, path)
            with self.assertRaises(RuntimeError):
                adapt.load_init_weights(path, tiny_args())

    def test_course_checkpoint_is_refused_as_resume(self):
        with temp_dir() as directory:
            run = TinyRun(Path(directory))
            with self.assertRaisesRegex(ValueError, "never as --resume"):
                run.main(Path(directory) / "out", "--resume", str(run.init), init=False)
            self.assertFalse((Path(directory) / "out" / "metrics.jsonl").exists())


class ScheduleTests(unittest.TestCase):
    def test_lr_factor_at_key_steps(self):
        total, warmup = 22, 5
        f = [adapt.adaptation_lr_factor(s, total, warmup) for s in range(total)]
        self.assertAlmostEqual(f[0], 1 / 5)                 # start
        self.assertEqual(f[warmup - 1], 1.0)                # end of warmup
        self.assertEqual(f[warmup], 1.0)                    # first decay update
        self.assertAlmostEqual(f[warmup + 8], 0.5)          # decay midpoint
        self.assertEqual(f[-1], 0.0)                        # final update
        self.assertTrue(all(a > b for a, b in zip(f[warmup:], f[warmup + 1:])))

    def test_budget_is_whole_updates_with_exact_source_split(self):
        plan = adapt.plan_schedule(400_097_280, 20, 4, 2048, 0.2, 0.02)
        self.assertEqual(plan["total_steps"], 2442)
        self.assertEqual(plan["total_scheduled_tokens"], 400_097_280)
        self.assertEqual(plan["warmup_steps"], 49)
        self.assertEqual(plan["replay_rows_per_update"], 16)
        self.assertEqual(plan["scheduled_tokens_by_source"],
                         {"italian": 320_077_824, "english_replay": 80_019_456})
        self.assertEqual(adapt.plan_schedule(400_000_000, 20, 4, 2048, 0.0, 0.02)["total_steps"], 2441)
        with self.assertRaisesRegex(ValueError, "whole number"):
            adapt.plan_schedule(400_000_000, 20, 4, 2048, 0.33, 0.02)
        with self.assertRaisesRegex(ValueError, "at least one update"):
            adapt.plan_schedule(1000, 20, 4, 2048, 0.2, 0.02)


class MixtureTests(unittest.TestCase):
    def make(self, directory, it_tokens=2000, en_tokens=2000, replay_rows=2, micro=5, accum=2):
        it_path, en_path = Path(directory) / "it.bin", Path(directory) / "en.bin"
        write_stream(it_path, np.arange(it_tokens) % 10_000)
        write_stream(en_path, 20_000 + np.arange(en_tokens) % 10_000)
        italian = adapt.TokenStream(it_path, "italian", SEQ_LEN)
        english = adapt.TokenStream(en_path, "english_replay", SEQ_LEN)
        return adapt.ReplayMixture(italian, english, micro, accum, replay_rows)

    def test_proportions_and_counters_are_exact(self):
        with temp_dir() as directory:
            mixture = self.make(directory, replay_rows=3, micro=5, accum=2)  # 30% of 10 rows
            it_rows, en_rows = [], []
            for update in range(1, 9):
                en_this = 0
                for micro in range(2):
                    x, y = mixture.next_microbatch_numpy(micro)
                    np.testing.assert_array_equal(y[:, :-1], x[:, 1:])
                    for row_x, row_y in zip(x, y):
                        (en_rows if row_x[0] >= 20_000 else it_rows).append((row_x, row_y))
                        en_this += row_x[0] >= 20_000
                self.assertEqual(en_this, 3)
                self.assertEqual(mixture.consumed_tokens(),
                                 {"italian": update * 7 * SEQ_LEN, "english_replay": update * 3 * SEQ_LEN})
            self.assertEqual([mixture.rows_for_microbatch(m) for m in range(2)], [(3, 2), (4, 1)])
            # Each source is read contiguously and every target is the next stream token.
            it_x = np.concatenate([r[0] for r in it_rows])
            it_y = np.concatenate([r[1] for r in it_rows])
            np.testing.assert_array_equal(it_x, np.arange(len(it_x)) % 10_000)
            np.testing.assert_array_equal(it_y, (np.arange(len(it_x)) + 1) % 10_000)
            en_x = np.concatenate([r[0] for r in en_rows])
            np.testing.assert_array_equal(en_x, 20_000 + np.arange(len(en_x)) % 10_000)
            total = sum(mixture.consumed_tokens().values())
            self.assertEqual(mixture.consumed_tokens()["english_replay"] * 10, total * 3)

    def test_running_out_raises_instead_of_wrapping(self):
        with temp_dir() as directory:
            # English has room for exactly 3 updates of 2 rows (3*2*16+1 = 97 tokens).
            mixture = self.make(directory, en_tokens=97, replay_rows=2, micro=5, accum=2)
            for _ in range(3):
                for micro in range(2):
                    mixture.next_microbatch_numpy(micro)
            before = mixture.consumed_tokens()
            with self.assertRaises(adapt.StreamExhausted):
                mixture.next_microbatch_numpy(0)
            self.assertEqual(mixture.consumed_tokens()["english_replay"], before["english_replay"])

    def test_replay_requires_an_english_stream(self):
        with temp_dir() as directory:
            path = Path(directory) / "it.bin"
            write_stream(path, np.arange(500))
            italian = adapt.TokenStream(path, "italian", SEQ_LEN)
            with self.assertRaises(ValueError):
                adapt.ReplayMixture(italian, None, 5, 2, 2)
            r0 = adapt.ReplayMixture(italian, None, 5, 2, 0)
            x, _ = r0.next_microbatch_numpy(0)
            self.assertEqual(x.shape, (5, SEQ_LEN))
            self.assertEqual(r0.consumed_tokens(), {"italian": 5 * SEQ_LEN, "english_replay": 0})


class ValidationAndTargetTests(unittest.TestCase):
    def test_validation_changes_no_model_rng_or_loader_state(self):
        model = tiny_model(seed=3)
        model.train()
        table = adapt.TokenByteTable(TOKENIZER)
        with temp_dir() as directory:
            root = Path(directory)
            mixture = MixtureTests().make(directory)
            mixture.next_microbatch_numpy(0)
            write_english_val(root / "val.bin", tokens=200)
            en_loader = MemmapTokenLoader(root / "val.bin", 5, SEQ_LEN, torch.device("cpu"), seed=1)
            en_loader.next_batch()
            dev = np.asarray(np.random.default_rng(0).integers(0, 32_000, 200), dtype=np.uint16)
            args = tiny_args("--micro-batch", "5", "--it-dev-rows", "4", "--en-val-sequences", "4")
            torch.manual_seed(99)
            np.random.seed(99)
            random.seed(99)
            params = {k: v.clone() for k, v in model.state_dict().items()}
            rng = (torch.get_rng_state(), np.random.get_state()[1].copy(), random.getstate())
            mix_state, en_state = mixture.state_dict(), en_loader.state_dict()
            first = adapt.run_validation(model, dev, en_loader, args, torch.device("cpu"),
                                         torch.float32, table)
            second = adapt.run_validation(model, dev, en_loader, args, torch.device("cpu"),
                                          torch.float32, table)
            self.assertEqual(first, second)
            self.assertTrue(model.training)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, params[key]), key)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng[0]))
            np.testing.assert_array_equal(np.random.get_state()[1], rng[1])
            self.assertEqual(random.getstate(), rng[2])
            self.assertEqual(mixture.state_dict(), mix_state)
            self.assertEqual(en_loader.state_dict(), en_state)
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_ce_matches_manual_next_token_computation(self):
        model = tiny_model(seed=4)
        table = adapt.TokenByteTable(TOKENIZER)
        stream = np.asarray(np.random.default_rng(1).integers(0, 32_768, 3 * SEQ_LEN + 1), dtype=np.uint16)
        result = adapt.score_rows(model, stream, 3, SEQ_LEN, 2, torch.device("cpu"), torch.float32, table)
        model.eval()
        manual = []
        with torch.no_grad():
            for row in range(3):
                x = torch.tensor(stream[row * SEQ_LEN:(row + 1) * SEQ_LEN], dtype=torch.long)[None]
                logits = model(x, return_logits=True)["logits"][0].double()
                for t in range(SEQ_LEN):
                    target = int(stream[row * SEQ_LEN + t + 1])  # the next token in the raw stream
                    manual.append(-torch.log_softmax(logits[t], -1)[target].item())
            x = torch.tensor(stream[:-1], dtype=torch.long).view(3, SEQ_LEN)
            y = torch.tensor(stream[1:], dtype=torch.long).view(3, SEQ_LEN)
            course_ce = float(model(x, y))
        self.assertEqual(result["targets"], 3 * SEQ_LEN)
        self.assertAlmostEqual(result["ce"], float(np.mean(manual)), places=5)
        self.assertAlmostEqual(result["ce"], course_ce, places=5)
        self.assertAlmostEqual(result["perplexity"], math.exp(result["ce"]), places=6)


class EndToEndTests(unittest.TestCase):
    def test_run_logs_exact_tokens_validation_and_checkpoints(self):
        with temp_dir() as directory:
            run = TinyRun(Path(directory), updates=8)
            out = Path(directory) / "r20"
            run.main(out)
            records = read_metrics(out)
            start = records[0]
            self.assertEqual(start["event"], "start")
            self.assertEqual(start["lineage"]["inherited_tokens"], 3200)
            self.assertEqual(start["lineage"]["init_checkpoint_sha256"], adapt.sha256_file(run.init))
            self.assertEqual(start["schedule"]["total_steps"], 8)
            self.assertEqual(start["schedule"]["adapt_tokens_requested"], 8 * 160 + 50)
            self.assertEqual(start["sources"]["english_replay"]["sha256"], run.replay_sha)
            self.assertIn("commit", start["git"])
            self.assertIn("torch", start["environment"])
            train = [r for r in records if r["event"] == "train"]
            self.assertEqual([r["step"] for r in train], list(range(1, 9)))
            for r in train:
                self.assertEqual(r["tokens_by_source"], {"italian": r["step"] * 8 * SEQ_LEN,
                                                         "english_replay": r["step"] * 2 * SEQ_LEN})
                self.assertEqual(r["tokens"], r["step"] * 160)
            self.assertEqual(train[-1]["lr_factor"], 0.0)
            self.assertAlmostEqual(train[0]["lr_factor"], 0.5)  # warmup = ceil(0.25 * 8) = 2
            validation = [r for r in records if r["event"] == "validation"]
            self.assertEqual([r["step"] for r in validation], [0, 4, 8])
            for r in validation:
                self.assertTrue(r["full_vocabulary"])
                self.assertIn("tokens_by_source", r)
                for key in ("it_dev_ce", "it_dev_bpb", "en_l2_ce"):
                    self.assertTrue(math.isfinite(r[key]))
            for step in (4, 8):
                snap = torch.load(out / "snapshots" / f"step_{step:06d}.pt", map_location="cpu",
                                  weights_only=False)
                self.assertEqual(snap["format"], adapt.SNAPSHOT_FORMAT)
                self.assertNotIn("optimizer", snap)
                self.assertTrue(all(v.dtype != torch.bfloat16 for v in snap["model"].values()))
                self.assertEqual(snap["adaptation"]["adaptation_tokens"], step * 160)
            complete = records[-1]
            self.assertEqual(complete["event"], "complete")
            self.assertEqual(complete["tokens"], 1280)
            self.assertEqual(complete["tokens_by_source"], {"italian": 1024, "english_replay": 256})
            final = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
            self.assertEqual(final["format"], adapt.FULL_FORMAT)
            self.assertEqual(final["step"], 7)
            self.assertTrue((out / "train.log").read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                run.main(out)

    def test_resume_reproduces_uninterrupted_run(self):
        with temp_dir() as directory:
            run = TinyRun(Path(directory), updates=8)
            full, part = Path(directory) / "full", Path(directory) / "part"
            run.main(full)
            self.assertEqual(run.main(part, "--stop-after-updates", "5"), {"stopped_at": 5})
            self.assertFalse((part / "final.pt").exists())
            run.main(part, "--resume", str(part / "latest.pt"), init=False)

            def by_step(out, event, key):
                return {r["step"]: r[key] for r in read_metrics(out) if r["event"] == event}

            self.assertEqual(by_step(full, "train", "loss"), by_step(part, "train", "loss"))
            self.assertEqual(by_step(full, "train", "tokens_by_source"),
                             by_step(part, "train", "tokens_by_source"))
            self.assertEqual(by_step(full, "validation", "it_dev_ce"),
                             by_step(part, "validation", "it_dev_ce"))
            self.assertEqual(by_step(full, "validation", "en_l2_ce"),
                             by_step(part, "validation", "en_l2_ce"))
            a = torch.load(full / "final.pt", map_location="cpu", weights_only=False)
            b = torch.load(part / "final.pt", map_location="cpu", weights_only=False)
            for key, value in a["model"].items():
                self.assertTrue(torch.equal(value, b["model"][key]), key)
            self.assertEqual(a["adaptation"], b["adaptation"])

    def test_r0_needs_no_replay_and_budget_beyond_data_fails_early(self):
        with temp_dir() as directory:
            run = TinyRun(Path(directory), updates=4)
            out = Path(directory) / "r0"
            run.main(out, share="0")
            complete = read_metrics(out)[-1]
            self.assertEqual(complete["tokens_by_source"], {"italian": 640, "english_replay": 0})
            run.updates = 1000  # far more Italian rows than the 4,000-token synthetic train split
            with self.assertRaises(adapt.StreamExhausted):
                run.main(Path(directory) / "too_big")
            self.assertFalse((Path(directory) / "too_big" / "metrics.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
