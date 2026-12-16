"""CPU checks for the Italian benchmark runner and the qualitative sample generator (D-301, D-302).

Nothing is downloaded. The lm_eval-dependent tests are skipped when requirements-eval.txt is not
installed (as in CI); they then use a local JSON copy in place of the Hugging Face dataset.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import pathlib
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt_fixtures import BOS, ROOT, TOKENIZER_SHA256, tiny_model  # noqa: E402

HAS_LM_EVAL = importlib.util.find_spec("lm_eval") is not None


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"miniple_test_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_script("evaluate_italian_benchmarks")
samples = load_script("generate_italian_samples")


class SavedOnLinux:
    """Pickles as a PosixPath on every system, like the run arguments in the course checkpoints."""

    def __reduce__(self):
        return pathlib.PosixPath, ("runs/50b/latest.pt",)


class LinuxCheckpointTests(unittest.TestCase):
    def test_checkpoint_with_linux_paths_loads_on_every_system(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "linux.pt"
            model = tiny_model(seed=4, seq_len=32)
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg), "step": 0,
                        "args": {"resume": SavedOnLinux()}}, path)
            original = pathlib.PosixPath
            if os.name == "nt":  # the failure this guards against
                with self.assertRaises(NotImplementedError):
                    torch.load(path, map_location="cpu", weights_only=False)
            with bench.linux_paths_loadable():
                state = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(state["args"]["resume"].as_posix(), "runs/50b/latest.pt")
            loaded = samples.load_model(path, "sdpa", torch.device("cpu"))
            for name, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded.state_dict()[name]), name)
            with self.assertRaises(RuntimeError), bench.linux_paths_loadable():
                raise RuntimeError("a failed load")
            self.assertIs(pathlib.PosixPath, original)  # restored, also after an error


class BenchmarkReportTests(unittest.TestCase):
    def test_primary_scores_and_evalita_summary(self):
        results = {"xcopa_it": {"acc,none": 0.61, "acc_stderr,none": 0.02},
                   "hellaswag_it": {"acc,none": 0.27, "acc_norm,none": 0.29, "acc_norm_stderr,none": 0.005},
                   "evalita-mp_faq_prompt-1": {"acc,none": 0.40},
                   "evalita-mp_faq_prompt-3": {"acc,none": 0.25},
                   "not_ours": {"acc,none": 1.0}}
        scores = bench.primary_scores(results)
        self.assertEqual(set(scores), {"xcopa_it", "hellaswag_it", "evalita-mp_faq_prompt-1",
                                       "evalita-mp_faq_prompt-3"})
        self.assertEqual(scores["hellaswag_it"]["metric"], "acc_norm")  # normalised, as in the course
        self.assertAlmostEqual(scores["hellaswag_it"]["value"], 0.29)
        self.assertEqual(scores["xcopa_it"]["chance"], 0.5)
        summary = bench.evalita_faq_summary(scores)
        self.assertAlmostEqual(summary["mean_acc"], 0.325)
        self.assertEqual(summary["best_prompt"], "evalita-mp_faq_prompt-1")
        self.assertFalse(summary["complete"])  # 2 of the 6 prompts
        self.assertIsNone(bench.evalita_faq_summary({"xcopa_it": scores["xcopa_it"]}))

    def test_unpinned_dataset_is_refused(self):
        with self.assertRaises(ValueError):
            bench.revision_for("cambridgeltl/xcopa", {"datasets": {}})
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            bench.load_revisions(Path(tmp) / "missing.json")


class SampleIndicatorTests(unittest.TestCase):
    def test_language_shares(self):
        italian = samples.language_shares("Il gatto è sul tavolo perché la casa della nonna non ha sedie.")
        english = samples.language_shares("The cat is on the table because the house has no chairs.")
        self.assertEqual(italian["en_share"], 0.0)
        self.assertEqual(english["en_share"], 1.0)
        self.assertIsNone(samples.language_shares("Roma 2026!")["en_share"])
        self.assertEqual(samples.language_shares("dell'università")["it_function_words"], 0)

    def test_repeated_ngram_share(self):
        self.assertEqual(samples.repeated_ngram_share([1, 2, 3, 4, 5]), 0.0)
        self.assertAlmostEqual(samples.repeated_ngram_share([1, 2, 3, 4, 1, 2, 3, 4]), 1 / 5)
        self.assertIsNone(samples.repeated_ngram_share([1, 2]))


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model(seed=5, seq_len=32).eval()
        self.prompt = [BOS, 101, 202, 303]

    def test_greedy_matches_full_forward_argmax(self):
        new, _ = samples.generate(self.model, self.prompt, 6, "greedy", bos=-1,
                                  device=torch.device("cpu"), autocast_dtype=None)
        ids = list(self.prompt)
        with torch.no_grad():
            for _ in range(6):
                logits = self.model(torch.tensor([ids]), return_logits=True)["logits"][0, -1]
                ids.append(int(logits.argmax()))
        self.assertEqual(new, ids[len(self.prompt):])

    def test_context_is_cropped_to_the_model_window(self):
        long_prompt = [BOS] + list(range(1, 40))  # longer than max_seq_len = 32
        new, _ = samples.generate(self.model, long_prompt, 3, "greedy", bos=-1,
                                  device=torch.device("cpu"), autocast_dtype=None)
        self.assertEqual(len(new), 3)

    def test_sampling_is_reproducible_and_stops_at_bos(self):
        kwargs = dict(device=torch.device("cpu"), autocast_dtype=None, seed=11)
        first, _ = samples.generate(self.model, self.prompt, 8, "sampled", bos=-1, **kwargs)
        second, _ = samples.generate(self.model, self.prompt, 8, "sampled", bos=-1, **kwargs)
        self.assertEqual(first, second)
        # Treat the first sampled token as the document end: generation stops before emitting it.
        stopped_new, stopped = samples.generate(self.model, self.prompt, 8, "sampled", bos=first[0], **kwargs)
        self.assertEqual((stopped_new, stopped), ([], True))

    def test_top_k_one_is_greedy(self):
        logits = torch.tensor([0.1, 3.0, 2.0, -1.0])
        generator = torch.Generator().manual_seed(0)
        for _ in range(5):
            self.assertEqual(samples.sample_next(logits, "sampled", 1.0, 1, 1.0, generator), 1)

    def test_cli_writes_blind_rubric_with_matching_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, seed in (("a", 1), ("b", 2)):
                model = tiny_model(seed=seed, seq_len=64)
                torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg), "step": 0},
                           tmp / f"{name}.pt")
            argv = ["generate_italian_samples.py", "--checkpoint", f"base={tmp / 'a.pt'}",
                    "--checkpoint", f"r0={tmp / 'b.pt'}", "--out-dir", str(tmp / "out"),
                    "--only", "it01", "en02", "--max-new-tokens", "4", "--device", "cpu"]
            old_argv = sys.argv
            try:
                sys.argv = argv
                samples.main()
            finally:
                sys.argv = old_argv
            records = [json.loads(line) for line in (tmp / "out/samples.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 2 * 2 * 2)  # checkpoints x prompts x modes
            # --only keeps the seeds of a full run: position in the whole prompts file.
            self.assertEqual({r["prompt_id"]: r["seed"] for r in records if r["mode"] == "sampled"},
                             {"it01": 1337, "en02": 1337 + 21})
            self.assertTrue((tmp / "out/rubric_blind.csv").read_bytes().startswith(b"\xef\xbb\xbf"))  # for Excel
            with (tmp / "out/rubric_blind.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            key = json.loads((tmp / "out/blind_key.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), len(records))
            self.assertEqual(set(key), {row["sample_id"] for row in rows})
            self.assertNotIn("checkpoint", rows[0])  # blind: no model name in the scoring sheet
            for row in rows:  # every row's text belongs to the checkpoint its key names
                entry = key[row["sample_id"]]
                match = [r for r in records if r["checkpoint"] == entry["checkpoint"]
                         and r["mode"] == entry["mode"] and r["prompt_id"] == row["prompt_id"]]
                self.assertEqual(match[0]["continuation"], row["continuation"])
            summary = json.loads((tmp / "out/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(summary["indicators"]), {"base", "r0"})

    def test_cli_refuses_a_directory_with_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            scored = Path(tmp) / "rubric_blind.csv"
            scored.write_text("S001,scored by hand", encoding="utf-8")
            old_argv = sys.argv
            try:
                sys.argv = ["generate_italian_samples.py", "--checkpoint", f"base={Path(tmp) / 'none.pt'}",
                            "--out-dir", tmp, "--device", "cpu"]
                with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                    samples.main()
            finally:
                sys.argv = old_argv
            self.assertIn("already has content", stderr.getvalue())
            self.assertEqual(scored.read_text(encoding="utf-8"), "S001,scored by hand")
            self.assertEqual(list(Path(tmp).iterdir()), [scored])


@unittest.skipUnless(HAS_LM_EVAL, "lm_eval (requirements-eval.txt) not installed")
class HarnessTaskTests(unittest.TestCase):
    def test_all_tasks_resolve_with_pinned_revisions(self):
        from lm_eval.tasks import TaskManager
        from lm_eval.tasks._yaml_loader import load_yaml

        manager = TaskManager()
        paths = {}
        with bench.hf_evaluate_unshadowed():
            for task in bench.ITALIAN_TASKS:
                paths[task] = load_yaml(manager.task_index[task].yaml_path, resolve_func=False)["dataset_path"]
        revisions = {"datasets": {path: {"revision": f"sha-{i}"} for i, path in enumerate(sorted(set(paths.values())))}}
        _, configs, used = bench.build_configs(list(bench.ITALIAN_TASKS), revisions)
        self.assertEqual(len(configs), len(bench.ITALIAN_TASKS))
        for task, config in zip(bench.ITALIAN_TASKS, configs):
            self.assertEqual(config["output_type"], "multiple_choice")
            self.assertEqual(config["dataset_kwargs"]["revision"],
                             revisions["datasets"][config["dataset_path"]]["revision"])
        self.assertEqual(set(used), set(paths.values()))

    def test_provenance_records_hashes_precision_and_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.pt"
            model = tiny_model(seed=3, seq_len=64)
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg), "step": 0,
                        "args": {"resume": SavedOnLinux()}}, path)
            data_dir = ROOT / "baselines/validation"
            harness = bench.load_harness(path, data_dir, 2)
            record = bench.provenance(path, data_dir, harness)
            self.assertEqual(record["checkpoint_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(record["tokenizer_sha256"], TOKENIZER_SHA256)
        cuda = torch.cuda.is_available()
        self.assertEqual(record["dtype"], "torch.bfloat16" if cuda else "torch.float32")
        self.assertEqual(record["attention_backend"], "flash" if cuda else "sdpa")
        self.assertEqual(record["torch_version"], torch.__version__)
        self.assertTrue(record["datasets_version"] and record["lm_eval_version"])

    def test_course_evaluate_module_does_not_shadow_hf_evaluate(self):
        # The course test suite imports scripts/evaluate.py as `evaluate`; the Evalita task code
        # needs the Hugging Face package of the same name.
        sys.path.insert(0, str(ROOT / "scripts"))
        saved = sys.modules.pop("evaluate", None)
        try:
            import evaluate as course  # noqa: F401  (the course module)
            self.assertEqual(Path(course.__file__).resolve(), (ROOT / "scripts/evaluate.py").resolve())
            revisions = {"datasets": {"evalitahf/faq": {"revision": "x"}}}
            _, configs, _ = bench.build_configs(["evalita-mp_faq_prompt-1"], revisions)
            self.assertEqual(configs[0]["dataset_path"], "evalitahf/faq")
            self.assertIs(sys.modules["evaluate"], course)  # restored afterwards
        finally:
            sys.path.remove(str(ROOT / "scripts"))
            sys.modules.pop("evaluate", None)
            if saved is not None:
                sys.modules["evaluate"] = saved

    def test_end_to_end_on_a_local_copy_with_the_course_harness(self):
        from lm_eval import simple_evaluate

        docs = [
            {"premise": "L'uomo aprì il rubinetto.", "choice1": "Il bagno si riempì.",
             "choice2": "Il cane abbaiò.", "question": "effect", "label": 0, "idx": 0},
            {"premise": "Il vetro si ruppe.", "choice1": "Qualcuno lanciò una palla.",
             "choice2": "Il sole tramontò.", "question": "cause", "label": 0, "idx": 1},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "xcopa_it.jsonl"
            data.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs), encoding="utf-8")
            model = tiny_model(seed=9, seq_len=64)
            torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg), "step": 0}, tmp / "m.pt")
            manager, configs, _ = bench.build_configs(
                ["xcopa_it"], {"datasets": {"cambridgeltl/xcopa": {"revision": "local"}}})
            config = configs[0]
            config.update(dataset_path="json", dataset_name=None,
                          dataset_kwargs={"data_files": {"test": str(data), "validation": str(data)}})
            harness = bench.load_course_evaluator().MiniPLEHarness(tmp / "m.pt", ROOT / "baselines/validation", 2)
            with bench.hf_evaluate_unshadowed():
                result = simple_evaluate(model=harness, tasks=[config], task_manager=manager, num_fewshot=0,
                                         batch_size=2, random_seed=0, numpy_random_seed=1234,
                                         torch_random_seed=1234, fewshot_random_seed=1234, log_samples=True)
            scores = bench.primary_scores(result["results"])

            # Recompute every choice's log-likelihood by hand from a plain forward pass.
            tokenizer = harness.tokenizer
            logged = {s["doc"]["idx"]: [float(r[0][0]) for r in s["resps"]]
                      for s in result["samples"]["xcopa_it"]}
            correct = 0
            for doc in docs:
                context = doc["premise"][:-1] + (" quindi" if doc["question"] == "effect" else " perché")
                totals = []
                for choice in (doc["choice1"], doc["choice2"]):
                    cont = " " + choice[0].lower() + choice[1:]
                    ctx_ids = [BOS] + tokenizer.encode(context, add_special_tokens=False).ids
                    whole = [BOS] + tokenizer.encode(context + cont, add_special_tokens=False).ids
                    cont_ids = whole[len(ctx_ids):]  # as lm_eval's TemplateLM._encode_pair
                    ids = ctx_ids + cont_ids
                    with torch.no_grad():
                        logits = harness.model(torch.tensor([ids[:-1]]), return_logits=True)["logits"][0].float()
                    logp = F.log_softmax(logits, -1)[range(len(ctx_ids) - 1, len(ids) - 1), cont_ids].sum()
                    totals.append(float(logp))
                for harness_value, hand_value in zip(logged[doc["idx"]], totals):
                    self.assertAlmostEqual(harness_value, hand_value, places=3)
                correct += int(totals.index(max(totals)) == doc["label"])
            self.assertAlmostEqual(scores["xcopa_it"]["value"], correct / len(docs))


if __name__ == "__main__":
    unittest.main()
