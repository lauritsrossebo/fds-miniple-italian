"""Checks for project/results/scripts/make_plots.py: which logs it picks and how it validates them."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("make_plots", ROOT / "project" / "results" / "scripts" / "make_plots.py")
make_plots = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(make_plots)


def write_log(folder, name, share, lr, steps, start_time, en_final=3.0, complete=True, resumed=False):
    start = {
        "event": "start", "time_unix": start_time, "total_steps": steps,
        "args": {"replay_share": share, "lr_mult": lr, "seed": 1337, "micro_batch": 4, "grad_accum": 20,
                 "adapt_tokens": steps * 163840, "warmup_fraction": 0.02,
                 "out_dir": f"runs/{name}"},
        "sources": {"italian_train": {"sha256": "abc"}},
    }
    val = lambda step, en: {"event": "validation", "step": step, "tokens": step * 163840,  # noqa: E731
                            "it_dev_bpb": 2.2 - step / steps, "en_l2_ce": en}
    events = [start, val(0, 2.8), val(steps // 2, 3.5)]
    if resumed:  # a resumed run logs the same step again; the later entry must win
        events.append(val(steps // 2, 3.4))
    events.append(val(steps, en_final))
    if complete:
        events.append({"event": "complete", "step": steps})
    (folder / f"{name}.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")


class MakePlotsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = Path(self.tmp.name)
        write_log(self.logs, "pilot_r0", 0.0, 1.0, make_plots.PILOT_STEPS, 1.0)
        write_log(self.logs, "pilot_r20", 0.2, 1.0, make_plots.PILOT_STEPS, 2.0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_uses_pilots_until_both_main_runs_have_finished(self):
        write_log(self.logs, "main_r0", 0.0, 1.0, make_plots.MAIN_STEPS, 3.0)
        write_log(self.logs, "main_r20", 0.2, 1.0, make_plots.MAIN_STEPS, 4.0, complete=False)
        _, label = make_plots.pick_curves(make_plots.load_logs(self.logs))
        self.assertEqual(label, "pilot")

        write_log(self.logs, "main_r20", 0.2, 1.0, make_plots.MAIN_STEPS, 4.0)
        pair, label = make_plots.pick_curves(make_plots.load_logs(self.logs))
        self.assertEqual(label, "main")
        self.assertEqual(set(pair), {"R0", "R20"})

    def test_copy_of_the_same_log_is_skipped_but_a_different_run_is_an_error(self):
        (self.logs / "copy.jsonl").write_text((self.logs / "pilot_r0.jsonl").read_text(encoding="utf-8"),
                                              encoding="utf-8")
        self.assertEqual(len(make_plots.load_logs(self.logs)), 2)
        write_log(self.logs, "pilot_r0_again", 0.0, 1.0, make_plots.PILOT_STEPS, 99.0)
        with self.assertRaises(SystemExit):
            make_plots.load_logs(self.logs)

    def test_repeated_step_keeps_the_last_value(self):
        write_log(self.logs, "pilot_r0", 0.0, 1.0, make_plots.PILOT_STEPS, 1.0, resumed=True)
        run = make_plots.load_logs(self.logs)[("R0", 1.0, make_plots.PILOT_STEPS)]
        steps = [e["step"] for e in run["val"]]
        self.assertEqual(steps, sorted(set(steps)))
        self.assertEqual(run["val"][1]["en_l2_ce"], 3.4)

    def test_log_must_match_the_separate_english_evaluation(self):
        pair, label = make_plots.pick_curves(make_plots.load_logs(self.logs))
        good = {"pilot_r0": {"english": {"loss": 3.0}}, "pilot_r20": {"english": {"loss": 3.001}}}
        make_plots.check_against_evals(pair, label, good)
        bad = {"pilot_r0": {"english": {"loss": 3.2}}}
        with self.assertRaises(SystemExit):
            make_plots.check_against_evals(pair, label, bad)


if __name__ == "__main__":
    unittest.main()
