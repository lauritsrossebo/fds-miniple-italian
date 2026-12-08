"""Run scripts/train_adapt.sh in an isolated tree with inert python/nvidia-smi/flock commands.

Mirrors the launcher check in scripts/check_starter.py. POSIX only (the mock commands are
shebang scripts); it runs in the Ubuntu CI.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(sys.platform == "win32" or shutil.which("bash") is None,
                 "launcher check needs a POSIX shell (runs in CI)")
class AdaptLauncherTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="adapt-launch-check-")
        self.root = Path(self._tmp.name)
        (self.root / "scripts").mkdir()
        shutil.copy2(ROOT / "scripts/train_adapt.sh", self.root / "scripts/train_adapt.sh")
        bindir = self.root / ".venv/bin"
        bindir.mkdir(parents=True)
        (bindir / "python").write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if '--preflight-only' in sys.argv: sys.exit(int(os.environ.get('MOCK_PREFLIGHT_EXIT', '0')))\n"
            "sys.exit(int(os.environ.get('MOCK_TRAIN_EXIT', '0')))\n")
        (bindir / "nvidia-smi").write_text(
            '#!/bin/bash\nprintf "%s\\n" "$*" >>"$GPU_LOG"\n'
            'if [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n')
        (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
        for file in bindir.iterdir():
            file.chmod(0o755)
        for name in ("baselines/validation/val_l2.bin", "baselines/validation/tokenizer.json",
                     "baselines/50b/final_l3_mix.pt", "data/italian_fw2/metadata.json"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).touch()
        self.log = self.root / "calls.jsonl"
        self.gpu_log = self.root / "gpu.log"
        self.env = {k: v for k, v in os.environ.items()
                    if k not in {"PYTHON", "OUT_DIR", "REPLAY_SHARE", "ADAPT_TOKENS", "LR_MULT",
                                 "IT_DATA_DIR", "REPLAY_DATA_DIR", "INIT_CHECKPOINT", "GPU_ID"}}
        self.env.update(PATH=str(bindir) + os.pathsep + self.env["PATH"], CALL_LOG=str(self.log),
                        GPU_LOG=str(self.gpu_log), OUT_DIR="runs/r20", REPLAY_SHARE="0.2",
                        ADAPT_TOKENS="400097280")

    def tearDown(self):
        self._tmp.cleanup()

    def launch(self, *args, **env):
        return subprocess.run(["bash", str(self.root / "scripts/train_adapt.sh"), *args],
                              env={**self.env, **env}, capture_output=True, text=True)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_fresh_run_preflights_on_cpu_then_trains_with_course_geometry(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        preflight, train = self.calls()
        self.assertIn("--preflight-only", preflight)
        self.assertEqual(preflight[preflight.index("--device") + 1], "cpu")
        self.assertEqual(train[:2], ["-u", "adapt.py"])
        expected = {"--init-from": "baselines/50b/final_l3_mix.pt", "--out-dir": "runs/r20",
                    "--replay-share": "0.2", "--adapt-tokens": "400097280", "--lr-mult": "1.0",
                    "--warmup-fraction": "0.02", "--it-data-dir": "data/italian_fw2",
                    "--replay-data-dir": "data/ultrafineweb_3b", "--micro-batch": "20",
                    "--grad-accum": "4", "--seq-len": "2048", "--eval-interval": "250",
                    "--save-interval": "1000", "--seed": "1337", "--dtype": "bf16", "--attn": "flash"}
        for flag, value in expected.items():
            self.assertEqual(train[train.index(flag) + 1], value, flag)
        self.assertIn("--compile", train)
        self.assertNotIn("--resume", train)
        self.assertEqual((self.root / "runs/r20/status").read_text().strip(), "complete")

    def test_refuses_existing_output_and_resumes_only_own_checkpoint(self):
        self.assertEqual(self.launch().returncode, 0)
        (self.root / "runs/r20/metrics.jsonl").touch()
        refused = self.launch()
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("already contains", refused.stderr)
        latest = self.root / "runs/r20/latest.pt"
        latest.touch()
        resumed = self.launch("--resume", str(latest))
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        train = self.calls()[-1]
        self.assertEqual(train[train.index("--resume") + 1], str(latest))
        self.assertNotIn("--init-from", train)

    def test_requires_arm_settings_and_stops_before_gpu_on_failed_preflight(self):
        missing = self.launch(REPLAY_SHARE="")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("REPLAY_SHARE", missing.stderr)
        failed = self.launch(OUT_DIR="runs/bad", MOCK_PREFLIGHT_EXIT="7")
        self.assertEqual(failed.returncode, 7)
        self.assertEqual(len(self.calls()), 1)
        self.assertFalse(self.gpu_log.exists())
        self.assertEqual((self.root / "runs/bad/status").read_text().strip(), "failed (exit 7)")


if __name__ == "__main__":
    unittest.main()
