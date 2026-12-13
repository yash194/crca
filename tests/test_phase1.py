from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from crca.batch import EpisodeBatch
from crca.phase1 import inspect_batch, run_phase1
from crca.smac_runtime import ROOT
from test_env import ScriptedWrapper


class Phase1Tests(unittest.TestCase):
    def test_run_replay_artifacts_and_inspect(self):
        runtime = SimpleNamespace(
            wrapper=ScriptedWrapper, map_source=nullcontext,
            metadata={"test_fixture": True},
        )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = Namespace(
                config=ROOT / "configs/terran_5v5.json", seed=27, output=output, map_file=None,
                smoke=2, baseline=2, replay=True, retries=0,
            )
            with patch("crca.phase1.SmacRuntime", return_value=runtime), redirect_stdout(StringIO()):
                self.assertEqual(run_phase1(args), 0)
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["baseline"]["wins"], 2)
            self.assertTrue(result["replay"]["scenario_generation_match"])
            self.assertTrue(result["replay"]["exact_match"])
            manifest = [json.loads(line) for line in (output / "scenarios.jsonl").read_text().splitlines()]
            self.assertEqual(len({row["scenario_id"] for row in manifest}), 4)
            batch_path = output / "rollouts/baseline_batch.npz"
            self.assertEqual(EpisodeBatch.load(batch_path).filled.sum(), 4)
            with redirect_stdout(StringIO()) as inspected:
                inspect_batch(Namespace(batch=batch_path, episode=0, step=1))
            transition = json.loads(inspected.getvalue())
            self.assertTrue(transition["terminated"])
            self.assertFalse(transition["bootstrap_allowed"])
            self.assertEqual(transition["legal_actions"][0], [0])
            self.assertEqual(transition["reward"], -0.5)

    def test_startup_failure_writes_run_verdict(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = Namespace(
                config=ROOT / "configs/terran_5v5.json", seed=27, output=output, map_file=None,
                smoke=1, baseline=0, replay=False, retries=0,
            )
            with patch("crca.phase1.SmacRuntime", side_effect=OSError("runtime unavailable")):
                with self.assertRaisesRegex(OSError, "runtime unavailable"):
                    run_phase1(args)
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(result["status"], "blocked")
            self.assertIn("runtime unavailable", result["error"])
