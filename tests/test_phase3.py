from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("Phase 3 runner tests require PyTorch") from error

from crca.phase3 import calibration, inspect_update, returns_to_go, run_phase3
from crca.smac_runtime import ROOT
from test_env import ScriptedWrapper


class Phase3Tests(unittest.TestCase):
    def test_terminal_return_label_and_calibration(self):
        batch = SimpleNamespace(
            rewards=np.array([[1.0, 2.0, 99.0], [3.0, 99.0, 99.0]]),
            filled=np.array([[True, True, False], [True, False, False]]),
            terminated=np.array([[False, True, False], [False, False, False]]),
        )
        labels = returns_to_go(batch, 0.5)
        np.testing.assert_array_equal(labels, [2.0, 2.0, np.nan])
        result = calibration(np.array([1.0, 3.0, 200]), labels, reference=4.0)
        self.assertEqual(result["transitions"], 2)
        self.assertEqual(result["rmse"], 1)
        self.assertEqual(result["mean_bias_q_minus_return"], 0)
        self.assertEqual(result["constant_rmse"], 2)

    def test_heldout_logs_inspection_and_resume_match_continuous_run(self):
        runtime = SimpleNamespace(wrapper=ScriptedWrapper, map_source=nullcontext,
                                  metadata={"source": "scripted fixture"})
        with TemporaryDirectory() as directory:
            path = Path(directory)
            config_path = path / "training.json"
            config = json.loads((ROOT / "configs/phase3_toy.json").read_text())
            config.update(episodes_per_update=2, eval_episodes=2, eval_every_steps=4)
            config_path.write_text(json.dumps(config))
            args = Namespace(
                config=ROOT / "configs/terran_5v5.json", training_config=config_path,
                output=path / "first", steps=100, updates=2, map_file=None,
                resume=None, seed=42, device="cpu", eval_episodes=None, eval_at_start=None,
            )
            with patch("crca.phase3.SmacRuntime", return_value=runtime), redirect_stdout(StringIO()):
                self.assertEqual(run_phase3(args), 0)
                resumed = Namespace(**vars(args))
                resumed.output = path / "resumed"
                resumed.resume = args.output / "latest.pt"
                resumed.seed = None
                resumed.updates = 1
                self.assertEqual(run_phase3(resumed), 0)
                continuous = Namespace(**vars(args))
                continuous.output = path / "continuous"
                continuous.updates = 3
                self.assertEqual(run_phase3(continuous), 0)

            def read_rows(run, name):
                return [json.loads(line) for line in (run / name).read_text().splitlines()]

            updates = read_rows(continuous.output, "updates.jsonl")
            evaluations = read_rows(continuous.output, "evaluations.jsonl")
            self.assertEqual([row["training_env_steps"] for row in updates], [4, 8, 12])
            self.assertEqual([row["training_env_steps"] for row in evaluations], [0, 4, 8, 12])
            self.assertIsNone(evaluations[0]["q_vs_discounted_return"]["constant_rmse"])
            self.assertEqual(evaluations[-1]["q_vs_discounted_return"]["transitions"], 4)
            self.assertGreater(updates[-1]["policy_kl_before_to_after"]["mean"], 0)
            self.assertGreater(updates[-1]["legal_action_value_spread"]["mean"], 0)
            train_ids = {row["scenario_id"] for row in read_rows(continuous.output, "scenarios.jsonl")}
            validation_ids = {
                row["scenario_id"] for row in read_rows(continuous.output, "validation_scenarios.jsonl")
            }
            episodes = read_rows(continuous.output, "episodes.jsonl")
            self.assertTrue(train_ids.isdisjoint(validation_ids))
            self.assertEqual({row["scenario_id"] for row in episodes if row["split"] == "validation"},
                             validation_ids)
            for key in ("td_rmse", "actor_loss", "max_rollout_replay_log_probability_error"):
                self.assertTrue(np.isfinite([row[key] for row in updates]).all())

            a, b = [torch.load(run / "latest.pt", weights_only=True)
                    for run in (resumed.output, continuous.output)]
            self.assertEqual(a["progress"], b["progress"])
            torch.testing.assert_close(a["target_rng_state"], b["target_rng_state"], rtol=0, atol=0)
            for network in ("actors", "critic", "target"):
                for key, tensor in a[network].items():
                    torch.testing.assert_close(tensor, b[network][key], rtol=0, atol=0)

            with redirect_stdout(StringIO()) as printed:
                self.assertEqual(inspect_update(Namespace(run=continuous.output, episode=0, step=1)), 0)
            detail = json.loads(printed.getvalue())
            self.assertEqual(detail["update"], 3)
            self.assertTrue(detail["terminated"])
            self.assertEqual(detail["td_target"], detail["reward"])
            self.assertEqual(detail["next_sampled_actions"], [-1] * 5)
            self.assertEqual(detail["legal_alternative_values"][0], {})
