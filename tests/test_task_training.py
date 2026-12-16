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
    raise unittest.SkipTest("Task training tests require PyTorch") from error

from crca.batch import EpisodeBatch
from crca.learner import BaseLearner
from crca.phase3 import inspect_update, run_phase3
from crca.relational_probe import ProbeEnv
from crca.smac_runtime import ROOT
from crca.task_rewards import TaskConfig, measure_tasks, task_participants
from test_env import ScriptedWrapper


ROLES = ("marine", "marine", "marauder", "marauder", "medivac")


def task_step(index, tags, *, ambiguous=False):
    a, b, c, d, healer = tags
    hits = [] if index == 0 else [
        {"source": b, "hp": 6, "target": "one"},
        {"source": c, "hp": 10, "target": "two"},
        {"source": d, "hp": 10, "target": "two"},
    ]
    if ambiguous:
        hits[-1] = {"source": None, "hp": 10, "target": "two", "candidates": [c, d]}
    return {"decision": index, "alive": list(tags if index == 0 else tags[1:]), "terminal_complete": index == 1,
            "game_loop_before": 2 + 8 * index, "game_loop_after": 10 + 8 * index,
            "damage": {"reconciled": True, "hits": hits},
            "healing": {"status": "verified_pair", "hp": 4.0, "pair": [healer, b]} if index == 0
            else {"status": "verified_zero", "hp": 0.0, "pair": None}}


class TaskTrainingTests(unittest.TestCase):
    def test_task_values_and_costs_keep_ambiguous_pairs_and_deaths_masked(self):
        tags = ("a", "b", "c", "d", "h")
        alive = np.array([[True] * 5, [False, True, True, True, True], [False, True, True, True, True]])
        native = np.array([1.25, -0.5])
        steps = [task_step(0, tags), task_step(1, tags)]
        trace = measure_tasks(steps, tags, ROLES, alive, native, TaskConfig(), gamma=0.9, complete=True)
        np.testing.assert_allclose(trace.rewards[1, :5], [np.nan, 0.3, 0.5, 0.5, 0.0], equal_nan=True)
        self.assertEqual(trace.details[0]["T1"]["h"]["score"], 0.2)
        self.assertEqual(trace.details[0]["T4"]["score"], 0.2)
        self.assertEqual(trace.details[1]["T5"], -0.5)
        self.assertEqual(trace.details[1]["T2"][0]["score"], 1.0)
        self.assertEqual(trace.details[0]["T3"][1]["score"], 0.06)
        self.assertAlmostEqual(trace.summary["T2"]["discounted_cost"], -0.45)
        self.assertAlmostEqual(trace.summary["T3"]["discounted_cost"], -0.015)
        self.assertAlmostEqual(trace.summary["T5"]["discounted_cost"], -0.8)
        steps[1] = task_step(1, tags, ambiguous=True)
        masked = measure_tasks(steps, tags, ROLES, alive, native, TaskConfig(), gamma=0.9, complete=True)
        self.assertTrue(np.isnan(masked.rewards[1, 6]))
        self.assertEqual(masked.details[1]["T2"][0]["status"], "masked")
        self.assertIsNone(masked.summary["T2"]["discounted_cost"])
        self.assertEqual(masked.summary["T3"]["discounted_cost"], trace.summary["T3"]["discounted_cost"])

    def test_phase3_task_training_writes_rewards_losses_and_resumes(self):
        class Fixture(ProbeEnv):
            def make_scenario(self, seed):
                scenario = super().make_scenario(seed)
                scenario["reset_config"]["team_gen"]["ally_team"] = list(ROLES)
                return scenario

            def step_with_evidence(self, actions, decision, *, cutoff=False):
                step = self.step(actions, external_cutoff=cutoff)
                return step, task_step(decision, tuple(self.allies.values()))

        runtime = SimpleNamespace(wrapper=ScriptedWrapper, map_source=nullcontext, metadata={"source": "fixture"})
        with TemporaryDirectory() as directory:
            path = Path(directory)
            settings = json.loads((ROOT / "configs/phase3_toy.json").read_text())
            settings.update(episodes_per_update=1, eval_episodes=1, eval_at_start=False, eval_every_steps=2)
            config = path / "training.json"
            config.write_text(json.dumps(settings))
            args = Namespace(config=ROOT / "configs/terran_5v5.json", training_config=config,
                             output=path / "first", steps=20, updates=1, map_file=None, resume=None, seed=42,
                             device="cpu", eval_episodes=None, eval_at_start=None, task_rewards=True)
            with (patch("crca.phase3.SmacRuntime", return_value=runtime), patch("crca.phase3.ProbeEnv", Fixture),
                  redirect_stdout(StringIO())):
                self.assertEqual(run_phase3(args), 0)
                later = Namespace(**vars(args))
                later.output = path / "resume"
                later.resume = args.output / "latest.pt"
                later.task_rewards = None
                self.assertEqual(run_phase3(later), 0)
            updated = json.loads((args.output / "updates.jsonl").read_text())
            for task in ("T1", "T2", "T3", "T4", "T5"):
                self.assertGreater(updated["task_losses"][task]["verified_positive"], 0)
                self.assertGreater(updated["task_losses"][task]["critic_td_loss"], 0)
                self.assertEqual(updated["task_costs"][task]["complete_cost_episodes"], 1)
            self.assertGreater(updated["critic_loss"], updated["td_loss"])
            self.assertEqual(updated["task_losses"]["T1"]["actor_labels"], 7)
            self.assertEqual(updated["task_losses"]["T4"]["actor_labels"], 2)
            self.assertEqual(len((args.output / "task_measurements.jsonl").read_text().splitlines()), 2)
            saved = torch.load(later.output / "latest.pt", weights_only=True)
            self.assertEqual(saved["progress"]["updates"], 2)
            self.assertIn("task_value.0.weight", saved["target"])
            with redirect_stdout(StringIO()) as printed:
                self.assertEqual(inspect_update(Namespace(run=args.output, episode=0, step=1)), 0)
            labels = json.loads(printed.getvalue())["tasks"]
            self.assertIsNone(labels["T1/slot_0"]["reward"])
            self.assertEqual(labels["T2/marine"]["td_target"], 1)
            self.assertEqual(labels["T5"]["td_target"], -0.5)
            batch = EpisodeBatch.load(args.output / "last_batch.npz")
            self.assertEqual(batch.task_rewards.shape, (1, 2, 10))
            self.assertEqual(batch.task_eligible.shape, (1, 3, 10))

    def test_masked_tasks_and_duplicate_support_credit_have_no_actor_gradient(self):
        learner = BaseLearner.__new__(BaseLearner)
        learner.tasks = TaskConfig()
        learner.device = torch.device("cpu")
        alive = np.ones((1, 1, 5), dtype=bool)
        types = np.eye(3)[np.array([[0, 0, 1, 1, 2]])]
        applicable = task_participants(alive, types.argmax(-1)[:, None]).any(axis=-2)
        scores = np.full(applicable.shape, np.nan)
        scores[0, 0, [1, 4, 9]] = [0.3, 0.2, 0.2]
        batch = SimpleNamespace(active_transitions=alive, unit_types=types, filled=np.ones((1, 1), dtype=bool),
                                actions=np.zeros_like(alive), task_rewards=scores,
                                task_eligible=np.repeat(applicable, 2, axis=1))
        logs = torch.zeros((1, 5), requires_grad=True)
        online = torch.zeros((1, 10), requires_grad=True)
        teacher = SimpleNamespace(task_targets=torch.ones_like(online), task_advantages=torch.ones((1, 5, 10)))
        td, actor, metrics = learner.task_losses(batch, logs, teacher, online)
        self.assertEqual(metrics["T1"]["actor_labels"], 1)
        self.assertEqual(metrics["T2"]["critic_td_loss"], 0)
        self.assertEqual(metrics["T3"]["policy_gradient_loss"], 0)
        td.backward()
        self.assertIsNone(logs.grad)
        torch.testing.assert_close(online.grad[0, [0, 2, 3, 5, 6, 7, 8]], torch.zeros(7))
        actor.backward()
        torch.testing.assert_close(logs.grad, torch.tensor([[0.0, -0.1, 0.0, 0.0, -0.1]]))
