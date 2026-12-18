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
    raise unittest.SkipTest("Phase 4 tests require PyTorch") from error

from crca.actor_rollout import ActorRolloutPolicy
from crca.batch import EpisodeBatch
from crca.contribution import ContributionModel, contribution_features, contribution_loss
from crca.phase3 import run_phase3
from crca.phase4 import build_credit_data, decision_mean, frozen_fingerprint, load_teacher, prediction_metrics, run
from crca.rollout import collect_episode
from crca.smac_runtime import ROOT
from crca.env_adapter import TerranEnv
from test_env import CONFIG, ScriptedWrapper


class ContributionTests(unittest.TestCase):
    def test_embedding_and_signed_head_mask_inactive_slots(self):
        model = ContributionModel(64, 11, 3, 4)
        histories = torch.zeros(2, 5, 64)
        actions = torch.ones(2, 5, dtype=torch.long)
        types = torch.zeros(2, 5, 3)
        descriptor = torch.rand(2, 4)
        features = contribution_features(histories, actions, types, descriptor, 11)
        self.assertEqual(features.shape, (2, 5, 82))
        torch.testing.assert_close(features[:, :, -4:], descriptor[:, None].expand(-1, 5, -1))
        active = torch.tensor([[True, False, True, False, False], [False] * 5])
        features[~active] = torch.nan
        with torch.no_grad():
            model.advantage_head[-1].weight.zero_()
            model.advantage_head[-1].bias.fill_(-2)
        embeddings, advantages = model(features, active)
        self.assertEqual(embeddings.shape, (2, 5, 32))
        torch.testing.assert_close(embeddings[~active], torch.zeros_like(embeddings[~active]))
        torch.testing.assert_close(advantages[active], torch.tensor([-2.0, -2.0]))
        torch.testing.assert_close(advantages[~active], torch.zeros_like(advantages[~active]))

    def test_active_loss_weighting_and_teacher_detachment(self):
        predicted = torch.tensor([[5.0, float("nan")]], requires_grad=True)
        labels = torch.tensor([[7.0, float("nan")]], requires_grad=True)
        active = torch.tensor([[True, False]])
        loss = contribution_loss(predicted, labels, active)
        self.assertEqual(loss.item(), 4.0)
        loss.backward()
        torch.testing.assert_close(predicted.grad, torch.tensor([[-4.0, 0.0]]))
        self.assertIsNone(labels.grad)
        self.assertEqual(contribution_loss(predicted, labels, torch.zeros_like(active)).item(), 0.0)

        predictions = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        targets = torch.tensor([[1.0, 3.0], [5.0, 999.0]])
        mask = torch.tensor([[True, True], [True, False]])
        self.assertEqual(contribution_loss(predictions, targets, mask).item(), 15.0)

    def test_tiny_signed_targets_can_be_fitted(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            model = ContributionModel(2, 2, 1, 1)
            features = torch.randn(8, 2, 6)
        active = torch.ones(8, 2, dtype=torch.bool)
        targets = features[..., 0] * 0.9 - features[..., 1] * 0.4
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = contribution_loss(model(features, active)[1], targets, active).item()
        for _ in range(100):
            optimizer.zero_grad(set_to_none=True)
            loss = contribution_loss(model(features, active)[1], targets, active)
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.01 * initial)
        self.assertGreater(model.encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.advantage_head[-1].weight.grad.abs().sum().item(), 0)

    def test_constant_comparisons_and_signed_threshold(self):
        data = SimpleNamespace(advantage=np.array([[1.0, 3.0], [5.0, 999.0]]),
                               active=np.array([[True, True], [True, False]]),
                               legal=np.ones((2, 2, 2), dtype=bool), role=np.array([[0, 1], [0, 1]]))
        constant = decision_mean(data.advantage, data.active)
        self.assertEqual(constant, 3.5)
        report = prediction_metrics(data, np.zeros((2, 2)), constant, 2.0)
        self.assertEqual(report["mse"], 15.0)
        self.assertEqual(report["mae"], 3.5)
        self.assertEqual(report["zero_baseline_mse"], 15.0)
        self.assertEqual(report["train_mean_baseline_mse"], 2.75)
        self.assertEqual(report["sign_count"], 2)
        self.assertEqual(report["sign_accuracy"], 0.0)
        self.assertIsNone(report["role"]["medivac"]["mse"])
        data.active[:] = False
        data.active[0] = True
        report = prediction_metrics(data, np.zeros((2, 2)), 2.0, 2.0)
        self.assertEqual(report["mse"], 2.5)
        self.assertEqual(report["zero_baseline_mse"], 2.5)
        self.assertEqual(report["train_mean_baseline_mse"], 0.5)

    def test_original_phase4_trains_from_native_checkpoint_and_preserves_teacher(self):
        runtime = SimpleNamespace(wrapper=ScriptedWrapper, map_source=nullcontext, metadata={"source": "fixture"})
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = Path(directory)
            settings = json.loads((ROOT / "configs/phase3_toy.json").read_text())
            settings.update(episodes_per_update=1, eval_episodes=1, eval_at_start=False)
            config = path / "teacher_config.json"
            config.write_text(json.dumps(settings))
            base = Namespace(config=ROOT / "configs/terran_5v5.json", training_config=config, output=path / "native",
                             steps=20, updates=1, map_file=None, resume=None, seed=42, device="cpu",
                             eval_episodes=None, eval_at_start=None)
            with patch("crca.phase3.SmacRuntime", return_value=runtime):
                self.assertEqual(run_phase3(base), 0)
            args = Namespace(teacher=base.output / "latest.pt", output=path / "phase4", map_file=None,
                             train_episodes=2, eval_episodes=1, epochs=3, minibatch_size=2,
                             lr=0.001, sign_threshold=1e-3, retries=0, seed=42, device="cpu", torch_threads=1)
            teacher_bytes = args.teacher.read_bytes()
            teacher, _ = load_teacher(args.teacher, "cpu")
            fingerprint = frozen_fingerprint(teacher)

            # Verify a mixed-length batch excludes padding and dead slots in native labels.
            episodes, logs = [], []
            with TerranEnv(CONFIG["env_args"], 30, wrapper_factory=ScriptedWrapper) as env:
                for length in (1, 2):
                    policy = ActorRolloutPolicy(teacher.actors, seed=length)
                    episode = collect_episode(env, env.make_scenario(length), discount=0.99,
                                              policy=policy, max_steps=length)
                    episodes.append(episode)
                    logs.append(policy.trace()["selected_log_probabilities"])
            batch = EpisodeBatch.from_episodes(episodes)
            padded = np.zeros(batch.actions.shape, dtype=np.float32)
            for index, trace in enumerate(logs):
                padded[index, :len(trace)] = trace
            data, replay_error = build_credit_data(teacher, batch, padded)
            np.testing.assert_array_equal(data.batch_row_time, [[0, 0], [1, 0], [1, 1]])
            self.assertEqual(data.active.sum(), 14)
            self.assertEqual(data.advantage[~data.active].sum(), 0)
            self.assertLess(replay_error, 1e-5)
            np.testing.assert_allclose(data.baseline, (data.action_values * data.probabilities).sum(-1), atol=1e-7)
            actual = np.broadcast_to(data.actual[:, None], data.advantage.shape)
            np.testing.assert_allclose(data.advantage[data.active], (actual - data.baseline)[data.active], atol=1e-7)
            self.assertLess(np.abs(data.baseline_residual[data.active]).max(), 1e-5)
            self.assertEqual(frozen_fingerprint(teacher), fingerprint)

            with patch("crca.phase4.SmacRuntime", return_value=runtime):
                self.assertEqual(run(args), 0)
            self.assertEqual(args.teacher.read_bytes(), teacher_bytes)

            def lines(name):
                return [json.loads(line) for line in (args.output / name).read_text().splitlines()]

            self.assertTrue({row["scenario_id"] for row in lines("scenarios.jsonl")}.isdisjoint(
                {row["scenario_id"] for row in lines("validation_scenarios.jsonl")}))
            self.assertEqual([row["epoch"] for row in lines("metrics.jsonl")], [0, 1, 2, 3])
            summary = json.loads((args.output / "summary.json").read_text())
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["completion_gate"]["frozen_teacher"], "passed")
            self.assertEqual(summary["completion_gate"]["counterfactual_baseline_identity"], "passed")
            self.assertEqual(summary["train"]["count"], 18)
            self.assertEqual(summary["validation"]["count"], 9)
            self.assertIsNotNone(summary["validation"]["train_mean_baseline_mse"])
            self.assertEqual(EpisodeBatch.load(args.output / "validation_batch.npz").filled.sum(), 2)

            saved = torch.load(args.output / "contribution.pt", weights_only=True)
            model = ContributionModel(**saved["architecture"])
            model.load_state_dict(saved["contribution"])
            with (np.load(args.output / "validation_targets.npz") as labels,
                  np.load(args.output / "validation_predictions.npz") as predictions):
                self.assertEqual(predictions["embeddings"].shape, (2, 5, 32))
                np.testing.assert_array_equal(predictions["active"], labels["active"])
                with torch.no_grad():
                    embeddings, advantage = model(torch.as_tensor(labels["features"]), torch.as_tensor(labels["active"]))
                np.testing.assert_allclose(embeddings.numpy(), predictions["embeddings"])
                np.testing.assert_allclose(advantage.numpy(), predictions["advantage"])

            changed_checkpoint = torch.load(args.teacher, weights_only=True)
            changed_checkpoint["identity"]["task_rewards"] = {}
            incompatible = path / "incompatible.pt"
            torch.save(changed_checkpoint, incompatible)
            with self.assertRaisesRegex(ValueError, "native-only"):
                load_teacher(incompatible, "cpu")
