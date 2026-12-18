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
    raise unittest.SkipTest("Phase 5 tests require PyTorch") from error

from crca.batch import EpisodeBatch
from crca.counterfactual import pairwise_counterfactuals
from crca.phase3 import run_phase3
from crca.phase4 import load_teacher, run as run_phase4
from crca.phase5 import load_contribution, load_splits, run as run_phase5, select_replacements
from crca.relation import RelationModel
from crca.smac_runtime import ROOT
from test_env import ScriptedWrapper


class SyntheticCritic(torch.nn.Module):
    def __init__(self, interaction):
        super().__init__()
        self.interaction = torch.nn.Parameter(torch.tensor(float(interaction)))
        self.evaluations = 0

    def forward(self, states, histories, actions, descriptor):
        self.evaluations += len(actions)
        x, y, z = (actions == 2).float().unbind(-1)
        # State/history/regime-dependent offset makes incorrect row selection visible.
        return (10 + states[:, 0] + histories[:, 0, 0] + descriptor[:, 0]
                + 2 * x + 4 * y + 3 * z + self.interaction * x * y)


class InteractionsTests(unittest.TestCase):
    def test_additive_and_signed_four_value_examples(self):
        actions = torch.tensor([[2, 2, 0]])
        active = torch.tensor([[True, True, False]])
        available = torch.tensor([[[False, True, True], [False, True, True], [True, False, False]]])
        states, histories, descriptor = torch.zeros(1, 1), torch.zeros(1, 3, 1), torch.zeros(1, 1)
        replacements = torch.tensor([[1, 1, 0]])
        for interaction in (0, 4, -4):
            critic = SyntheticCritic(interaction)
            result = pairwise_counterfactuals(critic, states, histories, actions, descriptor, available, active, replacements)
            self.assertEqual(result.actual.item(), 16 + interaction)
            self.assertEqual(result.singles[0, 0].item(), 14)
            self.assertEqual(result.singles[0, 1].item(), 12)
            self.assertEqual(result.doubles[0, 0, 1].item(), 10)
            self.assertEqual(result.interactions[0, 0, 1].item(), interaction)
            torch.testing.assert_close(result.interactions, result.interactions.transpose(-2, -1))
            self.assertTrue((result.interactions[~result.pairs] == 0).all())
            self.assertEqual(critic.evaluations, 4)
            self.assertFalse(result.interactions.requires_grad)
            self.assertIsNone(critic.interaction.grad)

    def test_batched_against_scalar_reference_and_replacement_reuse(self):
        critic = SyntheticCritic(3)
        actions = torch.tensor([[2, 2, 2], [2, 1, 2], [1, 0, 0], [0, 0, 0]])
        active = actions != 0
        available = torch.stack((~active, active, active), dim=-1)
        replacements = torch.where(active, 1, actions)
        states = torch.arange(4, dtype=torch.float32).unsqueeze(-1)
        histories = states[:, None].expand(-1, 3, -1) * 2
        descriptor = states * 3
        result = pairwise_counterfactuals(critic, states, histories, actions, descriptor, available,
                                          active, replacements, chunk_size=2)
        # Four actual rows, five changed singles, four changed doubles.
        self.assertEqual(critic.evaluations, 13)
        other = pairwise_counterfactuals(critic, states, histories, actions, descriptor, available,
                                         active, replacements, chunk_size=1)
        for key in vars(result):
            torch.testing.assert_close(getattr(result, key), getattr(other, key))
        for row in range(len(actions)):
            for i in range(actions.shape[-1]):
                for j in range(i + 1, actions.shape[-1]):
                    if not (active[row, i] and active[row, j]):
                        self.assertEqual(result.interactions[row, i, j].item(), 0)
                        continue
                    def q(*slots):
                        joint = actions[row:row + 1].clone()
                        for slot in slots:
                            joint[0, slot] = replacements[row, slot]
                        return critic(states[row:row + 1], histories[row:row + 1], joint, descriptor[row:row + 1]).item()
                    self.assertEqual(result.doubles[row, i, j].item(), q(i, j))
                    self.assertEqual(result.interactions[row, i, j].item(), q() - q(i) - q(j) + q(i, j))
        invalid = replacements.clone()
        invalid[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "legal"):
            pairwise_counterfactuals(critic, states, histories, actions, descriptor, available, active, invalid)

    def test_replacement_modes_legal_deterministic_and_stop_fallback(self):
        actions = torch.tensor([[2, 2, 0], [2, 1, 1]])
        active = actions != 0
        available = torch.stack((~active, active, active), dim=-1)
        available[0, 1, 1] = False
        probabilities = available.float() / available.sum(-1, keepdim=True)
        chosen = select_replacements(actions, available, active, probabilities, "stop", torch.Generator().manual_seed(15))
        torch.testing.assert_close(chosen, torch.tensor([[1, 2, 0], [1, 1, 1]]))
        sampled = select_replacements(actions, available, active, probabilities, "policy", torch.Generator().manual_seed(15))
        repeated = select_replacements(actions, available, active, probabilities, "policy", torch.Generator().manual_seed(15))
        torch.testing.assert_close(sampled, repeated)
        self.assertTrue(available.gather(-1, sampled[..., None]).all())

    def test_complete_phase5_uses_frozen_phase4_artifacts_and_writes_metrics(self):
        runtime = SimpleNamespace(wrapper=ScriptedWrapper, map_source=nullcontext, metadata={"source": "fixture"})
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            config = json.loads((ROOT / "configs/phase3_toy.json").read_text())
            config.update(episodes_per_update=1, eval_episodes=1, eval_at_start=False)
            settings = root / "config.json"
            settings.write_text(json.dumps(config))
            base = Namespace(config=ROOT / "configs/terran_5v5.json", training_config=settings, output=root / "native",
                             steps=20, updates=1, map_file=None, resume=None, seed=42, device="cpu",
                             eval_episodes=None, eval_at_start=None)
            with patch("crca.phase3.SmacRuntime", return_value=runtime):
                self.assertEqual(run_phase3(base), 0)
            teacher = base.output / "latest.pt"
            phase4 = Namespace(teacher=teacher, output=root / "phase4", map_file=None,
                               train_episodes=2, eval_episodes=1, epochs=2, minibatch_size=2,
                               lr=0.001, sign_threshold=1e-3, retries=0, seed=42, device="cpu", torch_threads=1)
            with patch("crca.phase4.SmacRuntime", return_value=runtime):
                self.assertEqual(run_phase4(phase4), 0)
            contribution = phase4.output / "contribution.pt"
            source_bytes = teacher.read_bytes(), contribution.read_bytes()
            phase5 = Namespace(teacher=teacher, phase4=phase4.output, output=root / "phase5", epochs=3,
                               minibatch_size=2, lr=0.001, beta=1., sign_threshold=1e-3, seed=42,
                               device="cpu", torch_threads=1, replacement="stop")
            self.assertEqual(run_phase5(phase5), 0)
            self.assertEqual(source_bytes, (teacher.read_bytes(), contribution.read_bytes()))
            summary = json.loads((phase5.output / "summary.json").read_text())
            self.assertEqual(summary["status"], "completed")
            for gate in ("four_value_identity", "attention_masks_and_symmetry", "frozen_teacher_and_contribution", "disjoint_scenarios"):
                self.assertEqual(summary["completion_gate"][gate], "passed")
            self.assertEqual(summary["target_diagnostics"]["train"]["pairs"], 32)
            self.assertEqual(summary["target_diagnostics"]["validation"]["pairs"], 16)
            records = [json.loads(line) for line in (phase5.output / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([record["epoch"] for record in records], list(range(4)))
            self.assertIn("both_changed", records[-1]["validation"]["pairs"])
            self.assertIn("by_living_agents", records[-1]["validation"]["attention"])
            self.assertEqual(set(records[-1]["max_grad_norm_before_clip"]), {"query", "key", "value", "pair_head", "total"})
            model_state = torch.load(phase5.output / "relation.pt", weights_only=True)
            model = RelationModel(**model_state["architecture"])
            model.load_state_dict(model_state["relation"])
            batch = EpisodeBatch.load(phase4.output / "validation_batch.npz")
            with (np.load(phase5.output / "validation_targets.npz") as targets,
                  np.load(phase5.output / "validation_predictions.npz") as predictions,
                  np.load(phase4.output / "validation_predictions.npz") as previous):
                np.testing.assert_array_equal(targets["batch_row_time"], np.argwhere(batch.filled))
                np.testing.assert_allclose(targets["contributions"], previous["embeddings"], atol=1e-6)
                self.assertEqual(predictions["attention"].shape, (2, 5, 5))
                self.assertEqual(predictions["context"].shape, (2, 5, 32))
                with torch.no_grad():
                    produced = model(torch.as_tensor(targets["contributions"]), torch.as_tensor(targets["active"]))
                for expected, name in zip(produced, ("context", "attention", "interactions")):
                    np.testing.assert_allclose(expected.numpy(), predictions[name], atol=1e-6)

            frozen, identity = load_teacher(teacher, "cpu")
            with self.assertRaisesRegex(ValueError, "supplied native teacher"):
                load_contribution(contribution, {**identity, "sha256": "wrong"}, frozen, "cpu")

            # Corrupting the held-out manifest must prevent train/validation leakage.
            manifest = phase4.output / "validation_scenarios.jsonl"
            contents = json.loads(manifest.read_text())
            first = json.loads((phase4.output / "scenarios.jsonl").read_text().splitlines()[0])
            manifest.write_text(json.dumps({**contents, "scenario_id": first["scenario_id"]}) + "\n")
            with self.assertRaisesRegex(ValueError, "disjoint"):
                load_splits(phase4.output)
