from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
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
    raise unittest.SkipTest("Phase 6 tests require PyTorch") from error

from crca.actor import IndependentActors
from crca.actor_rollout import ActorRolloutPolicy
from crca.batch import EpisodeBatch
from crca.contribution import contribution_features
from crca.critic import BaseCritic
from crca.env_adapter import TerranEnv
from crca.joint_learner import JointConfig, JointLearner, gradient_report
from crca.learner import BaseLearner, LearnerConfig, policy_loss
from crca.phase3 import inspect_update, run_phase3
from crca.phase6 import compare_runs, run_phase6, verify_activation
from crca.rollout import collect_episode
from crca.smac_runtime import ROOT
from test_env import CONFIG, ScriptedWrapper


def fixture_batch(actors, *, unequal=True):
    episodes, traces = [], []
    with TerranEnv(CONFIG["env_args"], 42, wrapper_factory=ScriptedWrapper) as env:
        for row in range(2):
            policy = ActorRolloutPolicy(actors, seed=row + 37)
            episodes.append(collect_episode(env, env.make_scenario(row + 31), discount=0.99, policy=policy,
                                            max_steps=1 if unequal and row else None))
            traces.append(policy.trace()["selected_log_probabilities"])
    batch = EpisodeBatch.from_episodes(episodes)
    logs = np.zeros(batch.actions.shape, dtype=np.float32)
    for row, trace in enumerate(traces):
        logs[row, :len(trace)] = trace
    return batch, logs


class JointUpdateTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            actors = IndependentActors(5, 82, 11, 3, 4)
            critic = BaseCritic(5, 82, 121, 11, 3, 4)
        self.base = BaseLearner(actors, critic, LearnerConfig(), target_seed=7)

    def activate(self, joint=JointConfig()):
        return JointLearner.activate(self.base, joint, init_seed=31, pair_seed=32)

    def cached_teacher(self, learner, batch):
        actor = learner.actors.replay(batch, include_terminal_frames=False)
        target_generator = torch.Generator().set_state(learner.target_generator.get_state())
        pair_generator = torch.Generator().set_state(learner.pair_generator.get_state())
        return actor, learner.teacher(batch, actor.probabilities.detach(), generator=target_generator, pair_generator=pair_generator)

    def test_activation_preserves_base_lag_optimizer_and_near_zero_correction(self):
        batch, logs = fixture_batch(self.base.actors)
        self.base.update(batch, behavior_logs=logs)
        learner = self.activate()
        verify_activation(self.base, learner)
        self.assertEqual(learner.critic.correction_input_width, 660)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(self.base.target.parameters(), self.base.critic.parameters())))
        torch.testing.assert_close(learner.target_generator.get_state(), self.base.target_generator.get_state(), rtol=0, atol=0)
        for name, parameter in self.base.critic.named_parameters():
            new = dict(learner.critic.named_parameters())[name]
            for key, value in self.base.critic_optimizer.state[parameter].items():
                torch.testing.assert_close(learner.critic_optimizer.state[new][key], value, rtol=0, atol=0)
        self.assertEqual(learner.actor_optimizer.state_dict()["param_groups"], self.base.actor_optimizer.state_dict()["param_groups"])
        with torch.no_grad():
            base_values = self.base.values(batch)
            _, output = learner.online_components(batch)
            torch.testing.assert_close(output.base, base_values, rtol=0, atol=0)
            self.assertLess(output.correction.square().mean().sqrt().item(), 0.001)
            self.assertLess(output.correction.square().mean().sqrt().item(), base_values.square().mean().sqrt().item() * 0.01)
            learner.critic.correction[-1].weight.zero_()
            learner.critic.correction[-1].bias.zero_()
            torch.testing.assert_close(learner.values(batch), base_values, rtol=0, atol=0)
        self.assertTrue(all(not p.requires_grad for p in learner.target.parameters()))
        self.assertIsNone(learner.target.contribution.advantage_head)
        self.assertIsNone(learner.target.relation.pair_head)

    def test_each_loss_reaches_only_the_documented_modules(self):
        learner = self.activate()
        batch, _ = fixture_batch(learner.actors)
        # A nondegenerate correction makes the upstream TD gradient observable.
        with torch.no_grad():
            learner.critic.correction[-1].weight.mul_(500)
        actor, cached = self.cached_teacher(learner, batch)
        _, _, losses = learner.loss_terms(batch, cached)
        report = gradient_report(learner.critic, losses, {"td": 1., "individual": .1, "relational": .1})
        expected = {
            "td": {"critic_grus", "base", "contribution_encoder", "attention_query", "attention_key", "attention_value", "correction"},
            "individual": {"critic_grus", "contribution_encoder", "advantage_head"},
            "relational": {"critic_grus", "contribution_encoder", "attention_query", "attention_key", "attention_value", "pair_head"},
        }
        for name, allowed in expected.items():
            self.assertEqual({module for module, norm in report[name]["raw"].items() if norm > 0}, allowed)
        self.assertTrue(all(p.grad is None for p in learner.actors.parameters()))
        self.assertTrue(all(p.grad is None for p in learner.target.parameters()))
        full_advantages = torch.zeros_like(actor.selected_log_probabilities)
        full_advantages[batch.filled] = cached.counterfactuals.advantages
        loss = policy_loss(actor.selected_log_probabilities, actor.entropy, full_advantages,
                           torch.as_tensor(batch.filled), learner.config.entropy_weight)[0]
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in learner.actors.parameters()), 0)
        self.assertTrue(all(p.grad is None for p in learner.critic.parameters()))

    def test_full_target_counterfactuals_match_independent_scalar_recomputation(self):
        learner = self.activate()
        with torch.no_grad():
            learner.target.correction[-1].weight.mul_(500)
        batch, _ = fixture_batch(learner.actors)
        calls = []
        hook = learner.target.register_forward_hook(lambda module, inputs, output: calls.append(len(inputs[0])))
        _, cached = self.cached_teacher(learner, batch)
        hook.remove()
        d = learner.decision_inputs(batch, learner.target.histories(batch))
        expected_calls = (len(d.actions) + int(cached.counterfactuals.legal.sum() - d.active.sum())
                          + int(cached.pair_credit.both_changed.triu(1).sum()) + int(batch.bootstrap_allowed.sum()))
        self.assertEqual(sum(calls), expected_calls)
        target = learner.target

        def scalar(row, joint):
            states, history, descriptor = d.states[row:row+1], d.histories[row:row+1], d.descriptor[row:row+1]
            types, active = d.unit_types[row:row+1], d.active[row:row+1]
            features = contribution_features(history, joint, types, descriptor, target.actions)
            c = target.contribution.encoder(features.masked_fill(~active[..., None], 0)).masked_fill(~active[..., None], 0)
            context, _ = target.relation.attention(c, active)
            b = target.value_inputs(states, history, joint, descriptor)
            return (target.value(b) + target.correction(torch.cat((b, context.flatten(-2)), -1))).squeeze()

        with torch.no_grad():
            for row in range(len(d.actions)):
                action = d.actions[row:row+1]
                actual = scalar(row, action)
                torch.testing.assert_close(cached.counterfactuals.actual[row], actual, atol=1e-6, rtol=1e-5)
                for i in d.active[row].nonzero().flatten().tolist():
                    for choice in cached.counterfactuals.legal[row, i].nonzero().flatten().tolist():
                        joint = action.clone()
                        joint[0, i] = choice
                        torch.testing.assert_close(cached.counterfactuals.values[row, i, choice], scalar(row, joint), atol=1e-6, rtol=1e-5)
                    for j in range(i + 1, action.shape[-1]):
                        if not d.active[row, j]:
                            continue
                        single_i, single_j, both = action.clone(), action.clone(), action.clone()
                        single_i[0, i] = both[0, i] = cached.replacements[row, i]
                        single_j[0, j] = both[0, j] = cached.replacements[row, j]
                        expected = actual - scalar(row, single_i) - scalar(row, single_j) + scalar(row, both)
                        torch.testing.assert_close(cached.pair_credit.interactions[row, i, j], expected, atol=1e-6, rtol=1e-5)
            # A replacement changes the encoder/features while frozen histories stay fixed.
            changed = d.actions.clone()
            changed[0, 0] = next(int(k) for k in d.available[0, 0].nonzero().flatten() if k != d.actions[0, 0])
            original = target.components(d.states, d.histories, d.actions, d.descriptor, unit_types=d.unit_types, active=d.active)
            alternate = target.components(d.states, d.histories, changed, d.descriptor, unit_types=d.unit_types, active=d.active)
            self.assertFalse(torch.equal(original.contributions[0, 0], alternate.contributions[0, 0]))
            self.assertFalse(torch.equal(original.context[0], alternate.context[0]))
            learner.config = replace(learner.config, counterfactual_chunk=1)
            _, chunked = self.cached_teacher(learner, batch)
            torch.testing.assert_close(chunked.counterfactuals.values, cached.counterfactuals.values, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(chunked.pair_credit.interactions, cached.pair_credit.interactions, atol=1e-6, rtol=1e-5)

    def test_terminal_and_cutoff_bootstrap_use_full_target(self):
        learner = self.activate()
        batch, _ = fixture_batch(learner.actors)
        batch.states[0, 2] = np.nan
        batch.observations[0, 2] = np.nan
        batch.available_actions[0, 2] = False
        batch.rewards[batch.filled] = [2, -0.5, 2]
        with torch.no_grad():
            for parameter in learner.target.parameters():
                parameter.zero_()
            learner.target.value[-1].bias.fill_(28)
            learner.target.correction[-1].bias.fill_(3)
        actor = learner.actors.replay(batch, include_terminal_frames=False)
        actor.probabilities[0, 2] = torch.nan
        cached = learner.teacher(batch, actor.probabilities)
        torch.testing.assert_close(cached.targets, torch.tensor([32.69, -0.5, 32.69]))
        self.assertTrue((cached.next_actions[1] == -1).all())
        rows, steps = np.argwhere(batch.bootstrap_allowed).T
        for row, step, actions in zip(rows, steps, cached.next_actions[[0, 2]], strict=True):
            self.assertTrue(batch.available_actions[row, step + 1, np.arange(5), actions.numpy()].all())

    def test_uniform_attention_control_keeps_value_projection_trainable(self):
        learner = self.activate(JointConfig(attention_mode="uniform"))
        batch, _ = fixture_batch(learner.actors)
        _, cached = self.cached_teacher(learner, batch)
        inputs, output, losses = learner.loss_terms(batch, cached)
        mask = cached.pair_credit.pairs
        expected = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
        torch.testing.assert_close(output.attention, expected, rtol=0, atol=0)
        losses["relational"].backward()
        self.assertIsNone(learner.critic.relation.attention.query.weight.grad)
        self.assertIsNone(learner.critic.relation.attention.key.weight.grad)
        self.assertGreater(learner.critic.relation.attention.value.weight.grad.abs().sum().item(), 0)

    def test_cached_actor_advantages_polyak_and_padding(self):
        learner = self.activate(JointConfig(replacement="policy"))
        batch, logs = fixture_batch(learner.actors)
        actor, cached = self.cached_teacher(learner, batch)
        expected_advantages = cached.counterfactuals.advantages.clone()
        expected_pairs = cached.pair_credit.interactions.clone()
        expected_values = learner.values(batch).detach().clone()
        expected_targets = cached.targets.clone()
        original = {k: p.clone() for k, p in learner.target.named_parameters()}
        # Inactive/padded input corruption has no effect on valid decisions.
        batch.observations[~batch.filled_frames] = np.nan
        batch.states[~batch.filled_frames] = np.nan
        batch.actions[~batch.filled] = -999
        batch.rewards[~batch.filled] = np.nan
        torch.testing.assert_close(learner.values(batch), expected_values, rtol=0, atol=0)
        _, recached = self.cached_teacher(learner, batch)
        torch.testing.assert_close(recached.targets, expected_targets, rtol=0, atol=0)
        torch.testing.assert_close(recached.counterfactuals.advantages, expected_advantages, rtol=0, atol=0)
        torch.testing.assert_close(recached.pair_credit.interactions, expected_pairs, rtol=0, atol=0)
        filled = torch.as_tensor(batch.filled)
        advantage = torch.zeros_like(actor.selected_log_probabilities)
        advantage[filled] = expected_advantages
        expected_actor_loss = policy_loss(actor.selected_log_probabilities, actor.entropy, advantage, filled, learner.config.entropy_weight)[0].item()
        # Deliberately change the auxiliary head; the actor still learns from cached Q-based advantages.
        with torch.no_grad():
            learner.critic.contribution.advantage_head[-1].bias.fill_(4)
        metrics, arrays = learner.update(batch, behavior_logs=logs)
        self.assertAlmostEqual(metrics["actor_loss"], expected_actor_loss, places=7)
        np.testing.assert_array_equal(arrays["advantage"], expected_advantages.numpy())
        np.testing.assert_array_equal(arrays["pair_target"], expected_pairs.numpy())
        np.testing.assert_array_equal(arrays["td_target"], expected_targets.numpy())
        np.testing.assert_array_equal(arrays["td_target"][batch.terminated[batch.filled]], batch.rewards[batch.terminated].astype(np.float32))
        self.assertAlmostEqual(metrics["critic_loss"], sum(metrics["weighted_losses"].values()), places=6)
        self.assertGreater(metrics["actor_grad_norm_before_clip"], 0)
        self.assertEqual(metrics["target_grad_count"], 0)
        for name, parameter in learner.target.named_parameters():
            expected = original[name].lerp(dict(learner.critic.named_parameters())[name], learner.config.tau)
            torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
        torch.testing.assert_close(cached.counterfactuals.advantages, expected_advantages, rtol=0, atol=0)
        torch.testing.assert_close(cached.pair_credit.interactions, expected_pairs, rtol=0, atol=0)


class JointRunnerTests(unittest.TestCase):
    def test_warmup_joint_resume_diagnostics_and_matched_control(self):
        runtime = SimpleNamespace(wrapper=ScriptedWrapper, map_source=nullcontext, metadata={"source": "fixture"})
        with TemporaryDirectory() as directory, patch("crca.phase3.SmacRuntime", return_value=runtime), redirect_stdout(StringIO()):
            root = Path(directory)
            settings = json.loads((ROOT / "configs/phase3_toy.json").read_text())
            settings.update(episodes_per_update=2, eval_episodes=2, eval_every_steps=4)
            config = root / "training.json"
            config.write_text(json.dumps(settings))
            common = dict(config=ROOT / "configs/terran_5v5.json", training_config=config, map_file=None,
                          seed=42, device="cpu", steps=100, eval_episodes=None, eval_at_start=None)
            args = Namespace(**common, output=root / "first", teacher=None, resume=None, warmup_steps=4,
                             updates=2, lambda_c=None, lambda_r=None, beta=None, attention_mode=None,
                             replacement="policy", sign_threshold=None)
            self.assertEqual(run_phase6(args), 0)
            teacher_path = root / "first_warmup" / "latest.pt"
            resumed = Namespace(**{**vars(args), "warmup_steps": None, "resume": args.output / "latest.pt",
                                   "output": root / "resumed", "updates": 1, "seed": None, "replacement": None})
            self.assertEqual(run_phase6(resumed), 0)
            continuous = Namespace(**{**vars(args), "warmup_steps": None, "teacher": teacher_path,
                                      "output": root / "continuous", "updates": 3})
            self.assertEqual(run_phase6(continuous), 0)
            a, b = [torch.load(run / "latest.pt", weights_only=True) for run in (resumed.output, continuous.output)]
            self.assertEqual(a["identity"], b["identity"])
            self.assertEqual(a["progress"], b["progress"])
            for key in ("target_rng_state",):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            torch.testing.assert_close(a["learner_extra"]["pair_rng_state"], b["learner_extra"]["pair_rng_state"], rtol=0, atol=0)
            for network in ("actors", "critic", "target"):
                for key in a[network]:
                    torch.testing.assert_close(a[network][key], b[network][key], rtol=0, atol=0)
            for key in a["learner_extra"]["fixed"]["individual"]:
                torch.testing.assert_close(a["learner_extra"]["fixed"]["individual"][key], b["learner_extra"]["fixed"]["individual"][key], rtol=0, atol=0)
            self.assertFalse(any("advantage_head" in key or "pair_head" in key for key in b["target"]))
            self.assertTrue((resumed.output / "fixed_diagnostic_batch.npz").exists())
            rows = [json.loads(line) for line in (continuous.output / "updates.jsonl").read_text().splitlines()]
            self.assertEqual([row["training_env_steps"] for row in rows], [8, 12, 16])
            self.assertTrue(all(row["target_grad_count"] == 0 for row in rows))
            self.assertIn("critic_gradients_by_loss", rows[-1])
            self.assertIn("counterfactual_checks", rows[-1]["relational_credit"])
            evals = [json.loads(line) for line in (continuous.output / "evaluations.jsonl").read_text().splitlines()]
            self.assertEqual([row["training_env_steps"] for row in evals], [4, 8, 12, 16])
            self.assertIn("fixed_diagnostic", evals[-1]["target_counterfactuals"])
            with redirect_stdout(StringIO()) as printed:
                self.assertEqual(inspect_update(Namespace(run=continuous.output, episode=0, step=0)), 0)
            self.assertEqual(len(json.loads(printed.getvalue())["attention"]), 5)
            base = Namespace(**{**common, "eval_at_start": True}, resume=teacher_path,
                             output=root / "control", updates=3)
            self.assertEqual(run_phase3(base), 0)
            with redirect_stdout(StringIO()) as printed:
                self.assertEqual(compare_runs(Namespace(base=base.output, relational=continuous.output)), 0)
            result = json.loads(printed.getvalue())
            self.assertEqual([row["evaluation_budget"] for row in result], [4, 8, 12, 16])
            self.assertTrue(all(row["episodes"] == 2 for row in result))
