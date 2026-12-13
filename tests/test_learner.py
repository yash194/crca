from dataclasses import replace
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("Phase 3 learner tests require PyTorch") from error

from crca.actor import IndependentActors
from crca.actor_rollout import ActorRolloutPolicy
from crca.batch import EpisodeBatch
from crca.counterfactual import individual_counterfactuals
from crca.critic import BaseCritic
from crca.env_adapter import TerranEnv
from crca.learner import BaseLearner, LearnerConfig, policy_loss, polyak_update
from crca.rollout import collect_episode
from test_env import CONFIG, ScriptedWrapper


class LearnerTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            actors = IndependentActors(5, 82, 11, 3, 4)
            critic = BaseCritic(5, 82, 121, 11, 3, 4)
        self.learner = BaseLearner(actors, critic, LearnerConfig(), target_seed=7)

    def batch(self, *, unequal=True):
        episodes, traces = [], []
        with TerranEnv(CONFIG["env_args"], 42, wrapper_factory=ScriptedWrapper) as env:
            for row in range(2):
                policy = ActorRolloutPolicy(self.learner.actors, seed=row + 37)
                episode = collect_episode(
                    env, env.make_scenario(row + 31), discount=0.99, policy=policy,
                    max_steps=1 if unequal and row else None,
                )
                episodes.append(episode)
                traces.append(policy.trace()["selected_log_probabilities"])
        batch = EpisodeBatch.from_episodes(episodes)
        logs = np.zeros(batch.actions.shape, dtype=np.float32)
        for row, trace in enumerate(traces):
            logs[row, :len(trace)] = trace
        return batch, logs

    def test_exact_target_init_and_polyak(self):
        learner = self.learner
        self.assertEqual(learner.critic.input_width, 500)
        target_before = [p.clone() for p in learner.target.parameters()]
        for target, critic in zip(target_before, learner.critic.parameters(), strict=True):
            torch.testing.assert_close(target, critic, rtol=0, atol=0)
        with torch.no_grad():
            for parameter in learner.critic.parameters():
                parameter.add_(2.0)
        polyak_update(learner.target, learner.critic, 0.005)
        for target, original in zip(learner.target.parameters(), target_before, strict=True):
            self.assertFalse(target.requires_grad)
            torch.testing.assert_close(target, original + 0.01, atol=1e-7, rtol=0)

    def test_td_bootstrap_uses_final_cutoff_frame_and_skips_terminal_frame(self):
        learner = self.learner
        batch, _ = self.batch()
        batch.states[0, 2] = np.nan
        batch.observations[0, 2] = np.nan
        batch.available_actions[0, 2] = False
        batch.rewards[batch.filled] = [2, -0.5, 2]
        with torch.no_grad():
            for parameter in learner.target.parameters():
                parameter.zero_()
            learner.target.value[-1].bias.fill_(28)
        actor = learner.actors.replay(batch, include_terminal_frames=False)
        actor.probabilities[0, 2] = torch.nan
        cached = learner.teacher(batch, actor.probabilities)
        torch.testing.assert_close(cached.targets, torch.tensor([29.72, -0.5, 29.72]))
        self.assertTrue((cached.next_actions[1] == -1).all())
        rows, times = np.argwhere(batch.bootstrap_allowed).T
        for row, time, actions in zip(rows, times, cached.next_actions[[0, 2]], strict=True):
            self.assertTrue(batch.available_actions[row, time + 1, np.arange(5), actions.numpy()].all())
        sample_loss = 0.5 * (cached.targets[0] - 25).square()
        self.assertAlmostEqual(sample_loss.item(), 11.1392, delta=1e-5)
        self.assertFalse(cached.targets.requires_grad)
        self.assertFalse(cached.counterfactuals.advantages.requires_grad)

    def test_critic_gradients_are_isolated_and_fixed_targets_fit(self):
        learner = self.learner
        batch, _ = self.batch(unequal=False)
        actor = learner.actors.replay(batch, include_terminal_frames=False)
        targets = learner.teacher(batch, actor.probabilities).targets
        initial = (targets - learner.values(batch)).square().mean().item()
        for iteration in range(140):
            learner.critic_optimizer.zero_grad()
            mse = (targets - learner.values(batch)).square().mean()
            mse.backward()
            if iteration == 0:
                self.assertGreater(learner.critic.grus[1].weight_hh_l0.grad.abs().sum().item(), 0)
            learner.critic_optimizer.step()
        final = (targets - learner.values(batch)).square().mean().item()
        self.assertLess(final, 0.1 * initial)
        self.assertTrue(all(p.grad is None for p in learner.actors.parameters()))
        self.assertTrue(all(p.grad is None for p in learner.target.parameters()))

    def test_update_ignores_padding_and_checks_behavior(self):
        batch, logs = self.batch()
        batch.observations[~batch.filled_frames] = np.nan
        batch.states[~batch.filled_frames] = np.nan
        batch.actions[~batch.filled] = -999
        batch.rewards[~batch.filled] = np.nan
        self.assertRaisesRegex(ValueError, "Rollout policy differs", self.learner.update,
                               batch, behavior_logs=logs + 1)
        metrics, detail = self.learner.update(batch, behavior_logs=logs)
        self.assertLessEqual(metrics["max_rollout_replay_log_probability_error"], 1e-5)
        self.assertEqual((metrics["transitions"], metrics["terminals"], metrics["truncations"],
                          metrics["padding_transitions"], metrics["bootstraps"]), (3, 1, 1, 1, 2))
        self.assertEqual(detail["batch_row_time"].tolist(), [[0, 0], [0, 1], [1, 0]])
        self.assertGreater(metrics["critic_grad_norm_before_clip"], 0)
        self.assertGreater(metrics["actor_grad_norm_before_clip"], 0)
        self.assertTrue(np.isfinite(detail["td_target"]).all())
        self.assertTrue(all(p.grad is None for p in self.learner.target.parameters()))

    def test_critic_padding_leaves_values_unchanged(self):
        batch, _ = self.batch()
        baseline = self.learner.values(batch).detach().clone()
        observations = batch.observations.copy()
        observations[~batch.filled_frames] = np.nan
        states = batch.states.copy()
        states[~batch.filled_frames] = np.nan
        changed = replace(batch, observations=observations, states=states)
        torch.testing.assert_close(baseline, self.learner.values(changed), rtol=0, atol=0)


class CreditTests(unittest.TestCase):
    def test_chunked_counterfactuals_match_reference(self):
        actions = torch.tensor([[2, 1, 0], [1, 2, 0]])
        active = torch.tensor([[True, True, False], [True, True, False]])
        available = torch.tensor([
            [[False, True, True], [False, True, False], [True, False, False]],
            [[False, True, True], [False, True, True], [True, False, False]],
        ])
        probabilities = torch.tensor([
            [[0, 0.5, 0.5], [0, 1, 0], [1, 0, 0]],
            [[0, 0.75, 0.25], [0, 0.4, 0.6], [1, 0, 0]],
        ])
        states, history, z = torch.tensor([[0.0], [1.0]]), torch.zeros(2, 3, 1), torch.zeros(2, 1)
        queried = []

        def value(state, history, joint, descriptor):
            queried.extend(joint.tolist())
            return 6 + state[:, 0] + 14 * (joint[:, 0] == 2) + 2 * (joint[:, 1] == 2)

        credit = individual_counterfactuals(
            value, states, history, actions, z, probabilities, available, active, chunk_size=1,
        )
        self.assertEqual(len(queried), 5)  # two actual and three changed joint actions
        self.assertEqual(credit.actual[0].item(), 20)
        self.assertEqual(credit.baseline[0, 0].item(), 13)
        self.assertEqual(credit.advantages[0, 0].item(), 7)
        self.assertEqual(credit.advantages[0, 1].item(), 0)
        self.assertTrue((credit.advantages[:, 2] == 0).all())
        for row in range(2):
            for agent in range(3):
                expected = 0
                for action in credit.legal[row, agent].nonzero().flatten():
                    alternative = actions[row:row + 1].clone()
                    alternative[0, agent] = action
                    alternate_q = value(states[row:row + 1], history[row:row + 1], alternative, z[row:row + 1])
                    torch.testing.assert_close(alternate_q[0], credit.values[row, agent, action])
                    expected += probabilities[row, agent, action] * alternate_q[0]
                self.assertAlmostEqual(credit.baseline[row, agent].item(), float(expected), places=6)
        residual = ((credit.values - credit.baseline[..., None]) * probabilities).sum(-1)
        self.assertTrue((residual[active].abs() < 1e-6).all())
        self.assertFalse(credit.advantages.requires_grad)

    def test_policy_gradient_has_expected_sign(self):
        for signal in (1.0, -1.0):
            logits = torch.zeros(2, requires_grad=True)
            advantage = torch.tensor([[[signal]]], requires_grad=True)
            selected = logits.log_softmax(0)[0].reshape(1, 1, 1)
            loss, _, _ = policy_loss(selected, torch.zeros_like(selected), advantage,
                                     torch.tensor([[True]]), 0)
            loss.backward()
            updated = logits.detach() - 0.1 * logits.grad
            self.assertGreater(signal * (updated.softmax(0)[0].item() - 0.5), 0)
            self.assertIsNone(advantage.grad)
