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
    raise unittest.SkipTest("Phase 2 actor tests require PyTorch") from error

from crca.actor import IndependentActors
from crca.actor_rollout import ActorRolloutPolicy
from crca.batch import EpisodeBatch
from crca.env_adapter import TerranEnv
from crca.phase2 import actor_diagnostics, run_phase2
from crca.rollout import collect_episode
from crca.smac_runtime import ROOT
from test_env import CONFIG, ScriptedWrapper


class ActorTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            self.actors = IndependentActors(5, 82, 11, 3, 4)

    def inputs(self):
        observations = torch.arange(5 * 82, dtype=torch.float32).reshape(1, 5, 82) / 410
        previous_actions = torch.zeros(1, 5, 11)
        types = torch.eye(3)[[0, 0, 1, 1, 2]].unsqueeze(0)
        descriptor = torch.tensor([[0.45, 0.45, 0.1, 0.5]])
        available = torch.zeros(1, 5, 11, dtype=torch.bool)
        available[:, :, [1, 2, 6]] = True
        alive = torch.tensor([[True, True, True, True, False]])
        return observations, previous_actions, types, descriptor, available, alive

    def test_probability_masks_and_greedy_ties(self):
        inputs = self.inputs()
        result = self.actors(*inputs, self.actors.initial_hidden(1))
        self.assertLessEqual((result.probabilities.sum(-1) - 1).abs().max().item(), 1e-6)
        self.assertTrue((result.probabilities[0, :4, [0, 3, 4, 5, 7, 8, 9, 10]] == 0).all())
        torch.testing.assert_close(result.probabilities[0, 4], torch.eye(11)[0])
        self.assertEqual(result.entropy[0, 4].item(), 0)
        self.assertTrue((result.hidden[0, 4] == 0).all())
        with torch.no_grad():
            for actor in self.actors.actors:
                actor.policy_head[-1].weight.zero_()
                actor.policy_head[-1].bias.zero_()
        policy = ActorRolloutPolicy(self.actors, seed=49, greedy=True)
        policy.reset(inputs[2].numpy()[0], inputs[3].numpy()[0])
        actions = policy.act(inputs[0].numpy()[0], inputs[4].numpy()[0], inputs[5].numpy()[0])
        np.testing.assert_array_equal(actions, [1, 1, 1, 1, 0])

    def test_rejects_bad_live_mask_and_handles_empty_inactive_mask(self):
        inputs = self.inputs()
        inputs[4][0, 0] = False
        with self.assertRaisesRegex(ValueError, "living slot"):
            self.actors(*inputs, self.actors.initial_hidden(1))
        inputs[5][0] = False
        inputs[4][0] = False
        result = self.actors(*inputs, self.actors.initial_hidden(1))
        torch.testing.assert_close(result.probabilities[0], torch.eye(11)[[0] * 5])

    def test_independent_weights_and_gradients_through_time(self):
        actors = self.actors
        self.assertEqual(len({module.gru.weight_hh.data_ptr() for module in actors.actors}), 5)
        self.assertEqual(len({module.policy_head[0].weight.data_ptr() for module in actors.actors}), 5)
        observations, *rest = self.inputs()
        observations.requires_grad_()
        first = actors(observations, *rest, actors.initial_hidden(1))
        second = actors(observations.detach() * 2, *rest, first.hidden)
        third = actors(observations.detach() * 3, *rest, second.hidden)
        loss = -third.log_probabilities[0, :4, 2].mean() - 0.01 * third.entropy[0, :4].mean()
        loss.backward()
        self.assertTrue(torch.isfinite(observations.grad).all())
        self.assertGreater(float(observations.grad[0, :4].abs().sum()), 0)
        self.assertEqual(float(observations.grad[0, 4].abs().sum()), 0)
        for actor in actors.actors[:4]:
            for tensor in (actor.gru.weight_ih, actor.gru.weight_hh, actor.policy_head[-1].weight):
                self.assertTrue(torch.isfinite(tensor.grad).all())
                self.assertGreater(float(tensor.grad.abs().sum()), 0)
        self.assertTrue((actors.actors[4].gru.weight_hh.grad == 0).all())

    def collect_fixture(self, *, seed=19, greedy=False):
        with TerranEnv(CONFIG["env_args"], 38, wrapper_factory=ScriptedWrapper) as env:
            policy = ActorRolloutPolicy(self.actors, seed=seed, greedy=greedy)
            scenario = env.make_scenario(6)
            first = collect_episode(env, scenario, discount=0.99, policy=policy)
            first_trace = policy.trace()
            second = collect_episode(env, scenario, discount=0.99, policy=policy, max_steps=1)
            second_trace = policy.trace()
        return [first, second], [first_trace, second_trace]

    def test_replay_online_log_probabilities_and_reset(self):
        episodes, traces = self.collect_fixture(greedy=True)
        batch, diagnostics = actor_diagnostics(self.actors, episodes, traces)
        self.assertTrue(diagnostics["passed"])
        np.testing.assert_array_equal(traces[0]["action_probabilities"][0],
                                      traces[1]["action_probabilities"][0])
        np.testing.assert_array_equal(episodes[0].actions[0], episodes[1].actions[0])
        first, first_traces = self.collect_fixture()
        again, again_traces = self.collect_fixture()
        for episode, repeat, trace, repeated_trace in zip(first, again, first_traces, again_traces):
            np.testing.assert_array_equal(episode.actions, repeat.actions)
            np.testing.assert_array_equal(trace["action_probabilities"], repeated_trace["action_probabilities"])
        replay = self.actors.replay(batch)
        self.assertEqual(replay.probabilities.shape, (2, 3, 5, 11))
        np.testing.assert_array_equal(replay.active_transitions.numpy(), batch.active_transitions)
        self.assertTrue((replay.selected_log_probabilities[~replay.active_transitions] == 0).all())
        self.assertTrue((replay.entropy[~replay.active_transitions] == 0).all())
        loss = -replay.selected_log_probabilities[replay.active_transitions].mean()
        loss.backward()
        self.assertGreater(float(self.actors.actors[1].gru.weight_hh.grad.abs().sum()), 0)

    def test_private_history_global_state_and_padding(self):
        episodes, _ = self.collect_fixture()
        batch = EpisodeBatch.from_episodes(episodes)
        original = self.actors.replay(batch)
        observations = batch.observations.copy()
        observations[:, :, 1:] = 4
        observations[~batch.filled_frames] = np.nan
        available = batch.available_actions.copy()
        available[~batch.filled_frames] = False
        actions = batch.actions.copy()
        actions[~batch.filled] = -500
        batch_changed = replace(
            batch, states=np.full_like(batch.states, np.nan), observations=observations,
            available_actions=available, actions=actions,
        )
        changed = self.actors.replay(batch_changed)
        torch.testing.assert_close(changed.probabilities[:, :, 0],
                                   original.probabilities[:, :, 0], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(changed.probabilities).all())
        loss = -changed.selected_log_probabilities[changed.active_transitions].sum()
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.actors.parameters()))

    def test_run_artifacts_and_checkpoint_reload(self):
        runtime = SimpleNamespace(
            wrapper=ScriptedWrapper, map_source=nullcontext,
            metadata={"test_fixture": True},
        )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "actor_run"
            args = Namespace(
                config=ROOT / "configs/terran_5v5.json", seed=24, output=output,
                map_file=None, episodes=2, retries=0, hidden_width=64,
                mlp_width=64, greedy=False,
            )
            with patch("crca.phase2.SmacRuntime", return_value=runtime), redirect_stdout(StringIO()):
                self.assertEqual(run_phase2(args), 0)
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(result["status"], "partial")
            self.assertTrue(result["actor_checks"]["passed"])
            self.assertEqual(sum(role["active_decisions"] for role in result["actor_checks"]["roles"].values()), 18)
            batch = EpisodeBatch.load(output / "actor_batch.npz")
            checkpoint = torch.load(output / "initial_actor.pt", weights_only=True)
            restored = IndependentActors(**checkpoint["architecture"])
            restored.load_state_dict(checkpoint["state_dict"])
            trace = json.loads((output / "actor_traces.jsonl").read_text().splitlines()[0])
            with torch.no_grad():
                replayed = restored.replay(batch).selected_log_probabilities.numpy()
            np.testing.assert_allclose(replayed[0], trace["selected_log_probabilities"], atol=1e-5, rtol=0)
