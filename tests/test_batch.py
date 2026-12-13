from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from crca.batch import EpisodeBatch
from crca.env_adapter import TerranEnv
from crca.rollout import collect_episode
from test_env import CONFIG, ScriptedWrapper


class BatchTests(unittest.TestCase):
    def make_episodes(self):
        with TerranEnv(CONFIG["env_args"], 12, wrapper_factory=ScriptedWrapper) as env:
            first = collect_episode(env, env.make_scenario(8), discount=0.99, rng=np.random.default_rng(7))
            shorter = collect_episode(env, env.make_scenario(9), discount=0.99, rng=np.random.default_rng(8),
                                      max_steps=1)
        return first, shorter

    def test_padded_frames_bootstrap_and_previous_actions(self):
        first, shorter = self.make_episodes()
        batch = EpisodeBatch.from_episodes([first, shorter])
        self.assertEqual(batch.observations.shape, (2, 3, 5, 82))
        self.assertEqual(batch.states.shape, (2, 3, 121))
        self.assertEqual(batch.available_actions.shape, (2, 3, 5, 11))
        self.assertEqual(batch.unit_types.shape, (2, 5, 3))
        self.assertEqual(batch.regime_descriptor.shape, (2, 4))
        np.testing.assert_array_equal(batch.filled, [[True, True], [True, False]])
        np.testing.assert_array_equal(batch.filled_frames, [[True, True, True], [True, True, False]])
        np.testing.assert_array_equal(batch.terminated, [[False, True], [False, False]])
        np.testing.assert_array_equal(batch.truncated, [[False, False], [True, False]])
        np.testing.assert_array_equal(batch.bootstrap_allowed, [[True, False], [True, False]])
        np.testing.assert_array_equal(batch.observations[1, 1], shorter.frames[-1].observations)
        self.assertTrue(batch.active_transitions[0, 0, 0])
        self.assertFalse(batch.active_transitions[0, 1, 0])
        previous = batch.previous_actions()
        np.testing.assert_array_equal(previous[:, 0], 0)
        np.testing.assert_array_equal(previous[0, 1:].argmax(axis=-1), first.actions)
        np.testing.assert_array_equal(previous[1, 1].argmax(axis=-1), shorter.actions[-1])
        np.testing.assert_array_equal(previous[1, 2], 0)
        self.assertTrue(batch.available_actions[1, 2, :, 0].all())

    def test_padding_is_excluded_and_round_trip(self):
        batch = EpisodeBatch.from_episodes(self.make_episodes())
        rewards = batch.rewards[batch.filled].copy()
        previous = batch.previous_actions()
        batch.rewards[~batch.filled] = np.nan
        batch.observations[~batch.filled_frames] = 999
        batch.actions[~batch.filled] = -500
        np.testing.assert_array_equal(batch.rewards[batch.filled], rewards)
        np.testing.assert_array_equal(batch.previous_actions(), previous)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "batch.npz"
            batch.save(path)
            loaded = EpisodeBatch.load(path)
        for key, value in vars(batch).items():
            np.testing.assert_array_equal(getattr(loaded, key), value)

    def test_reject_corrupted_transition(self):
        batch = EpisodeBatch.from_episodes(self.make_episodes())
        batch.actions[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "unavailable"):
            batch.validate()

    def test_reject_empty_batch(self):
        with self.assertRaises(ValueError):
            EpisodeBatch.from_episodes([])
