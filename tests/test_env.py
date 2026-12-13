from collections import Counter
from copy import deepcopy
import json
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from crca.env_adapter import EnvSpec, InterruptedEpisode, TerranEnv
from crca.objectives import objective_participants
from crca.rollout import collect_episode, compare_replay
from crca.smac_runtime import ROOT, local_smac


CONFIG = json.loads((ROOT / "configs/terran_5v5.json").read_text())
SC2_WRAPPER = local_smac()


class ScriptedWrapper(SC2_WRAPPER):
    """Use SMAC schema and action mapping with scripted engine observations."""

    def __init__(self, **args):
        super().__init__(**args)
        env = self.env
        env.reset = Mock(side_effect=self.reset_scenario)
        env.step = Mock(side_effect=self.step_scenario)
        env.get_obs = Mock(side_effect=self.observe)
        env.get_state = Mock(side_effect=self.state)
        env.unit_sight_range = lambda _: 9
        env.unit_shoot_range = lambda _: 5
        env.can_move = lambda *_: True
        env.marine_id, env.marauder_id, env.medivac_id = 100, 101, 102
        env.map_x = env.map_y = env.max_distance_x = env.max_distance_y = 32
        env.episode_limit = 2
        self.mode = "win"
        self.calls = []

    @staticmethod
    def unit(unit_type, x=0, y=0):
        return SimpleNamespace(
            tag=unit_type * 100 + x, unit_type=unit_type, health=45, health_max=45, shield=0,
            shield_max=0, weapon_cooldown=0, energy=50,
            pos=SimpleNamespace(x=x, y=y),
        )

    def reset_scenario(self, config):
        env = self.env
        self.calls.append("reset")
        env.episode_config = config
        team = config["team_gen"]
        ids = dict(marine=100, marauder=101, medivac=102)
        enemy_ids = dict(marine=48, marauder=51, medivac=54)
        env.agents = {i: self.unit(ids[role], i) for i, role in enumerate(sorted(team["ally_team"]))}
        env.enemies = {i: self.unit(enemy_ids[role], i) for i, role in enumerate(team["enemy_team"])}
        env.obs_enemies = np.zeros((5, 5))
        env.enemy_tags = [None] * 5
        env._episode_steps = 0
        env.last_action.fill(0)
        env.defeat_counted = False
        return self.observe(), self.state()

    def observe(self):
        self.calls.append("obs")
        return [np.full(82, self.env._episode_steps) for _ in range(5)]

    def state(self):
        self.calls.append("state")
        return self.env.__class__.get_state(self.env)

    def step_scenario(self, actions):
        env = self.env
        self.calls.append("step")
        if self.mode == "disconnect":
            env.force_restarts += 1
            return 0, True, {}
        env.last_action = np.eye(11)[actions]
        env._episode_steps += 1
        env.reward = 1.25 if env._episode_steps == 1 else -0.5
        env.agents[0].health = 0
        done = env._episode_steps >= env.episode_limit
        info = {"battle_won": done and self.mode == "win", "dead_allies": 1, "dead_enemies": 0}
        if done and self.mode == "timeout":
            env.timeouts += 1
            if env.continuing_episode:
                info["episode_limit"] = True
        if done and self.mode == "loss":
            env.defeat_counted = True
        return env.reward, done, info


class EnvironmentTests(unittest.TestCase):
    def adapter(self, *, continuing=False):
        config = deepcopy(CONFIG["env_args"])
        config["continuing_episode"] = continuing
        env = TerranEnv(config, 12, wrapper_factory=ScriptedWrapper)
        self.addCleanup(env.close)
        return env

    def support_scenario(self, env):
        return next(s for seed in range(100) if "medivac" in (
            s := env.make_scenario(seed)
        )["reset_config"]["team_gen"]["ally_team"])

    def test_native_schema_and_reset_frame(self):
        env = self.adapter()
        self.assertEqual(env.spec, EnvSpec(5, 5, 11, 82, 121, 3, 2))
        scenario = self.support_scenario(env)
        result = env.reset(scenario)
        self.assertEqual(env._env.calls, ["reset", "obs", "state"])
        self.assertEqual(result.observations.shape, (5, 82))
        self.assertTrue(result.alive.all())
        self.assertEqual(result.state[-1], 0)
        self.assertTrue((result.state[-56:-1] == 0).all())
        self.assertEqual(Counter(env.roles), Counter(env.enemy_roles))
        self.assertEqual(env.env_args, CONFIG["env_args"])

    def test_marine_attack_medivac_heal_and_dead_noop(self):
        env = self.adapter()
        env.reset(self.support_scenario(env))
        native = env._env.env
        support = env.roles.index("medivac")
        fighter = next(i for i, role in enumerate(env.roles) if role != "medivac")
        self.assertTrue(env.frame.available_actions[support, 6 + fighter])
        self.assertFalse(env.frame.available_actions[support, 6 + support])
        self.assertTrue(env.frame.available_actions[fighter, 6 + support])
        self.assertEqual(native.get_agent_action(support, 6 + fighter).action_raw.unit_command.ability_id, 386)
        self.assertEqual(native.get_agent_action(fighter, 6 + support).action_raw.unit_command.ability_id, 23)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            env.step([0, 1, 1, 1, 1])
        self.assertEqual(native.step.call_count, 0)
        step = env.step([1] * 5)
        self.assertFalse(step.frame.alive[0])
        np.testing.assert_array_equal(np.flatnonzero(step.frame.available_actions[0]), [0])
        np.testing.assert_array_equal(step.frame.state[-56:-1].reshape(5, 11)[:, 1], np.ones(5))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            env.step([1] * 5)

    def test_outcomes_and_bootstrap(self):
        for mode, continuing, external_cap, expected in (
            ("win", False, 2, ("win", True, False, False, False)),
            ("loss", False, None, ("loss", True, False, False, False)),
            ("draw", False, None, ("draw", True, False, False, False)),
            ("timeout", False, None, ("timeout", True, False, False, True)),
            ("timeout", True, None, ("timeout", False, True, True, True)),
            ("win", False, 1, ("external_cutoff", False, True, True, False)),
        ):
            with self.subTest(mode=mode, continuing=continuing, cap=external_cap):
                env = self.adapter(continuing=continuing)
                env._env.mode = mode
                scenario = env.make_scenario(19)
                episode = collect_episode(env, scenario, discount=0.99, rng=np.random.default_rng(8),
                                          max_steps=external_cap)
                self.assertEqual((episode.summary["outcome"], episode.terminated[-1], episode.truncated[-1],
                                  episode.bootstrap_allowed[-1], episode.summary["native_timeout"]), expected)
                self.assertEqual(len(episode.frames), episode.length + 1)
                self.assertEqual(episode.summary["return"], 1.25 if external_cap == 1 else 0.75)
                self.assertEqual(episode.summary["return"], episode.summary["native_return"])
                if external_cap == 1:
                    old_env = env._env
                    env.reset(scenario)
                    self.assertIsNot(old_env, env._env)

    def test_seeded_scenarios_and_replay(self):
        env = self.adapter()
        other = self.adapter()
        python_state = random.getstate()
        scenario = env.make_scenario(44)
        self.assertEqual(scenario, other.make_scenario(44))
        self.assertNotEqual(scenario["scenario_id"], other.make_scenario(45)["scenario_id"])
        first = collect_episode(env, scenario, discount=0.99, rng=np.random.default_rng(11))
        replay = collect_episode(other, scenario, discount=0.99, action_trace=first.actions)
        self.assertTrue(compare_replay(first, replay)["exact_match"])
        self.assertTrue(compare_replay(first, replay)["within_tolerance"])
        self.assertEqual(random.getstate(), python_state)

    def test_disconnect_quarantined_before_next_observation(self):
        env = self.adapter()
        scenario = env.make_scenario(1)
        env.reset(scenario)
        broken = env._env
        broken.mode = "disconnect"
        with self.assertRaisesRegex(InterruptedEpisode, "disconnected"):
            env.step([1] * 5)
        self.assertEqual(broken.calls, ["reset", "obs", "state", "step"])
        self.assertIsNone(env.frame)
        env.reset(scenario)
        self.assertIsNot(env._env, broken)

    def test_native_visibility_fixture(self):
        env = self.adapter()
        env.reset(env.make_scenario(10))
        native = env._env.env
        for i, unit in native.enemies.items():
            unit.pos.x = 1 if i == 0 else 20
        native.obs_enemies.fill(0)
        native.enemy_tags = [None] * 5
        observation = native.get_obs_agent(0)
        self.assertEqual(native.obs_enemies[0, 0], 1)
        self.assertEqual(native.obs_enemies[1, 0], 0)
        self.assertFalse(observation[4:44].any())
        native.enemies[4].pos.x = 1
        second_observation = native.get_obs_agent(0)
        self.assertFalse(second_observation[4:12].any())
        self.assertGreater(second_observation[36:44].sum(), 0)

    def test_objective_membership_is_concurrent(self):
        groups = objective_participants(("marine", "marine", "marauder", "medivac", "medivac"),
                                        (True, True, False, True, False))
        self.assertEqual(groups["T1"], {"0": (0,), "1": (1,), "3": (3,)})
        self.assertEqual(groups["T2"], {"marine": (0, 1)})
        self.assertEqual(groups["T3"], {"marine/medivac": (0, 1, 3)})
        self.assertEqual(groups["T4"], {"medivac": (3,)})
        self.assertEqual(groups["T5"], {"team": (0, 1, 3)})
        self.assertEqual(objective_participants(("marine",))["T4"], {})
