from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from s2clientprotocol.sc2api_pb2 import ResponseObservation

from crca.t1_probe import (
    DamageProbeEnv, damage_intervals, estimate_shared_damage, individual_credit, read_observation, run_case,
)


def snapshot(loop, hp, score, *, dead=False, cooldown=(0, 0)):
    response = ResponseObservation()
    obs = response.observation
    obs.game_loop = loop
    if hp is not None:
        obs.raw_data.units.add(tag=21, health=hp)
    if dead:
        obs.raw_data.event.dead_units.append(21)
    if score is not None:
        obs.score.score_details.total_damage_dealt.life = score
    for tag, value in enumerate(cooldown, 1):
        obs.raw_data.units.add(tag=tag, weapon_cooldown=value)
    return response


class DamageProbeTests(unittest.TestCase):
    def test_single_nonlethal_hit_uses_hp_and_normalizes(self):
        frames = [snapshot(12, 20, 0), snapshot(13, 14, 6, cooldown=(8, 0))]
        interval, = damage_intervals([read_observation(frame, 21, [1]) for frame in frames])
        self.assertEqual(interval["effective_hp_loss"], 6)
        self.assertEqual(interval["team_score_damage"], 6)
        self.assertEqual(interval["cooldown_increase_tags"], ["1"])
        result = individual_credit(interval["effective_hp_loss"], [1], 20)
        self.assertEqual(result["effective_hp_by_attacker"], {"1": 6})
        self.assertEqual(result["t1_by_attacker"], {"1": 0.3})

    def test_lethal_damage_uses_remaining_hp_even_if_score_reports_more(self):
        frames = [snapshot(13, 4, 0), snapshot(14, None, 10, dead=True), snapshot(15, None, 10)]
        lethal, after = damage_intervals([read_observation(frame, 21, [1]) for frame in frames])
        self.assertTrue(lethal["target_dead"])
        self.assertEqual(lethal["effective_hp_loss"], 4)
        self.assertEqual(lethal["team_score_damage"], 10)
        self.assertEqual(individual_credit(4, [1], 20)["t1_by_attacker"], {"1": 0.2})
        self.assertEqual(after["effective_hp_loss"], 0)

    def test_lethal_step_preserves_pre_step_hp_when_smac_mutates_the_unit(self):
        env = DamageProbeEnv.__new__(DamageProbeEnv)
        native = SimpleNamespace(_obs=snapshot(106, 5, 40))
        env._env = SimpleNamespace(env=native)
        env.frame = SimpleNamespace(available_actions=np.array([[False, True]]))
        previous_unit = native._obs.observation.raw_data.units[0]

        def step(actions, *, external_cutoff):
            # SMACv2 holds a reference to this unit and zeros it on death.
            previous_unit.health = 0
            native._obs = snapshot(114, None, 45, dead=True)
            return SimpleNamespace(reward=0.0, outcome=None)

        env.step = step
        _, row = env.damage_step([1], 21, [1], 20, finer_observations=False, cutoff=False)
        self.assertEqual(row["target_hp_before"], 5)
        self.assertEqual(row["target_hp_after"], 0)
        self.assertEqual(row["effective_hp_by_attacker"], {"1": 5})
        self.assertEqual(row["t1_by_attacker"], {"1": 0.25})

    def test_two_attackers_share_target_and_damage_stays_unassigned(self):
        frames = [snapshot(12, 8, 0), snapshot(13, None, 8, dead=True, cooldown=(5, 5))]
        interval, = damage_intervals([read_observation(frame, 21, [1, 2]) for frame in frames])
        self.assertEqual(interval["effective_hp_loss"], 8)
        self.assertEqual(interval["cooldown_increase_tags"], ["1", "2"])
        result = individual_credit(8, [1, 2], 20)
        self.assertEqual(result["status"], "ambiguous_attackers")
        self.assertEqual(result["effective_hp_by_attacker"], {"1": None, "2": None})
        rows = [{"attacker_tags": ["1", "2"], "intervals": [interval]}]
        self.assertIsNone(estimate_shared_damage(rows, 10, 20))

    def test_shared_estimate_checks_damage_and_firing_before_impact(self):
        frames = [snapshot(4, 45, 0), snapshot(5, 45, 0, cooldown=(5, 5)),
                  snapshot(9, 29, 16, cooldown=(1, 1))]
        observed = [read_observation(frame, 21, [1, 2]) for frame in frames]
        intervals = damage_intervals(observed)
        rows = [{"attacker_tags": ["1", "2"], "intervals": intervals}]
        estimate = estimate_shared_damage(rows, 10, 20)
        self.assertFalse(estimate["matches_observed_total"])
        self.assertEqual(estimate["estimated_effective_hp_by_attacker"], {"1": None, "2": None})
        self.assertIsNone(estimate_shared_damage(rows, None, 20))

        # A shot detected after the damage landed cannot explain that damage.
        intervals.reverse()
        self.assertIsNone(estimate_shared_damage(rows, 8, 20))

    def test_missing_target_or_repeated_frame_is_unknown(self):
        for after in (snapshot(13, None, 0), snapshot(12, 20, 0)):
            frames = (snapshot(12, 20, 0), after)
            interval, = damage_intervals([read_observation(frame, 21, [1]) for frame in frames])
            self.assertIsNone(interval["effective_hp_loss"])
            self.assertEqual(individual_credit(None, [1], 20)["t1_by_attacker"], {"1": None})

    def test_three_cases_run_through_control_driver(self):
        class Fixture:
            spec = SimpleNamespace(episode_limit=200)

            def make_scenario(self, seed):
                return {"scenario_id": str(seed), "reset_config": {
                    "team_gen": {}, "ally_start_positions": {}, "enemy_start_positions": {},
                }}

            def reset(self, scenario):
                team = scenario["reset_config"]["team_gen"]["ally_team"]
                self.roles = tuple(team)
                self.enemy_roles = ("marine", "marauder", "marauder", "marauder", "marauder")
                self.target_action_offset = 6
                self.native = SimpleNamespace(
                    agents={slot: SimpleNamespace(tag=slot + 1) for slot in range(5)},
                    enemies={0: SimpleNamespace(tag=21, pos=SimpleNamespace(x=12, y=16))},
                )
                masks = np.zeros((5, 11), dtype=bool)
                masks[:, 1] = True
                masks[:team.count("marauder"), 6] = True
                self.frame = SimpleNamespace(alive=np.ones(5, dtype=bool), available_actions=masks)
                self.hp = 45 if team.count("marauder") == 2 else 14
                self.total, self.loop = 0, 0

            def damage_step(self, actions, target_tag, attacker_tags, damage_ref, *, finer_observations, cutoff):
                self.assert_actions(actions)
                damage = min(self.hp, 10 * len(attacker_tags))
                before = snapshot(self.loop, self.hp, self.total)
                self.hp -= damage
                self.total += damage
                self.loop += 1
                cooldown = (5, 5) if len(attacker_tags) == 2 else (5, 0)
                after = snapshot(self.loop, self.hp or None, self.total, dead=self.hp == 0,
                                 cooldown=cooldown)
                frames = [read_observation(obs, target_tag, attacker_tags) for obs in (before, after)]
                intervals = damage_intervals(frames)
                row = {
                    "attacker_tags": [str(tag) for tag in attacker_tags],
                    "effective_target_hp_lost": damage, "target_dead": self.hp == 0,
                    "team_score_damage": damage, "intervals": intervals,
                    **individual_credit(damage, attacker_tags, damage_ref),
                }
                return SimpleNamespace(terminated=False, truncated=cutoff), row

            def assert_actions(self, actions):
                for slot, action in enumerate(actions):
                    assert action == (6 if self.roles[slot] == "marauder" else 1)

        with TemporaryDirectory() as directory:
            args = Namespace(output=Path(directory), max_steps=5, damage_ref=20, sample_game_loops=True)
            solo = run_case(Fixture(), "single_nonlethal", 1, args)
            lethal = run_case(Fixture(), "single_lethal", 2, args)
            shared = run_case(Fixture(), "two_attackers_same_target", 3, args,
                              calibrated_hit_hp=solo["typical_nonlethal_hp_loss_per_game_loop"])
        self.assertEqual(solo["conclusion"], "single_attacker_credit_observed")
        self.assertEqual(lethal["conclusion"], "lethal_credit_capped_at_remaining_hp")
        self.assertEqual(lethal["lethal_interval"]["effective_hp_loss"], 4)
        self.assertEqual(lethal["lethal_step_t1_by_attacker"], {"1": 0.2})
        self.assertEqual(shared["conclusion"], "shared_damage_observed_both_attackers_detected")
        self.assertEqual(shared["single_attacker_credit_steps"], 0)
        estimate = shared["shared_damage_estimate"]
        self.assertTrue(estimate["matches_observed_total"])
        self.assertEqual(estimate["estimated_effective_hp_by_attacker"], {"1": 10, "2": 10})
        self.assertEqual(estimate["estimated_t1_by_attacker"], {"1": 0.5, "2": 0.5})
