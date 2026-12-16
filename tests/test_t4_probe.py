import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from s2clientprotocol.sc2api_pb2 import RequestJoinGame, ResponseObservation

from crca.t4_probe import (
    HealingScore, enable_score, healing_delta, observe_units, read_healing_score, run_control,
    sample_between_game_loops,
)


class HealingProbeTests(unittest.TestCase):
    def test_score_absence_implicit_zero_and_explicit_zero(self):
        response = ResponseObservation()
        self.assertEqual(read_healing_score(response), HealingScore(None, False))
        details = response.observation.score.score_details
        details.SetInParent()
        self.assertEqual(read_healing_score(response), HealingScore(0.0, False))
        details.total_healed.life = 0
        self.assertEqual(read_healing_score(response), HealingScore(0.0, True))

    def test_positive_healing_with_one_or_multiple_medivacs(self):
        before, after = HealingScore(100, True), HealingScore(108, True)
        sole = healing_delta(before, after, ["101"])
        self.assertEqual(sole["per_medivac_healed_hp"], {"101": 8})
        ambiguous = healing_delta(before, after, ["101", "102"])
        self.assertEqual(ambiguous["status"], "multiple_medivacs")
        self.assertEqual(ambiguous["team_healed_hp"], 8)
        self.assertEqual(ambiguous["per_medivac_healed_hp"], {"101": None, "102": None})
        unowned = healing_delta(before, after, [])
        self.assertEqual(unowned["status"], "no_medivac")
        self.assertEqual(unowned["team_healed_hp"], 8)

    def test_unavailable_or_reset_score_is_not_reported_as_zero(self):
        start = HealingScore(10, True)
        for other, status in ((HealingScore(None, False), "score_unavailable"),
                              (HealingScore(0, True), "counter_decreased")):
            result = healing_delta(start, other, ["101"])
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["team_healed_hp"])
        zero = healing_delta(HealingScore(0, False), HealingScore(0, False), ["101"])
        self.assertEqual(zero["per_medivac_healed_hp"], {"101": 0})
        self.assertTrue(zero["implicit_zero_used"])

    def test_score_can_rise_while_recipient_health_falls(self):
        before, after = ResponseObservation(), ResponseObservation()
        for obs, life, health in ((before, 100, 40), (after, 108, 38)):
            obs.observation.score.score_details.total_healed.life = life
            obs.observation.raw_data.units.add(tag=7, health=health, health_max=45)
        self.assertEqual(observe_units(before, [7])["7"]["hp"], 40)
        self.assertEqual(observe_units(after, [7])["7"]["hp"], 38)
        healing = healing_delta(read_healing_score(before), read_healing_score(after), ["101"])
        self.assertEqual(healing["per_medivac_healed_hp"], {"101": 8})

    def test_subdivision_advances_the_same_game_loops(self):
        current_loop = 12
        calls = []

        def step(count):
            nonlocal current_loop
            current_loop += count
            calls.append(count)

        controller = SimpleNamespace(step=step, observe=lambda: current_loop)
        snapshots = []
        with sample_between_game_loops(controller, snapshots, expected_count=8):
            controller.step(8)
        self.assertEqual(snapshots, list(range(13, 20)))
        self.assertEqual(calls, [1] * 8)
        self.assertEqual(current_loop, 20)
        self.assertIs(controller.step, step)

    def test_score_option_enabled_only_inside_probe_scope(self):
        from pysc2.lib.remote_controller import RemoteController

        request = RequestJoinGame()
        observed = []

        def join(_, request):
            observed.append(request.options.score)

        with patch.object(RemoteController, "join_game", join):
            with enable_score():
                RemoteController.join_game(None, request)
            RemoteController.join_game(None, RequestJoinGame())
        self.assertEqual(observed, [True, False])

    def test_debug_hp_unchanged_falls_back_to_combat_and_heals(self):
        class ProbeFixture:
            roles = ("marine", "medivac")
            target_action_offset = 6

            def make_scenario(self, seed):
                return {
                    "scenario_id": str(seed), "reset_config": {
                        "team_gen": {}, "ally_start_positions": {}, "enemy_start_positions": {},
                    },
                }

            def reset(self, scenario):
                self.in_combat = scenario["scenario_id"].endswith("-t4-combat")
                self.native = SimpleNamespace(
                    agents={0: SimpleNamespace(tag=7, health=40, health_max=40)},
                )
                masks = np.zeros((2, 11), dtype=bool)
                masks[:, 1] = True
                masks[1, 6] = True
                self.frame = SimpleNamespace(alive=np.ones(2, dtype=bool), available_actions=masks)

            def injure_ally(self, slot):
                return {"hp_before": 40, "hp_requested": 20, "hp_observed": 40, "injury_observed": False}

            def probe_step(self, actions, *, finer_observations=False, cutoff=False):
                marine = self.native.agents[0]
                before = marine.health
                if self.in_combat and actions[1] == 1:
                    marine.health -= 10
                if actions[1] == 6:
                    marine.health += 4
                return SimpleNamespace(terminated=False, truncated=cutoff), {
                    "allies_before": {"7": {"hp": before}},
                    "allies_after": {"7": {"hp": marine.health}},
                    "team_healed_hp": 4 if actions[1] == 6 else 0,
                    "heal_commands": [{"target_tag": "7"}] if actions[1] == 6 else [],
                }

        with TemporaryDirectory() as directory:
            output = Path(directory)
            result = run_control(ProbeFixture(), 10, 1, output, False, injure=True)
            rows = [json.loads(line) for line in (output / "steps.jsonl").read_text().splitlines()]
        self.assertEqual([row["case"] for row in rows], ["combat_setup", "injured_recipient"])
        self.assertEqual(result["injury_source"], "combat")
        self.assertFalse(result["debug_attempt"]["injury_observed"])
        self.assertEqual(result["score_healed_hp"], 4)
        self.assertEqual(result["matching_heal_decisions"], [0])
        self.assertTrue(result["passed"])
