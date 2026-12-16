from types import SimpleNamespace
import unittest
from unittest.mock import patch

from s2clientprotocol.sc2api_pb2 import RequestJoinGame, ResponseObservation

from crca.t4_probe import (
    HealingScore, enable_score, healing_delta, observe_units, read_healing_score,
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
