from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np
from s2clientprotocol.sc2api_pb2 import Action, ResponseObservation

from crca.relational_evidence import DamageTracker, capture, measure_healing
from crca.relational_probe import (
    Battle, ProbeEnv, T3_ATTACK_LOOPS, T3_CASES, T3_CONTROL_ENV, counts, run, t2_labels, t3_control, t3_labels,
)


ROLES = {"1": "marauder", "2": "marauder", "3": "medivac"}


def response(loop, damage=0, healing=0, hp=45, cooldowns=(0, 0), recipient_hp=40, heal_order=False):
    response = ResponseObservation()
    obs = response.observation
    obs.game_loop = loop
    obs.score.score_details.total_damage_dealt.life = damage
    obs.score.score_details.total_healed.life = healing
    for tag, cooldown in enumerate(cooldowns, 1):
        unit = obs.raw_data.units.add(tag=tag, health=recipient_hp if tag == 1 else 125,
                                     weapon_cooldown=cooldown)
        if cooldown:
            unit.orders.add(ability_id=23, target_unit_tag=10)
    medivac = obs.raw_data.units.add(tag=3, health=150)
    if heal_order:
        medivac.orders.add(ability_id=386, target_unit_tag=1)
    if hp > 0:
        obs.raw_data.units.add(tag=10, health=hp)
    else:
        obs.raw_data.event.dead_units.append(10)
    return response


def row(decision, *, damage=None, healing=None, terminal=False):
    return {"decision": decision, "alive": list(ROLES), "terminal_complete": terminal,
            "game_loop_before": decision * 8, "game_loop_after": (decision + 1) * 8,
            "damage": damage or {"hits": [], "shots": [], "reconciled": True},
            "healing": healing or {"status": "verified_zero", "hp": 0, "pair": None}}


class RelationalEvidenceTests(unittest.TestCase):
    def test_staggered_shots_and_cross_decision_projectile(self):
        tracker = DamageTracker(("1", "2"), ("10",), 16)
        early = [response(0), response(1, cooldowns=(24, 0))]
        result = tracker.measure([capture(frame) for frame in early])
        self.assertEqual(result["hits"], [])
        volley = [early[-1], response(2, 10, hp=35, cooldowns=(23, 0)),
                  response(3, 10, hp=35, cooldowns=(22, 24)),
                  response(4, 20, hp=25, cooldowns=(21, 23))]
        result = tracker.measure([capture(frame) for frame in volley])
        self.assertTrue(result["reconciled"])
        self.assertEqual([(hit["source"], hit["fired_loop"]) for hit in result["hits"]], [("1", 1), ("2", 3)])
        pair, = t2_labels(row(1, damage=result), ROLES, 40)
        self.assertEqual(pair["status"], "verified_positive")
        self.assertEqual(pair["score"], 0.5)

    def test_shared_hit_is_masked_and_single_hit_is_zero(self):
        for cooldowns, expected in [((5, 5), "masked"), ((5, 0), "verified_zero")]:
            with self.subTest(cooldowns=cooldowns):
                frames = [response(0), response(1, 10, hp=35, cooldowns=cooldowns)]
                result = DamageTracker(("1", "2"), ("10",), 16).measure([capture(frame) for frame in frames])
                pair, = t2_labels(row(0, damage=result), ROLES, 20)
                self.assertEqual(pair["status"], expected)
        frames = [response(0), response(1, 12, hp=35, cooldowns=(5, 0))]
        result = DamageTracker(("1", "2"), ("10",), 16).measure([capture(frame) for frame in frames])
        pair, = t2_labels(row(0, damage=result), ROLES, 20)
        self.assertEqual(pair["reason"], "damage_total_unreconciled")

    def test_healing_needs_recipient_evidence_and_sole_healer(self):
        frames = [capture(response(0, heal_order=True)),
                  capture(response(1, healing=4, recipient_hp=44, heal_order=True))]
        value = measure_healing(frames, ["3"], ["1", "2"], {"3": "1"})
        self.assertEqual(value["pair"], ["3", "1"])
        self.assertEqual(value["hp"], 4)
        value = measure_healing(frames, ["3", "2"], ["1"], {"3": "1"})
        self.assertEqual(value["status"], "heal_pair_unresolved")
        value = measure_healing(frames, ["3"], ["1", "2"], {"3": "2"})
        self.assertIsNone(value["pair"])

    def test_t3_boundary_excludes_heal_decision_and_late_hits(self):
        healing = {"status": "verified_pair", "hp": 4.0, "pair": ["3", "1"]}
        first = {"reconciled": True, "hits": [{"hp": 20, "source": "1"}]}
        last = {"reconciled": True, "hits": [{"hp": 10, "source": "1"}, {"hp": 10, "source": "2"}]}
        for index in (2, 3):
            with self.subTest(hit_decision=index):
                rows = [row(0, healing=healing, damage=first)] + [row(i) for i in range(1, 4)]
                rows[index]["damage"] = last
                scores = list(t3_labels(rows, ROLES, 2, 20, 20))
                self.assertEqual(scores[0]["score"], 0.1 if index == 2 else 0.0)
                self.assertEqual(scores[1]["score"], 0.0)
        mask = list(t3_labels([row(0, healing=healing)], ROLES, 2, 20, 20))[0]
        self.assertEqual(mask["reason"], "post_heal_window_incomplete")
        uncertain = {"reconciled": True, "hits": [{"hp": 10, "source": None, "candidates": ["1", "2"]}]}
        rows = [row(0, healing=healing), row(1, damage=uncertain, terminal=True)]
        mask = list(t3_labels(rows, ROLES, 2, 20, 20))[0]
        self.assertEqual(mask["reason"], "recipient_damage_unresolved")

    def test_measure_captures_lethal_hp_before_native_mutation(self):
        native = SimpleNamespace(_step_mul=8, _obs=response(0, hp=5))
        env = ProbeEnv.__new__(ProbeEnv)
        env._env = SimpleNamespace(env=native)
        env.frame = SimpleNamespace(available_actions=np.ones((3, 2), dtype=bool), alive=np.ones(3, dtype=bool))
        env.allies = {0: "1", 1: "2", 2: "3"}
        env.healers, env.attackers, env.target_action_offset = ["3"], ["1", "2"], 6
        env.tracker = DamageTracker(env.attackers, ("10",), 16)
        step_counter = 0

        def controller_step(count):
            nonlocal step_counter
            step_counter += count

        native._controller = SimpleNamespace(step=controller_step,
                                             observe=lambda: response(step_counter, 5, hp=0, cooldowns=(8, 0)))

        def step(actions, *, external_cutoff):
            native._controller.step(native._step_mul)
            native._obs.observation.raw_data.units[-1].health = 0
            native._obs = native._controller.observe()
            return SimpleNamespace(reward=1.0, terminated=False, truncated=False, outcome=None)

        with patch.object(env, "step", step):
            result = env.measure([1, 1, 1], 0, step_loops=2)
        self.assertEqual(result["game_loop_after"], 2)
        self.assertEqual(native._step_mul, 8)
        hit, = result["damage"]["hits"]
        self.assertEqual((hit["target_hp_before"], hit["hp"], hit["source"]), (5, 5, "1"))

    def test_staggered_command_is_sent_only_after_first_impact(self):
        observations = [response(0), response(1, cooldowns=(8, 0)),
                        response(2, 10, hp=35, cooldowns=(7, 0)),
                        response(3, 10, hp=35, cooldowns=(6, 8)),
                        response(4, 20, hp=25, cooldowns=(5, 7))]
        current_loop, issued = 0, []

        def advance(count):
            nonlocal current_loop
            current_loop += count

        controller = SimpleNamespace(step=advance, observe=lambda: observations[current_loop],
                                     actions=lambda request: issued.append((current_loop, len(request.actions))))
        native = SimpleNamespace(_step_mul=4, _obs=observations[0], _controller=controller,
                                 get_agent_action=lambda *_: Action())
        env = ProbeEnv.__new__(ProbeEnv)
        env._env = SimpleNamespace(env=native)
        env.frame = SimpleNamespace(available_actions=np.ones((3, 7), dtype=bool), alive=np.ones(3, dtype=bool))
        env.allies = {0: "1", 1: "2", 2: "3"}
        env.healers, env.attackers, env.target_action_offset = ["3"], ["1", "2"], 6
        env.tracker = DamageTracker(env.attackers, ("10",), 16)

        def step(actions, *, external_cutoff):
            controller.step(4)
            native._obs = controller.observe()
            return SimpleNamespace(reward=1.0, terminated=False, truncated=True, outcome="external_cutoff")

        with patch.object(env, "step", step):
            result = env.measure([6, 2, 1], 0, cutoff=True, stagger=(1, 6, "10"))
        self.assertEqual(issued, [(2, 1)])
        self.assertEqual(result["staged_commands"][0]["issued_at_game_loop"], 2)
        self.assertEqual([hit["source"] for hit in result["damage"]["hits"]], ["1", "2"])

    def test_t3_control_driver_places_attacks_and_cutoff_at_expected_offsets(self):
        class Fixture:
            roles = ("marauder", "marauder", "medivac")
            target_action_offset = 6

            def __init__(self, *, extend_attack=True, ground_target_available=True, require_follow=False,
                         first_layout_uninjured=False):
                self.extend_attack = extend_attack
                self.ground_target_available = ground_target_available
                self.require_follow = require_follow
                self.first_layout_uninjured = first_layout_uninjured
                self.measured_lengths = []

            def make_scenario(self, seed):
                return {"scenario_id": str(seed), "reset_config": {
                    "team_gen": {}, "ally_start_positions": {}, "enemy_start_positions": {},
                }}

            def start(self, scenario, window):
                self.role_by_tag = ROLES
                self.allies, self.enemies = {0: "1", 1: "2", 2: "3"}, {0: "10", 1: "11"}
                self.enemy_roles = (scenario["reset_config"]["team_gen"]["enemy_team"][0], "medivac")
                self.uninjured = self.first_layout_uninjured and scenario["t3_layout"] == "isolated_ground_attacker"
                self.native = SimpleNamespace(_step_mul=T3_CONTROL_ENV["step_mul"], agents={
                    0: SimpleNamespace(health=125 if self.uninjured else 40, health_max=125,
                                       pos=SimpleNamespace(x=11, y=16)),
                    2: SimpleNamespace(health=150, energy=100,
                                       pos=SimpleNamespace(x=6 if self.require_follow else 9, y=16)),
                }, enemies={0: SimpleNamespace(health=45, pos=SimpleNamespace(x=15, y=16))})
                self.frame = SimpleNamespace(available_actions=np.ones((3, 9), dtype=bool),
                                             alive=np.ones(3, dtype=bool))
                self.frame.available_actions[:, 8:] = False
                self.frame.available_actions[0, 6] = self.ground_target_available
                self.frame.available_actions[2, 6] = not self.require_follow

            def measure(self, actions, decision, *, cutoff=False, step_loops=None):
                loops = (step_loops if self.extend_attack else None) or self.native._step_mul
                self.measured_lengths.append(loops)
                unit = self.native.agents[0]
                healing = None
                if actions[2] == 4:
                    self.native.agents[2].pos.x = 9
                    self.frame.available_actions[2, 6] = True
                # A distant healer needs to rejoin the Marauder before continuing recovery.
                # Without continued healing the recipient dies before the shot.
                if actions[2] == 6:
                    healing = {"status": "verified_pair", "hp": 4, "pair": ["3", "1"]}
                elif not self.uninjured:
                    unit.health = max(0, unit.health - 10)
                    if not unit.health:
                        self.frame.alive[0] = False
                        self.frame.available_actions[0, 1:] = False
                damage = None
                # This fixture models a launch too late for the old eight-loop decision.
                if actions[0] == 6 and loops >= 10 and unit.health:
                    damage = {"reconciled": True, "hits": [{"hp": 10, "source": "1", "target": "10",
                                                            "fired_loop": 10}],
                              "shots": [{"source": "1", "loop": 10}]}
                return {**row(decision, healing=healing, damage=damage),
                        "heal_commands": {"3": "1"} if healing else {}}

        with TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory), shot_window=16, window=3, control_steps=4,
                                   t3_heal_ref=20, t3_damage_ref=20)
            outcomes = [t3_control(Fixture(), 12, case, args) for case in T3_CASES]
            self.assertTrue(all(result["passed"] for result in outcomes))
            self.assertEqual([result["pair"]["score"] for result in outcomes], [0.1, 0.0, None])
            self.assertEqual([r["scheduled_attack"]["offset"] for r in outcomes[:2]], [3, 4])
            self.assertEqual(outcomes[0]["scheduled_attack"]["recipient_hp_before"], 40)
            steps = [json.loads(line) for line in (args.output / "steps.jsonl").read_text().splitlines()]
            self.assertEqual(steps[-1]["collection_cutoff"], "control_post_heal_cutoff")
            missed = t3_control(Fixture(extend_attack=False), 12, "t3_window_boundary", args)
            self.assertFalse(missed["passed"])
            self.assertEqual(missed["reason"], "attack_issued_without_observed_shot")
            airborne = t3_control(Fixture(ground_target_available=False), 12, "t3_window_boundary", args)
            self.assertFalse(airborne["passed"])
            self.assertEqual(airborne["reason"], "no_legal_target_at_scheduled_attack")
            self.assertIsNone(airborne["scheduled_attack"]["issued_target_tag"])
            following = Fixture(require_follow=True)
            recovered = t3_control(following, 12, "t3_window_boundary", args)
            self.assertTrue(recovered["passed"])
            self.assertEqual(recovered["setup"]["verified_heal_decision"], 1)
            self.assertEqual(recovered["setup"]["wounded_decisions_with_heal_available"], 1)
            self.assertEqual(following.measured_lengths, [8, 8, 8, 8, T3_ATTACK_LOOPS])
            retried = t3_control(Fixture(first_layout_uninjured=True), 12, "t3_truncated_window", args)
            self.assertTrue(retried["passed"])
            self.assertEqual(retried["attempts"][0]["reason"], "no_verified_heal_for_control_pair")
            self.assertEqual(retried["attempts"][0]["setup"]["wounded_decisions"], 0)
            self.assertEqual(retried["attempts"][0]["setup"]["bottleneck"], "no_wounded_recipient_at_decision_start")
            self.assertEqual(retried["layout"], "original_combat")

    def test_t3_control_timing_is_isolated_from_regular_battles(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            env_args = {"map_name": "10gen_terran", "step_mul": 10, "move_amount": 3,
                        "capability_config": {"n_units": 5, "n_enemies": 5}}
            config = path / "config.json"
            config.write_text(json.dumps({"env_args": env_args}))
            args = SimpleNamespace(config=config, output=path / "output", map_file=None, task="t3",
                                   controls=True, episodes=1, seed=12)
            with (patch("crca.relational_probe.SmacRuntime", return_value=SimpleNamespace(metadata={})),
                  patch("crca.relational_probe.ProbeEnv") as factory,
                  patch("crca.relational_probe.t3_control", return_value={"passed": True}),
                  patch("crca.relational_probe.regular_battles", return_value={"interruptions": []}),
                  patch("builtins.print")):
                self.assertEqual(run(args), 0)
            self.assertEqual([call.args[0] for call in factory.call_args_list],
                             [{**env_args, **T3_CONTROL_ENV}, env_args])

    def test_regular_battle_persists_counts_and_pair_identity(self):
        env = SimpleNamespace(role_by_tag=ROLES, allies={0: "1", 1: "2", 2: "3"}, enemies={0: "10"},
                              native=SimpleNamespace(_step_mul=8), start=lambda *_: None,
                              measure=lambda actions, decision, **kwargs: row(decision))
        with TemporaryDirectory() as directory:
            out = Path(directory)
            args = SimpleNamespace(output=out, shot_window=16, t2_damage_ref=20,
                                   t3_heal_ref=20, t3_damage_ref=20, window=2)
            battle = Battle(env, {"scenario_id": "ordinary"}, "regular", 0, args)
            battle.step([1, 1, 1])
            self.assertEqual(counts(battle.pairs("T2"))["verified_zero"], 1)
            self.assertEqual(counts(battle.pairs("T3"))["verified_zero"], 2)
            log = [json.loads(line) for line in (out / "pairs.jsonl").read_text().splitlines()]
            self.assertEqual([(entry["case"], entry["task"], entry["tags"]) for entry in log],
                             [("regular", "T2", ["1", "2"]), ("regular", "T3", ["3", "1"]),
                              ("regular", "T3", ["3", "2"])])
