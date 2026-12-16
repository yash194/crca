"""Probe StarCraft II's healing score without turning it into a training reward."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import numpy as np

from .env_adapter import TerranEnv, validate_actions
from .objectives import SUPPORT_ROLE
from .phase1 import append_json, write_json
from .rollout import sample_legal
from .smac_runtime import ROOT, SmacRuntime

HEAL_ABILITY = 386  # Matches the bundled SMACv2 heal command.


@dataclass(frozen=True)
class HealingScore:
    life: float | None
    life_field_present: bool


def read_healing_score(response):
    observation = response.observation
    if not observation.HasField("score") or not observation.score.HasField("score_details"):
        return HealingScore(None, False)
    details = observation.score.score_details
    present = details.HasField("total_healed") and details.total_healed.HasField("life")
    life = float(details.total_healed.life)
    return HealingScore(life if isfinite(life) and life >= 0 else None, present)


def healing_delta(before, after, live_medivacs):
    """Report a player-level delta and assign it only to a sole possible healer."""
    if before.life is None or after.life is None:
        return {
            "status": "score_unavailable", "team_healed_hp": None,
            "per_medivac_healed_hp": {}, "implicit_zero_used": False,
        }
    delta = after.life - before.life
    implicit = not (before.life_field_present and after.life_field_present)
    medivacs = tuple(live_medivacs)
    per_medivac = dict.fromkeys(medivacs)
    if delta < -1e-6:
        status, delta = "counter_decreased", None
    elif delta <= 1e-6:
        status, delta = "reported_zero", 0.0
        per_medivac = dict.fromkeys(medivacs, 0.0)
    elif len(medivacs) == 1:
        status = "sole_medivac"
        per_medivac[medivacs[0]] = delta
    else:
        status = "multiple_medivacs" if medivacs else "no_medivac"
    return {
        "status": status, "team_healed_hp": delta,
        "per_medivac_healed_hp": per_medivac, "implicit_zero_used": implicit,
    }


@contextmanager
def enable_score():
    """Enable scores on the existing SMACv2 launch path for this probe."""
    from pysc2.lib.remote_controller import RemoteController

    join_game = RemoteController.join_game

    def join_with_score(controller, request):
        request.options.score = True
        return join_game(controller, request)

    with patch.object(RemoteController, "join_game", join_with_score):
        yield


def observe_units(response, ally_tags):
    units = response.observation.raw_data.units
    return {
        str(unit.tag): {
            "hp": float(unit.health),
            "max_hp": float(unit.health_max),
            "energy": float(unit.energy),
            "heal_targets": [str(order.target_unit_tag) for order in unit.orders
                             if order.ability_id == HEAL_ABILITY and order.HasField("target_unit_tag")],
        }
        for unit in units if unit.tag in ally_tags and unit.HasField("health")
    }


def sample_between_game_loops(controller, snapshots, expected_count, *, after_observe=None):
    original_step = controller.step

    def step_with_observation(count=1):
        # Only subdivide the configured command interval. Restarts and setup keep
        # their normal step calls.
        if count != expected_count:
            return original_step(count)
        for elapsed in range(1, count):
            original_step(1)
            snapshots.append(controller.observe())
            if after_observe is not None:
                after_observe(elapsed, snapshots[-1])
        return original_step(1)

    return patch.object(controller, "step", step_with_observation)


class HealingProbeEnv(TerranEnv):
    @property
    def native(self):
        return self._env.env

    def probe_step(self, actions, *, finer_observations=False, cutoff=False):
        actions = validate_actions(self.frame, actions)
        native = self.native
        before = native._obs
        tag_by_slot = {i: unit.tag for i, unit in native.agents.items()}
        alive_medivacs = [str(tag_by_slot[i]) for i, role in enumerate(self.roles)
                          if role == SUPPORT_ROLE and self.frame.alive[i]]
        commands = []
        for i, role in enumerate(self.roles):
            if role != SUPPORT_ROLE or actions[i] < self.target_action_offset:
                continue
            target = int(actions[i]) - self.target_action_offset
            commands.append({
                "medivac_tag": str(tag_by_slot[i]), "target_tag": str(tag_by_slot[target]),
            })
        snapshots = []
        sampling = (
            sample_between_game_loops(native._controller, snapshots, native._step_mul)
            if finer_observations else nullcontext()
        )
        with sampling:
            step = self.step(actions, external_cutoff=cutoff)
        after = native._obs
        before_score, after_score = read_healing_score(before), read_healing_score(after)
        credit = healing_delta(before_score, after_score, alive_medivacs)
        if after.observation.game_loop <= before.observation.game_loop:
            # PySC2 can repeat the last observation at game end.
            credit = healing_delta(before_score, HealingScore(None, False), alive_medivacs)
            credit["status"] = "end_frame_unobserved"
        row = {
            "game_loop_before": before.observation.game_loop,
            "game_loop_after": after.observation.game_loop,
            "score_life_before": before_score.life, "score_life_after": after_score.life,
            "life_field_present_before": before_score.life_field_present,
            "life_field_present_after": after_score.life_field_present,
            "allies_before": observe_units(before, tag_by_slot.values()),
            "allies_after": observe_units(after, tag_by_slot.values()),
            "heal_commands": commands, "alive_medivac_tags": alive_medivacs,
            "action_errors": [
                {"unit_tag": str(error.unit_tag), "ability_id": error.ability_id, "result": error.result}
                for response in [*snapshots, after] for error in response.action_errors
            ],
            "native_reward": step.reward,
            "outcome": step.outcome,
            **credit,
        }
        if finer_observations:
            row["intermediate_observations"] = [
                {
                    "game_loop": obs.observation.game_loop,
                    "score_life": read_healing_score(obs).life,
                    "allies": observe_units(obs, tag_by_slot.values()),
                }
                for obs in snapshots
            ]
        return step, row

    def injure_ally(self, slot):
        """Set one unit to half health and synchronize the adapter's current frame."""
        from s2clientprotocol import debug_pb2

        unit = self.native.agents[slot]
        original_hp = unit.health
        value = debug_pb2.DebugSetUnitValue(
            unit_value=debug_pb2.DebugSetUnitValue.Life, unit_tag=unit.tag,
            value=unit.health_max / 2,
        )
        controller = self.native._controller
        controller.debug([debug_pb2.DebugCommand(unit_value=value)])
        self.native._obs = controller.observe()
        self.native.update_units()
        if self.native.agents[slot].health >= original_hp:
            controller.step(1)
            self.native._obs = controller.observe()
            self.native.update_units()
        self.frame = self._snapshot(self.native.get_obs(), self.native.get_state())
        observed_hp = float(self.native.agents[slot].health)
        return {
            "hp_before": float(original_hp), "hp_requested": float(value.value),
            "hp_observed": observed_hp, "injury_observed": 0 < observed_hp < original_hp,
        }


def controlled_scenario(env, seed, *, combat=False):
    scenario = env.make_scenario(seed)
    scenario["scenario_id"] += "-t4-combat" if combat else "-t4-control"
    config = scenario["reset_config"]
    config["team_gen"]["ally_team"] = ["medivac", "marine", "marine", "marine", "marine"]
    config["team_gen"]["enemy_team"] = ["marine"] * 5
    config["ally_start_positions"]["item"] = [[6, 16], [8, 16], [5, 14], [5, 18], [4, 16]]
    config["enemy_start_positions"]["item"] = [[27, y] for y in (12, 14, 16, 18, 20)]
    if combat:
        config["ally_start_positions"]["item"] = [[9, 16], [11, 16], [8, 14], [8, 18], [7, 16]]
        config["enemy_start_positions"]["item"][0] = [15, 16]
    return scenario


def prepare_combat_recipient(env, scenario, output, finer_observations, max_steps=24):
    """Wait for the enemy to injure a living ally within the Medivac's heal range."""
    env.reset(scenario)
    append_json(output / "scenarios.jsonl", {"case": "combat_setup", **scenario})
    healer = env.roles.index(SUPPORT_ROLE)
    for decision in range(max_steps + 1):
        if env.frame is None or not env.frame.alive[healer]:
            break
        reachable = np.flatnonzero(env.frame.available_actions[healer, env.target_action_offset:])
        wounded = [
            int(slot) for slot in reachable
            if 0 < env.native.agents[slot].health < env.native.agents[slot].health_max
        ]
        if wounded:
            return max(wounded, key=lambda slot: env.native.agents[slot].health_max
                       - env.native.agents[slot].health)
        if decision == max_steps:
            break
        actions = np.where(env.frame.alive, 1, 0)
        step, row = env.probe_step(actions, finer_observations=finer_observations)
        row.update(case="combat_setup", decision=decision, scenario_id=scenario["scenario_id"])
        append_json(output / "steps.jsonl", row)
        if step.terminated or step.truncated:
            break
    return None


def run_control(env, seed, steps, output, finer_observations, *, injure, injury_source="auto"):
    case = "injured_recipient" if injure else "full_health_control"
    scenario = controlled_scenario(env, seed)
    source, debug_attempt = "none", None
    recipient = None
    if not injure or injury_source != "combat":
        env.reset(scenario)
        append_json(output / "scenarios.jsonl", {"case": case, **scenario})
        healer = env.roles.index(SUPPORT_ROLE)
        targets = np.flatnonzero(env.frame.available_actions[healer, env.target_action_offset:])
        if targets.size:
            recipient = int(targets[0])
            if injure:
                debug_attempt = env.injure_ally(recipient)
                source = "debug"
                if not debug_attempt["injury_observed"]:
                    recipient = None
    if injure and recipient is None and injury_source != "debug":
        source = "combat"
        scenario = controlled_scenario(env, seed, combat=True)
        recipient = prepare_combat_recipient(env, scenario, output, finer_observations)
    if recipient is None:
        return {
            "passed": False, "injury_source": source, "debug_attempt": debug_attempt,
            "reason": "No injured ally in heal range was observed" if injure
                      else "No legal heal target was available for the full-health control",
        }
    healer = env.roles.index(SUPPORT_ROLE)
    tag = str(env.native.agents[recipient].tag)
    if injure:
        env.injure_ally(recipient)
    hp_start = float(env.native.agents[recipient].health)
    rows = []
    for i in range(steps):
        actions = np.where(env.frame.alive, 1, 0)
        if source == "combat":
            # Give the recipient a chance to recover while the other Marines
            # engage the opponent that supplied the injury.
            for slot in np.flatnonzero(env.frame.alive):
                if slot in (healer, recipient):
                    continue
                targets = np.flatnonzero(env.frame.available_actions[slot, env.target_action_offset:])
                if targets.size:
                    actions[slot] = env.target_action_offset + targets[0]
            if env.frame.available_actions[recipient, 5]:  # Retreat west on this layout.
                actions[recipient] = 5
        if env.frame.available_actions[healer, env.target_action_offset + recipient]:
            actions[healer] = env.target_action_offset + recipient
        step, row = env.probe_step(actions, finer_observations=finer_observations, cutoff=i + 1 == steps)
        row.update(case=case, decision=i, scenario_id=scenario["scenario_id"], recipient_tag=tag)
        append_json(output / "steps.jsonl", row)
        rows.append(row)
        if step.terminated or step.truncated:
            break
    hp_end = rows[-1]["allies_after"].get(tag, {}).get("hp")
    deltas = [row["team_healed_hp"] for row in rows]
    score_total = sum(deltas) if all(value is not None for value in deltas) else None
    hp_gain = hp_end - hp_start if hp_end is not None else None
    match = score_total is not None and hp_gain is not None and abs(hp_gain - score_total) <= 0.05
    expected_gain = hp_gain is not None and (hp_gain > 0.05 if injure else abs(hp_gain) <= 0.05)
    # Combat can include incoming damage. Look for an individual interval where
    # the positive score delta matches the recipient's observed HP gain.
    matching_heal_decisions = []
    for row in rows:
        before = row["allies_before"].get(tag)
        after = row["allies_after"].get(tag)
        amount = row["team_healed_hp"]
        sent_heal_to_recipient = any(cmd["target_tag"] == tag for cmd in row["heal_commands"])
        if before and after and sent_heal_to_recipient and amount is not None and amount > 0.05:
            if abs(after["hp"] - before["hp"] - amount) <= 0.05:
                matching_heal_decisions.append(row["decision"])
    return {
        "decisions": len(rows), "recipient_hp_gain": hp_gain,
        "score_healed_hp": score_total, "score_matches_recipient_hp_gain": match,
        "injury_source": source, "debug_attempt": debug_attempt,
        "score_increased": any(value is not None and value > 0.05 for value in deltas),
        "matching_heal_decisions": matching_heal_decisions,
        "passed": bool(matching_heal_decisions if source == "combat" else match and expected_gain),
    }


def run_probe(args):
    if not 0 <= args.seed < 2**32 or args.episodes < 0 or min(args.max_steps, args.control_steps) < 1:
        raise ValueError("Use a 32-bit nonnegative seed, nonnegative episode count and positive step limits")
    if not args.controls and not args.episodes:
        raise ValueError("Request at least one control or random episode")
    config = json.loads(args.config.read_text())
    env_args = config["env_args"]
    if (env_args.get("map_name") != "10gen_terran"
            or env_args["capability_config"]["n_units"] != 5
            or env_args["capability_config"]["n_enemies"] != 5):
        raise ValueError("The probe expects the Terran 5v5 configuration")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {
        "environment": config, "seed": args.seed, "episodes": args.episodes,
        "controls": args.controls, "max_steps": args.max_steps, "control_steps": args.control_steps,
        "sample_game_loops": args.sample_game_loops, "injury_source": args.injury_source,
    })
    result = {"controls": {}}
    statuses, command_statuses = Counter(), Counter()
    rng = np.random.default_rng(args.seed)
    try:
        runtime = SmacRuntime(env_args, args.map_file)
        write_json(args.output / "runtime.json", runtime.metadata)
        with enable_score(), HealingProbeEnv(env_args, args.seed, runtime=runtime) as env:
            if args.controls:
                for offset, injure in enumerate((False, True)):
                    case = "injured_recipient" if injure else "full_health_control"
                    result["controls"][case] = run_control(
                        env, args.seed + offset, args.control_steps, args.output,
                        args.sample_game_loops, injure=injure, injury_source=args.injury_source,
                    )
            for episode in range(args.episodes):
                scenario = env.make_scenario(int(rng.integers(0, 2**63)))
                env.reset(scenario)
                append_json(args.output / "scenarios.jsonl", {"case": "random", "episode": episode, **scenario})
                for decision in range(min(args.max_steps, env.spec.episode_limit)):
                    actions = sample_legal(env.frame, rng)
                    step, row = env.probe_step(
                        actions, finer_observations=args.sample_game_loops, cutoff=decision + 1 == args.max_steps,
                    )
                    row.update(case="random", episode=episode, decision=decision, scenario_id=scenario["scenario_id"])
                    append_json(args.output / "steps.jsonl", row)
                    statuses[row["status"]] += 1
                    if row["heal_commands"]:
                        command_statuses[row["status"]] += 1
                    if step.terminated or step.truncated:
                        break
        controls_passed = bool(result["controls"]) and all(case["passed"] for case in result["controls"].values())
        result.update(
            status="controls_passed" if controls_passed else "inconclusive",
            random_step_counts=dict(statuses), random_heal_command_step_counts=dict(command_statuses),
        )
    except Exception as error:
        result.update(status="blocked", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
        write_json(args.output / "summary.json", result)
        print(result["error"], file=sys.stderr)
        return 1
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/terran_5v5.json")
    parser.add_argument("--map-file", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--controls", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--control-steps", type=int, default=5)
    parser.add_argument("--injury-source", choices=("auto", "debug", "combat"), default="auto",
                        help="How to injure the positive control's recipient (default: debug, then combat)")
    parser.add_argument("--sample-game-loops", action="store_true")
    args = parser.parse_args()
    try:
        return run_probe(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
