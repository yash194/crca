"""Measure effective damage in controlled Terran 5v5 battles."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import sys
import traceback

import numpy as np

from .env_adapter import TerranEnv, validate_actions
from .objectives import SUPPORT_ROLE
from .phase1 import append_json, write_json
from .smac_runtime import ROOT, SmacRuntime
from .t4_probe import enable_score, sample_between_game_loops

CASES = ("single_nonlethal", "single_lethal", "two_attackers_same_target")
HP_TOLERANCE = 0.05


@dataclass(frozen=True)
class DamageObservation:
    game_loop: int
    target_hp: float | None
    target_dead: bool
    team_damage_life: float | None
    damage_field_present: bool
    cooldown_by_attacker: dict[str, float | None]


def read_observation(response, target_tag, attacker_tags):
    observation = response.observation
    raw = observation.raw_data
    units = {unit.tag: unit for unit in raw.units}
    target = units.get(target_tag)
    dead = target_tag in raw.event.dead_units
    hp = float(target.health) if target is not None and target.HasField("health") else None
    dead = dead or hp == 0
    if dead:
        hp = 0.0
    damage, explicit = None, False
    if observation.HasField("score") and observation.score.HasField("score_details"):
        details = observation.score.score_details
        total = details.total_damage_dealt
        explicit = details.HasField("total_damage_dealt") and total.HasField("life")
        if isfinite(total.life) and total.life >= 0:
            damage = float(total.life)
    cooldown = {}
    for tag in attacker_tags:
        unit = units.get(tag)
        cooldown[str(tag)] = (
            float(unit.weapon_cooldown) if unit is not None and unit.HasField("weapon_cooldown") else None
        )
    return DamageObservation(observation.game_loop, hp, dead, damage, explicit, cooldown)


def damage_intervals(observations):
    """Compare observed HP, retaining a death after a confirmed death event."""
    intervals = []
    target_dead = observations[0].target_dead
    last_hp = observations[0].target_hp
    for before, after in zip(observations, observations[1:]):
        target_dead |= after.target_dead
        next_hp = 0.0 if target_dead else after.target_hp
        advances = after.game_loop > before.game_loop
        lost = None
        if advances and last_hp is not None and next_hp is not None:
            delta = last_hp - next_hp
            if delta >= -HP_TOLERANCE:
                lost = max(delta, 0.0)
        team_damage = None
        if advances and before.team_damage_life is not None and after.team_damage_life is not None:
            delta = after.team_damage_life - before.team_damage_life
            if delta >= -1e-6:
                team_damage = max(delta, 0.0)
        cooldown_increases = [
            tag for tag, old in before.cooldown_by_attacker.items()
            if old is not None and (new := after.cooldown_by_attacker.get(tag)) is not None
            and new > old + 1e-6
        ]
        intervals.append({
            "game_loop_before": before.game_loop, "game_loop_after": after.game_loop,
            "target_hp_before": last_hp, "target_hp_after": next_hp,
            "target_dead": target_dead, "effective_hp_loss": lost,
            "team_score_damage": team_damage,
            "implicit_score_zero_used": team_damage is not None and not (
                before.damage_field_present and after.damage_field_present
            ),
            "cooldown_increase_tags": cooldown_increases,
        })
        last_hp = next_hp
    return intervals


def individual_credit(hp_loss, attacker_tags, damage_ref):
    """Attribute positive HP loss only when the scenario permits a sole source."""
    tags = [str(tag) for tag in attacker_tags]
    attributed = dict.fromkeys(tags)
    if hp_loss is None:
        status = "target_hp_unavailable"
    elif hp_loss <= 1e-6:
        attributed = dict.fromkeys(tags, 0.0)
        status = "observed_zero"
    elif len(tags) == 1:
        attributed[tags[0]] = hp_loss
        status = "sole_attacker"
    else:
        status = "ambiguous_attackers"
    return {
        "status": status,
        "effective_hp_by_attacker": attributed,
        "t1_by_attacker": {
            tag: min(amount / damage_ref, 1.0) if amount is not None else None
            for tag, amount in attributed.items()
        },
    }


def estimate_shared_damage(rows, calibrated_hit_hp, damage_ref):
    """Check the first nonlethal volley of two identical attackers."""
    tags = rows[-1]["attacker_tags"]
    if calibrated_hit_hp is None or len(tags) != 2:
        return None

    shots = Counter()
    impact = None
    for row in rows:
        for interval in row["intervals"]:
            loss = interval["effective_hp_loss"]
            if loss is None or interval["target_dead"]:
                return None
            shots.update(interval["cooldown_increase_tags"])
            if loss > 0:
                if impact is not None or shots != Counter(tags):
                    return None
                impact = loss
    if impact is None:
        return None

    expected = len(tags) * calibrated_hit_hp
    matches = abs(expected - impact) <= HP_TOLERANCE
    share = impact / len(tags) if matches else None
    estimated_t1 = min(share / damage_ref, 1.0) if share is not None else None
    return {
        "method": "solo_hit_calibration",
        "calibrated_hp_per_hit": calibrated_hit_hp,
        "predicted_total_hp_loss": expected,
        "observed_total_hp_loss": impact,
        "matches_observed_total": matches,
        "estimated_effective_hp_by_attacker": dict.fromkeys(tags, share),
        "estimated_t1_by_attacker": dict.fromkeys(tags, estimated_t1),
    }


def controlled_scenario(env, seed, case):
    scenario = env.make_scenario(seed)
    scenario["scenario_id"] += f"-t1-{case}"
    scenario["t1_case"] = case
    count = 2 if case == "two_attackers_same_target" else 1
    config = scenario["reset_config"]
    # The other allied slots are Medivacs and cannot damage the selected target.
    config["team_gen"]["ally_team"] = ["marauder"] * count + ["medivac"] * (5 - count)
    config["team_gen"]["enemy_team"] = ["marine"] + ["marauder"] * 4
    front = [[8, 16]] if count == 1 else [[8, 15.5], [8, 16.5]]
    config["ally_start_positions"]["item"] = front + [[4, y] for y in range(14, 19 - count)]
    config["enemy_start_positions"]["item"] = [[12, 16]] + [[28, y] for y in (12, 14, 18, 20)]
    return scenario


class DamageProbeEnv(TerranEnv):
    @property
    def native(self):
        return self._env.env

    def damage_step(self, actions, target_tag, attacker_tags, damage_ref, *, finer_observations, cutoff):
        actions = validate_actions(self.frame, actions)
        native = self.native
        # SMACv2 can zero the previous observation's unit HP when that unit dies.
        observations = [read_observation(native._obs, target_tag, attacker_tags)]
        snapshots = []
        if finer_observations:
            with sample_between_game_loops(native._controller, snapshots, native._step_mul):
                step = self.step(actions, external_cutoff=cutoff)
        else:
            step = self.step(actions, external_cutoff=cutoff)
        after = native._obs
        observations.extend(
            read_observation(frame, target_tag, attacker_tags)
            for frame in [*snapshots, after]
        )
        intervals = damage_intervals(observations)
        losses = [row["effective_hp_loss"] for row in intervals]
        hp_loss = sum(losses) if all(value is not None for value in losses) else None
        # Compute the scoreboard delta at the decision boundary independently of
        # missing or delayed intermediate scoreboard samples.
        score_window = damage_intervals([observations[0], observations[-1]])[0]
        result = {
            "target_tag": str(target_tag), "attacker_tags": [str(tag) for tag in attacker_tags],
            "game_loop_before": observations[0].game_loop,
            "game_loop_after": observations[-1].game_loop,
            "target_hp_before": observations[0].target_hp,
            "target_hp_after": intervals[-1]["target_hp_after"],
            "target_dead": intervals[-1]["target_dead"],
            "effective_target_hp_lost": hp_loss,
            "team_score_damage": score_window["team_score_damage"],
            "implicit_score_zero_used": score_window["implicit_score_zero_used"],
            "joint_actions": actions.tolist(),
            "action_errors": [
                {"unit_tag": str(error.unit_tag), "ability_id": error.ability_id, "result": error.result}
                for response in [*snapshots, after] for error in response.action_errors
            ],
            "native_reward": step.reward,
            "outcome": step.outcome,
            "intervals": intervals,
            **individual_credit(hp_loss, attacker_tags, damage_ref),
        }
        return step, result


def attack_actions(env, attackers, target):
    actions = np.where(env.frame.alive, 1, 0)
    attack = env.target_action_offset + target
    target_position = env.native.enemies[target].pos
    for slot in attackers:
        if not env.frame.alive[slot]:
            continue
        legal = env.frame.available_actions[slot]
        if legal[attack]:
            actions[slot] = attack
            continue
        pos = env.native.agents[slot].pos
        dx, dy = target_position.x - pos.x, target_position.y - pos.y
        horizontal = 4 if dx > 0 else 5
        vertical = 2 if dy > 0 else 3
        preferences = (horizontal, vertical) if abs(dx) > abs(dy) else (vertical, horizontal)
        actions[slot] = next((direction for direction in preferences if legal[direction]), 1)
    return actions


def summarize_case(case, rows, *, finer_observations):
    positive = [row for row in rows if (row["effective_target_hp_lost"] or 0) > 0]
    survivors = [row for row in positive if not row["target_dead"]]
    lethal = next(
        (part for row in rows for part in row["intervals"]
         if part["target_dead"] and part["effective_hp_loss"] is not None
         and part["effective_hp_loss"] > 0),
        None,
    )
    lethal_step = next((row for row in positive if row["target_dead"]), None)
    # A one-loop nonlethal HP drop is an empirical comparison for this attacker
    # and target. Several hits in one interval are possible in the shared case.
    samples = [
        round(part["effective_hp_loss"], 3) for row in rows for part in row["intervals"]
        if finer_observations and not part["target_dead"] and part["effective_hp_loss"] is not None
        and part["effective_hp_loss"] > 0 and part["game_loop_after"] - part["game_loop_before"] == 1
    ]
    solo_case = case != "two_attackers_same_target"
    typical = Counter(samples).most_common(1)[0][0] if samples and solo_case else None
    would_overkill = (
        typical > lethal["target_hp_before"] + HP_TOLERANCE
        if typical is not None and lethal is not None else None
    )
    confirmed_score_matches = [
        abs(row["team_score_damage"] - row["effective_target_hp_lost"]) <= HP_TOLERANCE
        for row in positive if row["team_score_damage"] is not None
    ]
    ambiguous = sum(row["status"] == "ambiguous_attackers" for row in rows)
    if case == "single_nonlethal":
        conclusion = "single_attacker_credit_observed" if survivors else "inconclusive"
    elif case == "single_lethal":
        conclusion = "lethal_credit_capped_at_remaining_hp" if would_overkill else (
            "lethal_credit_observed_overkill_unconfirmed" if lethal is not None else "inconclusive"
        )
    else:
        # The raw trace can show both units starting attacks, but contains no
        # source-tagged hit event with which to split a shared target's HP loss.
        shots = {tag for row in rows for part in row["intervals"]
                 for tag in part["cooldown_increase_tags"]}
        conclusion = (
            "shared_damage_observed_both_attackers_detected" if ambiguous and len(shots) >= 2
            else "shared_damage_observed_hit_sources_unconfirmed" if ambiguous else "inconclusive"
        )
    summary = {
        "conclusion": conclusion, "decisions": len(rows),
        "decisions_with_positive_hp_loss": len(positive),
        "single_attacker_credit_steps": sum(row["status"] == "sole_attacker" for row in rows),
        "ambiguous_positive_steps": ambiguous,
        "team_score_comparisons": len(confirmed_score_matches),
        "team_score_matches_target_hp_loss": sum(confirmed_score_matches),
        "typical_nonlethal_hp_loss_per_game_loop": typical,
        "nonlethal_calibration_sample_count": len(samples) if solo_case else None,
        "lethal_interval": lethal, "lethal_step_team_score_damage": (
            lethal_step["team_score_damage"] if lethal_step else None
        ),
        "lethal_step_t1_by_attacker": lethal_step["t1_by_attacker"] if lethal_step else None,
        "empirical_overkill_candidate": would_overkill,
        "cooldown_increase_tags": sorted({
            tag for row in rows for part in row["intervals"] for tag in part["cooldown_increase_tags"]
        }),
    }
    if not solo_case:
        summary["shared_damage_estimate"] = next(
            (row["shared_damage_estimate"] for row in rows if row.get("shared_damage_estimate")), None
        )
    return summary


def run_case(env, case, seed, args, *, calibrated_hit_hp=None):
    scenario = controlled_scenario(env, seed, case)
    env.reset(scenario)
    attackers = [i for i, role in enumerate(env.roles) if role != SUPPORT_ROLE]
    target = env.enemy_roles.index("marine")
    target_tag = env.native.enemies[target].tag
    attacker_tags = [env.native.agents[slot].tag for slot in attackers]
    append_json(args.output / "scenarios.jsonl", {
        "case": case, "target_tag": str(target_tag), "attacker_tags": [str(tag) for tag in attacker_tags],
        "target_slot": target, "attacker_slots": attackers,
        **scenario,
    })
    rows = []
    for decision in range(min(args.max_steps, env.spec.episode_limit)):
        actions = attack_actions(env, attackers, target)
        step, row = env.damage_step(
            actions, target_tag, attacker_tags, args.damage_ref,
            finer_observations=args.sample_game_loops, cutoff=decision + 1 == args.max_steps,
        )
        row.update(case=case, decision=decision, scenario_id=scenario["scenario_id"])
        rows.append(row)
        if case == "two_attackers_same_target" and row["status"] == "ambiguous_attackers":
            row["shared_damage_estimate"] = estimate_shared_damage(rows, calibrated_hit_hp, args.damage_ref)
        append_json(args.output / "steps.jsonl", row)
        positive = (row["effective_target_hp_lost"] or 0) > 0
        if case == "single_nonlethal" and positive and not row["target_dead"]:
            break
        detected = {tag for part in rows for interval in part["intervals"]
                    for tag in interval["cooldown_increase_tags"]}
        if case == "two_attackers_same_target" and positive and len(detected) >= 2:
            break
        if row["target_dead"] or step.terminated or step.truncated:
            break
    return summarize_case(case, rows, finer_observations=args.sample_game_loops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", default=ROOT / "configs/terran_5v5.json", type=Path)
    parser.add_argument("--map-file", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--case", choices=CASES, action="append", help="Repeat to select cases; default runs all three")
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--damage-ref", type=float, default=20)
    parser.add_argument("--sample-game-loops", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not (0 <= args.seed < 2**32 and args.max_steps > 0 and isfinite(args.damage_ref) and args.damage_ref > 0):
        parser.error("Use a 32-bit nonnegative seed and positive step limit and damage reference")
    config = json.loads(args.config.read_text())
    env_args = config["env_args"]
    capabilities = env_args["capability_config"]
    if (env_args["map_name"], capabilities["n_units"], capabilities["n_enemies"]) != ("10gen_terran", 5, 5):
        parser.error("This probe expects Terran 5v5")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = list(dict.fromkeys(args.case or CASES))
    write_json(args.output / "config.json", {
        "environment": config, "seed": args.seed, "cases": cases, "max_steps": args.max_steps,
        "damage_ref": args.damage_ref, "sample_game_loops": args.sample_game_loops,
    })
    result = {"cases": {}}
    try:
        runtime = SmacRuntime(env_args, args.map_file)
        write_json(args.output / "runtime.json", runtime.metadata)
        with enable_score(), DamageProbeEnv(env_args, args.seed, runtime=runtime) as env:
            calibrated_hit_hp = None
            for index, case in enumerate(cases):
                summary = run_case(env, case, args.seed + index, args, calibrated_hit_hp=calibrated_hit_hp)
                result["cases"][case] = summary
                if summary["typical_nonlethal_hp_loss_per_game_loop"] is not None:
                    calibrated_hit_hp = summary["typical_nonlethal_hp_loss_per_game_loop"]
    except Exception as error:
        result.update(status="blocked", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        write_json(args.output / "summary.json", result)
        print(result["error"], file=sys.stderr)
        return 1
    result["status"] = "completed"
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
