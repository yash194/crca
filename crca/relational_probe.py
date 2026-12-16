"""Verify T2 and T3 on controlled and ordinary Terran 5v5 battles."""

import argparse
from collections import Counter
from contextlib import nullcontext
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import numpy as np
from s2clientprotocol.sc2api_pb2 import RequestAction

from .env_adapter import InterruptedEpisode, TerranEnv, validate_actions
from .objectives import SUPPORT_ROLE
from .phase1 import append_json, write_json
from .relational_evidence import DamageTracker, capture, measure_healing
from .rollout import sample_legal
from .smac_runtime import ROOT, SmacRuntime
from .t1_probe import controlled_scenario
from .t4_probe import enable_score, sample_between_game_loops

T2_CASES = ("t2_staggered", "t2_single_attacker", "t2_unresolved")
T3_CASES = ("t3_window_boundary", "t3_hit_after_window", "t3_truncated_window")
T3_CONTROL_ENV = {"step_mul": 8, "move_amount": 2}
T3_ATTACK_LOOPS = 24
T3_LAYOUTS = ("isolated_ground_attacker", "original_combat")


def t2_labels(step, roles, damage_ref):
    active = [tag for tag in step["alive"] if roles[tag] != SUPPORT_ROLE]
    by_target = {}
    for hit in step["damage"]["hits"]:
        by_target.setdefault(hit["target"], []).append(hit)
    for i, j in combinations(active, 2):
        if roles[i] != roles[j]:
            continue
        pair = (i, j)
        total, targets = 0.0, []
        reason = None if step["damage"]["reconciled"] else "damage_total_unreconciled"
        for target, hits in sorted(by_target.items()):
            known = dict.fromkeys(pair, 0.0)
            possible = set()
            for hit in hits:
                if hit["source"] in known:
                    known[hit["source"]] += hit["hp"]
                elif hit["source"] is None:
                    possible.update(set(pair).intersection(hit["candidates"]))
            if all(known[tag] > 0 or tag in possible for tag in pair):
                if possible:
                    reason = reason or "shared_hit_sources_unresolved"
                else:
                    total += sum(known.values())
                targets.append({"enemy_tag": target, "verified_hp_by_attacker": known,
                                "unresolved_attackers": sorted(possible)})
        yield {"task": "T2", "decision": step["decision"], "tags": list(pair), "roles": [roles[i], roles[j]],
               "game_loop_before": step["game_loop_before"], "game_loop_after": step["game_loop_after"],
               "targets": targets, "damage_hp": None if reason else total,
               **label(None if reason else min(total / damage_ref, 1.0), reason)}


def label(score, reason=None):
    status = "masked" if score is None else "verified_positive" if score > 0 else "verified_zero"
    return {"status": status, "score": score, "reason": reason}


def damage_for(step, source):
    damage = step["damage"]
    if not damage["reconciled"]:
        return None
    if any(hit["source"] is None and source in hit["candidates"] for hit in damage["hits"]):
        return None
    return sum(hit["hp"] for hit in damage["hits"] if hit["source"] == source)


def t3_labels(steps, roles, window, heal_ref, damage_ref):
    for index, step in enumerate(steps):
        future = steps[index + 1:index + window + 1]
        complete = len(future) == window or steps[-1]["terminal_complete"]
        healing = step["healing"]
        for i in (tag for tag in step["alive"] if roles[tag] == SUPPORT_ROLE):
            for j in (tag for tag in step["alive"] if roles[tag] != SUPPORT_ROLE):
                pair = [i, j]
                hp_healed = 0.0
                damage_hp = None
                if healing["status"] == "verified_zero" or (
                    healing["pair"] is not None and healing["pair"] != pair
                ):
                    result = label(0.0)
                elif healing["pair"] != pair:
                    hp_healed = None
                    result = label(None, healing["status"])
                else:
                    hp_healed = healing["hp"]
                    amounts = [damage_for(row, j) for row in future]
                    if not complete:
                        result = label(None, "post_heal_window_incomplete")
                    elif any(amount is None for amount in amounts):
                        result = label(None, "recipient_damage_unresolved")
                    else:
                        damage_hp = sum(amounts)
                        result = label(min(hp_healed / heal_ref, 1.0) * min(damage_hp / damage_ref, 1.0))
                yield {"task": "T3", "decision": step["decision"], "tags": pair,
                       "game_loop_before": step["game_loop_before"], "game_loop_after": step["game_loop_after"],
                       "roles": [roles[i], roles[j]], "heal_hp": hp_healed, "damage_hp": damage_hp,
                       "first_window_decision": step["decision"] + 1,
                       "last_window_decision": step["decision"] + window,
                       "observed_window_decisions": len(future), "window_complete": complete, **result}


class ProbeEnv(TerranEnv):
    @property
    def native(self):
        return self._env.env

    def start(self, scenario, shot_window):
        frame = self.reset(scenario)
        self.allies = {slot: str(unit.tag) for slot, unit in self.native.agents.items()}
        self.enemies = {slot: str(unit.tag) for slot, unit in self.native.enemies.items()}
        self.role_by_tag = {tag: self.roles[slot] for slot, tag in self.allies.items()}
        self.healers = [tag for tag, role in self.role_by_tag.items() if role == SUPPORT_ROLE]
        self.attackers = [tag for tag, role in self.role_by_tag.items() if role != SUPPORT_ROLE]
        self.tracker = DamageTracker(self.attackers, self.enemies.values(), shot_window)
        return frame

    def measure(self, actions, decision, **kwargs):
        return self.step_with_evidence(actions, decision, **kwargs)[1]

    def step_with_evidence(self, actions, decision, *, cutoff=False, stagger=None, step_loops=None):
        actions = validate_actions(self.frame, actions)
        native = self.native
        before = capture(native._obs)
        snapshots, staged = [], []
        alive = [self.allies[slot] for slot in np.flatnonzero(self.frame.alive)]
        commands = {self.allies[slot]: self.allies[action - self.target_action_offset]
                    for slot, action in enumerate(actions)
                    if self.allies[slot] in self.healers and action >= self.target_action_offset}

        def release_second_attacker(elapsed, response):
            slot, action, target = stagger
            if staged:
                return
            observed = next((unit for unit in response.observation.raw_data.units
                             if str(unit.tag) == target and unit.HasField("health")), None)
            if observed is None or observed.health >= before.units[target].hp:
                return
            command = native.get_agent_action(slot, action)
            if command is not None:
                staged.append({"slot": slot, "action": action, "target": target, "elapsed_loops": elapsed,
                               "issued_at_game_loop": response.observation.game_loop})
                native._controller.actions(RequestAction(actions=[command]))

        loops = native._step_mul if step_loops is None else step_loops
        timing = patch.object(native, "_step_mul", loops) if step_loops is not None else nullcontext()
        with (timing,
              sample_between_game_loops(native._controller, snapshots, loops,
                                        after_observe=release_second_attacker if stagger else None)):
            step = self.step(actions, external_cutoff=cutoff)
        responses = [*snapshots, native._obs]
        frames = [before, *(capture(response) for response in responses)]
        return step, {
            "decision": decision, "alive": alive, "actions": actions.tolist(), "staged_commands": staged,
            "game_loop_before": before.loop, "game_loop_after": frames[-1].loop,
            "damage_score_before": before.damage, "damage_score_after": frames[-1].damage,
            "healing_score_before": before.healing, "healing_score_after": frames[-1].healing,
            "heal_commands": commands, "damage": self.tracker.measure(frames),
            "healing": measure_healing(frames, self.healers, self.attackers, commands),
            "action_errors": [{"unit_tag": str(error.unit_tag), "ability_id": error.ability_id,
                               "result": error.result, "game_loop": response.observation.game_loop}
                              for response in responses for error in response.action_errors],
            "reward": step.reward, "terminated": step.terminated, "truncated": step.truncated,
            "terminal_complete": step.terminated and not step.native_timeout, "outcome": step.outcome,
        }


class Battle:
    def __init__(self, env, scenario, mode, episode, args):
        self.env, self.args = env, args
        self.identity = {"case": mode, "episode": episode, "scenario_id": scenario["scenario_id"]}
        self.rows = []
        env.start(scenario, args.shot_window)
        append_json(args.output / "scenarios.jsonl", {
            **scenario, **self.identity, "slot_tags": env.allies, "enemy_slot_tags": env.enemies,
            "roles_by_tag": env.role_by_tag, "step_mul": env.native._step_mul,
        })

    def step(self, actions, *, stop_after_heal=None, control_attack=None, t3_pair=None, **kwargs):
        before = t3_heal_state(self.env, *t3_pair) if t3_pair else None
        row = self.env.measure(actions, len(self.rows), **kwargs)
        if t3_pair:
            row["control_heal_state"] = {"before": before, "after": t3_heal_state(self.env, *t3_pair)}
        if stop_after_heal is not None and row["healing"]["pair"] == stop_after_heal:
            row["collection_cutoff"] = "control_post_heal_cutoff"
        if control_attack is not None:
            row["control_attack"] = control_attack
        self.rows.append(row)
        append_json(self.args.output / "steps.jsonl", {**self.identity, **row})
        return row

    def pairs(self, task):
        roles = self.env.role_by_tag
        if task == "T2":
            pairs = [pair for row in self.rows for pair in t2_labels(row, roles, self.args.t2_damage_ref)]
        else:
            pairs = list(t3_labels(self.rows, roles, self.args.window, self.args.t3_heal_ref,
                                   self.args.t3_damage_ref))
        for pair in pairs:
            append_json(self.args.output / "pairs.jsonl", {**self.identity, **pair})
        return pairs


def hold(env):
    return np.where(env.frame.alive, 1, 0)


def move_recipient(env, actions, slot):
    if env.frame.alive[slot]:
        unit = env.native.agents[slot]
        # Movement suppresses automatic firing while keeping the ally near the healer.
        actions[slot] = next((move for move in ((2, 3) if unit.pos.y <= 16 else (3, 2))
                              if env.frame.available_actions[slot, move]), 1)


def t3_heal_state(env, healer, recipient):
    carrier, ally = env.native.agents[healer], env.native.agents[recipient]
    return {
        "healer_hp": float(carrier.health), "healer_energy": float(carrier.energy),
        "recipient_hp": float(ally.health), "recipient_max_hp": float(ally.health_max),
        "healer_position": [float(carrier.pos.x), float(carrier.pos.y)],
        "recipient_position": [float(ally.pos.x), float(ally.pos.y)],
        "heal_available": (bool(env.frame.available_actions[healer, env.target_action_offset + recipient])
                           if env.frame is not None else None),
    }


def move_toward(env, actions, slot, position):
    start = env.native.agents[slot].pos
    dx, dy = position.x - start.x, position.y - start.y
    axes = sorted(((abs(dx), 4 if dx > 0 else 5), (abs(dy), 2 if dy > 0 else 3)), reverse=True)
    actions[slot] = next((action for distance, action in axes
                          if distance >= 1 and env.frame.available_actions[slot, action]), actions[slot])


def t3_actions(env, healer, recipient, *, approach_target=None):
    actions = hold(env)
    move_recipient(env, actions, recipient)
    if not env.frame.alive[healer] or not env.frame.alive[recipient]:
        return actions
    carrier, ally = env.native.agents[healer], env.native.agents[recipient]
    heal = env.target_action_offset + recipient
    wounded = ally.health < ally.health_max
    if wounded and env.frame.available_actions[healer, heal]:
        actions[healer] = heal
    elif (carrier.pos.x - ally.pos.x) ** 2 + (carrier.pos.y - ally.pos.y) ** 2 > 2.5 ** 2:
        move_toward(env, actions, healer, ally.pos)
        if wounded:
            move_toward(env, actions, recipient, carrier.pos)
            return actions
    if approach_target is not None:
        enemy = env.native.enemies[approach_target]
        if enemy.health > 0 and (enemy.pos.x - ally.pos.x) ** 2 + (enemy.pos.y - ally.pos.y) ** 2 > 3 ** 2:
            move_toward(env, actions, recipient, enemy.pos)
    return actions


def t3_attack(env, actions, recipient, preferred_target, offset):
    unit = env.native.agents[recipient]
    # The Marauder can only attack ground targets, even if the native range mask includes a Medivac.
    legal = [i for i in np.flatnonzero(env.frame.available_actions[recipient, env.target_action_offset:])
             if env.enemy_roles[i] != SUPPORT_ROLE]
    target = preferred_target if preferred_target in legal else legal[0] if legal else None
    if target is not None:
        actions[recipient] = env.target_action_offset + target
    return {"offset": offset, "recipient_alive": bool(env.frame.alive[recipient]),
            "recipient_hp_before": float(unit.health), "legal_target_tags": [env.enemies[i] for i in legal],
            "issued_target_tag": env.enemies[target] if target is not None else None}


def t2_control(env, seed, case, args):
    scenario = controlled_scenario(env, seed, "two_attackers_same_target")
    scenario["scenario_id"] += f"-{case}"
    if case == "t2_single_attacker":
        scenario["reset_config"]["ally_start_positions"]["item"][1] = [8, 24]
    battle = Battle(env, scenario, case, 0, args)
    first, second = [slot for slot, role in enumerate(env.roles) if role != SUPPORT_ROLE]
    target = env.enemy_roles.index("marine")
    target_tag = env.enemies[target]
    attack = env.target_action_offset + target
    actions = hold(env)
    actions[first] = attack
    stagger = None
    if case == "t2_staggered":
        actions[second] = 2
        stagger = second, attack, target_tag
    elif case == "t2_unresolved":
        actions[second] = attack
    required = [(first, attack), (second, int(actions[second]))]
    if stagger:
        required.append((second, attack))
    if any(not env.frame.available_actions[slot, action] for slot, action in required):
        return {"passed": False, "reason": "control_actions_unavailable"}
    row = battle.step(actions, cutoff=True, stagger=stagger)
    pair, = battle.pairs("T2")
    targets = [hit for hit in row["damage"]["hits"] if hit["target"] == target_tag]
    measured_sources = {hit["source"] for hit in targets if hit["source"] is not None}
    expected = set(pair["tags"])
    if case == "t2_staggered":
        passed = (pair["status"] == "verified_positive" and measured_sources == expected
                  and len({hit["loop"] for hit in targets}) >= 2 and bool(row["staged_commands"]))
    elif case == "t2_single_attacker":
        passed = pair["status"] == "verified_zero" and measured_sources == {env.allies[first]}
    else:
        passed = (pair["reason"] == "shared_hit_sources_unresolved" and not measured_sources
                  and any(expected <= set(hit["candidates"]) for hit in targets))
    return {"passed": passed, "pair": pair, "target_hits": targets}


def t3_trial(env, seed, case, args, layout, index):
    scenario = env.make_scenario(seed)
    scenario["scenario_id"] += f"-{case}-{layout}"
    scenario["t3_layout"] = layout
    reset = scenario["reset_config"]
    reset["team_gen"]["ally_team"] = ["medivac", "marauder", "marine", "marine", "marine"]
    reset["ally_start_positions"]["item"] = [[9, 16], [11, 16], [4, 8], [4, 10], [4, 12]]
    if layout == "isolated_ground_attacker":
        # A Marauder can wound the recipient without shooting the airborne healer.
        reset["team_gen"]["enemy_team"] = ["marauder"] + ["medivac"] * 4
        reset["enemy_start_positions"]["item"] = [[15, 16]] + [[29, y] for y in (6, 9, 23, 26)]
    else:
        # The original eight-loop setup produced a verified heal on the iMac.
        reset["team_gen"]["enemy_team"] = ["marine"] + ["marauder"] * 4
        reset["enemy_start_positions"]["item"] = [[15, 16]] + [[28, y] for y in (12, 14, 18, 20)]
    battle = Battle(env, scenario, case, index, args)
    healer, recipient = env.roles.index(SUPPORT_ROLE), env.roles.index("marauder")
    slots = healer, recipient
    tags = [env.allies[healer], env.allies[recipient]]
    target = env.enemy_roles.index("marauder" if layout == "isolated_ground_attacker" else "marine")
    stop_after_heal = tags if case == "t3_truncated_window" else None
    anchor = None
    for _ in range(args.control_steps):
        approach = target if layout == "isolated_ground_attacker" else None
        actions = t3_actions(env, *slots, approach_target=approach)
        row = battle.step(actions, stop_after_heal=stop_after_heal, t3_pair=slots)
        if row["healing"]["pair"] == tags:
            anchor = row["decision"]
            break
        if env.frame is None or not env.frame.alive[recipient] or not env.frame.alive[healer]:
            break

    setup = [row["control_heal_state"] for row in battle.rows]
    wounded = [state["before"] for state in setup
               if 0 < state["before"]["recipient_hp"] < state["before"]["recipient_max_hp"]]
    setup_summary = {
        "decisions": len(setup), "first": setup[0]["before"], "last": setup[-1]["after"],
        "minimum_recipient_hp": min(state[when]["recipient_hp"] for state in setup for when in ("before", "after")),
        "wounded_decisions": len(wounded),
        "wounded_decisions_with_heal_available": sum(bool(state["heal_available"]) for state in wounded),
        "heal_command_decisions": sum(row["heal_commands"].get(tags[0]) == tags[1] for row in battle.rows),
        "verified_heal_decision": anchor,
    }
    if anchor is None:
        if not wounded:
            setup_summary["bottleneck"] = "no_wounded_recipient_at_decision_start"
        elif not setup_summary["wounded_decisions_with_heal_available"]:
            setup_summary["bottleneck"] = "wounded_recipient_without_available_heal"
        else:
            setup_summary["bottleneck"] = "heal_attempt_without_verified_credit"
        battle.pairs("T3")
        return {"passed": False, "reason": "no_verified_heal_for_control_pair", "setup": setup_summary}

    attempt = None
    attack_row = None
    if stop_after_heal is None:
        last_offset = args.window + int(case == "t3_hit_after_window")
        for offset in range(1, last_offset + 1):
            if env.frame is None:
                break
            # Stay close to the healer and keep the ground target within reach during the short waits.
            actions = t3_actions(env, *slots, approach_target=target)
            if offset == last_offset:
                attempt = t3_attack(env, actions, recipient, target, offset)
                attack_row = battle.step(actions, cutoff=True, control_attack=attempt,
                                         t3_pair=slots, step_loops=T3_ATTACK_LOOPS)
            else:
                battle.step(actions, t3_pair=slots)

    pair, = [pair for pair in battle.pairs("T3") if pair["decision"] == anchor and pair["tags"] == tags]
    by_offset = {str(offset): damage_for(row, tags[1]) for offset, row in
                 enumerate(battle.rows[anchor + 1:], 1)}
    shots = []
    scheduled_hit = False
    if attack_row is not None:
        shots = [shot for shot in attack_row["damage"]["shots"] if shot["source"] == tags[1]]
        shot_loops = {shot["loop"] for shot in shots}
        scheduled_hit = (attack_row["damage"]["reconciled"] and any(
            hit["source"] == tags[1] and hit["target"] == attempt["issued_target_tag"]
            and hit["fired_loop"] in shot_loops for hit in attack_row["damage"]["hits"]
        ))
    if case == "t3_window_boundary":
        passed = (pair["status"] == "verified_positive" and scheduled_hit
                  and all(by_offset.get(str(offset)) == 0 for offset in range(1, args.window)))
    elif case == "t3_hit_after_window":
        passed = pair["status"] == "verified_zero" and scheduled_hit
    else:
        passed = pair["reason"] == "post_heal_window_incomplete"
    reason = None
    if not passed and stop_after_heal is None:
        if attempt is None:
            reason = "battle_ended_before_scheduled_attack"
        elif not attempt["recipient_alive"]:
            reason = "recipient_died_before_scheduled_attack"
        elif attempt["issued_target_tag"] is None:
            reason = "no_legal_target_at_scheduled_attack"
        elif not shots:
            reason = "attack_issued_without_observed_shot"
        elif not scheduled_hit:
            reason = "no_attributable_impact_in_scheduled_decision"
    return {"passed": passed, "reason": reason or (None if passed else "unexpected_window_score"),
            "setup": setup_summary, "pair": pair,
            "recipient_damage_hp_by_offset": by_offset, "scheduled_attack": attempt, "scheduled_attack_shots": shots}


def t3_control(env, seed, case, args):
    attempts = []
    for index, layout in enumerate(T3_LAYOUTS):
        result = {"layout": layout, **t3_trial(env, seed, case, args, layout, index)}
        attempts.append(result)
        if result["passed"]:
            break
    best = max(attempts, key=lambda trial: (trial["passed"], "pair" in trial))
    return {**best, "attempts": [{key: trial[key] for key in ("layout", "passed", "reason", "setup")}
                                for trial in attempts]}


def regular_actions(env, rng, policy):
    actions = sample_legal(env.frame, rng)
    if policy == "random":
        return actions
    offset = env.target_action_offset
    for slot in np.flatnonzero(env.frame.alive):
        legal = np.flatnonzero(env.frame.available_actions[slot, offset:])
        if env.roles[slot] == SUPPORT_ROLE:
            wounded = [target for target in legal if env.native.agents[target].health
                       < env.native.agents[target].health_max]
            if wounded:
                target = max(wounded, key=lambda i: env.native.agents[i].health_max - env.native.agents[i].health)
                actions[slot] = offset + target
        elif legal.size:
            target = min(legal, key=lambda i: (env.native.enemies[i].health, i))
            actions[slot] = offset + target
    return actions


def counts(labels):
    statuses = Counter(pair["status"] for pair in labels)
    reasons = Counter(pair["reason"] for pair in labels if pair["reason"])
    return {"eligible_pairs": sum(statuses.values()),
            **{status: statuses[status] for status in ("verified_positive", "verified_zero", "masked")},
            "mask_reasons": dict(reasons)}


def run_controls(env, args, cases, control, results):
    for case in cases:
        try:
            results[case] = control(env, args.seed, case, args)
        except InterruptedEpisode as error:
            results[case] = {"passed": False, "reason": "control_interrupted", "error": str(error)}


def regular_battles(env, args, tasks):
    rng = np.random.default_rng(args.seed)
    labels = {task: [] for task in tasks}
    decisions, outcomes, interruptions = 0, Counter(), []
    for index in range(args.episodes):
        seed = int(rng.integers(2**32))
        try:
            battle = Battle(env, env.make_scenario(seed), "regular", index, args)
        except InterruptedEpisode as error:
            interruptions.append({"episode": index, "reason": str(error)})
            continue
        limit = min(args.max_steps, env.spec.episode_limit)
        for decision in range(limit):
            try:
                row = battle.step(regular_actions(env, rng, args.policy), cutoff=decision + 1 == limit)
            except InterruptedEpisode as error:
                interruptions.append({"episode": index, "reason": str(error)})
                break
            if row["terminated"] or row["truncated"]:
                outcomes[row["outcome"]] += 1
                break
        decisions += len(battle.rows)
        for task in tasks:
            labels[task].extend(battle.pairs(task))
    return {"episodes_requested": args.episodes, "decisions": decisions, "outcomes": dict(outcomes),
            "interruptions": interruptions, "tasks": {task: counts(pairs) for task, pairs in labels.items()}}


def run(args):
    config = json.loads(args.config.read_text())
    env_args = config["env_args"]
    capabilities = env_args["capability_config"]
    if (env_args["map_name"], capabilities["n_units"], capabilities["n_enemies"]) != ("10gen_terran", 5, 5):
        raise ValueError("This probe expects Terran 5v5")
    if env_args.get("heuristic_ai") or env_args.get("stochastic_health") or env_args.get("stochastic_attack"):
        raise ValueError("This probe expects normal Terran action and health mechanics")
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = ("T2", "T3") if args.task == "both" else (args.task.upper(),)
    write_json(args.output / "config.json", {"environment": config, "t3_control_env_overrides": T3_CONTROL_ENV,
                                            "t3_scheduled_attack_loops": T3_ATTACK_LOOPS, **{
        key: value for key, value in vars(args).items() if not isinstance(value, Path)
    }})
    result = {"controls": {}, "regular": None}
    try:
        runtime = SmacRuntime(env_args, args.map_file)
        write_json(args.output / "runtime.json", runtime.metadata)
        with enable_score():
            if args.controls and "T2" in tasks:
                # The control schedules a second command inside a 24-loop decision.
                # Regular battles retain the configured step size and joint commands.
                with ProbeEnv({**env_args, "step_mul": 24}, args.seed, runtime=runtime) as env:
                    run_controls(env, args, T2_CASES, t2_control, result["controls"])
            if args.controls and "T3" in tasks:
                with ProbeEnv({**env_args, **T3_CONTROL_ENV}, args.seed, runtime=runtime) as env:
                    run_controls(env, args, T3_CASES, t3_control, result["controls"])
            if args.episodes:
                with ProbeEnv(env_args, args.seed, runtime=runtime) as env:
                    result["regular"] = regular_battles(env, args, tasks)
    except Exception as error:
        result.update(status="blocked", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        write_json(args.output / "summary.json", result)
        print(result["error"], file=sys.stderr)
        return 1
    controls_passed = all(case["passed"] for case in result["controls"].values())
    regular_complete = result["regular"] is None or not result["regular"]["interruptions"]
    if not controls_passed:
        result["status"] = "controls_inconclusive"
    elif not regular_complete:
        result["status"] = "regular_incomplete"
    else:
        result["status"] = "completed"
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/terran_5v5.json")
    parser.add_argument("--map-file", type=Path)
    parser.add_argument("--task", choices=("both", "t2", "t3"), default="both")
    parser.add_argument("--controls", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--control-steps", type=int, default=24, help="Maximum decisions to obtain a T3 heal")
    parser.add_argument("--policy", choices=("combat", "random"), default="combat")
    parser.add_argument("--window", type=int, default=3, help="T3 damage window in decisions after healing")
    parser.add_argument("--shot-window", type=int, default=16, help="Maximum shot-to-impact age in game loops")
    parser.add_argument("--t2-damage-ref", type=float, default=20)
    parser.add_argument("--t3-heal-ref", type=float, default=20)
    parser.add_argument("--t3-damage-ref", type=float, default=20)
    args = parser.parse_args()
    if (not 0 <= args.seed < 2**32 or args.episodes < 0 or not (args.controls or args.episodes)
        or min(args.control_steps, args.max_steps, args.window, args.shot_window) < 1
        or not all(isfinite(value) and value > 0 for value in (args.t2_damage_ref, args.t3_heal_ref,
                                                               args.t3_damage_ref))):
        parser.error("Use a 32-bit seed, a nonempty run, and positive step limits, windows, and reference scales")
    try:
        return run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
