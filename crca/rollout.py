"""Collect complete episodes using random, recurrent or replayed actions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .objectives import SUPPORT_ROLE, objective_participants

if TYPE_CHECKING:
    from .task_rewards import TaskConfig, TaskTrace


@dataclass(frozen=True)
class Episode:
    frames: tuple
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    bootstrap_allowed: np.ndarray
    unit_types: np.ndarray
    descriptor: np.ndarray
    summary: dict
    task_trace: TaskTrace | None = None

    @property
    def length(self):
        return len(self.actions)

    def trace(self):
        return {
            "actions": self.actions.tolist(),
            "rewards": self.rewards.tolist(),
            "terminated": self.terminated.tolist(),
            "truncated": self.truncated.tolist(),
            "bootstrap_allowed": self.bootstrap_allowed.tolist(),
            "frame_checksums": [frame.checksums() for frame in self.frames],
            "outcome": self.summary["outcome"],
            "reward_denominator": self.summary["reward_denominator"],
        }


def sample_legal(frame, rng):
    """Uniform per-slot actions, with deterministic no-op for inactive slots."""
    actions = np.zeros(len(frame.alive), dtype=np.int64)
    for i in np.flatnonzero(frame.alive):
        actions[i] = rng.choice(np.flatnonzero(frame.available_actions[i]))
    return actions


def collect_episode(env, scenario, *, discount, rng=None, action_trace=None,
                    policy=None, max_steps=None, task_config: TaskConfig | None = None):
    if sum(source is not None for source in (rng, action_trace, policy)) != 1:
        raise ValueError("Specify one action source: random generator, trace or policy")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    start = perf_counter()
    frames = [env.start(scenario, task_config.shot_window) if task_config is not None else env.reset(scenario)]
    if policy is not None:
        policy.reset(env.unit_types, env.descriptor)
    decisions, transitions = [], []
    task_steps = []
    native_total = 0.0
    heal_opportunities, heal_choices = 0, 0
    support = np.asarray([role == SUPPORT_ROLE for role in env.roles])
    target_offset = env.target_action_offset
    cap = min(env.spec.episode_limit, max_steps or env.spec.episode_limit)
    for index in range(cap):
        frame = frames[-1]
        if policy is not None:
            actions = policy.act(frame.observations, frame.available_actions, frame.alive)
        elif action_trace is not None:
            if index >= len(action_trace):
                raise ValueError(f"Replay exhausted its actions at step {index}")
            actions = action_trace[index]
        else:
            actions = sample_legal(frame, rng)
        eligible = support & frame.alive & frame.available_actions[:, target_offset:].any(axis=1)
        heal_opportunities += int(eligible.sum())
        heal_choices += int((eligible & (np.asarray(actions) >= target_offset)).sum())
        cutoff = max_steps == index + 1
        if task_config is None:
            step = env.step(actions, external_cutoff=cutoff)
        else:
            step, evidence = env.step_with_evidence(actions, index, cutoff=cutoff)
            task_steps.append(evidence)
        native_total += env.last_native_reward
        decisions.append(actions)
        transitions.append(step)
        frames.append(step.frame)
        if step.terminated or step.truncated:
            break
    if not (step.terminated or step.truncated):
        raise RuntimeError("SMACv2 did not end the rollout at its declared episode limit")
    if action_trace is not None and len(action_trace) != len(decisions):
        raise ValueError(f"Replay ended before step {len(action_trace)}")
    rewards = np.asarray([step.reward for step in transitions], dtype=np.float64)
    observed_total = math.fsum(rewards)
    if not math.isclose(native_total, observed_total, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"Stored return {observed_total} differs from simulator return {native_total}")
    spawn = scenario["reset_config"]["ally_start_positions"]["item"]
    start_config = env.env_args["capability_config"]["start_positions"]
    center = [start_config["map_x"] / 2, start_config["map_y"] / 2]
    spawn_mode = "surrounded" if np.all(np.asarray(spawn) == center) else "reflected"
    summary = {
        "scenario_id": scenario["scenario_id"],
        "outcome": step.outcome,
        "native_timeout": step.native_timeout,
        "length": len(decisions),
        "return": observed_total,
        "native_return": native_total,
        "discounted_return": float(rewards @ (discount ** np.arange(len(rewards)))),
        "reward_denominator": env.reward_denominator,
        "slot_roles": env.roles,
        "enemy_slot_roles": env.enemy_roles,
        "spawn_mode": spawn_mode,
        "actual_spawn_positions": env.spawned_positions,
        "support_present": bool(support.any()),
        "heal_opportunities": heal_opportunities,
        "heal_actions": heal_choices,
        "dead_allies": step.dead_allies,
        "dead_enemies": step.dead_enemies,
        "initial_checksums": frames[0].checksums(),
        "objective_participants": objective_participants(env.roles),
        "elapsed_seconds": perf_counter() - start,
    }
    task_trace = None
    if task_config is not None:
        from .task_rewards import measure_tasks

        task_trace = measure_tasks(task_steps, [env.allies[i] for i in range(len(env.roles))], env.roles,
                                   np.stack([frame.alive for frame in frames]), rewards, task_config,
                                   gamma=discount, complete=step.terminated or step.native_timeout)
        summary["tasks"] = task_trace.summary
    return Episode(
        tuple(frames), np.array(decisions, dtype=np.int64), rewards,
        np.array([step.terminated for step in transitions]),
        np.array([step.truncated for step in transitions]),
        np.array([step.bootstrap_allowed for step in transitions]),
        env.unit_types.copy(), env.descriptor.copy(), summary, task_trace,
    )


def compare_replay(reference, replay):
    """Report exact and tolerance-based agreement for one fixed action trace."""
    if reference.length != replay.length:
        return {"exact_match": False, "within_tolerance": False, "reason": "length"}
    exact = reference.trace() == replay.trace()
    first_difference = None
    for time, (expected, actual) in enumerate(zip(reference.frames, replay.frames)):
        for field in ("observations", "state", "available_actions", "alive"):
            if not np.allclose(getattr(expected, field), getattr(actual, field), atol=1e-6, rtol=0):
                first_difference = {"frame": time, "field": field}
                break
        if first_difference:
            break
    reward_difference = float(np.max(np.abs(reference.rewards - replay.rewards)))
    match = first_difference is None and reward_difference <= 1e-8
    match &= np.array_equal(reference.actions, replay.actions)
    match &= all(np.array_equal(getattr(reference, flag), getattr(replay, flag))
                 for flag in ("terminated", "truncated", "bootstrap_allowed"))
    match &= all(reference.summary[key] == replay.summary[key]
                 for key in ("outcome", "reward_denominator", "slot_roles", "enemy_slot_roles"))
    return {
        "exact_match": exact,
        "within_tolerance": bool(match),
        "first_frame_difference": first_difference,
        "max_abs_reward_difference": reward_difference,
    }
