"""Collect and verify untrained recurrent actor rollouts on Terran 5v5."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from .actor import IndependentActors
from .actor_rollout import ActorRolloutPolicy
from .batch import EpisodeBatch
from .env_adapter import InterruptedEpisode, TerranEnv
from .objectives import TERRAN_ROLES
from .phase1 import append_json, summarize, write_json
from .rollout import collect_episode
from .smac_runtime import ROOT, SmacRuntime


def actor_diagnostics(actors, episodes, traces):
    """Compare saved online decisions with offline recurrent unrolling."""
    batch = EpisodeBatch.from_episodes(episodes)
    with torch.no_grad():
        replay = actors.replay(batch)
    active = batch.active_transitions
    actions = batch.actions
    available = batch.available_actions[:, :-1]
    probabilities = replay.probabilities[:, :-1].cpu().numpy()
    selected_logs = replay.selected_log_probabilities.cpu().numpy()
    entropies = replay.entropy.cpu().numpy()

    max_log_error, max_probability_error = 0.0, 0.0
    for index, (episode, trace) in enumerate(zip(episodes, traces, strict=True)):
        length = episode.length
        max_log_error = max(max_log_error, float(np.max(np.abs(
            trace["selected_log_probabilities"] - selected_logs[index, :length],
        ))))
        max_probability_error = max(max_probability_error, float(np.max(np.abs(
            trace["action_probabilities"] - probabilities[index, :length],
        ))))

    valid_slots = np.broadcast_to(batch.filled[..., None], actions.shape)
    legal_counts = available.sum(axis=-1)
    illegal_mass = np.where(available, 0, probabilities).sum(axis=-1)
    action_available = np.take_along_axis(available, actions[..., None], axis=-1).squeeze(-1)
    per_role = {}
    for role_index, role in enumerate(TERRAN_ROLES):
        role_slots = active & batch.unit_types[:, None, :, role_index].astype(bool)
        choices = role_slots & (legal_counts >= 2)
        decisions = int(role_slots.sum())
        forced = int((role_slots & (legal_counts == 1)).sum())
        per_role[role] = {
            "active_decisions": decisions,
            "forced_decisions": forced,
            "forced_fraction": forced / decisions if decisions else None,
            "mean_entropy_nats": float(entropies[role_slots].mean()) if decisions else None,
            "normalized_entropy_decisions": int(choices.sum()),
            "mean_normalized_entropy": (
                float(np.mean(entropies[choices] / np.log(legal_counts[choices])))
                if choices.any() else None
            ),
            "action_counts_by_id": np.bincount(actions[role_slots], minlength=actors.actions).tolist(),
        }
    result = {
        "active_decisions": int(active.sum()),
        "max_probability_sum_error": float(np.max(np.abs(probabilities.sum(axis=-1)[valid_slots] - 1))),
        "max_illegal_probability_mass": float(np.max(illegal_mass[valid_slots])),
        "illegal_samples": int((valid_slots & ~action_available).sum()),
        "dead_non_noops": int((valid_slots & ~active & (actions != 0)).sum()),
        "live_noops": int((active & (actions == 0)).sum()),
        "max_rollout_replay_log_probability_error": max_log_error,
        "max_rollout_replay_probability_error": max_probability_error,
        "roles": per_role,
    }
    finite = (np.isfinite(probabilities[valid_slots]).all()
              and np.isfinite(selected_logs[valid_slots]).all()
              and np.isfinite(entropies[valid_slots]).all())
    result["passed"] = bool(
        finite
        and result["max_probability_sum_error"] <= 1e-6
        and result["max_illegal_probability_mass"] == 0
        and result["illegal_samples"] == result["dead_non_noops"] == result["live_noops"] == 0
        and max_log_error <= 1e-5
        and max_probability_error <= 1e-5
    )
    return batch, result


def run_phase2(args):
    config = json.loads(args.config.read_text())
    env_args, discount = config["env_args"], float(config["discount"])
    if not 0 <= discount <= 1:
        raise ValueError("Discount must be in [0, 1]")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Seed must fit in an unsigned 32-bit integer")
    if min(args.episodes, args.hidden_width, args.mlp_width) < 1 or args.retries < 0:
        raise ValueError("Episode count and widths must be positive and retries nonnegative")

    streams = np.random.SeedSequence(args.seed).spawn(args.episodes + 2)
    model_seed, sc2_seed = (int(stream.generate_state(1)[0]) for stream in streams[:2])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {
        **config, "root_seed": args.seed, "model_seed": model_seed, "sc2_seed": sc2_seed,
        "requested_episodes": args.episodes, "retry_limit": args.retries,
        "hidden_width": args.hidden_width, "mlp_width": args.mlp_width,
        "policy": "greedy" if args.greedy else "categorical",
        "torch_version": torch.__version__,
    })
    start = perf_counter()
    episodes, traces = [], []
    excluded = 0
    try:
        runtime = SmacRuntime(env_args, args.map_file)
        write_json(args.output / "runtime.json", runtime.metadata)
        with TerranEnv(env_args, sc2_seed, runtime=runtime) as env:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(model_seed)
                actors = IndependentActors(
                    env.spec.agents, env.spec.observation, env.spec.actions, env.spec.unit_types,
                    len(env.descriptor), args.hidden_width, args.mlp_width,
                ).eval()
            torch.save({
                "architecture": actors.architecture, "state_dict": actors.state_dict(),
                "model_seed": model_seed, "format_version": 1,
            }, args.output / "initial_actor.pt")
            write_json(args.output / "schema.json", {
                **asdict(env.spec), "actor_parameters": sum(p.numel() for p in actors.parameters()),
                "descriptor": env.descriptor.tolist(),
                "observation_features": env.obs_features,
                "state_features": env.state_features,
            })
            for index, stream in enumerate(streams[2:]):
                scenario_stream, action_stream = stream.spawn(2)
                scenario_seed = int(scenario_stream.generate_state(1, dtype=np.uint64)[0])
                action_seed = int(action_stream.generate_state(1, dtype=np.uint64)[0])
                scenario = env.make_scenario(scenario_seed)
                append_json(args.output / "scenarios.jsonl", {
                    "index": index, "sc2_seed": sc2_seed, "action_seed": action_seed, **scenario,
                })
                for attempt in range(1, args.retries + 2):
                    policy = ActorRolloutPolicy(actors, seed=action_seed, greedy=args.greedy)
                    try:
                        episode = collect_episode(env, scenario, discount=discount, policy=policy)
                    except InterruptedEpisode as error:
                        excluded += 1
                        append_json(args.output / "episodes.jsonl", {
                            "index": index, "attempt": attempt, "valid": False,
                            "scenario_id": scenario["scenario_id"],
                            "reason": str(error), "restarts": error.restarts,
                        })
                        if attempt == args.retries + 1:
                            raise RuntimeError(f"SC2 repeatedly interrupted {scenario['scenario_id']}") from error
                    else:
                        trace = policy.trace()
                        episodes.append(episode)
                        traces.append(trace)
                        append_json(args.output / "episodes.jsonl", {
                            "index": index, "attempt": attempt, "valid": True, **episode.summary,
                        })
                        append_json(args.output / "actor_traces.jsonl", {
                            "index": index, "scenario_id": scenario["scenario_id"],
                            **episode.trace(),
                            **{name: values.tolist() for name, values in trace.items()},
                        })
                        print(f"actor rollout {index + 1}/{args.episodes}", flush=True)
                        break
    except Exception as error:
        write_json(args.output / "summary.json", {
            "status": "blocked", "completed_episodes": len(episodes), "excluded": excluded,
            "error": f"{type(error).__name__}: {error}",
        })
        if episodes:
            EpisodeBatch.from_episodes(episodes).save(args.output / "actor_batch.npz")
        raise

    batch, diagnostics = actor_diagnostics(actors, episodes, traces)
    batch.save(args.output / "actor_batch.npz")
    result = {
        "status": ("pass" if args.episodes >= 10 else "partial") if diagnostics["passed"] else "investigate",
        "untrained_policy": summarize([episode.summary for episode in episodes], excluded, perf_counter() - start),
        "actor_checks": diagnostics,
    }
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2))
    return 0 if diagnostics["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/terran_5v5.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map-file", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--hidden-width", type=int, default=64)
    parser.add_argument("--mlp-width", type=int, default=64)
    parser.add_argument("--retries", type=int, default=2)
    try:
        return run_phase2(parser.parse_args())
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
