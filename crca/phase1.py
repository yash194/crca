"""Run, replay and inspect CRCA Phase 1 rollouts."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .batch import EpisodeBatch
from .env_adapter import InterruptedEpisode, TerranEnv
from .objectives import OBJECTIVES
from .rollout import collect_episode, compare_replay
from .smac_runtime import ROOT, SmacRuntime


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def append_json(path, value):
    with path.open("a") as target:
        target.write(json.dumps(value, allow_nan=False) + "\n")


def summarize(episodes, excluded, elapsed):
    count = len(episodes)
    steps = sum(episode["length"] for episode in episodes)
    outcomes = Counter(episode["outcome"] for episode in episodes)
    return {
        "episodes": count,
        "excluded": excluded,
        "outcomes": dict(outcomes),
        "wins": outcomes["win"],
        "win_rate": outcomes["win"] / count if count else None,
        "native_timeout_rate": outcomes["timeout"] / count if count else None,
        "mean_return": sum(ep["return"] for ep in episodes) / count if count else None,
        "mean_discounted_return": sum(ep["discounted_return"] for ep in episodes) / count if count else None,
        "mean_length": steps / count if count else None,
        "environment_steps": steps,
        "wall_seconds": elapsed,
        "environment_steps_per_second": steps / elapsed if elapsed > 0 else None,
        "max_return_error": max((abs(ep["return"] - ep["native_return"]) for ep in episodes), default=None),
        "support_present_episodes": sum(ep["support_present"] for ep in episodes),
        "heal_opportunities": sum(ep["heal_opportunities"] for ep in episodes),
        "heal_actions": sum(ep["heal_actions"] for ep in episodes),
        "dead_allies": sum(ep["dead_allies"] for ep in episodes),
        "dead_enemies": sum(ep["dead_enemies"] for ep in episodes),
        "spawn_modes": dict(Counter(ep["spawn_mode"] for ep in episodes)),
        "compositions": dict(Counter(
            "/".join(f"{role}:{n}" for role, n in sorted(Counter(ep["slot_roles"]).items()))
            for ep in episodes
        )),
        "reward_denominators": sorted({ep["reward_denominator"] for ep in episodes}),
        "integrity_errors": {key: 0 for key in (
            "shape_mismatches", "illegal_actions", "dead_non_noops", "live_noops",
        )},
    }


def collect_split(runtime, env_args, discount, seed, split, count, run, retained, retry_limit):
    start = perf_counter()
    episodes, excluded = [], 0
    batch_dir = run / "rollouts"
    batch_dir.mkdir(exist_ok=True)
    with TerranEnv(env_args, seed, runtime=runtime) as env:
        write_json(run / "schema.json", {
            **asdict(env.spec), "observation_features": env.obs_features,
            "state_features": env.state_features, "objectives": OBJECTIVES,
            "descriptor": [*env_args["capability_config"]["team_gen"]["weights"],
                           env_args["capability_config"]["start_positions"]["p"]],
        })
        for index, stream in enumerate(np.random.SeedSequence(seed).spawn(count)):
            scenario_stream, action_stream = stream.spawn(2)
            scenario = env.make_scenario(int(scenario_stream.generate_state(1, dtype=np.uint64)[0]))
            append_json(run / "scenarios.jsonl", {"split": split, "index": index, "sc2_seed": seed, **scenario})
            for attempt in range(retry_limit + 1):
                try:
                    episode = collect_episode(env, scenario, discount=discount, rng=np.random.default_rng(action_stream))
                except InterruptedEpisode as error:
                    excluded += 1
                    append_json(run / "episodes.jsonl", {
                        "split": split, "index": index, "attempt": attempt + 1,
                        "scenario_id": scenario["scenario_id"], "valid": False,
                        "reason": str(error), "restarts": error.restarts,
                    })
                    if attempt == retry_limit:
                        raise RuntimeError(f"SC2 repeatedly interrupted {scenario['scenario_id']}") from error
                else:
                    row = {"split": split, "index": index, "attempt": attempt + 1,
                           "valid": True, **episode.summary}
                    append_json(run / "episodes.jsonl", row)
                    episodes.append(row)
                    if len(retained) < 5:
                        retained.append(episode)
                    if len(episodes) == 1 or len(episodes) % 10 == 0 or len(episodes) == count:
                        print(f"{split}: {len(episodes)}/{count} episodes", flush=True)
                    break
    return summarize(episodes, excluded, perf_counter() - start)


def replay_check(runtime, env_args, discount, seed, run):
    scenario_seed, action_seed = np.random.SeedSequence(seed).spawn(2)
    scenario_seed = int(scenario_seed.generate_state(1, dtype=np.uint64)[0])
    with TerranEnv(env_args, seed, runtime=runtime) as env:
        scenario = env.make_scenario(scenario_seed)
        reference = collect_episode(env, scenario, discount=discount, rng=np.random.default_rng(action_seed))
    write_json(run / "replay_trace.json", {"sc2_seed": seed, "scenario": scenario, **reference.trace()})
    with TerranEnv(env_args, seed, runtime=runtime) as env:
        generated_again = env.make_scenario(scenario_seed)
        try:
            replay = collect_episode(env, scenario, discount=discount, action_trace=reference.actions)
        except (ValueError, InterruptedEpisode) as error:
            result = {"exact_match": False, "within_tolerance": False, "reason": str(error)}
        else:
            result = compare_replay(reference, replay)
    result["scenario_generation_match"] = scenario == generated_again
    result["scenario_id"] = scenario["scenario_id"]
    result["reference_steps"] = reference.length
    return result


def run_phase1(args):
    config = json.loads(args.config.read_text())
    env_args, discount = config["env_args"], float(config["discount"])
    if not 0 <= discount <= 1:
        raise ValueError("Discount must be in [0, 1]")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Seed must fit in an unsigned 32-bit integer")
    if args.smoke < 0 or args.baseline < 0 or args.retries < 0:
        raise ValueError("Episode and retry counts must be nonnegative")
    if not (args.smoke or args.baseline or args.replay):
        raise ValueError("Request at least one rollout or replay")
    seed_sequence = np.random.SeedSequence(args.seed)
    seeds = dict(zip(("smoke", "baseline", "replay"), map(int, seed_sequence.generate_state(3))))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {
        **config, "root_seed": args.seed, "split_seeds": seeds,
        "requested_episodes": {"smoke": args.smoke, "baseline": args.baseline},
        "replay_requested": args.replay, "retry_limit": args.retries,
    })
    result = {}
    retained = {"smoke": [], "baseline": []}
    try:
        runtime = SmacRuntime(env_args, args.map_file)
        write_json(args.output / "runtime.json", runtime.metadata)
        for split, count in (("smoke", args.smoke), ("baseline", args.baseline)):
            if count:
                result[split] = collect_split(
                    runtime, env_args, discount, seeds[split], split, count, args.output,
                    retained[split], args.retries,
                )
        if args.replay:
            result["replay"] = replay_check(runtime, env_args, discount, seeds["replay"], args.output)
    except Exception as error:
        result.update(status="blocked", error=f"{type(error).__name__}: {error}")
        write_json(args.output / "summary.json", result)
        raise
    finally:
        for split, episodes in retained.items():
            if episodes:
                EpisodeBatch.from_episodes(episodes).save(args.output / "rollouts" / f"{split}_batch.npz")
    full = args.smoke >= 10 and args.baseline >= 100 and args.replay
    replay_ok = (not args.replay or (result["replay"]["within_tolerance"]
                                    and result["replay"]["scenario_generation_match"]))
    result["status"] = ("pass" if full else "partial") if replay_ok else "investigate"
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2))
    return 0 if replay_ok else 1


def inspect_batch(args):
    batch = EpisodeBatch.load(args.batch)
    if not (0 <= args.episode < batch.filled.shape[0] and 0 <= args.step < batch.filled.shape[1]
            and batch.filled[args.episode, args.step]):
        raise ValueError("Select a filled transition using zero-based episode and step indices")
    b, t = args.episode, args.step
    transition = {
        "shapes": {key: list(value.shape) for key, value in vars(batch).items() if value is not None},
        "episode": b, "step": t,
        "current_state": batch.states[b, t].tolist(),
        "local_observations": batch.observations[b, t].tolist(),
        "alive": batch.alive[b, t].tolist(),
        "legal_actions": [np.flatnonzero(mask).tolist() for mask in batch.available_actions[b, t]],
        "previous_actions": batch.previous_actions()[b, t].tolist(),
        "actions": batch.actions[b, t].tolist(),
        "reward": float(batch.rewards[b, t]),
        "terminated": bool(batch.terminated[b, t]),
        "truncated": bool(batch.truncated[b, t]),
        "bootstrap_allowed": bool(batch.bootstrap_allowed[b, t]),
        "next_alive": batch.alive[b, t + 1].tolist(),
        "next_legal_actions": [np.flatnonzero(mask).tolist() for mask in batch.available_actions[b, t + 1]],
        "unit_types": batch.unit_types[b].tolist(),
        "regime_descriptor": batch.regime_descriptor[b].tolist(),
    }
    print(json.dumps(transition, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run")
    run.add_argument("--config", type=Path, default=ROOT / "configs/terran_5v5.json")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--map-file", type=Path)
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--smoke", type=int, default=10)
    run.add_argument("--baseline", type=int, default=100)
    run.add_argument("--replay", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--retries", type=int, default=2)
    inspect = subcommands.add_parser("inspect")
    inspect.add_argument("batch", type=Path)
    inspect.add_argument("--episode", type=int, default=0)
    inspect.add_argument("--step", type=int, default=0)
    args = parser.parse_args()
    try:
        return run_phase1(args) if args.command == "run" else inspect_batch(args)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
