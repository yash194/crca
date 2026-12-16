"""Train and inspect the Phase 3 base actor–critic on SMACv2 Terran 5v5."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
import torch

from .actor import IndependentActors
from .actor_rollout import ActorRolloutPolicy
from .batch import EpisodeBatch
from .critic import BaseCritic
from .env_adapter import InterruptedEpisode, TerranEnv
from .learner import BaseLearner, LearnerConfig
from .phase1 import append_json, summarize, write_json
from .relational_probe import ProbeEnv
from .rollout import collect_episode
from .smac_runtime import ROOT, SmacRuntime
from .t4_probe import enable_score
from .task_rewards import TaskConfig, task_channels


@dataclass
class Progress:
    updates: int = 0
    episodes: int = 0
    environment_steps: int = 0
    excluded: int = 0
    collection_attempts: int = 0
    return_sum: float = 0
    return_count: int = 0

    @property
    def return_reference(self):
        return self.return_sum / self.return_count if self.return_count else None


def seed_for(seed, stream, index=0, *, wide=False):
    dtype = np.uint64 if wide else np.uint32
    return int(np.random.SeedSequence([seed, stream, index]).generate_state(1, dtype=dtype)[0])


def returns_to_go(batch, gamma):
    """Realized discounted labels for episodes that end in a true terminal."""
    labels = np.full_like(batch.rewards, np.nan)
    for row, length in enumerate(batch.filled.sum(axis=1)):
        if not batch.terminated[row, length - 1]:
            continue
        value = 0.0
        for step in range(length - 1, -1, -1):
            value = batch.rewards[row, step] + gamma * value
            labels[row, step] = value
    return labels[batch.filled]


def calibration(predictions, returns, reference):
    valid = np.isfinite(returns)
    errors = predictions[valid] - returns[valid]
    return {
        "transitions": int(valid.sum()),
        "rmse": float(np.sqrt(np.mean(errors**2))) if errors.size else None,
        "mean_bias_q_minus_return": float(errors.mean()) if errors.size else None,
        "constant_training_return": reference,
        "constant_rmse": (
            float(np.sqrt(np.mean((reference - returns[valid]) ** 2)))
            if errors.size and reference is not None else None
        ),
    }


def episode_and_trace(env, learner, *, scenario, action_seed, retries, output, split, index,
                      update, environment_steps, progress=None):
    context = {
        "split": split, "index": index, "update": update,
        "training_env_steps": environment_steps, "scenario_id": scenario["scenario_id"],
    }
    if split == "train":
        append_json(output / "scenarios.jsonl", {
            "split": split, "index": index, "sc2_seed": env.seed,
            "action_seed": action_seed, **scenario,
        })
    for attempt in range(1, retries + 2):
        if progress is not None:
            progress.collection_attempts += 1
        policy = ActorRolloutPolicy(learner.actors, seed=action_seed)
        try:
            episode = collect_episode(env, scenario, discount=learner.config.gamma, policy=policy,
                                      task_config=learner.tasks)
        except InterruptedEpisode as error:
            if progress is not None:
                progress.excluded += 1
            append_json(output / "episodes.jsonl", {
                **context, "attempt": attempt, "valid": False,
                "reason": str(error), "restarts": error.restarts,
            })
            if attempt > retries:
                raise RuntimeError(f"SC2 repeatedly interrupted {scenario['scenario_id']}") from error
        else:
            append_json(output / "episodes.jsonl", {
                **context, "attempt": attempt, "valid": True, **episode.summary,
            })
            if episode.task_trace is not None:
                append_json(output / "task_measurements.jsonl", {
                    **context, "slot_tags": env.allies, "tasks": episode.task_trace.summary,
                    "steps": episode.task_trace.details,
                })
            return episode, policy.trace()["selected_log_probabilities"], attempt - 1


def task_cost_metrics(episodes):
    if episodes[0].task_trace is None:
        return {}
    metrics = {}
    for name in episodes[0].task_trace.summary:
        measurements = [episode.task_trace.summary[name] for episode in episodes]
        costs = [item["discounted_cost"] for item in measurements if item["discounted_cost"] is not None]
        label_count = {key: sum(item.get(key, 0) for item in measurements)
                       for key in ("eligible", "verified_positive", "verified_zero", "verified_negative", "masked")}
        if "pair_labels" in measurements[0]:
            label_count["pair_labels"] = {key: sum(item["pair_labels"][key] for item in measurements)
                                          for key in measurements[0]["pair_labels"]}
        metrics[name] = {**label_count, "complete_cost_episodes": len(costs),
                         "mean_discounted_cost": float(np.mean(costs)) if costs else None}
    return {"task_costs": metrics}


def evaluate(learner, runtime, env_args, seed, settings, progress, output):
    start = perf_counter()
    episodes, excluded = [], 0
    env_type = ProbeEnv if learner.tasks is not None else TerranEnv
    with env_type(env_args, seed_for(seed, 2), runtime=runtime) as env:
        for index in range(settings["eval_episodes"]):
            scenario = env.make_scenario(seed_for(seed, 5, index, wide=True))
            episode, _, attempts = episode_and_trace(
                env, learner, scenario=scenario, action_seed=seed_for(seed, 6, index, wide=True),
                retries=settings["retries"], output=output, split="validation", index=index,
                update=progress.updates, environment_steps=progress.environment_steps,
            )
            episodes.append(episode)
            excluded += attempts
    batch = EpisodeBatch.from_episodes(episodes)
    online_q, credit = learner.evaluate_batch(batch)
    labels = returns_to_go(batch, learner.config.gamma)
    outcomes = np.repeat([episode.summary["outcome"] for episode in episodes], batch.filled.sum(axis=1))
    fit = progress.return_reference
    by_outcome = {
        outcome: calibration(online_q[outcomes == outcome], labels[outcomes == outcome], fit)
        for outcome in ("win", "loss", "draw", "timeout", "external_cutoff")
    }
    for index, (episode, offset) in enumerate(zip(episodes, np.cumsum(
            np.r_[0, batch.filled.sum(axis=1)[:-1]]), strict=True)):
        value = labels[offset]
        append_json(output / "validation_predictions.jsonl", {
            "update": progress.updates, "training_env_steps": progress.environment_steps,
            "index": index, "scenario_id": episode.summary["scenario_id"],
            "outcome": episode.summary["outcome"], "initial_online_q": float(online_q[offset]),
            "initial_realized_discounted_return": float(value) if np.isfinite(value) else None,
        })
    result = {
        "update": progress.updates, "training_env_steps": progress.environment_steps,
        "policy": "frozen_masked_categorical",
        "performance": summarize([episode.summary for episode in episodes], excluded, perf_counter() - start),
        "q_vs_discounted_return": calibration(online_q, labels, fit),
        "q_vs_discounted_return_by_outcome": by_outcome,
        "target_counterfactuals": credit,
        **task_cost_metrics(episodes),
    }
    append_json(output / "evaluations.jsonl", result)
    print(f"eval step {progress.environment_steps}: "
          f"{result['performance']['wins']}/{len(episodes)} wins, "
          f"mean return {result['performance']['mean_return']:.4g}", flush=True)
    return result


def make_learner(env, settings, learning, seed, device, tasks=None):
    slots, obs, actions, types = (env.spec.agents, env.spec.observation,
                                  env.spec.actions, env.spec.unit_types)
    dimensions = (slots, obs, actions, types, len(env.descriptor))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed_for(seed, 0))
        actors = IndependentActors(*dimensions, settings["actor_hidden_width"], settings["mlp_width"])
        critic = BaseCritic(
            slots, obs, env.spec.state, actions, types, len(env.descriptor),
            settings["critic_hidden_width"], settings["mlp_width"],
            task_width=len(task_channels(slots)) if tasks is not None else 0,
        )
    return BaseLearner(actors.to(device), critic.to(device), learning, target_seed=seed_for(seed, 7), tasks=tasks)


def checkpoint(path, learner, progress, identity, env):
    next_index = progress.episodes
    next_scenario = env.make_scenario(seed_for(identity["seed"], 3, next_index, wide=True))
    temporary = path.with_suffix(".tmp")
    torch.save({
        "format_version": 1,
        "identity": identity,
        "progress": asdict(progress),
        "next_training_scenario_id": next_scenario["scenario_id"],
        "actor_architecture": learner.actors.architecture,
        "critic_architecture": learner.critic.architecture,
        "actors": learner.actors.state_dict(),
        "critic": learner.critic.state_dict(),
        "target": learner.target.state_dict(),
        "actor_optimizer": learner.actor_optimizer.state_dict(),
        "critic_optimizer": learner.critic_optimizer.state_dict(),
        "target_rng_state": learner.target_generator.get_state(),
    }, temporary)
    temporary.replace(path)


def restore(saved, learner, identity, env):
    if saved["format_version"] != 1 or saved["identity"] != identity:
        raise ValueError("Checkpoint settings or simulator build differ from this run")
    progress = Progress(**saved["progress"])
    scenario = env.make_scenario(seed_for(identity["seed"], 3, progress.episodes, wide=True))
    if scenario["scenario_id"] != saved["next_training_scenario_id"]:
        raise ValueError("Checkpoint's next training scenario did not reproduce")
    learner.actors.load_state_dict(saved["actors"])
    learner.critic.load_state_dict(saved["critic"])
    learner.target.load_state_dict(saved["target"])
    learner.actor_optimizer.load_state_dict(saved["actor_optimizer"])
    learner.critic_optimizer.load_state_dict(saved["critic_optimizer"])
    learner.target_generator.set_state(saved["target_rng_state"])
    return progress


def run_phase3(args):
    environment = json.loads(args.config.read_text())
    settings = json.loads(args.training_config.read_text())
    learning = LearnerConfig(**settings.pop("learning"))
    task_options = settings.pop("task_rewards", None)
    settings.setdefault("torch_threads", 1)
    if "discount" in environment and float(environment["discount"]) != learning.gamma:
        raise ValueError("Environment discount and learner gamma must agree")
    if args.steps is not None:
        settings["max_env_steps"] = args.steps
    if args.eval_episodes is not None:
        settings["eval_episodes"] = args.eval_episodes
    if args.eval_at_start is not None:
        settings["eval_at_start"] = args.eval_at_start
    if any(settings[key] <= 0 for key in (
        "max_env_steps", "episodes_per_update", "eval_every_steps", "eval_episodes",
        "actor_hidden_width", "critic_hidden_width", "mlp_width", "torch_threads",
    )) or settings["retries"] < 0 or (args.updates is not None and args.updates <= 0):
        raise ValueError("Phase 3 budgets and widths must be positive and retries nonnegative")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Use cpu or an available cuda device")
    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if task_options is None and saved:
        task_options = saved["identity"].get("task_rewards")
    task_flag = getattr(args, "task_rewards", None)
    tasks = (TaskConfig(**(task_options or {}))
             if task_flag is True or (task_flag is None and task_options is not None) else None)
    seed = args.seed if args.seed is not None else saved["identity"]["seed"] if saved else 2026
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must fit in an unsigned 32-bit integer")
    torch.set_num_threads(settings["torch_threads"])
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", {
        "environment": environment, "trainer": settings, "learning": asdict(learning),
        "seed": seed, "device": str(device), "torch_version": str(torch.__version__),
        "max_new_updates": args.updates, "resume": str(args.resume) if args.resume else None,
        **({"task_rewards": asdict(tasks)} if tasks is not None else {}),
    })

    env_args = environment["env_args"]
    progress = Progress()
    start = perf_counter()
    latest_eval = None
    collected_steps = 0
    eval_steps = 0
    try:
        runtime = SmacRuntime(env_args, args.map_file)
        write_json(output / "runtime.json", runtime.metadata)
        identity = {
            "environment": environment, "learning": asdict(learning), "seed": seed,
            "actor_hidden_width": settings["actor_hidden_width"],
            "critic_hidden_width": settings["critic_hidden_width"],
            "mlp_width": settings["mlp_width"],
            **{key: runtime.metadata.get(key) for key in ("sc2_version", "map_sha256", "smacv2_commit")},
            **({"task_rewards": asdict(tasks)} if tasks is not None else {}),
        }
        env_type = ProbeEnv if tasks is not None else TerranEnv
        score_scope = enable_score() if tasks is not None else nullcontext()
        with score_scope, env_type(env_args, seed_for(seed, 1), runtime=runtime) as env:
            learner = make_learner(env, settings, learning, seed, device, tasks)
            if saved:
                progress = restore(saved, learner, identity, env)
                if progress.environment_steps >= settings["max_env_steps"]:
                    raise ValueError("Resume budget must exceed the checkpoint's training steps")
            write_json(output / "schema.json", {
                **asdict(env.spec), "critic_input_width": learner.critic.input_width,
                "actor_parameters": sum(p.numel() for p in learner.actors.parameters()),
                "critic_parameters": sum(p.numel() for p in learner.critic.parameters()),
                "observation_features": env.obs_features, "state_features": env.state_features,
                **({"task_channels": task_channels(env.spec.agents)} if tasks is not None else {}),
            })
            checkpoint(output / "latest.pt", learner, progress, identity, env)
            new_updates = 0
            next_eval = (progress.environment_steps // settings["eval_every_steps"] + 1) * settings["eval_every_steps"]
            with (output / "validation_scenarios.jsonl").open("w") as manifest:
                for index in range(settings["eval_episodes"]):
                    scenario = env.make_scenario(seed_for(seed, 5, index, wide=True))
                    manifest.write(json.dumps({
                        "index": index, "sc2_seed": seed_for(seed, 2),
                        "action_seed": seed_for(seed, 6, index, wide=True), **scenario,
                    }) + "\n")
            if not saved and settings.get("eval_at_start", True):
                latest_eval = evaluate(learner, runtime, env_args, seed, settings, progress, output)
                eval_steps += latest_eval["performance"]["environment_steps"]
            while progress.environment_steps < settings["max_env_steps"]:
                collection_start = perf_counter()
                episodes, logs = [], []
                update = progress.updates + 1
                for _ in range(settings["episodes_per_update"]):
                    index = progress.episodes + len(episodes)
                    scenario = env.make_scenario(seed_for(seed, 3, index, wide=True))
                    episode, selected, _ = episode_and_trace(
                        env, learner, scenario=scenario, action_seed=seed_for(seed, 4, index, wide=True),
                        retries=settings["retries"], output=output, split="train", index=index,
                        update=update, environment_steps=progress.environment_steps,
                        progress=progress,
                    )
                    episodes.append(episode)
                    logs.append(selected)
                    collected_steps += episode.length
                    if progress.environment_steps + sum(ep.length for ep in episodes) >= settings["max_env_steps"]:
                        break
                collection_seconds = perf_counter() - collection_start
                batch = EpisodeBatch.from_episodes(episodes)
                batch.save(output / "in_progress_batch.npz")
                padded_logs = np.zeros(batch.actions.shape, dtype=np.float32)
                for row, episode in enumerate(episodes):
                    padded_logs[row, :episode.length] = logs[row]
                update_start = perf_counter()
                metrics, arrays = learner.update(batch, behavior_logs=padded_logs)
                update_seconds = perf_counter() - update_start
                progress.updates = update
                new_updates += 1
                progress.episodes += len(episodes)
                progress.environment_steps += metrics["transitions"]
                returns = returns_to_go(batch, learning.gamma)
                terminal_labels = returns[np.isfinite(returns)]
                progress.return_count += len(terminal_labels)
                progress.return_sum += float(terminal_labels.sum())
                progress_info = {
                    "update": update, "training_env_steps": progress.environment_steps,
                    "training_episodes": progress.episodes, "excluded_episodes": progress.excluded,
                    "collection_seconds": collection_seconds, "update_seconds": update_seconds,
                    "env_steps_per_second_collect": metrics["transitions"] / collection_seconds,
                    "env_steps_per_second_collect_and_update": (
                        metrics["transitions"] / (collection_seconds + update_seconds)
                    ),
                    "train_return_reference_count": progress.return_count,
                    "train_return_reference": progress.return_reference,
                }
                append_json(output / "updates.jsonl", {
                    **progress_info, **metrics,
                    **task_cost_metrics(episodes),
                    "batch_performance": summarize(
                        [ep.summary for ep in episodes], 0, collection_seconds,
                    ),
                })
                preview = output / ".last_update.npz"
                filled = batch.filled
                np.savez_compressed(
                    preview, update=update, training_env_steps=progress.environment_steps,
                    actions=batch.actions[filled], alive=batch.active_transitions[filled],
                    reward=batch.rewards[filled], terminated=batch.terminated[filled],
                    truncated=batch.truncated[filled], bootstrap_allowed=batch.bootstrap_allowed[filled],
                    **arrays,
                )
                preview.replace(output / "last_update.npz")
                (output / "in_progress_batch.npz").replace(output / "last_batch.npz")
                checkpoint(output / "latest.pt", learner, progress, identity, env)
                print(f"update {update} | steps {progress.environment_steps} | "
                      f"TD RMSE {metrics['td_rmse']:.4g} | actor grad {metrics['actor_grad_norm_before_clip']:.4g}",
                      flush=True)
                done = progress.environment_steps >= settings["max_env_steps"] or (
                    args.updates is not None and new_updates >= args.updates
                )
                if progress.environment_steps >= next_eval or done:
                    latest_eval = evaluate(learner, runtime, env_args, seed, settings, progress, output)
                    eval_steps += latest_eval["performance"]["environment_steps"]
                    checkpoint(output / f"step_{progress.environment_steps:08d}.pt",
                               learner, progress, identity, env)
                    next_eval = (progress.environment_steps // settings["eval_every_steps"] + 1) * settings["eval_every_steps"]
                if done:
                    break
    except Exception as error:
        write_json(output / "summary.json", {
            "status": "failed", **asdict(progress),
            "collected_steps_this_run": collected_steps,
            "validation_steps_this_run": eval_steps, "last_validation": latest_eval,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        })
        raise
    write_json(output / "summary.json", {
        "status": "completed", **asdict(progress), "collected_steps_this_run": collected_steps,
        "validation_steps_this_run": eval_steps, "elapsed_seconds": perf_counter() - start,
        "last_validation": latest_eval,
    })
    return 0


def inspect_update(args):
    with np.load(args.run / "last_update.npz", allow_pickle=False) as saved:
        matches = np.flatnonzero(np.all(saved["batch_row_time"] == (args.episode, args.step), axis=1))
        if len(matches) != 1:
            raise ValueError("Select a valid zero-based episode and step from the latest update")
        index = matches.item()
        result = {
            "update": int(saved["update"]),
            "training_env_steps": int(saved["training_env_steps"]),
            "episode": args.episode, "step": args.step,
        }
        for key in ("actions", "alive", "reward", "terminated", "truncated", "bootstrap_allowed",
                    "online_q_before_update", "td_target", "next_sampled_actions", "target_q_actual",
                    "counterfactual_baseline", "advantage", "actor_probabilities_before",
                    "actor_probabilities_after"):
            result[key] = saved[key][index].tolist()
        result["legal_alternative_values"] = [
            {int(a): float(values[a]) for a in np.flatnonzero(legal)}
            for legal, values in zip(saved["counterfactual_legal"][index], saved["counterfactual_q"][index])
        ]
        if "task_rewards" in saved:
            result["tasks"] = {}
            for column, name in enumerate(task_channels(len(result["alive"]))):
                valid = bool(saved["task_valid"][index, column])
                result["tasks"][name] = {
                    "eligible": bool(saved["task_eligible"][index, column]), "valid": valid,
                    "reward": float(saved["task_rewards"][index, column]) if valid else None,
                    "td_target": float(saved["task_td_target"][index, column]) if valid else None,
                    "online_value": float(saved["task_q_before_update"][index, column]),
                }
            result["tasks"]["T5"] = {"reward": result["reward"], "td_target": result["td_target"], "valid": True}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traceback", action="store_true", help="Show the Python traceback on failure")
    subcommands = parser.add_subparsers(dest="mode", required=True)
    train = subcommands.add_parser("train")
    train.add_argument("--config", type=Path, default=ROOT / "configs/terran_5v5.json")
    train.add_argument("--training-config", type=Path, default=ROOT / "configs/phase3_toy.json")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--map-file", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--seed", type=int)
    train.add_argument("--steps", type=int, help="Override the cumulative training-step budget")
    train.add_argument("--updates", type=int, help="Cap updates in this invocation")
    train.add_argument("--eval-episodes", type=int, help="Override the held-out episodes per evaluation")
    train.add_argument("--eval-at-start", action=argparse.BooleanOptionalAction)
    train.add_argument("--task-rewards", action=argparse.BooleanOptionalAction,
                       help="Train on the verified task rewards alongside native T5")
    train.add_argument("--device", default="cpu")
    inspect = subcommands.add_parser("inspect")
    inspect.add_argument("run", type=Path)
    inspect.add_argument("--episode", type=int, default=0)
    inspect.add_argument("--step", type=int, default=0)
    args = parser.parse_args()
    try:
        return run_phase3(args) if args.mode == "train" else inspect_update(args)
    except Exception as error:
        if args.traceback:
            traceback.print_exc()
        else:
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
