"""Train the original full native relational CRCA, from warm-up or a checkpoint."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import traceback

import torch

from .joint_learner import JointConfig, JointLearner
from .phase1 import write_json
from .phase3 import inspect_update, restore, run_phase3, seed_for
from .smac_runtime import ROOT


def verify_activation(base, joint):
    """Check original online and lagged target paths, and new target synchronization."""
    for original, activated in ((base.critic, joint.critic), (base.target, joint.target)):
        current = activated.state_dict()
        for name, weight in original.state_dict().items():
            if not torch.equal(weight, current[name]):
                raise RuntimeError(f"Activation changed warm-up value parameter {name}")
    old_target = set(base.target.state_dict())
    online = joint.critic.state_dict()
    for name, weight in joint.target.state_dict().items():
        if name not in old_target and not torch.equal(weight, online[name]):
            raise RuntimeError(f"New target parameter {name} does not match online")
    if joint.target.contribution.advantage_head is not None or joint.target.relation.pair_head is not None:
        raise RuntimeError("Target contains an auxiliary prediction head")


def run_phase6(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    selected = sum(value is not None for value in (args.teacher, args.resume, args.warmup_steps))
    if selected != 1:
        raise ValueError("Choose a native --teacher, a joint --resume, or --warmup-steps")
    if args.warmup_steps is not None and (args.warmup_steps < 1 or (args.steps is not None and args.steps <= args.warmup_steps)):
        raise ValueError("The total budget must exceed the positive warm-up budget")
    if args.updates is not None and args.updates < 1:
        raise ValueError("Use a positive joint update budget")

    joint_overrides = {key: getattr(args, key) for key in asdict(JointConfig()) if getattr(args, key) is not None}
    if args.warmup_steps is not None:
        # The warmed checkpoint also serves as the parent of the matched base-only run.
        warmup_output = args.output.with_name(args.output.name + "_warmup")
        warmup = argparse.Namespace(**vars(args))
        warmup.output, warmup.steps, warmup.updates, warmup.resume = warmup_output, args.warmup_steps, None, None
        JointConfig(**joint_overrides)
        run_phase3(warmup)
        source = warmup_output / "latest.pt"
    else:
        source = args.resume if args.resume is not None else args.teacher

    saved = torch.load(source, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    if saved.get("format_version") != 1 or "task_rewards" in identity or saved["critic_architecture"].get("task_width", 0):
        raise ValueError("Phase 6 requires a native Version 1 checkpoint")
    resumed = args.resume is not None
    if resumed != ("phase6" in identity):
        raise ValueError("Use --teacher for a native Phase 3 checkpoint and --resume for a joint Phase 6 checkpoint")
    if saved["progress"]["updates"] == 0:
        raise ValueError("Train the native base architecture before activating Phase 6")
    seed = identity["seed"]
    if args.seed is not None and args.seed != seed:
        raise ValueError("Keep the parent seed to preserve training and evaluation scenario streams")
    if resumed:
        phase6_identity = identity["phase6"]
        joint = JointConfig(**{**phase6_identity["joint"], **joint_overrides})
        if asdict(joint) != phase6_identity["joint"]:
            raise ValueError("Joint settings must match the resume checkpoint; start a new branch from the native teacher to change them")
    else:
        joint = JointConfig(**joint_overrides)
        phase6_identity = {"joint": asdict(joint), "initialization_seed": seed_for(seed, 60),
                           "pair_seed": seed_for(seed, 61), "warmup": {
                               "sha256": sha256(source.read_bytes()).hexdigest(),
                               "environment_steps": saved["progress"]["environment_steps"],
                               "updates": saved["progress"]["updates"], "episodes": saved["progress"]["episodes"],
                           }}

    def setup(base, checkpoint, base_identity, env, output):
        extended_identity = {**base_identity, "phase6": phase6_identity}
        if not resumed:
            progress = restore(checkpoint, base, base_identity, env)
        learner = JointLearner.activate(base, joint, init_seed=phase6_identity["initialization_seed"], pair_seed=phase6_identity["pair_seed"])
        if resumed:
            progress = restore(checkpoint, learner, extended_identity, env)
        else:
            verify_activation(base, learner)
            write_json(output / "activation.json", {**phase6_identity, "base_online_and_target_preserved": True,
                       "new_forward_path_target_synchronized": True, "target_auxiliary_heads": 0,
                       "parent_checkpoint": str(source), "correction_final_weight_std": learner.critic.correction[-1].weight.detach().std().item()})
        return learner, progress, extended_identity

    driver_args = argparse.Namespace(**vars(args))
    driver_args.resume = source
    if args.steps is None:
        additional = json.loads(args.training_config.read_text())["max_env_steps"]
        driver_args.steps = saved["progress"]["environment_steps"] + additional
    if driver_args.steps <= saved["progress"]["environment_steps"]:
        raise ValueError("The cumulative step budget must exceed the completed checkpoint steps")
    return run_phase3(driver_args, learner_setup=setup, extra_config={"phase6": phase6_identity, "source": str(source)})


def compare_runs(args):
    """Pair native evaluation outcomes on identical scenario IDs and requested budgets."""
    def read(run, filename):
        return [json.loads(line) for line in (run / filename).read_text().splitlines() if line.strip()]

    base_config = json.loads((args.base / "config.json").read_text())
    full_config = json.loads((args.relational / "config.json").read_text())
    parent = full_config["phase6"]["warmup"]["sha256"]
    if base_config.get("resume_sha256") is not None and base_config["resume_sha256"] != parent:
        raise ValueError("Start the matched native control from the same Phase 3 parent checkpoint")
    if base_config.get("phase6") is not None:
        raise ValueError("The base comparison must use the native Phase 3 learner")
    base_manifest = read(args.base, "validation_scenarios.jsonl")
    full_manifest = read(args.relational, "validation_scenarios.jsonl")
    if [(x["scenario_id"], x["action_seed"], x["sc2_seed"]) for x in base_manifest] != [
            (x["scenario_id"], x["action_seed"], x["sc2_seed"]) for x in full_manifest]:
        raise ValueError("Comparison requires matched held-out scenarios and action seeds")

    def evaluations(run):
        rows = read(run, "evaluations.jsonl")
        episodes = read(run, "episodes.jsonl")
        return {r.get("evaluation_budget", r["training_env_steps"]): (r, {
            ep["scenario_id"]: ep for ep in episodes if ep["valid"] and ep["split"] == "validation"
            and ep["update"] == r["update"] and ep["training_env_steps"] == r["training_env_steps"]
        }) for r in rows}

    base, full = evaluations(args.base), evaluations(args.relational)
    results = []
    for budget in sorted(base.keys() & full.keys()):
        control, base_episodes = base[budget]
        treatment, full_episodes = full[budget]
        if set(base_episodes) != set(full_episodes) or len(base_episodes) != len(base_manifest):
            raise ValueError(f"Evaluation at budget {budget} has unequal scenario coverage")
        count = len(base_episodes)
        win_delta = sum(int(full_episodes[k]["outcome"] == "win") - int(base_episodes[k]["outcome"] == "win") for k in base_episodes) / count
        return_delta = sum(full_episodes[k]["native_return"] - base_episodes[k]["native_return"] for k in base_episodes) / count
        results.append({"evaluation_budget": budget, "base_actual_steps": control["training_env_steps"],
                        "relational_actual_steps": treatment["training_env_steps"], "episodes": count,
                        "exact_step_match": control["training_env_steps"] == treatment["training_env_steps"],
                        "parent_hash_verified": base_config.get("resume_sha256") == parent,
                        "base_win_rate": control["performance"]["wins"] / count,
                        "relational_win_rate": treatment["performance"]["wins"] / count,
                        "paired_win_rate_difference": win_delta, "paired_mean_native_return_difference": return_delta})
    if not results:
        raise ValueError("No common evaluation budget was found")
    print(json.dumps(results, indent=2, allow_nan=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traceback", action="store_true")
    commands = parser.add_subparsers(dest="mode", required=True)
    train = commands.add_parser("train")
    parent = train.add_mutually_exclusive_group(required=True)
    parent.add_argument("--teacher", type=Path, help="Trained native Phase 3 checkpoint")
    parent.add_argument("--resume", type=Path, help="Phase 6 joint checkpoint")
    parent.add_argument("--warmup-steps", type=int, help="Train a fresh native parent first")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--config", type=Path, default=ROOT / "configs/terran_5v5.json")
    train.add_argument("--training-config", type=Path, default=ROOT / "configs/phase3_toy.json")
    train.add_argument("--map-file", type=Path)
    train.add_argument("--seed", type=int)
    train.add_argument("--steps", type=int, help="Cumulative training environment-step budget including warm-up")
    train.add_argument("--updates", type=int, help="Cap new joint updates")
    train.add_argument("--eval-episodes", type=int)
    train.add_argument("--eval-at-start", action=argparse.BooleanOptionalAction)
    train.add_argument("--device", default="cpu")
    train.add_argument("--lambda-c", type=float)
    train.add_argument("--lambda-r", type=float)
    train.add_argument("--beta", type=float)
    train.add_argument("--attention-mode", choices=("learned", "uniform"))
    train.add_argument("--replacement", choices=("stop", "policy"))
    train.add_argument("--sign-threshold", type=float)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("run", type=Path)
    inspect.add_argument("--episode", type=int, default=0)
    inspect.add_argument("--step", type=int, default=0)
    compare = commands.add_parser("compare")
    compare.add_argument("--base", type=Path, required=True)
    compare.add_argument("--relational", type=Path, required=True)
    args = parser.parse_args()
    try:
        return {"train": run_phase6, "inspect": inspect_update, "compare": compare_runs}[args.mode](args)
    except Exception as error:
        if args.traceback:
            traceback.print_exc()
        else:
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
