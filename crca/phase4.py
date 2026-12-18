"""Fit the original individual contribution network using a frozen native critic."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
import torch

from .actor import IndependentActors
from .batch import EpisodeBatch
from .contribution import ContributionModel, contribution_features, contribution_loss
from .counterfactual import individual_counterfactuals
from .critic import BaseCritic
from .env_adapter import TerranEnv
from .learner import LearnerConfig
from .objectives import TERRAN_ROLES
from .phase1 import append_json, summarize, write_json
from .phase3 import episode_and_trace, seed_for
from .smac_runtime import SmacRuntime

BASELINE_TOLERANCE = 1e-5


@dataclass(frozen=True)
class FrozenTeacher:
    actors: IndependentActors
    critic: BaseCritic
    target: BaseCritic
    config: LearnerConfig


def load_teacher(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != 1 or "actor_architecture" not in saved:
        raise ValueError("Use a trained Phase 3 checkpoint containing actors, critic and target critic")
    identity = saved["identity"]
    if "task_rewards" in identity or "phase6" in identity or saved["critic_architecture"].get("task_width", 0):
        raise ValueError("Original Phase 4 requires a native-only Phase 3 checkpoint from Version 1")
    if saved["progress"]["updates"] == 0:
        raise ValueError("The native checkpoint has zero updates. Train Phase 3 before fitting its advantages.")

    def freeze(model, weights):
        model.load_state_dict(weights)
        return model.to(device).eval().requires_grad_(False)

    teacher = FrozenTeacher(
        freeze(IndependentActors(**saved["actor_architecture"]), saved["actors"]),
        freeze(BaseCritic(**saved["critic_architecture"]), saved["critic"]),
        freeze(BaseCritic(**saved["critic_architecture"]), saved["target"]),
        LearnerConfig(**identity["learning"]),
    )
    checkpoint = {"sha256": sha256(path.read_bytes()).hexdigest(), "identity": identity,
                  "progress": saved["progress"]}
    return teacher, checkpoint


def frozen_fingerprint(teacher, *extra_modules):
    """Verify and fingerprint the teacher and any additional frozen modules."""
    digest = sha256()
    for model in (teacher.actors, teacher.critic, teacher.target, *extra_modules):
        if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen teacher and auxiliary modules must stay gradient-free")
        for name, tensor in model.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class CreditData:
    features: np.ndarray
    actions: np.ndarray
    active: np.ndarray
    role: np.ndarray
    advantage: np.ndarray
    actual: np.ndarray
    baseline: np.ndarray
    action_values: np.ndarray
    legal: np.ndarray
    probabilities: np.ndarray
    baseline_residual: np.ndarray
    scaled_residual: np.ndarray
    batch_row_time: np.ndarray

    def save(self, path):
        np.savez_compressed(path, **vars(self))


@torch.no_grad()
def build_credit_data(teacher, batch, behavior_logs):
    """Build one row per real decision from the online histories and target values."""
    batch.validate()
    weight = next(teacher.critic.parameters())
    device, dtype = weight.device, weight.dtype

    def tensor(values, kind=None):
        return torch.as_tensor(values, device=device, dtype=kind)

    rows, steps = tensor(batch.filled).nonzero(as_tuple=True)
    replay = teacher.actors.replay(batch, include_terminal_frames=False)
    active = replay.active_transitions[rows, steps]
    recorded = tensor(behavior_logs, dtype)
    if recorded.shape != replay.selected_log_probabilities.shape:
        raise ValueError("Rollout log probability shape differs from replay")
    error = (recorded[rows, steps] - replay.selected_log_probabilities[rows, steps]).abs()[active]
    if error.numel() and (not torch.isfinite(error).all() or error.max() > BASELINE_TOLERANCE):
        raise ValueError("Frozen actor replay disagrees with the rollout")

    actions = tensor(batch.actions, torch.long)[rows, steps]
    types = tensor(batch.unit_types, dtype)[rows]
    regimes = tensor(batch.regime_descriptor, dtype)[rows]
    probabilities = replay.probabilities[rows, steps]
    target_history = teacher.target.histories(batch)[rows, steps]
    online_history = teacher.critic.histories(batch)[rows, steps]
    credit = individual_counterfactuals(
        teacher.target, tensor(batch.states, dtype)[rows, steps], target_history, actions, regimes,
        probabilities, tensor(batch.available_actions)[rows, steps], active,
        chunk_size=teacher.config.counterfactual_chunk,
    )

    # The same legal policy weights used for the baseline must center its alternatives at zero.
    legal_probabilities = probabilities.masked_fill(~credit.legal, 0)
    residual = ((credit.values - credit.baseline[..., None]) * legal_probabilities).sum(-1)
    scaled_residual = residual.abs() / credit.values.abs().amax(-1).clamp_min(1.0)
    features = contribution_features(online_history, actions, types, regimes, teacher.actors.actions)
    if not all(torch.isfinite(values).all() for values in (features, credit.actual, credit.values, residual)):
        raise FloatingPointError("The frozen teacher produced nonfinite contribution labels")
    if active.any() and ((scaled_residual[active] > BASELINE_TOLERANCE).any()
                         or (legal_probabilities.sum(-1)[active] - 1).abs().max() > BASELINE_TOLERANCE):
        raise ValueError("The native counterfactual baseline fails the probability-weighted identity")

    result = CreditData(*(value.cpu().numpy() for value in (
        features, actions, active, types.argmax(-1), credit.advantages, credit.actual, credit.baseline,
        credit.values, credit.legal, legal_probabilities, residual, scaled_residual, torch.stack((rows, steps), -1),
    )))
    return result, float(error.max().item()) if error.numel() else 0.0


def collect_split(runtime, env_args, teacher, args, split, count, scenario_ids):
    stream = 20 if split == "train" else 30
    episodes, behavior_logs = [], []
    excluded = 0
    start = perf_counter()
    with TerranEnv(env_args, seed_for(args.seed, stream), runtime=runtime) as env:
        expected = (env.spec.agents, env.spec.observation, env.spec.actions, env.spec.unit_types, len(env.descriptor))
        keys = ("agents", "observation_width", "actions", "unit_types", "descriptor_width")
        for network in (teacher.actors, teacher.critic):
            if tuple(network.architecture[key] for key in keys) != expected:
                raise ValueError("Native checkpoint input dimensions differ from the simulator")
        if teacher.critic.architecture["state_width"] != env.spec.state:
            raise ValueError("Native checkpoint state width differs from the simulator")
        for index in range(count):
            scenario = env.make_scenario(seed_for(args.seed, stream + 1, index, wide=True))
            scenario_id = scenario["scenario_id"]
            if scenario_id in scenario_ids:
                raise ValueError("Phase 4 scenario IDs must be distinct across both splits")
            scenario_ids.add(scenario_id)
            action_seed = seed_for(args.seed, stream + 2, index, wide=True)
            if split == "validation":
                append_json(args.output / "validation_scenarios.jsonl", {
                    "split": split, "index": index, "sc2_seed": env.seed, "action_seed": action_seed, **scenario,
                })
            episode, logs, attempts = episode_and_trace(
                env, teacher, scenario=scenario, action_seed=action_seed, retries=args.retries,
                output=args.output, split=split, index=index, update=0, environment_steps=0,
            )
            episodes.append(episode)
            behavior_logs.append(logs)
            excluded += attempts
            if (index + 1) % 8 == 0 or index + 1 == count:
                print(f"collected {split} episodes {index + 1}/{count}", flush=True)
    performance = summarize([episode.summary for episode in episodes], excluded, perf_counter() - start)
    batch = EpisodeBatch.from_episodes(episodes)
    padded_logs = np.zeros(batch.actions.shape, dtype=np.float32)
    for index, logs in enumerate(behavior_logs):
        padded_logs[index, :len(logs)] = logs
    data, replay_error = build_credit_data(teacher, batch, padded_logs)
    if not data.active.any():
        raise ValueError(f"The {split} split contains no active decisions")
    batch.save(args.output / f"{split}_batch.npz")
    data.save(args.output / f"{split}_targets.npz")
    return data, {"native_performance": performance, "max_rollout_replay_log_probability_error": replay_error,
                  "max_abs_baseline_residual": float(np.abs(data.baseline_residual[data.active]).max()),
                  "max_scaled_baseline_residual": float(data.scaled_residual[data.active].max())}


def decision_mean(values, mask, *, include_empty=False):
    """Weight decision rows equally, optionally counting empty rows as zero."""
    counts = mask.sum(-1)
    if not counts.any():
        return None
    per_step = np.where(mask, values, 0).sum(-1) / np.maximum(counts, 1)
    return float(per_step.mean() if include_empty else per_step[counts > 0].mean())


def subset_metrics(targets, predictions, mask, constant, sign_threshold, *, include_empty=False):
    labels, estimated = targets[mask], predictions[mask]
    signed = np.abs(labels) > sign_threshold
    mse = decision_mean((predictions - targets) ** 2, mask, include_empty=include_empty)
    zero_mse = decision_mean(targets ** 2, mask, include_empty=include_empty)
    mean_mse = decision_mean((targets - constant) ** 2, mask, include_empty=include_empty)
    reference = min(zero_mse, mean_mse) if mse is not None else None
    return {
        "count": len(labels), "decisions": int(mask.any(-1).sum()), "mse": mse,
        "mae": decision_mean(np.abs(predictions - targets), mask, include_empty=include_empty),
        "target_mean": float(labels.mean()) if len(labels) else None,
        "target_std": float(labels.std()) if len(labels) else None,
        "prediction_mean": float(estimated.mean()) if len(estimated) else None,
        "prediction_std": float(estimated.std()) if len(estimated) else None,
        "zero_baseline_mse": zero_mse, "train_mean_baseline_mse": mean_mse,
        "stronger_baseline_mse": reference,
        "skill": 1 - mse / reference if reference is not None and reference > 1e-12 else None,
        "sign_threshold": sign_threshold, "sign_count": int(signed.sum()),
        "sign_coverage": float(signed.mean()) if len(signed) else None,
        "sign_accuracy": (float(np.mean(np.sign(labels[signed]) == np.sign(estimated[signed])))
                          if signed.any() else None),
    }


def prediction_metrics(data, predictions, constant, sign_threshold):
    result = subset_metrics(data.advantage, predictions, data.active, constant, sign_threshold, include_empty=True)
    choices = data.legal.sum(-1) >= 2
    result["with_action_choice"] = subset_metrics(data.advantage, predictions, data.active & choices, constant, sign_threshold)
    result["forced_actions"] = int((data.active & ~choices).sum())
    result["role"] = {role: subset_metrics(data.advantage, predictions, data.active & (data.role == index),
                                          constant, sign_threshold)
                      for index, role in enumerate(TERRAN_ROLES)}
    return result


def fit(model, train, validation, args):
    device = next(model.parameters()).device

    def inputs(data):
        return (torch.as_tensor(data.features, device=device), torch.as_tensor(data.active, device=device))

    features, active = inputs(train)
    advantages = torch.as_tensor(train.advantage, device=device)
    validation_inputs = inputs(validation)
    constant = decision_mean(train.advantage, train.active)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(seed_for(args.seed, 41))

    for epoch in range(args.epochs + 1):
        max_grad_norm = None
        if epoch:
            model.train()
            max_grad_norm = 0.0
            for rows in torch.randperm(len(features), generator=generator).split(args.minibatch_size):
                rows = rows.to(device)
                _, predicted = model(features[rows], active[rows])
                loss = contribution_loss(predicted, advantages[rows], active[rows])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite contribution loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                max_grad_norm = max(max_grad_norm, norm.item())
                optimizer.step()

        model.eval()
        with torch.no_grad():
            train_embeddings, train_advantage = (v.cpu().numpy() for v in model(features, active))
            eval_embeddings, eval_advantage = (v.cpu().numpy() for v in model(*validation_inputs))
        if not all(np.isfinite(values).all() for values in (train_embeddings, train_advantage,
                                                            eval_embeddings, eval_advantage)):
            raise FloatingPointError("Nonfinite Phase 4 prediction")
        train_metrics = prediction_metrics(train, train_advantage, constant, args.sign_threshold)
        validation_metrics = prediction_metrics(validation, eval_advantage, constant, args.sign_threshold)
        append_json(args.output / "metrics.jsonl", {
            "epoch": epoch, "train_loss": train_metrics["mse"], "max_grad_norm_before_clip": max_grad_norm,
            "train": train_metrics, "validation": validation_metrics,
        })
        print(f"epoch {epoch} | train MSE {train_metrics['mse']:.4g} | "
              f"validation MSE {validation_metrics['mse']:.4g}", flush=True)

    for name, data, embeddings, predictions in (("train", train, train_embeddings, train_advantage),
                                                ("validation", validation, eval_embeddings, eval_advantage)):
        np.savez_compressed(args.output / f"{name}_predictions.npz", embeddings=embeddings,
                            advantage=predictions, active=data.active, batch_row_time=data.batch_row_time)
    return train_metrics, validation_metrics, constant


def run(args):
    if (min(args.train_episodes, args.eval_episodes, args.epochs, args.minibatch_size, args.torch_threads) < 1
        or args.retries < 0 or not 0 <= args.seed < 2**32 or not isfinite(args.lr) or args.lr <= 0
        or not isfinite(args.sign_threshold) or args.sign_threshold < 0):
        raise ValueError("Use positive budgets and learning rate, a nonnegative sign threshold, and a valid seed")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Use cpu or an available cuda device")
    torch.set_num_threads(args.torch_threads)
    teacher, checkpoint = load_teacher(args.teacher, device)
    initial_fingerprint = frozen_fingerprint(teacher)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "teacher": checkpoint, "baseline_tolerance": BASELINE_TOLERANCE,
    })
    try:
        identity = checkpoint["identity"]
        env_args = identity["environment"]["env_args"]
        runtime = SmacRuntime(env_args, args.map_file)
        write_json(args.output / "runtime.json", runtime.metadata)
        map_checksum = identity.get("map_sha256")
        if map_checksum is not None and map_checksum != runtime.metadata.get("map_sha256"):
            raise ValueError("The native teacher was trained with a different map checksum")
        scenario_ids = set()
        train, train_diagnostics = collect_split(runtime, env_args, teacher, args, "train", args.train_episodes, scenario_ids)
        validation, val_diagnostics = collect_split(runtime, env_args, teacher, args, "validation", args.eval_episodes, scenario_ids)
        dimensions = teacher.critic.architecture
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed_for(args.seed, 40))
            model = ContributionModel(dimensions["hidden_width"], dimensions["actions"], dimensions["unit_types"],
                                      dimensions["descriptor_width"]).to(device)
        train_metrics, validation_metrics, constant = fit(model, train, validation, args)
        if frozen_fingerprint(teacher) != initial_fingerprint:
            raise RuntimeError("Phase 4 changed frozen teacher parameters")
        temporary = args.output / "contribution.tmp"
        torch.save({"format_version": 1, "architecture": model.architecture, "contribution": model.state_dict(),
                    "teacher": checkpoint}, temporary)
        temporary.replace(args.output / "contribution.pt")
        skill = validation_metrics["skill"]
        gate = "insufficient_signal" if skill is None else "passed" if skill > 0 else "did_not_beat_constant"
        write_json(args.output / "summary.json", {"status": "completed", "completion_gate": {
            "counterfactual_baseline_identity": "passed", "frozen_teacher": "passed", "heldout_prediction": gate,
        }, "train_mean_constant": constant, "train_episodes": args.train_episodes,
            "validation_episodes": args.eval_episodes, "train_decisions": len(train.features),
            "validation_decisions": len(validation.features), "train": train_metrics, "validation": validation_metrics,
            "teacher_diagnostics": {"train": train_diagnostics, "validation": val_diagnostics}})
    except Exception as error:
        write_json(args.output / "summary.json", {"status": "failed", "error": f"{type(error).__name__}: {error}",
                                                  "traceback": traceback.format_exc()})
        raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="Trained native Phase 3 checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map-file", type=Path)
    parser.add_argument("--train-episodes", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--sign-threshold", type=float, default=1e-3)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--traceback", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except Exception as error:
        if args.traceback:
            raise
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
