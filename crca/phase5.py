"""Learn original CRCA relational representations on the frozen Phase 4 split."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
import torch

from .batch import EpisodeBatch
from .contribution import ContributionModel, contribution_features
from .counterfactual import pairwise_counterfactuals
from .objectives import TERRAN_ROLES
from .phase1 import append_json, write_json
from .phase3 import seed_for
from .phase4 import decision_mean, frozen_fingerprint, load_teacher, subset_metrics
from .relation import RelationModel, relational_loss

STOP_ACTION = 1  # SMACv2: 0 is dead-slot no-op, 1 is stop.
TOLERANCE = 1e-5


def load_contribution(path, teacher_info, teacher, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != 1 or saved.get("teacher", {}).get("sha256") != teacher_info["sha256"]:
        raise ValueError("Phase 4 contribution checkpoint must come from the supplied native teacher")
    architecture = saved["architecture"]
    base = teacher.critic.architecture
    for key, expected in (("history_width", base["hidden_width"]), ("actions", base["actions"]),
                          ("unit_types", base["unit_types"]), ("descriptor_width", base["descriptor_width"])):
        if architecture[key] != expected:
            raise ValueError("Phase 4 contribution dimensions disagree with the teacher")
    model = ContributionModel(**architecture)
    model.load_state_dict(saved["contribution"])
    return model.to(device).eval().requires_grad_(False)


def load_splits(directory):
    splits, manifest = {}, {}
    scenario_ids = set()
    for name, scenarios in (("train", "scenarios.jsonl"), ("validation", "validation_scenarios.jsonl")):
        path = directory / f"{name}_batch.npz"
        batch = EpisodeBatch.load(path)
        records = [json.loads(line) for line in (directory / scenarios).read_text().splitlines() if line.strip()]
        ids = {record["scenario_id"] for record in records}
        if (len(records) != batch.filled.shape[0] or len(ids) != len(records)
                or scenario_ids.intersection(ids)
                or any(record["split"] != name or record["index"] != index for index, record in enumerate(records))):
            raise ValueError("Phase 4 scenario manifests must match the batches and have disjoint scenario IDs")
        scenario_ids.update(ids)
        splits[name] = batch
        manifest[name] = {"episodes": len(records), "scenario_ids": sorted(ids),
                          "batch_sha256": sha256(path.read_bytes()).hexdigest()}
    if manifest["train"]["batch_sha256"] == manifest["validation"]["batch_sha256"]:
        raise ValueError("Phase 4 training and validation batches are identical")
    return splits, manifest


@torch.no_grad()
def select_replacements(actions, available, active, probabilities, mode, generator):
    """Use stop when legal, or sample from the frozen legal policy using a split-specific seed."""
    if mode not in ("stop", "policy"):
        raise ValueError("Unknown replacement mode")
    replacements = actions.clone()
    stop = active & available[..., STOP_ACTION] if mode == "stop" else torch.zeros_like(active)
    replacements[stop] = STOP_ACTION
    sample = active & ~stop
    if sample.any():
        legal_probabilities = probabilities[sample].masked_fill(~available[sample], 0)
        if (not torch.isfinite(legal_probabilities).all() or (legal_probabilities < 0).any()
                or (legal_probabilities.sum(-1) <= 0).any()):
            raise ValueError("Frozen policies must supply positive mass on legal replacement actions")
        replacements[sample] = torch.multinomial(legal_probabilities.cpu(), 1, generator=generator).squeeze(-1).to(actions.device)
    return replacements


@dataclass(frozen=True)
class PairData:
    contributions: np.ndarray
    actions: np.ndarray
    available: np.ndarray
    active: np.ndarray
    role: np.ndarray
    replacements: np.ndarray
    actual: np.ndarray
    singles: np.ndarray
    doubles: np.ndarray
    interactions: np.ndarray
    pairs: np.ndarray
    both_changed: np.ndarray
    batch_row_time: np.ndarray

    def save(self, path):
        np.savez_compressed(path, **vars(self))


@torch.no_grad()
def build_pair_data(teacher, contribution, batch, mode, seed):
    batch.validate()
    weights = next(teacher.critic.parameters())
    device, dtype = weights.device, weights.dtype

    def tensor(values, kind=None):
        return torch.as_tensor(values, device=device, dtype=kind)

    rows, steps = tensor(batch.filled).nonzero(as_tuple=True)
    active = tensor(batch.active_transitions)[rows, steps]
    actions = tensor(batch.actions, torch.long)[rows, steps]
    available = tensor(batch.available_actions)[rows, steps]
    types = tensor(batch.unit_types, dtype)[rows]
    regimes = tensor(batch.regime_descriptor, dtype)[rows]
    replay = teacher.actors.replay(batch, include_terminal_frames=False)
    probabilities = replay.probabilities[rows, steps]
    replacements = select_replacements(actions, available, active, probabilities, mode,
                                       torch.Generator().manual_seed(seed))
    online_history = teacher.critic.histories(batch)[rows, steps]
    target_history = teacher.target.histories(batch)[rows, steps]
    features = contribution_features(online_history, actions, types, regimes, teacher.actors.actions)
    embeddings, _ = contribution(features, active)
    credit = pairwise_counterfactuals(
        teacher.target, tensor(batch.states, dtype)[rows, steps], target_history, actions, regimes,
        available, active, replacements, chunk_size=teacher.config.counterfactual_chunk,
    )
    data = PairData(*(value.cpu().numpy() for value in (
        embeddings, actions, available, active, types.argmax(-1), replacements,
        credit.actual, credit.singles, credit.doubles, credit.interactions, credit.pairs,
        credit.both_changed, torch.stack((rows, steps), -1),
    )))
    if not all(np.isfinite(value).all() for value in vars(data).values()):
        raise FloatingPointError("Nonfinite frozen contribution or pairwise target")
    return data


def pair_masks(data):
    upper = np.triu(data.pairs, k=1)
    support = data.role == TERRAN_ROLES.index("medivac")
    same = data.role[..., :, None] == data.role[..., None, :]
    masks = {"all": upper, "both_changed": upper & data.both_changed,
             "unchanged_replacement": upper & ~data.both_changed, "same_role": upper & same,
             "cross_role": upper & ~same, "support": upper & (support[..., :, None] | support[..., None, :])}
    role_i, role_j = data.role[..., :, None], data.role[..., None, :]
    for i, left in enumerate(TERRAN_ROLES):
        for j, right in enumerate(TERRAN_ROLES[i:], i):
            match = ((role_i == i) & (role_j == j)) | ((role_i == j) & (role_j == i))
            masks[f"{left}/{right}"] = upper & match
    return {name: mask.reshape(len(mask), -1) for name, mask in masks.items()}


def target_diagnostics(data):
    mask = data.pairs
    expected = (data.actual[:, None, None] - data.singles[..., :, None]
                - data.singles[..., None, :] + data.doubles)
    # Cancellation of algebraically zero terms may leave a small float32 residual.
    scale = np.maximum(1, np.maximum(abs(data.actual[:, None, None]), abs(data.doubles)))
    residual = np.abs(expected - data.interactions)
    max_residual = float(residual[mask].max()) if mask.any() else 0.0
    max_scaled = float((residual / scale)[mask].max()) if mask.any() else 0.0
    invalid_replacement = int((data.active & ~np.take_along_axis(data.available, data.replacements[..., None], -1).squeeze(-1)).sum())
    if (max_scaled > TOLERANCE or invalid_replacement or (data.interactions[~mask] != 0).any()
            or (data.interactions[mask & ~data.both_changed] != 0).any()
            or not np.array_equal(data.interactions, data.interactions.swapaxes(-1, -2))
            or not np.array_equal(data.doubles, data.doubles.swapaxes(-1, -2))):
        raise ValueError("Pairwise teacher labels fail legality, symmetry or four-value identity checks")
    changed = data.active & (data.replacements != data.actions)
    upper = np.triu(mask, k=1)
    return {"decisions": len(mask), "active_slots": int(data.active.sum()), "pairs": int(upper.sum()),
            "both_changed_pairs": int((upper & data.both_changed).sum()),
            "unchanged_replacement_pairs": int((upper & ~data.both_changed).sum()),
            "rows_without_pairs": int((~upper.any(axis=(-2, -1))).sum()),
            "changed_slots": int(changed.sum()), "stop_replacements": int((data.active & (data.replacements == STOP_ACTION)).sum()),
            "stop_unavailable_slots": int((data.active & ~data.available[..., STOP_ACTION]).sum()),
            "illegal_replacements": invalid_replacement, "max_four_value_residual": max_residual,
            "max_scaled_four_value_residual": max_scaled}


def pair_metrics(data, predictions, constants, sign_threshold):
    targets = data.interactions.reshape(len(data.active), -1)
    predictions = predictions.reshape(targets.shape)
    result = {}
    for name, mask in pair_masks(data).items():
        constant = constants[name]
        metrics = subset_metrics(targets, predictions, mask, constant, sign_threshold, include_empty=name == "all")
        labels, estimates = targets[mask], predictions[mask]
        positive, negative = labels > sign_threshold, labels < -sign_threshold
        count = int(positive.sum() + negative.sum())
        metrics.update(train_mean_constant=constant, exact_zero_count=int((labels == 0).sum()),
                       positive_sign_count=int(positive.sum()), negative_sign_count=int(negative.sum()),
                       majority_sign_accuracy=float(max(positive.sum(), negative.sum()) / count) if count else None,
                       positive_recall=float((estimates[positive] > 0).mean()) if positive.any() else None,
                       negative_recall=float((estimates[negative] < 0).mean()) if negative.any() else None)
        result[name] = metrics
    return result


def attention_metrics(data, weights, predictions):
    pair_mask = data.pairs
    neighbors = pair_mask.any(-1)
    row_error = float(np.abs(weights.sum(-1) - neighbors).max())
    forbidden = float(np.abs(weights[~pair_mask]).max())
    asymmetry = float(np.abs(predictions - predictions.swapaxes(-1, -2)).max())
    if (row_error > TOLERANCE or forbidden != 0 or (weights < 0).any() or asymmetry > TOLERANCE
            or (predictions[~pair_mask] != 0).any()):
        raise ValueError("Attention or pair predictions violate masking, normalization or symmetry")
    entropy = -(weights * np.log(np.maximum(weights, 1e-30))).sum(-1)
    count = data.active.sum(-1)
    by_count = {}
    for n in range(2, data.active.shape[-1] + 1):
        selected = data.active & (count[:, None] == n)
        observed = entropy[selected]
        by_count[str(n)] = {"rows": len(observed), "mean_entropy": float(observed.mean()) if len(observed) else None,
                            "normalized_entropy": float(observed.mean() / np.log(n - 1)) if len(observed) and n > 2 else None,
                            "mean_max_weight": float(weights.max(-1)[selected].mean()) if len(observed) else None}
    return {"max_row_sum_error": row_error, "max_forbidden_attention": forbidden,
            "max_pair_prediction_asymmetry": asymmetry, "zero_neighbor_rows": int((data.active & ~neighbors).sum()),
            "by_living_agents": by_count}


def fit(model, train, validation, args):
    device = next(model.parameters()).device
    features = torch.as_tensor(train.contributions, device=device)
    active = torch.as_tensor(train.active, device=device)
    labels = torch.as_tensor(train.interactions, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(seed_for(args.seed, 52))
    masks = pair_masks(train)
    targets = train.interactions.reshape(len(train.active), -1)
    overall = decision_mean(targets, masks["all"])
    constants = {name: decision_mean(targets, mask) for name, mask in masks.items()}
    constants = {name: overall if value is None else value for name, value in constants.items()}
    modules = {"query": model.attention.query, "key": model.attention.key,
               "value": model.attention.value, "pair_head": model.pair_head}

    for epoch in range(args.epochs + 1):
        gradients = None
        if epoch:
            model.train()
            gradients = dict.fromkeys((*modules, "total"), 0.0)
            for rows in torch.randperm(len(features), generator=generator).split(args.minibatch_size):
                rows = rows.to(device)
                _, _, predicted = model(features[rows], active[rows])
                loss = relational_loss(predicted, labels[rows], active[rows])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite relational loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                for name, module in modules.items():
                    norm = torch.linalg.vector_norm(torch.stack([param.grad.norm() for param in module.parameters()]))
                    gradients[name] = max(gradients[name], norm.item())
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                gradients["total"] = max(gradients["total"], norm.item())
                optimizer.step()

        model.eval()
        reports, outputs = {}, {}
        for name, data in (("train", train), ("validation", validation)):
            with torch.no_grad():
                parts = []
                for start in range(0, len(data.active), args.minibatch_size):
                    rows = slice(start, start + args.minibatch_size)
                    parts.append(model(torch.as_tensor(data.contributions[rows], device=device),
                                       torch.as_tensor(data.active[rows], device=device)))
                context, attention, predicted = (torch.cat(values).cpu().numpy() for values in zip(*parts))
            if not all(np.isfinite(array).all() for array in (context, attention, predicted)):
                raise FloatingPointError("Nonfinite relational representation or prediction")
            reports[name] = {"pairs": pair_metrics(data, predicted, constants, args.sign_threshold),
                             "attention": attention_metrics(data, attention, predicted)}
            outputs[name] = (data, context, attention, predicted)
        append_json(args.output / "metrics.jsonl", {"epoch": epoch, "train_loss": reports["train"]["pairs"]["all"]["mse"],
                    "max_grad_norm_before_clip": gradients, **reports})
        print(f"epoch {epoch} | train pair MSE {reports['train']['pairs']['all']['mse']:.4g} | "
              f"validation pair MSE {reports['validation']['pairs']['all']['mse']:.4g}", flush=True)

    for name, (data, context, attention, predicted) in outputs.items():
        np.savez_compressed(args.output / f"{name}_predictions.npz", context=context, attention=attention,
                            interactions=predicted, active=data.active, pairs=data.pairs,
                            batch_row_time=data.batch_row_time)
    return reports, constants


def run(args):
    if (min(args.epochs, args.minibatch_size, args.torch_threads) < 1 or not 0 <= args.seed < 2**32
            or not isfinite(args.lr) or args.lr <= 0 or not isfinite(args.beta) or args.beta < 0
            or not isfinite(args.sign_threshold) or args.sign_threshold < 0):
        raise ValueError("Use positive training budgets and learning rate, nonnegative beta and sign threshold, and a valid seed")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Use cpu or an available cuda device")
    torch.set_num_threads(args.torch_threads)
    teacher, teacher_info = load_teacher(args.teacher, device)
    path = args.phase4 / "contribution.pt"
    contribution = load_contribution(path, teacher_info, teacher, device)
    contribution_hash = sha256(path.read_bytes()).hexdigest()
    before = frozen_fingerprint(teacher, contribution)
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    try:
        batches, manifest = load_splits(args.phase4)
        metadata = {"teacher": teacher_info, "contribution_sha256": contribution_hash, "splits": manifest}
        write_json(args.output / "config.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                                  "input": metadata, "tolerance": TOLERANCE})
        data, diagnostics = {}, {}
        for name, stream in (("train", 50), ("validation", 51)):
            data[name] = build_pair_data(teacher, contribution, batches[name], args.replacement, seed_for(args.seed, stream))
            diagnostics[name] = target_diagnostics(data[name])
            if not diagnostics[name]["pairs"]:
                raise ValueError(f"The {name} split contains no active pair decisions")
            data[name].save(args.output / f"{name}_targets.npz")
            print(f"{name}: {diagnostics[name]['pairs']} pairs, {diagnostics[name]['both_changed_pairs']} with both actions changed", flush=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed_for(args.seed, 53))
            model = RelationModel(latent_width=contribution.architecture["latent_width"], beta=args.beta).to(device)
        reports, constants = fit(model, data["train"], data["validation"], args)
        if frozen_fingerprint(teacher, contribution) != before:
            raise RuntimeError("Phase 5 changed the frozen teacher or contribution checkpoint")
        temporary = args.output / "relation.tmp"
        torch.save({"format_version": 1, "architecture": model.architecture, "relation": model.state_dict(),
                    "teacher": teacher_info, "contribution_sha256": contribution_hash, "replacement": args.replacement}, temporary)
        temporary.replace(args.output / "relation.pt")
        def gate(name):
            train_signal = reports["train"]["pairs"][name]["zero_baseline_mse"]
            skill = reports["validation"]["pairs"][name]["skill"]
            if train_signal is None or train_signal <= 1e-12 or skill is None:
                return "insufficient_signal"
            return "passed" if skill > 0 else "did_not_beat_constant"

        write_json(args.output / "summary.json", {"status": "completed", "completion_gate": {
            "four_value_identity": "passed", "attention_masks_and_symmetry": "passed",
            "frozen_teacher_and_contribution": "passed", "disjoint_scenarios": "passed",
            "heldout_all_pairs": gate("all"), "heldout_both_changed_pairs": gate("both_changed"),
        }, "target_diagnostics": diagnostics, "train_mean_constants": constants, "elapsed_seconds": perf_counter() - start, **reports})
    except Exception as error:
        write_json(args.output / "summary.json", {"status": "failed", "error": f"{type(error).__name__}: {error}",
                                                  "traceback": traceback.format_exc()})
        raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="Exact native Phase 3 checkpoint used in Phase 4")
    parser.add_argument("--phase4", type=Path, required=True, help="Completed Phase 4 run directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replacement", choices=("stop", "policy"), default="stop")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--sign-threshold", type=float, default=1e-3)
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
