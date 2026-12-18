"""Original Phase 6 native-reward relational actor–critic."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
import resource
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .batch import EpisodeBatch
from .contribution import contribution_loss
from .counterfactual import PairCounterfactuals, pairwise_counterfactuals
from .critic import RelationalCritic
from .learner import BaseLearner, CriticObjective, TeacherBatch, distribution
from .phase4 import decision_mean, prediction_metrics
from .phase5 import PairData, attention_metrics, pair_masks, pair_metrics, select_replacements, target_diagnostics
from .relation import relational_loss


@dataclass(frozen=True)
class JointConfig:
    lambda_c: float = 0.1
    lambda_r: float = 0.1
    beta: float = 1.0
    attention_mode: str = "learned"
    replacement: str = "stop"
    sign_threshold: float = 1e-3

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.lambda_c, self.lambda_r, self.beta, self.sign_threshold)):
            raise ValueError("Auxiliary weights, attention beta and sign threshold must be finite and nonnegative")
        if self.attention_mode not in ("learned", "uniform") or self.replacement not in ("stop", "policy"):
            raise ValueError("Invalid attention or replacement mode")


@dataclass(frozen=True)
class JointTeacher(TeacherBatch):
    pair_credit: PairCounterfactuals
    replacements: torch.Tensor


def numpy(tensor):
    return tensor.detach().cpu().numpy()


def correction_metrics(output):
    base_rms = output.base.detach().square().mean().sqrt().item()
    correction_rms = output.correction.detach().square().mean().sqrt().item()
    return {"base_rms": base_rms, "correction_rms": correction_rms,
            "correction_to_base_rms": correction_rms / base_rms if base_rms > 1e-8 else None,
            "max_abs_correction": output.correction.detach().abs().max().item(),
            "base_q": distribution(output.base), "correction": distribution(output.correction),
            "total_q": distribution(output.total)}


def gradient_report(critic, losses, weights):
    """Measure each auxiliary and TD gradient on the same graph before the update."""
    modules = {"critic_grus": critic.grus, "base": critic.value,
               "contribution_encoder": critic.contribution.encoder,
               "advantage_head": critic.contribution.advantage_head,
               "attention_query": critic.relation.attention.query,
               "attention_key": critic.relation.attention.key,
               "attention_value": critic.relation.attention.value,
               "pair_head": critic.relation.pair_head, "correction": critic.correction}
    groups = {name: list(module.parameters()) for name, module in modules.items()}
    parameters = [p for group in groups.values() for p in group]
    result = {}
    for name, loss in losses.items():
        gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        norms = {}
        offset = 0
        for group, params in groups.items():
            selected = gradients[offset:offset + len(params)]
            used = [g.detach().square().sum() for g in selected if g is not None]
            norms[group] = torch.stack(used).sum().sqrt().item() if used else 0.0
            offset += len(params)
        if not all(isfinite(value) for value in norms.values()):
            raise FloatingPointError("Nonfinite per-loss critic gradient")
        result[name] = {"raw": norms, "weighted": {group: value * weights[name] for group, value in norms.items()}}
    return result


class JointLearner(BaseLearner):
    def __init__(self, actors, critic, config, joint, *, target_seed, pair_seed):
        super().__init__(actors, critic, config, target_seed=target_seed)
        self.target.remove_auxiliary_heads()
        self.joint = joint
        self.pair_generator = torch.Generator().manual_seed(pair_seed)
        self.references = None
        self.fixed_batch = None
        self.fixed_individual = None
        self.fixed_pairs = None
        self.fixed_references = None

    @classmethod
    def activate(cls, base, joint, *, init_seed, pair_seed):
        """Preserve the warm-up online/target weights, lag and optimizer moments."""
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(init_seed)
            critic = RelationalCritic(**base.critic.architecture, beta=joint.beta,
                                      attention_mode=joint.attention_mode).to(device=base.device, dtype=base.dtype)
        critic.grus.load_state_dict(base.critic.grus.state_dict())
        critic.value.load_state_dict(base.critic.value.state_dict())
        learner = cls(base.actors, critic, base.config, joint, target_seed=0, pair_seed=pair_seed)
        learner.target.grus.load_state_dict(base.target.grus.state_dict())
        learner.target.value.load_state_dict(base.target.value.state_dict())
        learner.target_generator.set_state(base.target_generator.get_state())
        learner.actor_optimizer.load_state_dict(deepcopy(base.actor_optimizer.state_dict()))
        new_parameters = dict(critic.named_parameters())
        for name, old in base.critic.named_parameters():
            if old in base.critic_optimizer.state:
                learner.critic_optimizer.state[new_parameters[name]] = deepcopy(base.critic_optimizer.state[old])
        return learner

    @torch.no_grad()
    def extend_teacher(self, cached, inputs, probabilities, pair_generator):
        replacements = select_replacements(inputs.actions, inputs.available, inputs.active, probabilities,
                                           self.joint.replacement, self.pair_generator if pair_generator is None else pair_generator)
        pairs = pairwise_counterfactuals(
            self.target, inputs.states, inputs.histories, inputs.actions, inputs.descriptor,
            inputs.available, inputs.active, replacements, chunk_size=self.config.counterfactual_chunk,
            unit_types=inputs.unit_types, individual=cached.counterfactuals,
        )
        return JointTeacher(cached.targets, cached.counterfactuals, cached.next_actions, pairs, replacements)

    def online_components(self, batch):
        inputs = self.decision_inputs(batch, self.critic.histories(batch))
        output = self.critic.components(inputs.states, inputs.histories, inputs.actions, inputs.descriptor,
                                        unit_types=inputs.unit_types, active=inputs.active, auxiliary=True)
        return inputs, output

    def loss_terms(self, batch, teacher):
        inputs, output = self.online_components(batch)
        td = 0.5 * (teacher.targets - output.total).square().mean()
        individual = contribution_loss(output.advantage, teacher.counterfactuals.advantages, inputs.active)
        relational = relational_loss(output.interactions, teacher.pair_credit.interactions, inputs.active)
        return inputs, output, {"td": td, "individual": individual, "relational": relational}

    def label_data(self, batch, inputs, output, teacher):
        individual = {"advantage": numpy(teacher.counterfactuals.advantages), "active": numpy(inputs.active),
                      "role": numpy(inputs.unit_types.argmax(-1)), "legal": numpy(teacher.counterfactuals.legal)}
        pair = teacher.pair_credit
        pairs = PairData(numpy(output.contributions), numpy(inputs.actions), numpy(inputs.available), individual["active"],
                         individual["role"], numpy(teacher.replacements), numpy(pair.actual), numpy(pair.singles),
                         numpy(pair.doubles), numpy(pair.interactions), numpy(pair.pairs), numpy(pair.both_changed),
                         np.argwhere(batch.filled))
        if not all(np.isfinite(array).all() for array in (*individual.values(), *vars(pairs).values())):
            raise FloatingPointError("Nonfinite native credit supervision")
        return individual, pairs

    def fit_references(self, individual, pairs):
        masks = pair_masks(pairs)
        targets = pairs.interactions.reshape(len(pairs.active), -1)
        mean = decision_mean(individual["advantage"], individual["active"])
        constants = {name: decision_mean(targets, mask) for name, mask in masks.items()}
        overall = constants["all"] if constants["all"] is not None else 0.0
        return {"individual": mean if mean is not None else 0.0,
                "pairs": {name: overall if value is None else value for name, value in constants.items()}}

    def credit_report(self, individual, pairs, output, references):
        if references is None:
            references = {"individual": 0.0, "pairs": dict.fromkeys(pair_masks(pairs), 0.0)}
            source = "zero_before_training"
        else:
            source = "training_labels"
        advantage, interaction, attention = numpy(output.advantage), numpy(output.interactions), numpy(output.attention)
        if not all(np.isfinite(array).all() for array in (advantage, interaction, attention, numpy(output.total))):
            raise FloatingPointError("Nonfinite relational prediction")
        return {"constant_reference_source": source,
                "individual": prediction_metrics(SimpleNamespace(**individual), advantage, references["individual"], self.joint.sign_threshold),
                "pairs": pair_metrics(pairs, interaction, references["pairs"], self.joint.sign_threshold),
                "attention": attention_metrics(pairs, attention, interaction),
                "counterfactual_checks": target_diagnostics(pairs), "value_correction": correction_metrics(output)}

    def critic_objective(self, batch, teacher):
        inputs, output, losses = self.loss_terms(batch, teacher)
        weights = {"td": 1.0, "individual": self.joint.lambda_c, "relational": self.joint.lambda_r}
        total = losses["td"] + weights["individual"] * losses["individual"] + weights["relational"] * losses["relational"]
        if not all(torch.isfinite(loss) for loss in (*losses.values(), total)):
            raise FloatingPointError("Nonfinite joint critic loss")
        gradients = gradient_report(self.critic, losses, weights)
        individual, pairs = self.label_data(batch, inputs, output, teacher)
        self.references = self.fit_references(individual, pairs)
        report = self.credit_report(individual, pairs, output, self.references)
        evaluations = {"actual": len(inputs.actions), "single_replacements": int(teacher.counterfactuals.legal.sum() - inputs.active.sum()),
                       "double_replacements": int(teacher.pair_credit.both_changed.triu(1).sum()), "bootstrap": int(batch.bootstrap_allowed.sum())}
        metrics = {"critic_loss": total.detach().item(), "contribution_loss": losses["individual"].detach().item(),
                   "relational_loss": losses["relational"].detach().item(), "weighted_losses": {name: loss.detach().item() * weights[name] for name, loss in losses.items()},
                   "loss_weights": {**weights, "alignment": 0.0}, "critic_gradients_by_loss": gradients,
                   "relational_credit": report, "target_critic_evaluations": {**evaluations, "total": sum(evaluations.values())}}
        arrays = {"base_q_before_update": numpy(output.base), "correction_before_update": numpy(output.correction),
                  "contributions": numpy(output.contributions), "relational_context": numpy(output.context),
                  "attention": numpy(output.attention), "predicted_advantage": numpy(output.advantage),
                  "predicted_interactions": numpy(output.interactions), "pair_replacements": pairs.replacements,
                  "pair_single_q": pairs.singles, "pair_double_q": pairs.doubles, "pair_target": pairs.interactions,
                  "pair_mask": pairs.pairs, "pair_both_changed": pairs.both_changed}
        return CriticObjective(output.total, losses["td"], total, metrics, arrays)

    def update(self, batch, *, behavior_logs=None):
        start = perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        metrics, arrays = super().update(batch, behavior_logs=behavior_logs)
        if any(p.grad is not None or p.requires_grad for p in self.target.parameters()):
            raise RuntimeError("Joint target must remain frozen and gradient-free")
        metrics["target_grad_count"] = 0
        metrics["joint_update_seconds"] = perf_counter() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        metrics["process_peak_rss_bytes"] = int(rss if sys.platform == "darwin" else rss * 1024)
        metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None
        return metrics, arrays

    @torch.no_grad()
    def evaluate_batch(self, batch):
        actor = self.actors.replay(batch, include_terminal_frames=False)
        # Evaluation must never advance a training RNG.
        cached = self.teacher(batch, actor.probabilities, generator=torch.Generator().manual_seed(611),
                              pair_generator=torch.Generator().manual_seed(612))
        inputs, output = self.online_components(batch)
        individual, pairs = self.label_data(batch, inputs, output, cached)
        current = self.credit_report(individual, pairs, output, self.references)
        if self.fixed_batch is None:
            self.fixed_batch = batch
            self.fixed_individual = individual
            self.fixed_pairs = pairs
            self.fixed_references = deepcopy(self.references)
            fixed_output = output
        else:
            _, fixed_output = self.online_components(self.fixed_batch)
        fixed = self.credit_report(self.fixed_individual, self.fixed_pairs, fixed_output, self.fixed_references)
        return numpy(output.total), {**self._credit_metrics(batch, actor, cached.counterfactuals),
                                     "relational_credit": current, "fixed_diagnostic": fixed}

    def save_diagnostic_artifacts(self, output):
        if self.fixed_batch is not None and not (output / "fixed_diagnostic_batch.npz").exists():
            self.fixed_batch.save(output / "fixed_diagnostic_batch.npz")
            np.savez_compressed(output / "fixed_diagnostic_targets.npz", **vars(self.fixed_pairs),
                                advantage=self.fixed_individual["advantage"], legal=self.fixed_individual["legal"])

    def extra_checkpoint(self):
        state = {"pair_rng_state": self.pair_generator.get_state(), "references": self.references}
        if self.fixed_batch is not None:
            state["fixed"] = {"batch": {k: torch.from_numpy(v) for k, v in vars(self.fixed_batch).items()},
                              "individual": {k: torch.from_numpy(v) for k, v in self.fixed_individual.items()},
                              "pairs": {k: torch.from_numpy(v) for k, v in vars(self.fixed_pairs).items()},
                              "references": self.fixed_references}
        return state

    def restore_extra_checkpoint(self, saved):
        self.pair_generator.set_state(saved["pair_rng_state"])
        self.references = saved["references"]
        if "fixed" in saved:
            fixed = saved["fixed"]
            self.fixed_batch = EpisodeBatch(**{k: numpy(v) for k, v in fixed["batch"].items()})
            self.fixed_batch.validate()
            self.fixed_individual = {k: numpy(v) for k, v in fixed["individual"].items()}
            self.fixed_pairs = PairData(**{k: numpy(v) for k, v in fixed["pairs"].items()})
            self.fixed_references = fixed["references"]
