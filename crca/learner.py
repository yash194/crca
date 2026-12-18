"""One on-policy batch update for the base recurrent actor–critic."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite

import numpy as np
import torch
from torch import Tensor, nn

from .counterfactual import Counterfactuals, individual_counterfactuals
from .objectives import TERRAN_ROLES


@dataclass(frozen=True)
class LearnerConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 0.0003
    critic_lr: float = 0.001
    entropy_weight: float = 0.01
    max_grad_norm: float = 10.0
    counterfactual_chunk: int = 4096

    def __post_init__(self):
        rates = (self.gamma, self.tau, self.actor_lr, self.critic_lr,
                 self.entropy_weight, self.max_grad_norm)
        if not all(isfinite(rate) for rate in rates):
            raise ValueError("Learning settings must be finite")
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("Discount and target update rate are outside their ranges")
        if min(self.actor_lr, self.critic_lr, self.max_grad_norm) <= 0:
            raise ValueError("Learning rates and gradient limit must be positive")
        if self.entropy_weight < 0 or self.counterfactual_chunk < 1:
            raise ValueError("Invalid entropy weight or counterfactual chunk size")


@dataclass(frozen=True)
class TeacherBatch:
    targets: Tensor
    counterfactuals: Counterfactuals
    next_actions: Tensor


@dataclass(frozen=True)
class DecisionInputs:
    states: Tensor
    histories: Tensor
    actions: Tensor
    descriptor: Tensor
    unit_types: Tensor
    active: Tensor
    available: Tensor

    def values(self, critic):
        return critic(self.states, self.histories, self.actions, self.descriptor,
                      unit_types=self.unit_types, active=self.active)


@dataclass(frozen=True)
class CriticObjective:
    values: Tensor
    td_loss: Tensor
    total_loss: Tensor
    metrics: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)


@torch.no_grad()
def polyak_update(target, online, tau):
    online_parameters = dict(online.named_parameters())
    for name, frozen in target.named_parameters():
        frozen.lerp_(online_parameters[name], tau)


def policy_loss(selected_logs, entropy, advantages, filled, entropy_weight):
    """Sum living slots per step, then average over real environment decisions."""
    policy_gradient = -(selected_logs * advantages.detach()).sum(-1)[filled].mean()
    bonus = entropy.sum(-1)[filled].mean()
    return policy_gradient - entropy_weight * bonus, policy_gradient, bonus


def distribution(values, *, quantiles=False):
    values = values.detach().to(dtype=torch.float64, device="cpu")
    result = {"count": values.numel(), "mean": None, "std": None}
    if values.numel():
        result.update(mean=values.mean().item(), std=values.std(unbiased=False).item())
    if quantiles:
        result.update(
            p05=values.quantile(0.05).item() if values.numel() else None,
            p50=values.quantile(0.50).item() if values.numel() else None,
            p95=values.quantile(0.95).item() if values.numel() else None,
        )
    return result


class BaseLearner:
    def __init__(self, actors, critic, config, *, target_seed):
        self.actors = actors
        self.critic = critic
        self.target = deepcopy(critic).requires_grad_(False).eval()
        self.config = config
        self.actor_optimizer = torch.optim.Adam(actors.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_lr)
        self.target_generator = torch.Generator(device="cpu").manual_seed(target_seed)
        self.device = next(critic.parameters()).device
        self.dtype = next(critic.parameters()).dtype

    def _tensor(self, values, dtype=None):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def decision_inputs(self, batch, histories):
        rows, steps = self._tensor(batch.filled).nonzero(as_tuple=True)
        return DecisionInputs(self._tensor(batch.states, self.dtype)[rows, steps], histories[rows, steps],
                              self._tensor(batch.actions, torch.long)[rows, steps],
                              self._tensor(batch.regime_descriptor, self.dtype)[rows],
                              self._tensor(batch.unit_types, self.dtype)[rows],
                              self._tensor(batch.active_transitions)[rows, steps],
                              self._tensor(batch.available_actions)[rows, steps])

    def individual_credit(self, inputs, probabilities):
        return individual_counterfactuals(
            self.target, inputs.states, inputs.histories, inputs.actions, inputs.descriptor,
            probabilities, inputs.available, inputs.active, chunk_size=self.config.counterfactual_chunk,
            unit_types=inputs.unit_types,
        )

    def extend_teacher(self, cached, inputs, probabilities, pair_generator):
        return cached

    @torch.no_grad()
    def teacher(self, batch, probabilities, *, generator=None, pair_generator=None):
        """Use the pre-update target history, critic and actor probabilities."""
        rows, steps = self._tensor(batch.filled).nonzero(as_tuple=True)
        states = self._tensor(batch.states, self.dtype)
        descriptors = self._tensor(batch.regime_descriptor, self.dtype)
        actions = self._tensor(batch.actions, torch.long)
        histories = self.target.histories(batch)
        targets = self._tensor(batch.rewards, self.dtype)[rows, steps].clone()
        bootstrap = self._tensor(batch.bootstrap_allowed)[rows, steps]
        next_actions = actions.new_full((len(rows), actions.shape[-1]), -1)
        if bootstrap.any():
            next_rows, next_steps = rows[bootstrap], steps[bootstrap] + 1
            next_prob = probabilities[next_rows, next_steps].detach().cpu()
            next_joint = torch.multinomial(
                next_prob.flatten(0, 1), 1,
                generator=self.target_generator if generator is None else generator,
            ).reshape(next_prob.shape[:-1]).to(self.device)
            targets[bootstrap] += self.config.gamma * self.target(
                states[next_rows, next_steps], histories[next_rows, next_steps],
                next_joint, descriptors[next_rows],
                unit_types=self._tensor(batch.unit_types, self.dtype)[next_rows],
                active=self._tensor(batch.alive)[next_rows, next_steps],
            )
            next_actions[bootstrap] = next_joint
        inputs = self.decision_inputs(batch, histories)
        decision_probabilities = probabilities[rows, steps]
        counterfactuals = self.individual_credit(inputs, decision_probabilities)
        cached = TeacherBatch(targets, counterfactuals, next_actions)
        return self.extend_teacher(cached, inputs, decision_probabilities, pair_generator)

    def values(self, batch):
        return self.decision_inputs(batch, self.critic.histories(batch)).values(self.critic)

    def critic_objective(self, batch, teacher):
        values = self.values(batch)
        td_loss = 0.5 * (teacher.targets - values).square().mean()
        return CriticObjective(values, td_loss, td_loss)

    def extra_checkpoint(self):
        return {}

    def restore_extra_checkpoint(self, saved):
        if saved:
            raise ValueError("Unexpected auxiliary state in a base checkpoint")

    def save_diagnostic_artifacts(self, output):
        pass

    def _credit_metrics(self, batch, actor, credit):
        rows, steps = self._tensor(batch.filled).nonzero(as_tuple=True)
        active = actor.active_transitions[rows, steps]
        legal_counts = credit.legal.sum(dim=-1)
        choices = active & (legal_counts >= 2)
        probabilities = actor.probabilities[rows, steps].detach()
        residual = ((credit.values - credit.baseline[..., None]) * probabilities).sum(dim=-1)
        spread = credit.action_value_spread
        entropy = actor.entropy[rows, steps].detach()
        active_count = int(active.sum())
        forced_count = int((active & (legal_counts == 1)).sum())
        roles = self._tensor(batch.unit_types)[rows].argmax(dim=-1)
        return {
            "active_decisions": active_count,
            "forced_decisions": forced_count,
            "forced_fraction": forced_count / active_count if active_count else None,
            "advantage": distribution(credit.advantages[active], quantiles=True),
            "legal_action_value_spread": distribution(spread[choices], quantiles=True),
            "entropy_nats": distribution(entropy[active]),
            "normalized_entropy": distribution(entropy[choices] / legal_counts[choices].log()),
            "counterfactual_changed_actions": int(credit.legal.sum()) - active_count,
            "max_abs_weighted_counterfactual_residual": (
                residual[active].abs().max().item() if active_count else None
            ),
            "role_advantage": {
                role: distribution(credit.advantages[active & (roles == i)], quantiles=True)
                for i, role in enumerate(TERRAN_ROLES)
            },
        }

    def update(self, batch, *, behavior_logs=None):
        batch.validate()
        actor = self.actors.replay(batch, include_terminal_frames=False)
        filled = self._tensor(batch.filled)
        active = actor.active_transitions

        log_error = None
        if behavior_logs is not None:
            recorded = self._tensor(behavior_logs, self.dtype)
            if recorded.shape != actor.selected_log_probabilities.shape:
                raise ValueError("Rollout log probability shape differs from replay")
            error = (recorded - actor.selected_log_probabilities.detach()).abs()[active]
            log_error = error.max().item() if error.numel() else 0.0
            if not isfinite(log_error) or log_error > 1e-5:
                raise ValueError(f"Rollout policy differs from replay by {log_error:g}")
        teacher = self.teacher(batch, actor.probabilities.detach())
        objective = self.critic_objective(batch, teacher)
        joint_values = objective.values
        delta = teacher.targets - joint_values
        td_loss = objective.td_loss
        advantages = torch.zeros_like(actor.selected_log_probabilities)
        advantages[filled] = teacher.counterfactuals.advantages
        actor_loss, pg_loss, entropy_bonus = policy_loss(
            actor.selected_log_probabilities, actor.entropy, advantages,
            filled, self.config.entropy_weight,
        )
        if not torch.isfinite(teacher.counterfactuals.values).all() or not torch.isfinite(
            torch.stack([objective.total_loss, td_loss, actor_loss]),
        ).all():
            raise FloatingPointError("Nonfinite critic values, TD loss or actor loss")
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        objective.total_loss.backward()
        critic_norm = nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
        )
        self.critic_optimizer.step()
        polyak_update(self.target, self.critic, self.config.tau)

        actor_loss.backward()
        actor_norm = nn.utils.clip_grad_norm_(
            self.actors.parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
        )
        self.actor_optimizer.step()
        with torch.no_grad():
            updated = self.actors.replay(batch, include_terminal_frames=False)
            before, after = actor.log_probabilities[:, :-1][active], updated.log_probabilities[:, :-1][active]
            probabilities = actor.probabilities[:, :-1][active]
            valid_logs = torch.isfinite(before)
            log_difference = before.masked_fill(~valid_logs, 0) - after.masked_fill(~valid_logs, 0)
            policy_kl = (probabilities * log_difference).sum(-1).clamp_min(0)
            chosen_shift = (
                updated.selected_log_probabilities[active] - actor.selected_log_probabilities[active]
            ).abs()
            if not torch.isfinite(policy_kl).all() or not torch.isfinite(chosen_shift).all():
                raise FloatingPointError("Nonfinite updated actor probabilities")
        metrics = {
            "td_loss": td_loss.detach().item(),
            "td_rmse": (delta.detach().square().mean().sqrt()).item(),
            "td_residual": distribution(delta),
            "online_q": distribution(joint_values),
            "td_target": distribution(teacher.targets),
            "actor_loss": actor_loss.detach().item(),
            "policy_gradient_loss": pg_loss.detach().item(),
            "entropy_per_environment_step": entropy_bonus.detach().item(),
            "critic_grad_norm_before_clip": critic_norm.item(),
            "actor_grad_norm_before_clip": actor_norm.item(),
            "critic_gradient_clipped": critic_norm.item() > self.config.max_grad_norm,
            "actor_gradient_clipped": actor_norm.item() > self.config.max_grad_norm,
            "policy_kl_before_to_after": distribution(policy_kl),
            "absolute_chosen_log_probability_change": distribution(chosen_shift),
            "max_rollout_replay_log_probability_error": log_error,
            "transitions": int(filled.sum()),
            "terminals": int(batch.terminated.sum()),
            "truncations": int(batch.truncated.sum()),
            "bootstraps": int(batch.bootstrap_allowed.sum()),
            "padding_transitions": batch.filled.size - int(filled.sum()),
            **self._credit_metrics(batch, actor, teacher.counterfactuals),
            **objective.metrics,
        }
        arrays = {
            "batch_row_time": np.argwhere(batch.filled),
            "online_q_before_update": joint_values.detach().cpu().numpy(),
            "td_target": teacher.targets.cpu().numpy(),
            "next_sampled_actions": teacher.next_actions.cpu().numpy(),
            "target_q_actual": teacher.counterfactuals.actual.cpu().numpy(),
            "counterfactual_q": teacher.counterfactuals.values.cpu().numpy(),
            "counterfactual_legal": teacher.counterfactuals.legal.cpu().numpy(),
            "counterfactual_baseline": teacher.counterfactuals.baseline.cpu().numpy(),
            "advantage": teacher.counterfactuals.advantages.cpu().numpy(),
            "actor_probabilities_before": actor.probabilities[:, :-1][filled].detach().cpu().numpy(),
            "actor_probabilities_after": updated.probabilities[:, :-1][filled].cpu().numpy(),
            **objective.arrays,
        }
        return metrics, arrays

    @torch.no_grad()
    def evaluate_batch(self, batch):
        actor = self.actors.replay(batch, include_terminal_frames=False)
        rows, steps = self._tensor(batch.filled).nonzero(as_tuple=True)
        inputs = self.decision_inputs(batch, self.target.histories(batch))
        credit = self.individual_credit(inputs, actor.probabilities[rows, steps])
        return self.values(batch).cpu().numpy(), self._credit_metrics(batch, actor, credit)
