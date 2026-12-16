"""One on-policy batch update for the base recurrent actor–critic."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch import Tensor, nn

from .counterfactual import Counterfactuals, individual_counterfactuals
from .objectives import SUPPORT_ROLE, TERRAN_ROLES
from .task_rewards import TASKS, score_counts, task_participants, task_slices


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
    task_targets: Tensor | None = None
    task_advantages: Tensor | None = None


@torch.no_grad()
def polyak_update(target, online, tau):
    for frozen, learned in zip(target.parameters(), online.parameters(), strict=True):
        frozen.lerp_(learned, tau)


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
    def __init__(self, actors, critic, config, *, target_seed, tasks=None):
        self.actors = actors
        self.critic = critic
        self.target = deepcopy(critic).requires_grad_(False).eval()
        self.config = config
        self.tasks = tasks
        self.actor_optimizer = torch.optim.Adam(actors.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_lr)
        self.target_generator = torch.Generator(device="cpu").manual_seed(target_seed)
        self.device = next(critic.parameters()).device
        self.dtype = next(critic.parameters()).dtype

    def _tensor(self, values, dtype=None):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    @torch.no_grad()
    def teacher(self, batch, probabilities, *, generator=None):
        """Use the pre-update target history, critic and actor probabilities."""
        rows, steps = self._tensor(batch.filled).nonzero(as_tuple=True)
        states = self._tensor(batch.states, self.dtype)
        descriptors = self._tensor(batch.regime_descriptor, self.dtype)
        actions = self._tensor(batch.actions, torch.long)
        histories = self.target.histories(batch)
        targets = self._tensor(batch.rewards, self.dtype)[rows, steps].clone()
        value_function = self.target
        task_targets = None
        if self.tasks is not None:
            if batch.task_rewards is None:
                raise ValueError("Task training requires measured task rewards and masks")
            task_targets = self._tensor(batch.task_rewards, self.dtype)[rows, steps].nan_to_num(nan=0.0)
            value_function = self.target.all_values
        bootstrap = self._tensor(batch.bootstrap_allowed)[rows, steps]
        next_actions = actions.new_full((len(rows), actions.shape[-1]), -1)
        if bootstrap.any():
            next_rows, next_steps = rows[bootstrap], steps[bootstrap] + 1
            next_prob = probabilities[next_rows, next_steps].detach().cpu()
            next_joint = torch.multinomial(
                next_prob.flatten(0, 1), 1,
                generator=self.target_generator if generator is None else generator,
            ).reshape(next_prob.shape[:-1]).to(self.device)
            next_values = value_function(
                states[next_rows, next_steps], histories[next_rows, next_steps],
                next_joint, descriptors[next_rows],
            )
            if task_targets is not None:
                next_eligible = self._tensor(batch.task_eligible)[next_rows, next_steps]
                task_targets[bootstrap] += self.config.gamma * next_values[:, 1:].masked_fill(~next_eligible, 0)
                next_values = next_values[:, 0]
            targets[bootstrap] += self.config.gamma * next_values
            next_actions[bootstrap] = next_joint
        counterfactuals = individual_counterfactuals(
            value_function, states[rows, steps], histories[rows, steps],
            actions[rows, steps], descriptors[rows], probabilities[rows, steps],
            self._tensor(batch.available_actions)[rows, steps],
            self._tensor(batch.active_transitions)[rows, steps],
            chunk_size=self.config.counterfactual_chunk,
        )
        if task_targets is None:
            return TeacherBatch(targets, counterfactuals, next_actions)
        return TeacherBatch(targets, counterfactuals.channel(0), next_actions, task_targets,
                            counterfactuals.advantages[..., 1:])

    def values(self, batch, *, include_tasks=False):
        rows, steps = self._tensor(batch.filled).nonzero(as_tuple=True)
        histories = self.critic.histories(batch)
        value_function = self.critic.all_values if include_tasks else self.critic
        return value_function(
            self._tensor(batch.states, self.dtype)[rows, steps],
            histories[rows, steps], self._tensor(batch.actions, torch.long)[rows, steps],
            self._tensor(batch.regime_descriptor, self.dtype)[rows],
        )

    def task_losses(self, batch, selected_logs, teacher, online):
        """Fit observed TD targets and give each task's credit to its participants."""
        roles = batch.unit_types.argmax(axis=-1)[:, None]
        participants = task_participants(batch.active_transitions, roles)[batch.filled]
        observations = batch.task_rewards[batch.filled]
        eligible = batch.task_eligible[:, :-1][batch.filled]
        if not np.array_equal(participants.any(axis=1), eligible):
            raise ValueError("Task eligibility disagrees with the rollout's live participants")
        valid = self._tensor(np.isfinite(observations))
        residual = teacher.task_targets - online
        critic_total = online.new_zeros(())
        actor_total = online.new_zeros(())
        metrics = {}
        for task, channels, weight in zip(TASKS, task_slices(batch.actions.shape[-1]),
                                          self.tasks.weights, strict=True):
            observed = valid[:, channels]
            member = participants[:, :, channels]
            actor_valid = observed
            if task == "T1" and self.tasks.weights[3] > 0:
                # A Medivac's direct healing credit reaches its actor through T4.
                non_support = np.broadcast_to(roles != TERRAN_ROLES.index(SUPPORT_ROLE), batch.actions.shape)
                actor_valid = observed & self._tensor(non_support[batch.filled])
            td = 0.5 * residual[:, channels][observed].square().mean() if observed.any() else online.new_zeros(())
            advantage = teacher.task_advantages[:, :, channels].masked_fill(~self._tensor(member), 0)
            pg = -(selected_logs[..., None] * advantage).sum(1)
            pg = pg[actor_valid].mean() if actor_valid.any() else online.new_zeros(())
            critic_total = critic_total + weight * td
            actor_total = actor_total + weight * pg
            metrics[task] = {**score_counts(observations[:, channels][eligible[:, channels]]), "weight": weight,
                             "critic_td_loss": td.detach().item(), "policy_gradient_loss": pg.detach().item(),
                             "actor_labels": int(actor_valid.sum())}
        return critic_total, actor_total, metrics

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
        online = self.values(batch, include_tasks=self.tasks is not None)
        joint_values = online if self.tasks is None else online[:, 0]
        delta = teacher.targets - joint_values
        td_loss = 0.5 * delta.square().mean()
        advantages = torch.zeros_like(actor.selected_log_probabilities)
        advantages[filled] = teacher.counterfactuals.advantages
        actor_loss, pg_loss, entropy_bonus = policy_loss(
            actor.selected_log_probabilities, actor.entropy, advantages,
            filled, self.config.entropy_weight,
        )
        critic_loss = td_loss
        task_metrics = None
        if self.tasks is not None:
            task_td, task_pg, task_metrics = self.task_losses(
                batch, actor.selected_log_probabilities[filled], teacher, online[:, 1:],
            )
            critic_loss = critic_loss + task_td
            actor_loss = actor_loss + task_pg
            task_metrics["T5"] = {"critic_td_loss": td_loss.detach().item(),
                                  "policy_gradient_loss": pg_loss.detach().item(), "weight": 1.0,
                                  "actor_labels": int(active.sum()), **score_counts(batch.rewards[batch.filled]),
                                  "verified_negative": int((batch.rewards[batch.filled] < 0).sum())}
        if not torch.isfinite(teacher.counterfactuals.values).all() or not torch.isfinite(
            torch.stack([critic_loss, actor_loss]),
        ).all():
            raise FloatingPointError("Nonfinite critic values, TD loss or actor loss")
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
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
        }
        if task_metrics is not None:
            metrics.update(critic_loss=critic_loss.detach().item(), task_losses=task_metrics)
            arrays.update(task_rewards=batch.task_rewards[batch.filled],
                          task_eligible=batch.task_eligible[:, :-1][batch.filled],
                          task_valid=np.isfinite(batch.task_rewards[batch.filled]),
                          task_td_target=teacher.task_targets.cpu().numpy(),
                          task_q_before_update=online[:, 1:].detach().cpu().numpy(),
                          task_advantage=teacher.task_advantages.cpu().numpy())
        return metrics, arrays

    @torch.no_grad()
    def evaluate_batch(self, batch):
        actor = self.actors.replay(batch, include_terminal_frames=False)
        rows, steps = self._tensor(batch.filled).nonzero(as_tuple=True)
        histories = self.target.histories(batch)
        credit = individual_counterfactuals(
            self.target, self._tensor(batch.states, self.dtype)[rows, steps],
            histories[rows, steps], self._tensor(batch.actions, torch.long)[rows, steps],
            self._tensor(batch.regime_descriptor, self.dtype)[rows], actor.probabilities[rows, steps],
            self._tensor(batch.available_actions)[rows, steps], actor.active_transitions[rows, steps],
            chunk_size=self.config.counterfactual_chunk,
        )
        return self.values(batch).cpu().numpy(), self._credit_metrics(batch, actor, credit)
