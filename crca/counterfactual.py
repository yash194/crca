"""Policy-weighted individual counterfactuals from a frozen joint critic."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .relation import active_pairs


def _value(critic, states, histories, actions, descriptor, unit_types, active):
    if unit_types is None:
        return critic(states, histories, actions, descriptor)
    return critic(states, histories, actions, descriptor, unit_types=unit_types, active=active)


@dataclass(frozen=True)
class Counterfactuals:
    actual: Tensor
    values: Tensor
    baseline: Tensor
    advantages: Tensor
    legal: Tensor

    @property
    def action_value_spread(self):
        maximum = self.values.masked_fill(~self.legal, -torch.inf).amax(dim=-1)
        minimum = self.values.masked_fill(~self.legal, torch.inf).amin(dim=-1)
        return (maximum - minimum).masked_fill(~self.legal.any(dim=-1), 0)


@torch.no_grad()
def individual_counterfactuals(critic, states, histories, actions, descriptor,
                               probabilities, available, active, *, chunk_size=4096, unit_types=None):
    """Hold state, histories and teammates' actions fixed for each legal replacement.

    The dense value array stores zeros for unavailable actions and inactive slots.
    Critic calls contain only recorded joint actions and legal changed joint actions.
    """
    if chunk_size < 1:
        raise ValueError("Counterfactual chunk size must be positive")
    actual = _value(critic, states, histories, actions, descriptor, unit_types, active)
    legal = available & active.unsqueeze(-1)
    values = actual.new_zeros(available.shape)
    rows, agents = active.nonzero(as_tuple=True)
    values[rows, agents, actions[rows, agents]] = actual[rows]
    alternatives = legal.clone()
    alternatives[rows, agents, actions[rows, agents]] = False
    for replacements in alternatives.nonzero().split(chunk_size):
        if not len(replacements):
            continue
        rows, agents, choices = replacements.unbind(dim=-1)
        changed_actions = actions[rows].clone()
        changed_actions[torch.arange(len(rows), device=rows.device), agents] = choices
        values[rows, agents, choices] = _value(
            critic, states[rows], histories[rows], changed_actions, descriptor[rows],
            None if unit_types is None else unit_types[rows], active[rows],
        )
    baseline = (values * probabilities.masked_fill(~legal, 0)).sum(dim=-1)
    advantages = (actual[:, None] - baseline).masked_fill(~active, 0)
    return Counterfactuals(actual, values, baseline, advantages, legal)


@dataclass(frozen=True)
class PairCounterfactuals:
    actual: Tensor
    singles: Tensor
    doubles: Tensor
    interactions: Tensor
    pairs: Tensor
    both_changed: Tensor


@torch.no_grad()
def pairwise_counterfactuals(critic, states, histories, actions, descriptor,
                            available, active, replacements, *, chunk_size=4096,
                            unit_types=None, individual=None):
    """Four-value signed interactions using one consistent legal replacement per slot.

    Evaluate each changed single slot once and each unordered double once. Unchanged
    replacements reuse the corresponding actual or single value and have exactly zero
    interaction. All pair outputs are symmetric with invalid entries zero.
    """
    if chunk_size < 1:
        raise ValueError("Counterfactual chunk size must be positive")
    if replacements.shape != actions.shape or replacements.dtype != torch.long:
        raise ValueError("Replacements must be integer actions aligned with the recorded joint action")
    if ((replacements < 0) | (replacements >= available.shape[-1])).any():
        raise ValueError("Replacement index is out of bounds")
    if not available.gather(-1, replacements[..., None]).squeeze(-1)[active].all():
        raise ValueError("Every active replacement must be legal")

    changed = active & (replacements != actions)
    if individual is not None:
        # The individual cache was evaluated on this same state/history/action snapshot.
        if not torch.equal(individual.legal, available & active[..., None]):
            raise ValueError("Individual cache does not have the same legal actions")
        actual = individual.actual
        singles = individual.values.gather(-1, replacements[..., None]).squeeze(-1).masked_fill(~active, 0)
    else:
        actual = _value(critic, states, histories, actions, descriptor, unit_types, active)
        singles = actual[:, None].expand_as(actions).clone().masked_fill(~active, 0)
        for indices in changed.nonzero().split(chunk_size):
            if not len(indices):
                continue
            rows, agents = indices.unbind(-1)
            joint = actions[rows].clone()
            joint[torch.arange(len(rows), device=rows.device), agents] = replacements[rows, agents]
            singles[rows, agents] = _value(critic, states[rows], histories[rows], joint, descriptor[rows],
                                            None if unit_types is None else unit_types[rows], active[rows])

    pairs = active_pairs(active)
    both_changed = pairs & changed[..., :, None] & changed[..., None, :]
    doubles = actual.new_zeros(pairs.shape)
    interactions = torch.zeros_like(doubles)

    # If at least one action is unchanged, the double is a cached single (or actual).
    rows, i, j = (pairs & ~both_changed).triu(1).nonzero(as_tuple=True)
    double = torch.where(changed[rows, i], singles[rows, i], singles[rows, j])
    doubles[rows, i, j] = doubles[rows, j, i] = double

    for indices in both_changed.triu(1).nonzero().split(chunk_size):
        if not len(indices):
            continue
        rows, i, j = indices.unbind(-1)
        joint = actions[rows].clone()
        local = torch.arange(len(rows), device=rows.device)
        joint[local, i] = replacements[rows, i]
        joint[local, j] = replacements[rows, j]
        double = _value(critic, states[rows], histories[rows], joint, descriptor[rows],
                        None if unit_types is None else unit_types[rows], active[rows])
        delta = actual[rows] - singles[rows, i] - singles[rows, j] + double
        doubles[rows, i, j] = doubles[rows, j, i] = double
        interactions[rows, i, j] = interactions[rows, j, i] = delta
    return PairCounterfactuals(actual, singles, doubles, interactions, pairs, both_changed)
