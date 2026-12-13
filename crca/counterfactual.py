"""Policy-weighted individual counterfactuals from a frozen joint critic."""

from dataclasses import dataclass

import torch
from torch import Tensor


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
                               probabilities, available, active, *, chunk_size=4096):
    """Hold state, histories and teammates' actions fixed for each legal replacement.

    The dense value array stores zeros for unavailable actions and inactive slots.
    Critic calls contain only recorded joint actions and legal changed joint actions.
    """
    if chunk_size < 1:
        raise ValueError("Counterfactual chunk size must be positive")
    actual = critic(states, histories, actions, descriptor)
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
        values[rows, agents, choices] = critic(
            states[rows], histories[rows], changed_actions, descriptor[rows],
        )
    baseline = (values * probabilities.masked_fill(~legal, 0)).sum(dim=-1)
    advantages = (actual[:, None] - baseline).masked_fill(~active, 0)
    return Counterfactuals(actual, values, baseline, advantages, legal)
