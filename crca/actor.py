"""Independent masked recurrent policies for fixed SMACv2 ally slots."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LocalActor(nn.Module):
    """One slot's recurrent memory and action logits."""

    def __init__(self, observation_width, actions, unit_types, descriptor_width,
                 hidden_width=64, mlp_width=64):
        super().__init__()
        self.gru = nn.GRUCell(observation_width + actions + unit_types, hidden_width)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_width + descriptor_width, mlp_width),
            nn.ReLU(),
            nn.Linear(mlp_width, actions),
        )

    def forward(self, observation, previous_action, unit_type, descriptor, hidden):
        local_input = torch.cat((observation, previous_action, unit_type), dim=-1)
        updated_hidden = self.gru(local_input, hidden)
        logits = self.policy_head(torch.cat((updated_hidden, descriptor), dim=-1))
        return logits, updated_hidden


@dataclass(frozen=True)
class ActorStep:
    probabilities: Tensor
    log_probabilities: Tensor
    entropy: Tensor
    hidden: Tensor


@dataclass(frozen=True)
class ActorReplay:
    """Policy distributions have T+1 frames; selected actions and entropy have T steps."""

    probabilities: Tensor
    log_probabilities: Tensor
    selected_log_probabilities: Tensor
    entropy: Tensor
    active_transitions: Tensor


class IndependentActors(nn.Module):
    """Separate parameters and recurrent states per slot, with local inputs only."""

    def __init__(self, agents, observation_width, actions, unit_types, descriptor_width,
                 hidden_width=64, mlp_width=64):
        super().__init__()
        dimensions = (agents, observation_width, actions, unit_types, descriptor_width,
                      hidden_width, mlp_width)
        if min(dimensions) <= 0 or actions < 2:
            raise ValueError("Actor dimensions must be positive and include at least two actions")
        self.agents = agents
        self.actions = actions
        self.hidden_width = hidden_width
        self.architecture = dict(zip((
            "agents", "observation_width", "actions", "unit_types",
            "descriptor_width", "hidden_width", "mlp_width",
        ), dimensions))
        self.actors = nn.ModuleList([
            LocalActor(observation_width, actions, unit_types, descriptor_width, hidden_width, mlp_width)
            for _ in range(agents)
        ])

    def initial_hidden(self, batch_size):
        return self.actors[0].gru.weight_hh.new_zeros(batch_size, self.agents, self.hidden_width)

    def forward(self, observations, previous_actions, unit_types, descriptor,
                available_actions, alive, hidden):
        """Run one decision for tensors indexed by batch and allied slot."""
        if observations.ndim != 3:
            raise ValueError("Actor observations must be [batch, agent, observation]")
        batch = observations.shape[0]
        slots = (batch, self.agents)
        expected = (
            (observations, (*slots, self.architecture["observation_width"])),
            (previous_actions, (*slots, self.actions)),
            (unit_types, (*slots, self.architecture["unit_types"])),
            (descriptor, (batch, self.architecture["descriptor_width"])),
            (available_actions, (*slots, self.actions)),
            (alive, slots),
            (hidden, (*slots, self.hidden_width)),
        )
        if any(tensor.shape != shape for tensor, shape in expected):
            raise ValueError("Actor inputs disagree with the batch or architecture dimensions")
        if available_actions.dtype != torch.bool or alive.dtype != torch.bool:
            raise ValueError("Availability and alive tensors must be boolean")
        if torch.any(alive & (available_actions[..., 0] | ~available_actions[..., 1:].any(dim=-1))):
            raise ValueError("Every living slot needs a legal action and must mask no-op")

        active = alive.unsqueeze(-1)
        # Inactive inputs can be padding. Suppress them before running the GRUs.
        observations = observations.masked_fill(~active, 0)
        previous_actions = previous_actions.masked_fill(~active, 0)
        unit_types = unit_types.masked_fill(~active, 0)
        hidden = hidden.masked_fill(~active, 0)
        logits_by_slot, hidden_by_slot = zip(*(
            actor(observations[:, slot], previous_actions[:, slot], unit_types[:, slot],
                  descriptor, hidden[:, slot])
            for slot, actor in enumerate(self.actors)
        ))
        logits = torch.stack(logits_by_slot, dim=1).masked_fill(~active, 0)
        hidden = torch.stack(hidden_by_slot, dim=1).masked_fill(~active, 0)
        legal = available_actions & active
        legal[..., 0] = ~alive
        log_probabilities = F.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=-1)
        probabilities = log_probabilities.exp()
        finite_logs = log_probabilities.masked_fill(~legal, 0)
        entropy = -(probabilities * finite_logs).sum(dim=-1)
        return ActorStep(probabilities, log_probabilities, entropy, hidden)

    def replay(self, batch, *, include_terminal_frames=True):
        """Unroll a Phase 1 batch from zero hidden states with autograd enabled."""
        weight = self.actors[0].gru.weight_hh

        def as_float(values):
            return torch.as_tensor(values, dtype=weight.dtype, device=weight.device)

        def as_bool(values):
            return torch.as_tensor(values, dtype=torch.bool, device=weight.device)

        observations = as_float(batch.observations)
        previous_actions = as_float(batch.previous_actions())
        unit_types = as_float(batch.unit_types)
        descriptor = as_float(batch.regime_descriptor)
        available = as_bool(batch.available_actions)
        frames = as_bool(batch.history_frames(include_terminal_frames))
        alive = as_bool(batch.alive) & frames.unsqueeze(-1)
        active = as_bool(batch.active_transitions)
        actions = torch.as_tensor(batch.actions, dtype=torch.long, device=weight.device)
        actions = actions.masked_fill(~active, 0)

        hidden = self.initial_hidden(observations.shape[0])
        probabilities, log_probabilities, entropies = [], [], []
        empty_probabilities = observations.new_zeros((alive.shape[0], self.agents, self.actions))
        empty_probabilities[..., 0] = 1
        empty_logs = empty_probabilities.log()
        empty_entropy = observations.new_zeros((alive.shape[0], self.agents))
        for time in range(observations.shape[1]):
            rows = frames[:, time].nonzero(as_tuple=True)[0]
            if not len(rows):
                probabilities.append(empty_probabilities)
                log_probabilities.append(empty_logs)
                entropies.append(empty_entropy)
                continue
            result = self(observations[rows, time], previous_actions[rows, time], unit_types[rows],
                          descriptor[rows], available[rows, time], alive[rows, time], hidden[rows])
            hidden = self.initial_hidden(observations.shape[0]).index_copy(0, rows, result.hidden)
            probabilities.append(empty_probabilities.index_copy(0, rows, result.probabilities))
            log_probabilities.append(empty_logs.index_copy(0, rows, result.log_probabilities))
            entropies.append(empty_entropy.index_copy(0, rows, result.entropy))
        log_probabilities = torch.stack(log_probabilities, dim=1)
        selected = log_probabilities[:, :-1].gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        return ActorReplay(
            torch.stack(probabilities, dim=1),
            log_probabilities,
            selected.masked_fill(~active, 0),
            torch.stack(entropies, dim=1)[:, :-1].masked_fill(~active, 0),
            active,
        )
