"""Recurrent centralized scalar critic for the Phase 3 base learner."""

import torch
from torch import nn
from torch.nn import functional as F


class BaseCritic(nn.Module):
    def __init__(self, agents, observation_width, state_width, actions, unit_types,
                 descriptor_width, hidden_width=64, mlp_width=64, *, task_width=0):
        super().__init__()
        self.architecture = dict(
            agents=agents, observation_width=observation_width, state_width=state_width,
            actions=actions, unit_types=unit_types, descriptor_width=descriptor_width,
            hidden_width=hidden_width, mlp_width=mlp_width,
        )
        self.actions = actions
        self.grus = nn.ModuleList([
            nn.GRU(observation_width + actions + unit_types, hidden_width, batch_first=True)
            for _ in range(agents)
        ])
        self.input_width = state_width + agents * (hidden_width + actions) + descriptor_width
        self.value = nn.Sequential(
            nn.Linear(self.input_width, mlp_width), nn.ReLU(),
            nn.Linear(mlp_width, mlp_width), nn.ReLU(),
            nn.Linear(mlp_width, 1),
        )
        if task_width:
            self.architecture["task_width"] = task_width
            self.task_value = nn.Sequential(
                nn.Linear(self.input_width, mlp_width), nn.ReLU(), nn.Linear(mlp_width, task_width),
            )
        else:
            self.task_value = None

    def histories(self, batch, *, include_terminal_frames=False):
        """Encode local histories independently from zero state on each sequence."""
        weight = self.grus[0].weight_ih_l0

        def floats(values):
            return torch.as_tensor(values, dtype=weight.dtype, device=weight.device)

        observation = floats(batch.observations)
        previous = floats(batch.previous_actions())
        types = floats(batch.unit_types)[:, None].expand(-1, observation.shape[1], -1, -1)
        alive = torch.as_tensor(batch.history_frames(include_terminal_frames)[..., None]
                                & batch.alive, device=weight.device)
        inputs = torch.cat((observation, previous, types), dim=-1).masked_fill(~alive[..., None], 0)
        rows = [gru(inputs[:, :, i])[0] for i, gru in enumerate(self.grus)]
        return torch.stack(rows, dim=2).masked_fill(~alive[..., None], 0)

    def _value_inputs(self, states, histories, actions, descriptor):
        joint_one_hot = F.one_hot(actions, num_classes=self.actions).to(states.dtype)
        return torch.cat(
            (states, histories.flatten(-2), joint_one_hot.flatten(-2), descriptor), dim=-1,
        )

    def forward(self, states, histories, actions, descriptor):
        return self.value(self._value_inputs(states, histories, actions, descriptor)).squeeze(-1)

    def all_values(self, states, histories, actions, descriptor):
        inputs = self._value_inputs(states, histories, actions, descriptor)
        return torch.cat((self.value(inputs), self.task_value(inputs)), dim=-1)
