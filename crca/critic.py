"""Recurrent centralized base and native relational critics."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .contribution import ContributionModel, contribution_features
from .relation import RelationModel


class BaseCritic(nn.Module):
    def __init__(self, agents, observation_width, state_width, actions, unit_types,
                 descriptor_width, hidden_width=64, mlp_width=64):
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

    def value_inputs(self, states, histories, actions, descriptor):
        joint_one_hot = F.one_hot(actions, num_classes=self.actions).to(states.dtype)
        return torch.cat(
            (states, histories.flatten(-2), joint_one_hot.flatten(-2), descriptor), dim=-1,
        )

    def forward(self, states, histories, actions, descriptor, *, unit_types=None, active=None):
        return self.value(self.value_inputs(states, histories, actions, descriptor)).squeeze(-1)


@dataclass(frozen=True)
class RelationalOutput:
    base: torch.Tensor
    correction: torch.Tensor
    contributions: torch.Tensor
    context: torch.Tensor
    attention: torch.Tensor
    advantage: torch.Tensor | None = None
    interactions: torch.Tensor | None = None

    @property
    def total(self):
        return self.base + self.correction


class RelationalCritic(BaseCritic):
    """Full action-dependent value B(b) + F(b, flatten(C_tilde))."""

    def __init__(self, agents, observation_width, state_width, actions, unit_types,
                 descriptor_width, hidden_width=64, mlp_width=64, *, latent_width=32,
                 query_width=32, auxiliary_width=64, beta=1.0, attention_mode="learned"):
        super().__init__(agents, observation_width, state_width, actions, unit_types,
                         descriptor_width, hidden_width, mlp_width)
        if attention_mode not in ("learned", "uniform"):
            raise ValueError("Attention mode must be learned or uniform")
        self.architecture.update(latent_width=latent_width, query_width=query_width,
                                 auxiliary_width=auxiliary_width, beta=beta, attention_mode=attention_mode)
        self.attention_mode = attention_mode
        self.contribution = ContributionModel(hidden_width, actions, unit_types, descriptor_width,
                                              hidden_width=auxiliary_width, latent_width=latent_width)
        self.relation = RelationModel(latent_width, query_width, auxiliary_width, beta)
        self.correction_input_width = self.input_width + agents * latent_width
        self.correction = nn.Sequential(nn.Linear(self.correction_input_width, mlp_width), nn.ReLU(),
                                        nn.Linear(mlp_width, mlp_width), nn.ReLU(), nn.Linear(mlp_width, 1))
        nn.init.normal_(self.correction[-1].weight, std=1e-4)
        nn.init.zeros_(self.correction[-1].bias)

    def components(self, states, histories, actions, descriptor, *, unit_types, active, auxiliary=False):
        inputs = self.value_inputs(states, histories, actions, descriptor)
        features = contribution_features(histories, actions, unit_types, descriptor, self.actions)
        contributions = self.contribution.encode(features, active)
        context, attention = self.relation.attention(contributions, active, uniform=self.attention_mode == "uniform")
        base = self.value(inputs).squeeze(-1)
        correction = self.correction(torch.cat((inputs, context.flatten(-2)), dim=-1)).squeeze(-1)
        advantage = interactions = None
        if auxiliary:
            advantage = self.contribution.predict_advantage(contributions, features[..., -self.contribution.descriptor_width:], active)
            interactions = self.relation.predict_pairs(context, active)
        return RelationalOutput(base, correction, contributions, context, attention, advantage, interactions)

    def forward(self, states, histories, actions, descriptor, *, unit_types, active):
        return self.components(states, histories, actions, descriptor, unit_types=unit_types, active=active).total

    def remove_auxiliary_heads(self):
        """Target critics only need the modules on the Q-value forward path."""
        self.contribution.advantage_head = None
        self.relation.pair_head = None
