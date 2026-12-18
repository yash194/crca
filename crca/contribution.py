"""Original Phase 4 shared contribution representation and signed advantage head."""

import torch
from torch import nn
from torch.nn import functional as F


def contribution_features(histories, actions, unit_types, descriptor, action_width):
    """Construct [critic history, selected action, type, regime] for every slot."""
    regimes = descriptor.unsqueeze(-2).expand(*histories.shape[:-1], descriptor.shape[-1])
    selected = F.one_hot(actions, num_classes=action_width).to(histories.dtype)
    return torch.cat((histories, selected, unit_types, regimes), dim=-1)


class ContributionModel(nn.Module):
    """One shared encoder and one signed prediction head for all agents."""

    def __init__(self, history_width, actions, unit_types, descriptor_width, *, hidden_width=64, latent_width=32):
        super().__init__()
        self.architecture = dict(history_width=history_width, actions=actions, unit_types=unit_types,
                                 descriptor_width=descriptor_width, hidden_width=hidden_width,
                                 latent_width=latent_width)
        self.descriptor_width = descriptor_width
        self.encoder = nn.Sequential(
            nn.Linear(history_width + actions + unit_types + descriptor_width, hidden_width),
            nn.ReLU(), nn.Linear(hidden_width, latent_width),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(latent_width + descriptor_width, hidden_width), nn.ReLU(),
            nn.Linear(hidden_width, 1),
        )

    def encode(self, features, active):
        features = features.masked_fill(~active[..., None], 0)
        return self.encoder(features).masked_fill(~active[..., None], 0)

    def predict_advantage(self, embeddings, descriptor, active):
        descriptor = descriptor.masked_fill(~active[..., None], 0)
        advantages = self.advantage_head(torch.cat((embeddings, descriptor), dim=-1)).squeeze(-1)
        return advantages.masked_fill(~active, 0)

    def forward(self, features, active):
        """Preserve the fixed slot axis and zero inactive embeddings and predictions."""
        embeddings = self.encode(features, active)
        return embeddings, self.predict_advantage(embeddings, features[..., -self.descriptor_width:], active)


def contribution_loss(predictions, advantages, active):
    """Average squared error over living slots, then over valid decision rows."""
    delta = predictions.masked_fill(~active, 0) - advantages.detach().masked_fill(~active, 0)
    per_step = delta.square().sum(-1) / active.sum(-1).clamp_min(1)
    return per_step.mean()
