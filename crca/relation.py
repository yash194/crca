"""Original Phase 5 directed attention and symmetric signed pair prediction."""

from math import sqrt

import torch
from torch import nn


def active_pairs(active):
    """Ordered mask for distinct living agents, preserving fixed slot indices."""
    diagonal = torch.eye(active.shape[-1], dtype=torch.bool, device=active.device)
    return active[..., :, None] & active[..., None, :] & ~diagonal


class MaskedSelfAttention(nn.Module):
    def __init__(self, latent_width=32, query_width=32, beta=1.0):
        super().__init__()
        self.query = nn.Linear(latent_width, query_width, bias=False)
        self.key = nn.Linear(latent_width, query_width, bias=False)
        self.value = nn.Linear(latent_width, latent_width, bias=False)
        self.scale = sqrt(query_width)
        self.beta = beta

    def forward(self, contributions, active, *, uniform=False):
        contributions = contributions.masked_fill(~active[..., None], 0)
        eligible = active_pairs(active)
        if uniform:
            weights = eligible.to(contributions.dtype) / eligible.sum(-1, keepdim=True).clamp_min(1)
        else:
            scores = self.query(contributions) @ self.key(contributions).transpose(-2, -1) / self.scale
            scores = scores.masked_fill(~eligible, -torch.inf)
            # An isolated agent (or padding) has a zero attention row, without softmax(-inf).
            scores = scores.masked_fill(~eligible.any(-1, keepdim=True), 0)
            weights = torch.softmax(scores, dim=-1).masked_fill(~eligible, 0)
        context = contributions + self.beta * (weights @ self.value(contributions))
        return context.masked_fill(~active[..., None], 0), weights


class RelationModel(nn.Module):
    """Shared projections and one signed prediction head for unordered pairs."""

    def __init__(self, latent_width=32, query_width=32, hidden_width=64, beta=1.0):
        super().__init__()
        self.architecture = dict(latent_width=latent_width, query_width=query_width,
                                 hidden_width=hidden_width, beta=beta)
        self.attention = MaskedSelfAttention(latent_width, query_width, beta)
        self.pair_head = nn.Sequential(nn.Linear(2 * latent_width, hidden_width), nn.ReLU(),
                                       nn.Linear(hidden_width, 1))

    def predict_pairs(self, context, active):
        context = context.masked_fill(~active[..., None], 0)
        slots = context.shape[-2]
        left = context.unsqueeze(-2).expand(*context.shape[:-2], slots, slots, context.shape[-1])
        right = left.transpose(-3, -2)
        ordered = self.pair_head(torch.cat((left, right), dim=-1)).squeeze(-1)
        signed = 0.5 * (ordered + ordered.transpose(-2, -1))
        return signed.masked_fill(~active_pairs(active), 0)

    def forward(self, contributions, active):
        context, weights = self.attention(contributions, active)
        return context, weights, self.predict_pairs(context, active)


def relational_loss(predictions, targets, active):
    """Mean over unordered living pairs, then over real decision rows."""
    pairs = active_pairs(active).triu(diagonal=1)
    delta = predictions.masked_fill(~pairs, 0) - targets.detach().masked_fill(~pairs, 0)
    return (delta.square().sum((-2, -1)) / pairs.sum((-2, -1)).clamp_min(1)).mean()
