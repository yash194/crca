"""Run recurrent actors through the shared episode collector."""

import numpy as np
import torch
from torch.nn import functional as F


class ActorRolloutPolicy:
    """Store the recurrent state and selected log probabilities for one episode."""

    def __init__(self, actors, *, seed, greedy=False):
        self.actors = actors
        self.greedy = greedy
        device = next(actors.parameters()).device
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def reset(self, unit_types, descriptor):
        self.hidden = self.actors.initial_hidden(1)
        self.previous_actions = self.hidden.new_zeros(1, self.actors.agents, self.actors.actions)
        self.unit_types = self.hidden.new_tensor(unit_types).unsqueeze(0)
        self.descriptor = self.hidden.new_tensor(descriptor).unsqueeze(0)
        self.selected_log_probabilities = []
        self.probabilities = []

    @torch.no_grad()
    def act(self, observations, available_actions, alive):
        result = self.actors(
            self.hidden.new_tensor(observations).unsqueeze(0), self.previous_actions,
            self.unit_types, self.descriptor,
            torch.tensor(available_actions, dtype=torch.bool, device=self.hidden.device).unsqueeze(0),
            torch.tensor(alive, dtype=torch.bool, device=self.hidden.device).unsqueeze(0),
            self.hidden,
        )
        probabilities = result.probabilities[0]
        if self.greedy:
            actions = probabilities.argmax(dim=-1)  # ties choose the lowest action ID
        else:
            actions = torch.multinomial(probabilities, 1, generator=self.generator).squeeze(-1)
        selected = result.log_probabilities[0].gather(-1, actions[:, None]).squeeze(-1)
        self.hidden = result.hidden
        self.previous_actions = F.one_hot(actions, num_classes=self.actors.actions)[None].to(self.hidden.dtype)
        self.selected_log_probabilities.append(selected.cpu().numpy())
        self.probabilities.append(probabilities.cpu().numpy())
        return actions.cpu().numpy()

    def trace(self):
        return {
            "selected_log_probabilities": np.stack(self.selected_log_probabilities),
            "action_probabilities": np.stack(self.probabilities),
        }
