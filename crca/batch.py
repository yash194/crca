"""Episode padding with one more frame than valid transitions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EpisodeBatch:
    observations: np.ndarray
    states: np.ndarray
    available_actions: np.ndarray
    alive: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    bootstrap_allowed: np.ndarray
    filled: np.ndarray
    unit_types: np.ndarray
    regime_descriptor: np.ndarray
    task_rewards: np.ndarray | None = None
    task_eligible: np.ndarray | None = None

    @classmethod
    def from_episodes(cls, episodes):
        episodes = list(episodes)
        if not episodes or any(episode.length == 0 for episode in episodes):
            raise ValueError("A batch requires at least one nonempty episode")
        template = episodes[0]
        B, T = len(episodes), max(episode.length for episode in episodes)
        N, A = template.frames[0].available_actions.shape
        O = template.frames[0].observations.shape[-1]
        S = template.frames[0].state.shape[0]
        task_trace = template.task_trace
        if any((episode.task_trace is None) != (task_trace is None) for episode in episodes):
            raise ValueError("Task measurements must be present for the entire batch")
        task_width = task_trace.rewards.shape[-1] if task_trace is not None else 0
        batch = cls(
            observations=np.zeros((B, T + 1, N, O), dtype=np.float32),
            states=np.zeros((B, T + 1, S), dtype=np.float32),
            available_actions=np.zeros((B, T + 1, N, A), dtype=bool),
            alive=np.zeros((B, T + 1, N), dtype=bool),
            actions=np.zeros((B, T, N), dtype=np.int64),
            rewards=np.zeros((B, T), dtype=np.float64),
            terminated=np.zeros((B, T), dtype=bool),
            truncated=np.zeros((B, T), dtype=bool),
            bootstrap_allowed=np.zeros((B, T), dtype=bool),
            filled=np.zeros((B, T), dtype=bool),
            unit_types=np.empty((B, *template.unit_types.shape), dtype=np.float32),
            regime_descriptor=np.empty((B, *template.descriptor.shape), dtype=np.float32),
            task_rewards=np.full((B, T, task_width), np.nan) if task_width else None,
            task_eligible=np.zeros((B, T + 1, task_width), dtype=bool) if task_width else None,
        )
        batch.available_actions[..., 0] = True  # safe normalization for unused frames
        for index, episode in enumerate(episodes):
            length = episode.length
            if len(episode.frames) != length + 1 or episode.actions.shape != (length, N):
                raise ValueError("Episode frame and action counts disagree")
            frames = slice(0, length + 1)
            transitions = slice(0, length)
            for field, frame_field in (
                ("observations", "observations"), ("states", "state"),
                ("available_actions", "available_actions"), ("alive", "alive"),
            ):
                values = np.stack([getattr(frame, frame_field) for frame in episode.frames])
                destination = getattr(batch, field)[index, frames]
                if destination.shape != values.shape:
                    raise ValueError(f"Incompatible episode {field} shape")
                destination[:] = values
            for field in ("rewards", "terminated", "truncated", "bootstrap_allowed"):
                values = getattr(episode, field)
                if values.shape != (length,):
                    raise ValueError(f"Incompatible episode {field} shape")
                getattr(batch, field)[index, transitions] = values
            if episode.unit_types.shape != template.unit_types.shape or episode.descriptor.shape != template.descriptor.shape:
                raise ValueError("Incompatible episode unit type or descriptor dimensions")
            batch.actions[index, transitions] = episode.actions
            batch.filled[index, transitions] = True
            batch.unit_types[index] = episode.unit_types
            batch.regime_descriptor[index] = episode.descriptor
            if task_trace is not None:
                batch.task_rewards[index, transitions] = episode.task_trace.rewards
                batch.task_eligible[index, frames] = episode.task_trace.eligible
        batch.validate()
        return batch

    @property
    def filled_frames(self):
        return np.concatenate([self.filled.any(axis=1, keepdims=True), self.filled], axis=1)

    @property
    def active_transitions(self):
        return self.alive[:, :-1] & self.filled[..., None]

    def history_frames(self, include_terminal_frames=False):
        """Frames used for decisions or one-step bootstrap targets."""
        if include_terminal_frames:
            return self.filled_frames
        frames = np.pad(self.filled, ((0, 0), (0, 1)))
        frames[:, 1:] |= self.bootstrap_allowed
        return frames

    def previous_actions(self):
        """Build one-hot previous actions, including the action before each final frame."""
        B, T, N = self.actions.shape
        A = self.available_actions.shape[-1]
        result = np.zeros((B, T + 1, N, A), dtype=np.float32)
        batch, time = np.nonzero(self.filled)
        result[batch[:, None], time[:, None] + 1, np.arange(N), self.actions[batch, time]] = 1
        return result

    def validate(self):
        if self.actions.ndim != 3 or not np.issubdtype(self.actions.dtype, np.integer):
            raise ValueError("Actions must be a [batch, time, agent] integer array")
        batch, time, agents = self.actions.shape
        frames = (batch, time + 1)
        transition_shape = (batch, time)
        if not all((
            self.observations.ndim == 4 and self.observations.shape[:3] == (*frames, agents),
            self.states.ndim == 3 and self.states.shape[:2] == frames,
            self.available_actions.ndim == 4 and self.available_actions.shape[:3] == (*frames, agents),
            self.alive.shape == (*frames, agents),
            self.unit_types.ndim == 3 and self.unit_types.shape[:2] == (batch, agents),
            self.regime_descriptor.ndim == 2 and self.regime_descriptor.shape[0] == batch,
            self.rewards.shape == transition_shape,
        )):
            raise ValueError("Inconsistent batch dimensions")
        for field in ("filled", "terminated", "truncated", "bootstrap_allowed"):
            mask = getattr(self, field)
            if mask.shape != transition_shape or mask.dtype != np.bool_:
                raise ValueError(f"Invalid {field} mask")
        if self.available_actions.dtype != np.bool_ or self.alive.dtype != np.bool_:
            raise ValueError("Action availability and alive masks must be boolean")
        lengths = self.filled.sum(axis=1)
        if (lengths == 0).any() or not np.array_equal(
            self.filled, np.arange(self.filled.shape[1]) < lengths[:, None],
        ):
            raise ValueError("Filled transitions must be nonempty and contiguous")
        ended = self.terminated | self.truncated
        if (self.terminated & self.truncated).any() or not np.array_equal(
            ended, np.arange(ended.shape[1]) == lengths[:, None] - 1,
        ):
            raise ValueError("Every episode must end exactly once at its last transition")
        if not np.array_equal(self.bootstrap_allowed, self.filled & ~self.terminated):
            raise ValueError("Invalid bootstrap flags")
        if not np.isfinite(self.rewards[self.filled]).all():
            raise ValueError("Stored rewards must be finite")
        if (self.task_rewards is None) != (self.task_eligible is None):
            raise ValueError("Task rewards and eligibility must be stored together")
        if self.task_rewards is not None:
            if self.task_rewards.ndim != 3:
                raise ValueError("Task rewards must be [batch, time, participant]")
            width = self.task_rewards.shape[-1]
            if (not width or self.task_rewards.shape != (*transition_shape, width)
                or self.task_eligible.shape != (*frames, width) or self.task_eligible.dtype != np.bool_):
                raise ValueError("Inconsistent task dimensions or eligibility mask")
            observed = np.isfinite(self.task_rewards)
            if (np.isinf(self.task_rewards).any() or (observed & ~self.task_eligible[:, :-1]).any()
                or (self.task_eligible & ~self.filled_frames[..., None]).any()
                or ((self.task_rewards[observed] < 0) | (self.task_rewards[observed] > 1)).any()):
                raise ValueError("Invalid task reward or eligibility on an unavailable frame")
        if not np.isfinite(self.observations[self.filled_frames]).all() or not np.isfinite(
            self.states[self.filled_frames],
        ).all():
            raise ValueError("Stored valid frames must be finite")
        selected = self.actions[self.filled]
        width = self.available_actions.shape[-1]
        if ((selected < 0) | (selected >= width)).any():
            raise ValueError("Stored action index is invalid")
        masks = self.available_actions[:, :-1][self.filled]
        if not np.take_along_axis(masks, selected[..., None], axis=-1).all():
            raise ValueError("Stored action is unavailable")

    def save(self, path):
        np.savez_compressed(Path(path), **{key: value for key, value in vars(self).items() if value is not None})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            batch = cls(**dict(data))
        batch.validate()
        return batch
