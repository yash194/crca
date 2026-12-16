"""The verified Terran task measurements and their participant axes."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .objectives import SUPPORT_ROLE, TERRAN_ROLES
from .relational_probe import damage_for, t2_labels, t3_labels

COMBAT_ROLES = tuple(role for role in TERRAN_ROLES if role != SUPPORT_ROLE)
TASKS = ("T1", "T2", "T3", "T4")


@dataclass(frozen=True)
class TaskConfig:
    t1_damage_ref: float = 20.0
    t2_damage_ref: float = 20.0
    t3_heal_ref: float = 20.0
    t3_damage_ref: float = 20.0
    t4_heal_ref: float = 20.0
    window: int = 3
    shot_window: int = 16
    weights: tuple[float, ...] = (0.1, 0.1, 0.1, 0.1)

    def __post_init__(self):
        refs = (self.t1_damage_ref, self.t2_damage_ref, self.t3_heal_ref, self.t3_damage_ref, self.t4_heal_ref)
        if not all(isfinite(value) and value > 0 for value in refs):
            raise ValueError("Task reference scales must be positive and finite")
        if any(type(size) is not int or size < 1 for size in (self.window, self.shot_window)):
            raise ValueError("Task observation windows must be positive integers")
        if len(self.weights) != len(TASKS) or not all(isfinite(w) and w >= 0 for w in self.weights):
            raise ValueError("Supply four finite nonnegative weights for T1 through T4")
        object.__setattr__(self, "weights", tuple(self.weights))


def task_slices(agents):
    roles = len(COMBAT_ROLES)
    return (slice(agents), slice(agents, agents + roles), slice(agents + roles, agents + 2 * roles),
            slice(agents + 2 * roles, agents + 2 * roles + 1))


def task_channels(agents):
    return [*(f"T1/slot_{i}" for i in range(agents)), *(f"T2/{r}" for r in COMBAT_ROLES),
            *(f"T3/{SUPPORT_ROLE}/{r}" for r in COMBAT_ROLES), "T4"]


def task_participants(alive, role_ids):
    """Return [..., actor slot, value channel] membership from live slots."""
    support = alive & (role_ids == TERRAN_ROLES.index(SUPPORT_ROLE))
    combat = [alive & (role_ids == TERRAN_ROLES.index(role)) for role in COMBAT_ROLES]
    t1 = alive[..., None] & np.eye(alive.shape[-1], dtype=bool)
    t2 = [group & (group.sum(-1, keepdims=True) >= 2) for group in combat]
    t3 = [(support | group) & support.any(-1, keepdims=True) & group.any(-1, keepdims=True)
          for group in combat]
    return np.concatenate((t1, np.stack([*t2, *t3, support], axis=-1)), axis=-1)


def score_counts(scores):
    verified = np.isfinite(scores)
    return {"eligible": int(scores.size), "verified_positive": int((scores[verified] > 0).sum()),
            "verified_zero": int((scores[verified] == 0).sum()), "masked": int((~verified).sum())}


@dataclass(frozen=True)
class TaskTrace:
    rewards: np.ndarray
    eligible: np.ndarray
    details: list[dict]
    summary: dict


def measure_tasks(steps, tags, roles, alive, native_rewards, config, *, gamma, complete):
    """Join verified events after the episode and keep unavailable labels as NaN."""
    agents = len(tags)
    by_tag = dict(zip(tags, roles, strict=True))
    role_ids = np.array([TERRAN_ROLES.index(role) for role in roles])
    eligible = task_participants(alive, role_ids).any(axis=-2)
    rewards = np.full(eligible[:-1].shape, np.nan)
    t1, t2, t3, t4 = task_slices(agents)
    inter_role = defaultdict(list)
    for pair in t3_labels(steps, by_tag, config.window, config.t3_heal_ref, config.t3_damage_ref):
        inter_role[pair["decision"]].append(pair)

    details, pair_scores = [], {"T2": [], "T3": []}
    for index, step in enumerate(steps):
        healing = step["healing"]["hp"]
        support = [tag for tag in step["alive"] if by_tag[tag] == SUPPORT_ROLE]
        individual = {}
        for slot, tag in enumerate(tags):
            if not eligible[index, slot]:
                continue
            is_support = by_tag[tag] == SUPPORT_ROLE
            hp = (healing if healing == 0 or len(support) == 1 else None) if is_support else damage_for(step, tag)
            scale = config.t4_heal_ref if is_support else config.t1_damage_ref
            score = min(hp / scale, 1.0) if hp is not None else None
            if score is not None:
                rewards[index, slot] = score
            individual[tag] = {"hp": hp, "score": score}
        if support and healing is not None:
            rewards[index, t4] = min(healing / config.t4_heal_ref, 1.0)

        same_role = list(t2_labels(step, by_tag, config.t2_damage_ref))
        cross_role = inter_role[index]
        for task, channels, pairs in (("T2", t2, same_role), ("T3", t3, cross_role)):
            for offset, role in enumerate(COMBAT_ROLES):
                scores = [pair["score"] for pair in pairs if pair["roles"][-1] == role]
                pair_scores[task].extend(np.nan if score is None else score for score in scores)
                if scores and all(score is not None for score in scores):
                    rewards[index, channels.start + offset] = np.mean(scores)
        details.append({"decision": index, "game_loop_before": step["game_loop_before"],
                        "game_loop_after": step["game_loop_after"], "T1": individual, "T2": same_role,
                        "T3": cross_role, "T4": {"team_healed_hp": healing,
                                                "score": float(rewards[index, t4.start])
                                                if np.isfinite(rewards[index, t4.start]) else None},
                        "T5": float(native_rewards[index])})

    summary = {}
    discount = gamma ** np.arange(len(steps))
    for task, channels in zip(TASKS, (t1, t2, t3, t4), strict=True):
        applicable = eligible[:-1, channels]
        scores = rewards[:, channels]
        counts = score_counts(scores[applicable])
        groups = applicable.any(axis=0)
        cost = None
        if complete and groups.any() and counts["masked"] == 0:
            discounted = discount @ np.where(applicable, scores, 0)
            cost = -float(discounted[groups].mean())
        summary[task] = {**counts, "discounted_cost": cost}
        if task in pair_scores:
            summary[task]["pair_labels"] = score_counts(np.asarray(pair_scores[task], dtype=float))
    summary["T5"] = {**score_counts(native_rewards), "discounted_cost": (
        -float(discount @ native_rewards) if complete else None
    )}
    # A negative native reward is still a verified T5 label.
    summary["T5"]["verified_negative"] = int((native_rewards < 0).sum())
    return TaskTrace(rewards, eligible, details, summary)
