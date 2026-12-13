"""Participant sets for the five concurrent diagnostic objectives."""

from itertools import combinations
from typing import Sequence

TERRAN_ROLES = ("marine", "marauder", "medivac")
SUPPORT_ROLE = "medivac"
OBJECTIVES = {
    "T1": "Individual performance",
    "T2": "Intra-role cooperation",
    "T3": "Inter-role cooperation",
    "T4": "Support contribution",
    "T5": "Collective coordination",
}


def objective_participants(slot_roles: Sequence[str], alive: Sequence[bool] | None = None):
    """Return named groups of slot IDs. Empty groups indicate unavailable tasks."""
    if any(role not in TERRAN_ROLES for role in slot_roles):
        raise ValueError("Unknown Terran role")
    if alive is not None and len(alive) != len(slot_roles):
        raise ValueError("Alive mask and role slots differ in length")
    active = tuple(i for i in range(len(slot_roles)) if alive is None or alive[i])
    groups = {role: tuple(i for i in active if slot_roles[i] == role)
              for role in TERRAN_ROLES}
    present = tuple(role for role in groups if groups[role])
    support = groups[SUPPORT_ROLE]
    return {
        "T1": {str(i): (i,) for i in active},
        "T2": {role: groups[role] for role in present if len(groups[role]) >= 2},
        "T3": {f"{first}/{second}": tuple(sorted(groups[first] + groups[second]))
               for first, second in combinations(present, 2)},
        "T4": {SUPPORT_ROLE: support} if support else {},
        "T5": {"team": active} if active else {},
    }
