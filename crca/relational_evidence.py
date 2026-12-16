"""Track observable damage and healing evidence for the Terran reward probes."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite

from .t1_probe import HP_TOLERANCE
from .t4_probe import HEAL_ABILITY, read_healing_score


@dataclass(frozen=True)
class UnitSample:
    hp: float | None
    cooldown: float | None
    target: str | None
    heal_target: str | None


@dataclass(frozen=True)
class CombatSample:
    loop: int
    units: dict[str, UnitSample]
    deaths: frozenset[str]
    damage: float | None
    healing: float | None


def capture(response):
    """Copy scalars before SMACv2 can mutate its previous observation on death."""
    obs = response.observation
    units = {}
    for unit in obs.raw_data.units:
        order = unit.orders[0] if unit.orders else None
        target = str(order.target_unit_tag) if order and order.HasField("target_unit_tag") else None
        units[str(unit.tag)] = UnitSample(
            float(unit.health) if unit.HasField("health") else None,
            float(unit.weapon_cooldown) if unit.HasField("weapon_cooldown") else None,
            target if order and order.ability_id in (23, 3674) else None,
            target if order and order.ability_id == HEAL_ABILITY else None,
        )
    damage = None
    if obs.HasField("score") and obs.score.HasField("score_details"):
        value = obs.score.score_details.total_damage_dealt.life
        if isfinite(value) and value >= 0:
            damage = float(value)
    return CombatSample(obs.game_loop, units, frozenset(map(str, obs.raw_data.event.dead_units)),
                        damage, read_healing_score(response).life)


def counter_delta(before, after):
    if before is None or after is None or after < before:
        return None
    return after - before


@dataclass(frozen=True)
class Shot:
    source: str
    target: str | None
    loop: int


class DamageTracker:
    """Match observed HP loss against outstanding shots, including earlier decisions."""

    def __init__(self, attackers, enemies, shot_window):
        self.attackers = tuple(attackers)
        self.enemies = frozenset(enemies)
        self.shot_window = shot_window
        self.pending = []
        self.unobserved = {}
        self.dead = set()

    def measure(self, frames):
        hits, shots = [], []
        self.dead.update(frames[0].deaths)
        for before, after in pairwise(frames):
            if before.loop >= after.loop:
                continue
            losses = {}
            for tag in self.enemies - self.dead:
                old = before.units.get(tag)
                new = after.units.get(tag)
                hp = 0.0 if tag in after.deaths else new.hp if new else None
                if old and old.hp is not None and hp is not None and old.hp > hp:
                    losses[tag] = (old.hp, hp)

            self.pending = [shot for shot in self.pending if after.loop - shot.loop <= self.shot_window
                            and shot.target not in self.dead]
            self.unobserved = {tag: loop for tag, loop in self.unobserved.items()
                               if after.loop - loop <= self.shot_window}
            for tag in self.attackers:
                if tag in self.dead:
                    continue
                old, new = before.units.get(tag), after.units.get(tag)
                if (after.loop != before.loop + 1 or not old or not new
                    or old.cooldown is None or new.cooldown is None):
                    self.unobserved[tag] = after.loop
                elif new.cooldown > old.cooldown + 1e-6:
                    targets = {unit.target for unit in (old, new) if unit.target in self.enemies}
                    shot = Shot(tag, next(iter(targets)) if len(targets) == 1 else None, after.loop)
                    self.pending.append(shot)
                    shots.append(vars(shot))

            matching = {target: [shot for shot in self.pending if shot.target in (None, target)]
                        for target in losses}
            uses = Counter(shot for candidates in matching.values() for shot in candidates)
            for target, (hp_before, hp_after) in sorted(losses.items()):
                candidates = matching[target]
                sources = {shot.source for shot in candidates} | self.unobserved.keys()
                unique = (len(candidates) == 1 and uses[candidates[0]] == 1
                          and len(sources) == 1 and after.loop == before.loop + 1)
                shot = candidates[0] if unique else None
                if shot is not None:
                    self.pending.remove(shot)
                hits.append({
                    "target": target, "hp": hp_before - hp_after, "loop": after.loop,
                    "target_hp_before": hp_before, "target_hp_after": hp_after,
                    "source": shot.source if shot else None,
                    "fired_loop": shot.loop if shot else None,
                    "candidates": sorted(sources or self.attackers),
                })
            self.dead.update(after.deaths)
            self.dead.update(tag for tag, unit in after.units.items() if unit.hp == 0)

        score = counter_delta(frames[0].damage, frames[-1].damage)
        loss = sum(hit["hp"] for hit in hits)
        complete = all(after.loop == before.loop + 1 for before, after in pairwise(frames))
        reconciled = complete and score is not None and abs(score - loss) <= HP_TOLERANCE
        return {"hits": hits, "shots": shots, "team_damage_hp": score, "observed_hp_loss": loss,
                "reconciled": reconciled, "game_loops_complete": complete}


def measure_healing(frames, healers, combat, commands):
    amount = counter_delta(frames[0].healing, frames[-1].healing)
    if amount is None or frames[-1].loop <= frames[0].loop:
        return {"status": "counter_unavailable", "hp": None, "pair": None}
    if amount <= 1e-6:
        return {"status": "verified_zero", "hp": 0.0, "pair": None}

    possible = {tag for tag in healers if tag in frames[0].units and tag not in frames[0].deaths}
    targets = set(commands.values())
    for frame in frames:
        targets.update(frame.units[tag].heal_target for tag in possible if tag in frame.units)
    targets.discard(None)
    result = {"status": "heal_pair_unresolved", "hp": amount, "pair": None,
              "possible_healers": sorted(possible), "observed_targets": sorted(targets)}
    if len(possible) != 1 or len(targets) != 1:
        return result
    target = next(iter(targets))
    if target not in combat:
        return result

    gains = Counter()
    for before, after in pairwise(frames):
        if after.loop != before.loop + 1:
            return result
        for tag in combat:
            old, new = before.units.get(tag), after.units.get(tag)
            if old and new and old.hp is not None and new.hp is not None and new.hp > old.hp:
                gains[tag] += new.hp - old.hp
    result["recipient_observed_gain_hp"] = gains[target]
    if gains[target] > 0 and abs(gains[target] - amount) <= HP_TOLERANCE and len(gains) == 1:
        result.update(status="verified_pair", pair=[next(iter(possible)), target])
    return result
