"""Fixed-slot Terran SMACv2 frames and explicit episode boundaries."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import random

import numpy as np

from .objectives import TERRAN_ROLES
from .smac_runtime import SmacRuntime


class InterruptedEpisode(RuntimeError):
    """The simulator stopped before returning a valid transition."""

    def __init__(self, message, restarts=0):
        super().__init__(message)
        self.restarts = restarts


@dataclass(frozen=True)
class EnvSpec:
    agents: int
    enemies: int
    actions: int
    observation: int
    state: int
    unit_types: int
    episode_limit: int


@dataclass(frozen=True)
class Frame:
    observations: np.ndarray
    state: np.ndarray
    available_actions: np.ndarray
    alive: np.ndarray

    def checksums(self):
        return {
            name: sha256(array.tobytes()).hexdigest()
            for name, array in vars(self).items()
        }


@dataclass(frozen=True)
class Step:
    frame: Frame
    reward: float
    terminated: bool
    truncated: bool
    bootstrap_allowed: bool
    native_timeout: bool
    outcome: str | None
    dead_allies: int
    dead_enemies: int


@contextmanager
def scoped_seeds(python_rng, numpy_rng):
    """Isolate upstream calls that use module-level RNGs."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    random.setstate(python_rng.getstate())
    np.random.set_state(numpy_rng.get_state())
    try:
        yield
    finally:
        python_rng.setstate(random.getstate())
        numpy_rng.set_state(np.random.get_state())
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def seed_distribution(distribution, seed):
    """Seed the private generators in the local team and position distributions."""
    if hasattr(distribution, "rng"):
        distribution.rng = np.random.default_rng(seed.spawn(1)[0])
    for name in ("surrounded_distribution", "reflect_distribution",
                 "pos_generator", "enemy_pos_generator"):
        child = getattr(distribution, name, None)
        if child is not None:
            seed_distribution(child, seed.spawn(1)[0])


def validate_actions(frame, actions):
    actions = np.asarray(actions)
    agents, width = frame.available_actions.shape
    if actions.shape != (agents,) or not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("Expected one integer action per allied slot")
    if ((actions < 0) | (actions >= width)).any():
        raise ValueError("Action index outside the environment action space")
    if not frame.available_actions[np.arange(agents), actions].all():
        raise ValueError("Joint action contains an unavailable action")
    return actions


class TerranEnv:
    """Sequential adapter for the vendored Terran configuration."""

    def __init__(self, env_args, seed, *, runtime=None, wrapper_factory=None,
                 reset_error=()):
        self.env_args = deepcopy(env_args)
        self.seed = int(seed)
        if not 0 <= self.seed < 2**32:
            raise ValueError("SC2 seed must fit in an unsigned 32-bit integer")
        if wrapper_factory is None:
            self.runtime = runtime or SmacRuntime(self.env_args)
            self._factory = self.runtime.wrapper
            from smacv2.env.starcraft2.starcraft2 import CannotResetException
            self._reset_error = (CannotResetException,)
        else:
            self.runtime = runtime
            self._factory = wrapper_factory
            self._reset_error = reset_error
        capability = self.env_args["capability_config"]
        team = capability["team_gen"]
        if team["unit_types"] != list(TERRAN_ROLES):
            raise ValueError("Expected the local Terran unit order")
        self.descriptor = np.asarray(
            [*team["weights"], capability["start_positions"]["p"]], dtype=np.float32,
        )
        self._env = None
        self.frame = None
        self._new_env()

    def _new_env(self):
        args = deepcopy(self.env_args)
        args["seed"] = self.seed
        self._env = self._factory(**args)
        info = self._env.get_env_info()
        self.spec = EnvSpec(
            info["n_agents"], self._env.n_enemies, info["n_actions"],
            info["obs_shape"], info["state_shape"], info["cap_shape"], info["episode_limit"],
        )
        self.target_action_offset = int(self._env.n_actions_no_attack)
        self.obs_features = tuple(self._env.get_obs_feature_names())
        self.state_features = tuple(self._env.get_state_feature_names())
        if (len(self.obs_features), len(self.state_features), self.spec.unit_types) != (
            self.spec.observation, self.spec.state, len(TERRAN_ROLES),
        ):
            raise ValueError("Terran observation, state or capability schema disagrees with get_env_info()")
        self.feature_indices = {
            "timestep": self.state_features.index("timestep"),
            "previous_actions": np.array([
                self.state_features.index(f"ally_last_action_{i}_action_{action}")
                for i in range(self.spec.agents)
                for action in range(self.spec.actions)
            ]),
        }
        self._restart_required = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
        self.frame = None

    def _map_source(self):
        return self.runtime.map_source() if self.runtime else nullcontext()

    def _snapshot(self, observations, state):
        n, a = self.spec.agents, self.spec.actions
        obs = np.array(observations, dtype=np.float32, copy=True)
        global_state = np.array(state, dtype=np.float32, copy=True)
        mask = np.asarray(self._env.get_avail_actions())
        if obs.shape != (n, self.spec.observation) or global_state.shape != (self.spec.state,):
            raise ValueError("Unexpected SMACv2 observation or state shape")
        if mask.shape != (n, a) or not np.isin(mask, (0, 1)).all():
            raise ValueError("Invalid action mask")
        if not np.isfinite(obs).all() or not np.isfinite(global_state).all():
            raise ValueError("Nonfinite environment features")
        mask = mask.astype(bool)
        alive = np.array([self._env.get_unit_by_id(i).health > 0 for i in range(n)])
        if (mask[:, 0] != ~alive).any() or mask[~alive, 1:].any() or not mask[alive, 1].all():
            raise ValueError("SMACv2 alive and action masks disagree")
        for array in (obs, global_state, mask, alive):
            array.setflags(write=False)
        return Frame(obs, global_state, mask, alive)

    def _check_state_history(self, frame, step, actions=None):
        expected = np.zeros((self.spec.agents, self.spec.actions), dtype=np.float32)
        if actions is not None:
            expected[np.arange(self.spec.agents), actions] = 1
        actual = frame.state[self.feature_indices["previous_actions"]]
        if not np.array_equal(actual, expected.ravel()):
            raise ValueError("Native previous-action state does not match recorded actions")
        actual_time = frame.state[self.feature_indices["timestep"]]
        if not np.isclose(actual_time, step / self.spec.episode_limit, atol=1e-7, rtol=0):
            raise ValueError("Native normalized timestep does not match the rollout")

    def make_scenario(self, scenario_seed):
        """Generate a JSON-safe reset configuration using upstream distributions."""
        streams = np.random.SeedSequence(scenario_seed).spawn(3)
        distributions = deepcopy(self._env.env_key_to_distribution_map)
        for distribution, subseed in zip(distributions.values(), streams[0].spawn(len(distributions))):
            seed_distribution(distribution, subseed)
        team_rng = random.Random(int(streams[1].generate_state(1)[0]))
        reset_config = {}
        with scoped_seeds(team_rng, np.random.RandomState(0)):
            for distribution in distributions.values():
                reset_config.update(distribution.generate())
        payload = {
            "scenario_seed": int(scenario_seed),
            "frame_seed": int(streams[2].generate_state(1)[0]),
            "reset_config": reset_config,
        }
        payload = json.loads(json.dumps(payload, default=lambda value: value.tolist()))
        digest = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return {"scenario_id": digest[:16], **payload}

    def reset(self, scenario):
        if self._env is None:
            raise RuntimeError("Cannot reset a closed adapter")
        if self.frame is not None or self._restart_required:
            self._env.close()
            self._new_env()
        self.frame = None
        self._steps = 0
        self._python_rng = random.Random(scenario["frame_seed"])
        self._numpy_rng = np.random.RandomState(scenario["frame_seed"])
        # Call the native reset with an explicit scenario. The wrapper's default
        # reset resamples on failure and can lose the successful retry's return value.
        config = deepcopy(scenario["reset_config"])
        for side in ("ally", "enemy"):
            config[f"{side}_start_positions"]["item"] = np.asarray(
                config[f"{side}_start_positions"]["item"], dtype=np.float64,
            )
        before = int(self._env.force_restarts)
        try:
            with self._map_source(), scoped_seeds(self._python_rng, self._numpy_rng):
                observations, state = self._env.env.reset(config)
        except self._reset_error as error:
            self._restart_required = True
            raise InterruptedEpisode(f"SC2 reset failed: {error}", int(self._env.force_restarts) - before) from error
        if self._env.force_restarts != before:
            self._restart_required = True
            raise InterruptedEpisode("SC2 restarted during reset", int(self._env.force_restarts) - before)
        if len(self._env.agents) != self.spec.agents or len(self._env.enemies) != self.spec.enemies:
            raise ValueError("Reset returned unexpected team sizes")
        frame = self._snapshot(observations, state)
        if not frame.alive.all() or any(unit.health <= 0 for unit in self._env.enemies.values()):
            raise ValueError("Reset returned a dead unit")
        types = np.asarray(self._env.get_capabilities(), dtype=np.float32).reshape(
            self.spec.agents, self.spec.unit_types,
        )
        if not np.isin(types, (0, 1)).all() or not (types.sum(axis=1) == 1).all():
            raise ValueError("Expected one unit type per allied slot")
        self.roles = tuple(TERRAN_ROLES[i] for i in types.argmax(axis=1))
        self.unit_types = types
        self.spawned_positions = {
            side: [[float(unit.pos.x), float(unit.pos.y)] for _, unit in sorted(units.items())]
            for side, units in (("ally", self._env.agents), ("enemy", self._env.enemies))
        }
        self.enemy_roles = tuple(
            TERRAN_ROLES[self._env.get_unit_type_id(unit, False)]
            for _, unit in sorted(self._env.enemies.items())
        )
        self.reward_denominator = (
            float(self._env.max_reward / self._env.reward_scale_rate)
            if self._env.reward_scale else 1.0
        )
        if not np.isfinite(self.reward_denominator) or self.reward_denominator <= 0:
            raise ValueError("Invalid SMACv2 reward scaling denominator")
        self._check_state_history(frame, 0)
        self.frame = frame
        return frame

    @property
    def last_native_reward(self):
        return float(self._env.reward)

    def step(self, actions, *, external_cutoff=False):
        if self.frame is None:
            raise RuntimeError("Reset is required before stepping")
        actions = validate_actions(self.frame, actions)
        timeouts, restarts = self._env.timeouts, self._env.force_restarts
        with self._map_source(), scoped_seeds(self._python_rng, self._numpy_rng):
            reward, done, info = self._env.step(actions.tolist())
            if (done and "battle_won" not in info) or restarts != self._env.force_restarts:
                self.frame = None
                self._restart_required = True
                raise InterruptedEpisode(
                    "SC2 disconnected during a joint action", int(self._env.force_restarts) - restarts,
                )
            frame = self._snapshot(self._env.get_obs(), self._env.get_state())
        self._steps += 1
        self._check_state_history(frame, self._steps, actions)
        native_timeout = self._env.timeouts > timeouts
        continuing_timeout = native_timeout and bool(info.get("episode_limit"))
        terminated = bool(done and not continuing_timeout)
        truncated = bool(continuing_timeout or (external_cutoff and not done))
        outcome = None
        if native_timeout:
            outcome = "timeout"
        elif done:
            outcome = "win" if info["battle_won"] else ("loss" if self._env.defeat_counted else "draw")
        elif truncated:
            outcome = "external_cutoff"
        if not np.isfinite(reward):
            raise ValueError("Nonfinite native reward")
        self.frame = None if terminated or truncated else frame
        self._restart_required = bool(external_cutoff and not done)
        return Step(frame, float(reward), terminated, truncated, not terminated,
                    native_timeout, outcome, int(info["dead_allies"]), int(info["dead_enemies"]))
