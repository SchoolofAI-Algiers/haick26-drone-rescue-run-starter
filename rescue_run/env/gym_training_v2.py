"""Versioned direct-control Gymnasium API for HAICK26 Rescue Run.

The V2 policy owns both decisions: (1) which pending task to serve, including
HOLD, and (2) the drone's normalized speed, turn and climb commands.

The episode return uses the same five normalized metric definitions as the
official score, with independent training weights and failure gap loaded from
``configs/training_reward_v2.yaml``.  The official evaluator and leaderboard
score are not changed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from rescue_run.bench.splits import load_split
from rescue_run.common.collision_recovery import (
    LidarRecoverySupervisor,
    record_recovery_events,
)
from rescue_run.common.config import DroneConfig, LidarConfig, SimulationConfig
from rescue_run.common.constants import LIDAR_MAX_RANGE, N_RAYS, V_MAX, VZ_MAX
from rescue_run.env.control_env import (
    CRUISE_ALTITUDE,
    ControlEnvironment,
    PassthroughController,
)
from rescue_run.env.environment import Environment, RewardConfig
from rescue_run.env.mission import MissionConfig, TaskStatus
from rescue_run.eval.scoring import (
    DEFAULT_WEIGHTS,
    EpisodeMetrics,
    ScoreConfig,
    score as weighted_score,
)

N_TASKS = 6
OWN_FEATURES = 10
TASK_FEATURES = 11
TASK_CHOICES = N_TASKS + 1  # six stable task slots plus HOLD
CONTROL_FEATURES = 3       # speed, turn, climb
ACTION_DIM = TASK_CHOICES + CONTROL_FEATURES
OBSERVATION_DIM = N_RAYS + OWN_FEATURES + 1 + N_TASKS * TASK_FEATURES + CONTROL_FEATURES
PRIORITY_MAX = 5.0
HARD_FAILURE_STATUSES = {
    "COLLISION",
    "DRONE_DESTROYED",
    "OUT_OF_BOUNDS",
    "BATTERY_DEPLETED",
    "ABORTED",
    "ABORT",
}

_WEIGHT_NAMES = ("coverage", "time", "energy", "distance", "urgency")


def _clip(value: float, lower: float = -1.0, upper: float = 1.0) -> float:
    return float(min(max(float(value), lower), upper))


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Training configuration must be a YAML mapping: {path}")
    return raw


def _make_mission_config(raw: Mapping[str, Any]) -> MissionConfig:
    values = dict(raw.get("mission", {}))
    for key in (
        "initial_tension_range",
        "escalation_rate_range",
        "activation_time_range",
    ):
        if key in values:
            values[key] = tuple(float(value) for value in values[key])
    return MissionConfig(**values)


def _make_simulation_config(raw: Mapping[str, Any], difficulty: str) -> SimulationConfig:
    values = dict(raw.get("simulation", {}))
    drone = DroneConfig(**values.pop("drone", {}))
    lidar = LidarConfig(**values.pop("lidar", {}))
    values["difficulty"] = difficulty
    values["drone"] = drone
    values["lidar"] = lidar
    return SimulationConfig(**values)


def _read_training_weights(raw: Mapping[str, Any]) -> tuple[float, float, float, float, float]:
    """Read independent training weights, ordered like the five score terms."""
    values = raw.get("weights", DEFAULT_WEIGHTS)
    if isinstance(values, Mapping):
        aliases = (
            ("coverage",),
            ("response_time", "time"),
            ("energy",),
            ("distance",),
            ("accumulated_urgency", "urgency"),
        )
        selected: list[float] = []
        for names in aliases:
            key = next((name for name in names if name in values), None)
            if key is None:
                raise ValueError(
                    "training reward weights must define coverage, response_time, "
                    "energy, distance and accumulated_urgency"
                )
            selected.append(float(values[key]))
        weights = tuple(selected)
    else:
        weights = tuple(float(value) for value in values)
    if len(weights) != 5:
        raise ValueError(f"Expected five training reward weights, got {weights}")
    # Reuse ScoreConfig's validation for finite, non-negative weights summing to 1.
    ScoreConfig(w_c=weights[0], w_t=weights[1], w_e=weights[2], w_d=weights[3], w_u=weights[4])
    return weights


def decode_training_v2_action(
    action: Any,
    task_ids: Sequence[int],
    observation: Mapping[str, Any],
) -> tuple[int | None, np.ndarray]:
    """Decode six task preferences + HOLD preference + three flight commands.

    The task preferences are interpreted as masked logits/preferences.  A task
    that is not pending is unavailable.  HOLD is always available.  The final
    three values are clipped to the direct-control command range [-1, 1].
    """
    values = np.asarray(action, dtype=np.float32).reshape(-1)
    if values.size != ACTION_DIM:
        raise ValueError(f"V2 action must have {ACTION_DIM} values, got {values.size}")
    values = np.nan_to_num(values, nan=-1.0, posinf=1.0, neginf=-1.0)
    if len(task_ids) != N_TASKS:
        raise ValueError(f"V2 requires exactly {N_TASKS} task slots, got {len(task_ids)}")

    by_id = {int(item["id"]): item for item in observation["mission"]["deliveries"]}
    preferences = values[:TASK_CHOICES].astype(np.float64, copy=True)
    for slot, task_id in enumerate(task_ids):
        task = by_id.get(int(task_id))
        if task is None or task.get("status") != "pending":
            preferences[slot] = -np.inf
    # HOLD is slot N_TASKS and is never masked.
    selected_slot = int(np.argmax(preferences))
    task_id = int(task_ids[selected_slot]) if selected_slot < N_TASKS else None
    command = np.clip(values[TASK_CHOICES:], -1.0, 1.0).astype(np.float32)
    return task_id, command


def encode_training_v2_observation(
    observation: Mapping[str, Any],
    task_ids: Sequence[int],
    previous_command: Any,
    *,
    horizon: float,
    max_tension: float,
    max_escalation_rate: float | None = None,
    max_speed: float = V_MAX,
    max_vertical_speed: float = VZ_MAX,
    lidar_max_range: float = LIDAR_MAX_RANGE,
    cruise_altitude: float = CRUISE_ALTITUDE,
) -> np.ndarray:
    """Encode the participant observation in stable task-ID order.

    Per-task features: direction cos/sin, coarse/fine distance, priority,
    mandatory, pending, selected, current tension, activation time remaining,
    and escalation rate.  No hidden map geometry is exposed.
    """
    drone = observation["drone"]
    mission = observation["mission"]
    lidar = np.asarray(observation["sensors"]["lidar"], dtype=np.float32).reshape(-1)
    if lidar.size != N_RAYS:
        raise ValueError(f"Expected {N_RAYS} LiDAR rays, received {lidar.size}")
    if max_speed <= 0.0 or max_vertical_speed <= 0.0 or lidar_max_range <= 0.0:
        raise ValueError("Observation normalization scales must be positive")
    lidar = np.clip(lidar / float(lidar_max_range), 0.0, 1.0)

    _, _, z = drone["position"]
    vx, vy, vz = drone["velocity"]
    yaw = float(drone["yaw"])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    forward = vx * cosine + vy * sine
    lateral = -vx * sine + vy * cosine
    damage = drone["damage"]
    own = np.asarray(
        [
            _clip(forward / max_speed),
            _clip(lateral / max_speed),
            _clip(vz / max_vertical_speed),
            _clip((float(z) - cruise_altitude) / 5.0),
            _clip(drone["battery"], 0.0, 1.0),
            _clip(drone["health"], 0.0, 1.0),
            _clip(damage["front"], 0.0, 1.0),
            _clip(damage["side"], 0.0, 1.0),
            _clip(damage["rear"], 0.0, 1.0),
            _clip(damage["body"], 0.0, 1.0),
        ],
        dtype=np.float32,
    )

    current_target = mission.get("current_target")
    elapsed = float(mission.get("elapsed_time", 0.0))
    deliveries = {int(item["id"]): item for item in mission.get("deliveries", ())}
    if max_escalation_rate is None:
        # Normalize from public task data so the inference adapter can recreate
        # exactly the same feature vector without access to private config.
        max_escalation_rate = max(
            (float(item.get("escalation_rate", 0.0)) for item in deliveries.values()),
            default=0.0,
        )
    max_escalation_rate = max(float(max_escalation_rate), 1e-8)
    task_blocks = np.zeros((N_TASKS, TASK_FEATURES), dtype=np.float32)

    for slot, task_id in enumerate(task_ids):
        task = deliveries.get(int(task_id))
        if task is None:
            continue
        relative = task.get("relative_position", (0.0, 0.0))
        rx, ry = float(relative[0]), float(relative[1])
        body_x = rx * cosine + ry * sine
        body_y = -rx * sine + ry * cosine
        distance = math.hypot(rx, ry)
        bearing = math.atan2(body_y, body_x)
        is_pending = task.get("status") == "pending"
        activation_time = float(task.get("activation_time", 0.0))
        escalation_rate = float(task.get("escalation_rate", 0.0))
        task_max_tension = float(task.get("max_tension", max_tension))
        task_blocks[slot] = np.asarray(
            [
                math.cos(bearing),
                math.sin(bearing),
                min(distance, 250.0) / 250.0,
                min(distance, 30.0) / 30.0,
                _clip(float(task.get("priority", 0.0)) / PRIORITY_MAX, 0.0, 1.0),
                1.0 if bool(task.get("mandatory", False)) else 0.0,
                1.0 if is_pending else 0.0,
                1.0 if current_target == int(task_id) else 0.0,
                _clip(float(task.get("tension", 0.0)) / max(task_max_tension, 1e-8), 0.0, 1.0),
                _clip(max(activation_time - elapsed, 0.0) / max(horizon, 1e-8), 0.0, 1.0),
                _clip(escalation_rate / max(max_escalation_rate, 1e-8), 0.0, 1.0),
            ],
            dtype=np.float32,
        )

    time_left = _clip(float(mission.get("remaining_time", horizon)) / max(horizon, 1e-8), 0.0, 1.0)
    previous = np.asarray(previous_command, dtype=np.float32).reshape(-1)
    if previous.size != CONTROL_FEATURES:
        raise ValueError(f"Previous command must have {CONTROL_FEATURES} values")
    vector = np.concatenate(
        [lidar, own, np.asarray([time_left], dtype=np.float32), task_blocks.ravel(), previous]
    )
    if vector.size != OBSERVATION_DIM:
        raise RuntimeError(f"Internal V2 observation size mismatch: {vector.size} != {OBSERVATION_DIM}")
    return np.clip(vector, -1.0, 1.0).astype(np.float32)


class DroneRescueTrainingV2Env(gym.Env):
    """Gymnasium V2 API matching the public direct-control evaluation dynamics.

    Action: ``Box(-1, 1, (10,))``. Slots 0..5 select task IDs in ascending
    stable-ID order, slot 6 selects HOLD, and slots 7..9 are speed/turn/climb.

    Simulation and mission dynamics are read from ``public_eval.yaml``.
    Independent normalized training weights and the failure gap are read from
    ``training_reward_v2.yaml``; neither changes the official ``scoring`` block.
    Native environment reward is configured with
    zero service/time/energy/collision/failure terms and a non-zero normalized
    ``waiting_cost_weight`` for urgency.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        split: str = "train",
        difficulty: str | None = None,
        *,
        config_path: str | Path | None = None,
        reward_config_path: str | Path | None = None,
        reward_scale: float | None = None,
        use_recovery: bool = False,
    ) -> None:
        super().__init__()
        self.split = str(split)
        self.difficulty = difficulty
        self.use_recovery = bool(use_recovery)

        repo_root = Path(__file__).resolve().parents[2]
        self.config_path = Path(config_path) if config_path is not None else repo_root / "configs" / "public_eval.yaml"
        if not self.config_path.is_absolute():
            self.config_path = (repo_root / self.config_path).resolve()
        self.reward_config_path = (
            Path(reward_config_path)
            if reward_config_path is not None
            else repo_root / "configs" / "training_reward_v2.yaml"
        )
        if not self.reward_config_path.is_absolute():
            self.reward_config_path = (repo_root / self.reward_config_path).resolve()
        self._raw_config = _load_yaml(self.config_path)
        self._raw_training_reward = _load_yaml(self.reward_config_path)
        self._mission_config = _make_mission_config(self._raw_config)
        self._weights = _read_training_weights(self._raw_training_reward)
        self._fail_gap = float(self._raw_training_reward.get("fail_gap", 0.25))
        configured_scale = self._raw_training_reward.get("reward_scale", 1.0)
        self.reward_scale = float(configured_scale if reward_scale is None else reward_scale)
        if not math.isfinite(self.reward_scale) or self.reward_scale <= 0.0:
            raise ValueError("reward_scale must be finite and strictly positive")
        if not math.isfinite(self._fail_gap) or not 0.0 < self._fail_gap < 1.0:
            raise ValueError("training reward fail_gap must lie strictly between 0 and 1")
        # Observation normalization derives the scale from public task data.
        self._max_escalation_rate: float | None = None

        self._pool = load_split(self.split, difficulty=self.difficulty)
        if not self._pool:
            raise ValueError(f"No map seeds found for split={self.split!r}, difficulty={self.difficulty!r}")
        self._envs: dict[str, ControlEnvironment] = {}
        self._simulation_configs: dict[str, SimulationConfig] = {}
        self._env: ControlEnvironment | None = None
        self._obs: dict[str, Any] | None = None
        self._map: tuple[int, str] | None = None
        self._task_ids: list[int] = []
        self._score_config: ScoreConfig | None = None
        self._previous_command = np.zeros(CONTROL_FEATURES, dtype=np.float32)
        self._episode_return = 0.0
        self._recovery_supervisor = LidarRecoverySupervisor() if self.use_recovery else None

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(OBSERVATION_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(ACTION_DIM,),
            dtype=np.float32,
        )

    def _env_for(self, difficulty: str) -> ControlEnvironment:
        if difficulty not in self._envs:
            sim_config = _make_simulation_config(self._raw_config, difficulty)
            # The urgency coefficient is finalized after reset, when the exact
            # task count and maximum task tension are known.
            neutral_reward = RewardConfig(
                service_reward_per_priority=0.0,
                time_cost_per_second=0.0,
                energy_cost_per_battery_unit=0.0,
                waiting_cost_weight=0.0,
                collision_penalty=0.0,
                failure_penalty=0.0,
                abort_penalty=0.0,
            )
            core = Environment(
                config=sim_config,
                mission_config=self._mission_config,
                reward_config=neutral_reward,
            )
            self._envs[difficulty] = ControlEnvironment(
                core,
                PassthroughController(hold_altitude=False),
            )
            self._simulation_configs[difficulty] = sim_config
        return self._envs[difficulty]

    def _episode_state(self):
        if self._env is None:
            raise RuntimeError("Call reset() before accessing episode state")
        return self._env._env._episode_state()

    def _score_config_for_episode(self, state: Any) -> ScoreConfig:
        sim = self._simulation_configs[self._map[1]]
        task_values = list(state.tasks.values())
        max_tension = max(
            (float(task.max_tension) for task in task_values),
            default=float(self._mission_config.max_tension),
        )
        return ScoreConfig(
            w_c=self._weights[0],
            w_t=self._weights[1],
            w_e=self._weights[2],
            w_d=self._weights[3],
            w_u=self._weights[4],
            t_ref=float(sim.max_episode_time),
            e_ref=1.0,
            d_ref=float(sim.drone.max_speed) * float(sim.max_episode_time),
            n_tasks=max(1, len(task_values)),
            tau_max=max_tension,
            fail_gap=self._fail_gap,
        )

    def _install_urgency_reward(self) -> None:
        if self._env is None or self._score_config is None:
            raise RuntimeError("Environment and score config must be initialized first")
        self._env._env.reward_config = RewardConfig(
            service_reward_per_priority=0.0,
            time_cost_per_second=0.0,
            energy_cost_per_battery_unit=0.0,
            waiting_cost_weight=(
                self.reward_scale * self._score_config.w_u / self._score_config.u_ref
            ),
            collision_penalty=0.0,
            failure_penalty=0.0,
            abort_penalty=0.0,
        )

    @staticmethod
    def _served(task: Any) -> bool:
        return task.status is TaskStatus.SERVED

    def _coverage_and_mandatory_progress(self, state: Any) -> tuple[float, float]:
        tasks = list(state.tasks.values())
        total_priority = sum(float(task.priority) for task in tasks)
        served_priority = sum(float(task.priority) for task in tasks if self._served(task))
        coverage = float(served_priority / total_priority) if total_priority > 0.0 else 0.0

        mandatory = [task for task in tasks if bool(task.mandatory)]
        if not mandatory:
            return coverage, 1.0
        mandatory_priority = sum(float(task.priority) for task in mandatory)
        if mandatory_priority > 0.0:
            progress = sum(
                float(task.priority) for task in mandatory if self._served(task)
            ) / mandatory_priority
        else:
            progress = sum(1 for task in mandatory if self._served(task)) / len(mandatory)
        return coverage, float(progress)

    def _partial_feasible_cost(self, state: Any) -> float:
        """Accumulated coverage/time/energy/distance score terms, excluding U."""
        cfg = self._score_config
        if cfg is None:
            raise RuntimeError("Score config is not initialized")
        tasks = list(state.tasks.values())
        coverage, _ = self._coverage_and_mandatory_progress(state)
        coverage_cost = cfg.w_c * (1.0 - min(max(coverage, 0.0), 1.0))

        mandatory = [task for task in tasks if bool(task.mandatory)]
        served_mandatory = [task for task in mandatory if self._served(task)]
        if not mandatory:
            partial_response = 0.0
        else:
            total_priority = sum(float(task.priority) for task in mandatory)
            if total_priority > 0.0:
                response_numerator = sum(
                    float(task.priority) * float(task.service_time)
                    for task in served_mandatory
                )
                partial_response = response_numerator / total_priority
            else:
                response_numerator = sum(float(task.service_time) for task in served_mandatory)
                partial_response = response_numerator / len(mandatory)
        time_cost = cfg.w_t * min(max(partial_response / cfg.t_ref, 0.0), 1.0)

        battery = float(state.drone.battery)
        energy_fraction = max(0.0, 1.0 - battery) / cfg.e_ref
        energy_cost = cfg.w_e * min(max(energy_fraction, 0.0), 1.0)

        distance_fraction = max(0.0, float(state.travel_distance_3d)) / cfg.d_ref
        distance_cost = cfg.w_d * min(max(distance_fraction, 0.0), 1.0)
        return float(coverage_cost + time_cost + energy_cost + distance_cost)

    def _episode_metrics(self, state: Any) -> EpisodeMetrics:
        cfg = self._score_config
        if cfg is None:
            raise RuntimeError("Score config is not initialized")
        tasks = list(state.tasks.values())
        coverage, mandatory_progress = self._coverage_and_mandatory_progress(state)
        mandatory = [task for task in tasks if bool(task.mandatory)]
        all_mandatory_served = all(self._served(task) for task in mandatory)
        status = str(state.status).upper()
        feasible = bool(all_mandatory_served and status not in HARD_FAILURE_STATUSES)

        if not mandatory:
            mandatory_mean_response: float | None = 0.0 if feasible else None
        elif feasible:
            priority_sum = sum(float(task.priority) for task in mandatory)
            if priority_sum > 0.0:
                mandatory_mean_response = sum(
                    float(task.priority) * float(task.service_time) for task in mandatory
                ) / priority_sum
            else:
                mandatory_mean_response = sum(
                    float(task.service_time) for task in mandatory
                ) / len(mandatory)
        else:
            mandatory_mean_response = None

        return EpisodeMetrics(
            feasible=feasible,
            cp=float(coverage),
            t_m=mandatory_mean_response,
            e=max(0.0, 1.0 - float(state.drone.battery)),
            d3d=max(0.0, float(state.travel_distance_3d)),
            u=max(
                0.0,
                sum(float(task.accumulated_waiting_cost) for task in tasks),
            ),
            mandatory_progress=float(mandatory_progress),
        )

    def _encode(self) -> np.ndarray:
        if self._obs is None or self._map is None or self._score_config is None:
            raise RuntimeError("Call reset() before encoding an observation")
        sim = self._simulation_configs[self._map[1]]
        return encode_training_v2_observation(
            self._obs,
            self._task_ids,
            self._previous_command,
            horizon=self._score_config.t_ref,
            max_tension=self._score_config.tau_max,
            max_escalation_rate=self._max_escalation_rate,
            max_speed=float(sim.drone.max_speed),
            max_vertical_speed=float(getattr(sim.drone, "max_vertical_speed", VZ_MAX)),
            lidar_max_range=float(getattr(sim.lidar, "max_range", LIDAR_MAX_RANGE)),
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        requested_difficulty = options.get("difficulty", self.difficulty)
        if "map_seed" in options:
            if requested_difficulty is None:
                matching = [diff for _, diff in self._pool]
                requested_difficulty = matching[0]
            map_seed = int(options["map_seed"])
            difficulty = str(requested_difficulty)
        else:
            candidates = self._pool
            if requested_difficulty is not None:
                candidates = [(s, d) for s, d in self._pool if d == requested_difficulty]
            if not candidates:
                raise ValueError(f"No seeds available for difficulty={requested_difficulty!r}")
            map_seed, difficulty = candidates[int(self.np_random.integers(len(candidates)))]

        self._env = self._env_for(str(difficulty))
        self._obs, _ = self._env.reset(seed=int(map_seed))
        self._map = (int(map_seed), str(difficulty))
        state = self._episode_state()
        self._task_ids = sorted(int(task_id) for task_id in state.tasks)
        if len(self._task_ids) != N_TASKS:
            raise ValueError(
                f"V2 policy expects {N_TASKS} tasks per episode; found {len(self._task_ids)} "
                f"for seed={map_seed}, difficulty={difficulty}"
            )
        self._score_config = self._score_config_for_episode(state)
        self._install_urgency_reward()
        self._previous_command = np.zeros(CONTROL_FEATURES, dtype=np.float32)
        self._episode_return = 0.0
        if self._recovery_supervisor is not None:
            self._recovery_supervisor.reset()
        return self._encode(), {
            "map_seed": int(map_seed),
            "difficulty": str(difficulty),
            "task_ids": tuple(self._task_ids),
            "action_schema": {
                "task_preferences": N_TASKS,
                "hold_preference_index": N_TASKS,
                "command_indices": (TASK_CHOICES, TASK_CHOICES + 1, TASK_CHOICES + 2),
            },
            "score_weights": self._weights,
            "waiting_cost_weight": self._env._env.reward_config.waiting_cost_weight,
            "reward_scale": self.reward_scale,
        }

    def step(self, action: Any):
        if self._env is None or self._obs is None or self._score_config is None:
            raise RuntimeError("Call reset() before step().")

        state_before = self._episode_state()
        cost_before = self._partial_feasible_cost(state_before)
        task_id, command = decode_training_v2_action(action, self._task_ids, self._obs)
        control_action: dict[str, Any] = {
            "type": "control",
            "task_id": task_id,
            "command": command.tolist(),
        }
        if self._recovery_supervisor is not None:
            control_action = self._recovery_supervisor.apply(self._obs, control_action)
            record_recovery_events(self._env, self._recovery_supervisor.drain_events())

        executed_command = np.asarray(control_action["command"], dtype=np.float32).reshape(-1)
        obs, environment_reward, terminated, truncated, step_info = self._env.step(control_action)
        self._obs = obs
        self._previous_command = np.clip(executed_command[:CONTROL_FEATURES], -1.0, 1.0)

        state_after = self._episode_state()
        cost_after = self._partial_feasible_cost(state_after)
        # Environment reward contains only the normalized urgency increment.
        reward = float(environment_reward) - self.reward_scale * (cost_after - cost_before)
        self._episode_return += reward

        info = {
            **step_info,
            "map_seed": self._map[0],
            "difficulty": self._map[1],
            "policy_task_id": task_id,
            "executed_command": tuple(float(value) for value in self._previous_command),
            "partial_normalized_cost": float(cost_after),
            "urgency_weight": self._score_config.w_u,
        }

        if terminated or truncated:
            metrics = self._episode_metrics(state_after)
            training_score = float(weighted_score(metrics, self._score_config))
            target_return = -self.reward_scale * training_score
            terminal_correction = target_return - self._episode_return
            reward += terminal_correction
            self._episode_return = target_return
            info.update(
                {
                    "feasible": metrics.feasible,
                    "training_score": training_score,
                    "episode_return_target": target_return,
                    "terminal_reward_correction": float(terminal_correction),
                    "coverage_p": metrics.cp,
                    "mandatory_progress": metrics.mandatory_progress,
                    "mandatory_mean_response": metrics.t_m,
                    "energy_consumed": metrics.e,
                    "distance_3d": metrics.d3d,
                    "urgency_cost": metrics.u,
                    "episode_return": float(self._episode_return),
                    "episode_status": str(state_after.status),
                }
            )

        return self._encode(), float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        for env in self._envs.values():
            close_method = getattr(env._env, "close", None)
            if callable(close_method):
                close_method()
        self._envs.clear()
        self._simulation_configs.clear()
        self._env = None
        self._obs = None
