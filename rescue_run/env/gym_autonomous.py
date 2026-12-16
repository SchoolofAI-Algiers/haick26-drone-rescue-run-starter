"""Gymnasium environment for an AUTONOMOUS agent: one policy that chooses where to go AND flies.

Observation  32 LiDAR rays | 10 state values (speeds, altitude error, battery, health,
             4 damage zones) | time left | 6 task slots x 8 (direction and distance in the drone's own
             frame, priority, mandatory, pending, urgency; pending tasks nearest first; feature 6 marks the selected target) | previous action
Action       Box(-1, 1, (2,)) = [speed, turn]; altitude is held at 5 m. 
Reward       the Environment's own reward (priority-weighted deliveries, time / energy / collision /
             failure costs) + a bonus for mandatory deliveries + a small "getting closer" shaping term (provisional).
"""

from __future__ import annotations

from rescue_run.common.target_selection import UrgencyTargetSelector
from rescue_run.common.collision_recovery import LidarRecoverySupervisor, record_recovery_events

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rescue_run.bench.splits import load_split
from rescue_run.common.constants import LIDAR_MAX_RANGE, N_RAYS, T_MAX, V_MAX, VZ_MAX
from rescue_run.env.control_env import CRUISE_ALTITUDE, ControlEnvironment, make_control_env
from rescue_run.env.environment import RewardConfig

N_TASKS = 6
TASK_FEATURES = 8
OWN_FEATURES = 10
DIST_FAR = 250.0            # metres, coarse distance scale
DIST_NEAR = 30.0            # metres, fine distance scale
PRIORITY_MAX = 5.0
TENSION_MAX = 100.0

AUTO_REWARD_W: dict[str, float] = {
    "service_per_priority": 2.0,      # each delivered task: + priority x this (Environment reward)
    "mandatory_bonus": 3.0,           # extra for a delivered mandatory task
    "progress": 0.02,                 # per metre gained towards the tracked pending task (shaping)
    "time_per_second": 0.01,
    "energy_per_battery": 2.0,
    "collision": 15.0,
    "failure": 15.0,                  # out of bounds or empty battery
}


def auto_obs_dim(n_actions: int = 2) -> int:
    return N_RAYS + OWN_FEATURES + 1 + N_TASKS * TASK_FEATURES + n_actions


def make_auto_reward_config(weights: dict[str, float] | None = None) -> RewardConfig:
    w = {**AUTO_REWARD_W, **(weights or {})}
    return RewardConfig(
        service_reward_per_priority=w["service_per_priority"],
        time_cost_per_second=w["time_per_second"],
        energy_cost_per_battery_unit=w["energy_per_battery"],
        collision_penalty=w["collision"],
        failure_penalty=w["failure"],
    )


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(min(max(x, lo), hi))


def encode_auto_observation(
    obs: dict[str, Any],
    prev_action: Any,
    cruise_altitude: float = CRUISE_ALTITUDE,
    target_id: int | None = None,
) -> np.ndarray:
    """Environment observation -> flat training vector"""
    drone, mission = obs["drone"], obs["mission"]
    selected_target_id = mission.get("current_target") if target_id is None else target_id
    lidar = np.clip(np.asarray(obs["sensors"]["lidar"], dtype=np.float64) / LIDAR_MAX_RANGE, 0.0, 1.0)

    _, _, z = drone["position"]
    vx, vy, vz = drone["velocity"]
    yaw = float(drone["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    forward, lateral = vx * c + vy * s, -vx * s + vy * c           # velocity in the drone's own frame
    dmg = drone["damage"]
    own = [
        _clip(forward / V_MAX), _clip(lateral / V_MAX), _clip(vz / VZ_MAX), _clip((z - cruise_altitude) / 5.0),
        _clip(drone["battery"], 0.0, 1.0), _clip(drone["health"], 0.0, 1.0),
        _clip(dmg["front"], 0.0, 1.0), _clip(dmg["side"], 0.0, 1.0),
        _clip(dmg["rear"], 0.0, 1.0), _clip(dmg["body"], 0.0, 1.0),
    ]

    rows = []
    for t in mission["deliveries"]:
        if t["status"] != "pending":
            continue
        rx, ry = t["relative_position"]
        bx, by = rx * c + ry * s, -rx * s + ry * c       # target in the drone's own frame
        dist, bearing = math.hypot(rx, ry), math.atan2(by, bx)

        rows.append((dist, [
            math.cos(bearing), math.sin(bearing), min(dist, DIST_FAR) / DIST_FAR, min(dist, DIST_NEAR) / DIST_NEAR,
            _clip(t["priority"] / PRIORITY_MAX, 0.0, 1.0), 1.0 if t["mandatory"] else 0.0,
            1.0 if int(t["id"]) == selected_target_id else 0.0,
            _clip(t["tension"] / TENSION_MAX, 0.0, 1.0),
        ]))
        
    rows.sort(key=lambda r: r[0])    # nearest pending task first
    block = np.zeros((N_TASKS, TASK_FEATURES))
    for i, (_, feats) in enumerate(rows[:N_TASKS]):
        block[i] = feats

    time_left = _clip(mission["remaining_time"] / T_MAX, 0.0, 1.0)
    vec = np.concatenate([lidar, own, [time_left], block.ravel(), np.asarray(prev_action, dtype=np.float64)])
    return np.clip(vec, -1.0, 1.0).astype(np.float32)


class DroneRescueAutoEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, split: str = "train", difficulty: str | None = None, learn_altitude: bool = False,
                 reward_weights: dict[str, float] | None = None, shape_mandatory_first: bool = True) -> None:
        super().__init__()
        self.split, self.difficulty, self.learn_altitude = split, difficulty, bool(learn_altitude)
        self.n_actions = 3 if learn_altitude else 2
        self._w = {**AUTO_REWARD_W, **(reward_weights or {})}
        self._reward_config = make_auto_reward_config(self._w)
        self._shape_mandatory_first = shape_mandatory_first
        self._pool = load_split(split, difficulty=difficulty)
        self._envs: dict[str, ControlEnvironment] = {}
        self._env: ControlEnvironment | None = None
        self._obs: dict[str, Any] | None = None
        self._map: tuple[int, str] | None = None
        self._tracked: int | None = None
        self._target_selector = UrgencyTargetSelector()
        self._recovery_supervisor = LidarRecoverySupervisor()
        self._prev_action = np.zeros(self.n_actions)
        self.observation_space = spaces.Box(-1.0, 1.0, (auto_obs_dim(self.n_actions),), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.n_actions,), np.float32)

    # -- helpers --
    def _env_for(self, difficulty: str) -> ControlEnvironment:
        if difficulty not in self._envs:
            self._envs[difficulty] = make_control_env(
                difficulty, reward_config=self._reward_config, hold_altitude=not self.learn_altitude)
        return self._envs[difficulty]

    @staticmethod
    def _distance(obs: dict[str, Any], task_id: int | None) -> float | None:
        if task_id is None:
            return None
        for t in obs["mission"]["deliveries"]:
            if t["id"] == task_id and t["status"] == "pending":
                return math.hypot(*t["relative_position"])
        return None

    # -- gym API --
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """seed seeds the sampling of maps; force one map with options={"map_seed": 9000, "difficulty": "easy"}."""
        super().reset(seed=seed)
        options = options or {}
        if "map_seed" in options:
            map_seed, diff = int(options["map_seed"]), str(options["difficulty"])
        else:
            map_seed, diff = self._pool[int(self.np_random.integers(len(self._pool)))]
        self._env = self._env_for(diff)
        self._obs, _ = self._env.reset(seed=map_seed)
        self._map = (map_seed, diff)
        self._prev_action = np.zeros(self.n_actions)
        self._target_selector.reset()
        self._recovery_supervisor.reset()
        self._tracked = self._target_selector.select(self._obs)
        return encode_auto_observation(
            self._obs, self._prev_action, target_id=self._tracked
        ), {"map_seed": map_seed, "difficulty": diff}

    def step(self, action):
        if self._env is None or self._obs is None:
            raise RuntimeError("Call reset() before step().")
        policy_action = np.clip(
            np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0
        )[: self.n_actions]
        target_id = self._target_selector.select(self._obs)
        mandatory_ids = {t["id"] for t in self._obs["mission"]["deliveries"] if t["mandatory"]}
        distance_before = self._distance(self._obs, target_id)
        tracked_before = target_id

        control_action = {
            "type": "control", "task_id": target_id, "command": policy_action.tolist()
        }
        control_action = self._recovery_supervisor.apply(self._obs, control_action)
        executed_action = np.asarray(
            control_action["command"], dtype=np.float32
        ).reshape(-1)[: self.n_actions]
        record_recovery_events(self._env, self._recovery_supervisor.drain_events())
        obs, reward, terminated, truncated, info = self._env.step(control_action)

        newly = set(info.get("newly_served_task_ids", ()))
        total = float(reward) + self._w["mandatory_bonus"] * len(newly & mandatory_ids)
        if tracked_before is not None and tracked_before not in newly and distance_before is not None:
            distance_after = self._distance(obs, tracked_before)
            if distance_after is not None:
                total += self._w["progress"] * (distance_before - distance_after)

        self._obs, self._prev_action = obs, executed_action.astype(np.float64)
        self._tracked = self._target_selector.select(obs)
        out = {
            "map_seed": self._map[0], "difficulty": self._map[1], "status": info.get("status"),
            "served_task_count": info.get("served_task_count"),
            "mandatory_complete": info.get("mandatory_complete"), "elapsed_time": info.get("elapsed_time"),
        }
        return encode_auto_observation(obs, self._prev_action, target_id=self._tracked), float(total), bool(terminated), bool(truncated), out