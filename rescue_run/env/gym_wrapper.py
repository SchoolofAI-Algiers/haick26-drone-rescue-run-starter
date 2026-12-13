"""Gymnasium wrapper for RL participants: ``DroneRescueGymEnv``.
 
The core Environment is mission-level: each decision is SELECT(task) / HOLD /
ABORT, and a shared waypoint controller flies the drone. This wrapper turns
that into a standard fixed-size problem for stable-baselines3 (SAC, TD3, PPO).
 
Observation  flat float32 vector, every entry in [-1, 1] (see ``OBS_DIM``):
             32 LiDAR rays | 14 drone values | time left | 6 task slots x 8.
Action       Box(-1, 1, (6,)): one preference score per task slot. The wrapper
             picks the highest-scoring task that is still pending. Continuous
             scores let SAC and TD3 (continuous-only) and PPO share one interface.
commit=True  (default) the chosen task is kept until it is served, so one RL
             step = one delivery (about 6 steps per episode). commit=False gives
             one RL step per 0.5 s decision, so the policy may switch targets.
Reward       the Environment's own RewardConfig (priority-weighted delivery
             plus time/energy/collision/failure costs) plus a mandatory bonus.
             Terms live in REWARD_W and are provisional, not the official score.
"""

from __future__ import annotations
 
from typing import Any
 
import gymnasium as gym
import numpy as np
from gymnasium import spaces
 
from rescue_run.bench.splits import load_split
from rescue_run.common.config import SimulationConfig
from rescue_run.common.constants import LIDAR_MAX_RANGE, MAP_SIZE, N_RAYS, T_MAX, V_MAX, VZ_MAX
from rescue_run.env.environment import Environment, RewardConfig
 
# layout 
N_TASKS = 6                  # fixed number of task slots (every map has 6 deliveries)
TASK_FEATURES = 8            # dx, dy, dist, priority, mandatory, pending, tension, is_target
DRONE_FEATURES = 14          # pos(3) vel(3) yaw sin/cos(2) battery health damage(4)
OBS_DIM = N_RAYS + DRONE_FEATURES + 1 + N_TASKS * TASK_FEATURES      # 95
 
# normalization scales 
ALT_MAX = 25.0               # DroneConfig.max_altitude (the shared Z_MAX constant says 50)
PRIORITY_MAX = 5.0           # MissionConfig.priority_max
TENSION_MAX = 100.0          # MissionConfig.max_tension
DIAGONAL = MAP_SIZE * 2 ** 0.5
 
# reward terms 
REWARD_W: dict[str, float] = {
    "service_per_priority": 1.0,     # each delivered task: + priority x this
    "mandatory_bonus": 2.0,          # extra for a delivered mandatory task (wrapper-level)
    "time_per_second": 0.02,         # cost per simulated second
    "energy_per_battery": 2.0,       # cost per unit of battery used (0..1)
    "collision": 5.0,                # collision or drone destroyed
    "failure": 5.0,                  # out of bounds or battery depleted
}
 
MAX_COMMIT_STEPS = 1000              # safety cap on env decisions inside one RL step
 
def make_reward_config(weights: dict[str, float] | None = None) -> RewardConfig:
    w = {**REWARD_W, **(weights or {})}
    return RewardConfig(
        service_reward_per_priority=w["service_per_priority"],
        time_cost_per_second=w["time_per_second"],
        energy_cost_per_battery_unit=w["energy_per_battery"],
        collision_penalty=w["collision"],
        failure_penalty=w["failure"],
    )

def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(min(max(x, lo), hi))

def encode_observation(obs: dict[str, Any]) -> np.ndarray:
    """Turn the Environment's nested observation into the flat training vector."""
    drone, mission = obs["drone"], obs["mission"]
    lidar = np.clip(np.asarray(obs["sensors"]["lidar"], dtype=np.float64) / LIDAR_MAX_RANGE, 0.0, 1.0)
 
    x, y, z = drone["position"]
    vx, vy, vz = drone["velocity"]
    yaw = float(drone["yaw"])
    dmg = drone["damage"]
    drone_vec = [
        _clip(x / MAP_SIZE), _clip(y / MAP_SIZE), _clip(z / ALT_MAX),
        _clip(vx / V_MAX), _clip(vy / V_MAX), _clip(vz / VZ_MAX),
        float(np.sin(yaw)), float(np.cos(yaw)),
        _clip(drone["battery"], 0.0, 1.0), _clip(drone["health"], 0.0, 1.0),
        _clip(dmg["front"], 0.0, 1.0), _clip(dmg["side"], 0.0, 1.0),
        _clip(dmg["rear"], 0.0, 1.0), _clip(dmg["body"], 0.0, 1.0),
    ]
 
    tasks = np.zeros((N_TASKS, TASK_FEATURES), dtype=np.float64)
    current = mission.get("current_target")
    for slot, t in enumerate(mission["deliveries"][:N_TASKS]):
        rx, ry = t["relative_position"]
        tasks[slot] = [
            _clip(rx / MAP_SIZE), _clip(ry / MAP_SIZE),
            _clip(np.hypot(rx, ry) / DIAGONAL, 0.0, 1.0),
            _clip(t["priority"] / PRIORITY_MAX, 0.0, 1.0),
            1.0 if t["mandatory"] else 0.0,
            1.0 if t["status"] == "pending" else 0.0,
            _clip(t["tension"] / TENSION_MAX, 0.0, 1.0),
            1.0 if (current is not None and t["id"] == current) else 0.0,
        ]
 
    time_left = _clip(mission["remaining_time"] / T_MAX, 0.0, 1.0)
    vec = np.concatenate([lidar, drone_vec, [time_left], tasks.ravel()])
    return vec.astype(np.float32)

def pending_mask(obs: dict[str, Any]) -> np.ndarray:
    """Boolean mask over the task slots: True where the task is still pending."""
    mask = np.zeros(N_TASKS, dtype=bool)
    for slot, t in enumerate(obs["mission"]["deliveries"][:N_TASKS]):
        mask[slot] = t["status"] == "pending"
    return mask

def pick_task(scores: np.ndarray, obs: dict[str, Any]) -> int | None:
    """Task id with the highest score among pending tasks (None if none pending)."""
    mask = pending_mask(obs)
    if not mask.any():
        return None
    masked = np.where(mask, np.asarray(scores, dtype=np.float64)[:N_TASKS], -np.inf)
    return int(obs["mission"]["deliveries"][int(np.argmax(masked))]["id"])

def current_pending_target(obs: dict[str, Any]) -> int | None:
    """The currently selected task id if it is still pending, else None."""
    mission = obs["mission"]
    cur = mission.get("current_target")
    if cur is not None and any(t["id"] == cur and t["status"] == "pending"
                               for t in mission["deliveries"]):
        return int(cur)
    return None

class DroneRescueGymEnv(gym.Env):
    metadata = {"render_modes": []}
 
    def __init__(self, split: str = "train", difficulty: str | None = None, commit: bool = True, reward_weights: dict[str, float] | None = None) -> None:
        super().__init__()
        self.split, self.difficulty, self.commit = split, difficulty, commit
        self._weights = {**REWARD_W, **(reward_weights or {})}
        self._reward_config = make_reward_config(self._weights)
        self._pool = load_split(split, difficulty=difficulty)
        self._envs: dict[str, Environment] = {}       # one Environment per difficulty
        self._env: Environment | None = None
        self._obs: dict[str, Any] | None = None
        self._map: tuple[int, str] | None = None
 
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (N_TASKS,), np.float32)
 
    #helpers 
    def _env_for(self, difficulty: str) -> Environment:
        if difficulty not in self._envs:
            self._envs[difficulty] = Environment(
                config=SimulationConfig(difficulty=difficulty),
                reward_config=self._reward_config,
            )
        return self._envs[difficulty]
    
    #  gym API 
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Start a new episode.
 
        seed seeds the sampling of maps from the split (reproducible
        training). To force one specific map pass
        options={"map_seed": 9000, "difficulty": "easy"}.
        """
        super().reset(seed=seed)
        options = options or {}

        if "map_seed" in options:
            map_seed, diff = int(options["map_seed"]), str(options["difficulty"])
        else:
            map_seed, diff = self._pool[int(self.np_random.integers(len(self._pool)))]
        self._env = self._env_for(diff)
        self._obs, _ = self._env.reset(seed=map_seed)
        self._map = (map_seed, diff)
        return encode_observation(self._obs), {"map_seed": map_seed, "difficulty": diff}
    
    def step(self, action):
        if self._env is None or self._obs is None:
            raise RuntimeError("Call reset() before step().")
        scores = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        chosen = pick_task(scores, self._obs)
 
        total, terminated, truncated, info = 0.0, False, False, {}
        for _ in range(MAX_COMMIT_STEPS):
            act = {"type": "hold"} if chosen is None else {"type": "select", "task_id": chosen}
            mandatory = {t["id"] for t in self._obs["mission"]["deliveries"] if t["mandatory"]}
            self._obs, reward, terminated, truncated, info = self._env.step(act)
            newly = set(info.get("newly_served_task_ids", ()))
            total += float(reward) + self._weights["mandatory_bonus"] * len(newly & mandatory)
            if terminated or truncated or not self.commit:
                break
            if chosen is None or not any(
                t["id"] == chosen and t["status"] == "pending"
                for t in self._obs["mission"]["deliveries"]
            ):
                break                                   # target served (or failed): decide again
 
        out = {
            "map_seed": self._map[0], "difficulty": self._map[1], "status": info.get("status"),
            "served_task_count": info.get("served_task_count"),
            "mandatory_complete": info.get("mandatory_complete"),
            "elapsed_time": info.get("elapsed_time"),
        }
        return encode_observation(self._obs), float(total), bool(terminated), bool(truncated), out