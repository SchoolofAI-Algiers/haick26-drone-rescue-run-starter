"""Here we let a learned policy fly the existing Environment directly (no waypoint controller).

* PassthroughController  a controller that returns the command a policy gave it
* ControlEnvironment     wraps the Environment so step() accepts {"type": "control", "command": [speed, turn(, climb)]}
* make_control_env       builds the wrapped environment for a difficulty level
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rescue_run.common.config import SimulationConfig
from rescue_run.env.environment import Environment, RewardConfig

AUTO_DECISION_INTERVAL = 0.1      # seconds between policy decisions 
CRUISE_ALTITUDE = 5.0             # metres, held automatically unless the policy controls climbing


class PassthroughController:
    def __init__(self, cruise_altitude: float = CRUISE_ALTITUDE, hold_altitude: bool = True) -> None:
        self.cruise = float(cruise_altitude)
        self.hold_altitude = bool(hold_altitude)
        self.reset()

    def reset(self) -> None:
        self.command = np.array([-1.0, 0.0, 0.0])          # brake until a policy says otherwise

    def set_command(self, command: Any) -> None:
        c = np.clip(np.asarray(command, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if c.size < 2:
            raise ValueError("A control command needs at least [speed, turn].")
        self.command = np.array([c[0], c[1], c[2] if c.size > 2 else 0.0])

    def compute_action(
        self,
        state: Any,
        target: Any,
        lidar_readings: Any,
        *,
        lidar_max_range: float | None = None,
    ) -> np.ndarray:
        # The direct-control wrapper does not navigate from LiDAR, but it
        # shares the controller protocol with the obstacle-aware controller,
        # which receives the episode's possibly degraded effective range.
        del target, lidar_readings, lidar_max_range
        if self.hold_altitude:
            climb = float(np.clip((self.cruise - state.z) / 3.0, -1.0, 1.0))
        else:
            climb = float(self.command[2])
        return np.array([self.command[0], self.command[1], climb], dtype=np.float32)


class ControlEnvironment:

    def __init__(self, env: Environment, controller: PassthroughController | None = None) -> None:
        self._env = env
        self._controller = controller or PassthroughController()
        env._waypoint_controller = self._controller         
        self._obs: dict[str, Any] | None = None

    def __getattr__(self, name: str) -> Any: 
        return getattr(self._env, name)

    def reset(self, *args: Any, **kwargs: Any):
        obs, info = self._env.reset(*args, **kwargs)
        self._controller.reset()
        self._obs = obs
        return obs, info

    @staticmethod
    def _task_to_select(obs: dict[str, Any]) -> int | None:
        """Any pending task keeps the Environment in "fly" mode; it does not limit what can be delivered."""
        mission = obs["mission"]
        pending = [t["id"] for t in mission["deliveries"] if t["status"] == "pending"]
        if not pending:
            return None
        current = mission.get("current_target")
        return int(current) if current in pending else int(pending[0])

    def step(self, action: dict[str, Any]):
        if not (isinstance(action, dict) and action.get("type") == "control"):
            raise ValueError('ControlEnvironment only accepts {"type": "control", "command": [speed, turn(, climb)]}.')
        if self._obs is None:
            self._obs = self._env.observe()
        self._controller.set_command(action["command"])
        task_id = self._task_to_select(self._obs)
        env_action = {"type": "hold"} if task_id is None else {"type": "select", "task_id": task_id}
        result = self._env.step(env_action)
        self._obs = result[0]
        return result


def make_control_env(difficulty: str, *, reward_config: RewardConfig | None = None, hold_altitude: bool = True,
                     decision_interval: float = AUTO_DECISION_INTERVAL,
                     max_episode_time: float | None = None) -> ControlEnvironment:
    """The standard environment for a difficulty, flown with direct commands at 10 Hz."""
    horizon = 120.0 if max_episode_time is None else max_episode_time
    config = SimulationConfig(
        difficulty=difficulty,
        agent_decision_interval=decision_interval,
        max_episode_time=horizon,
    )
    env = Environment(config=config, reward_config=reward_config)
    return ControlEnvironment(env, PassthroughController(hold_altitude=hold_altitude))
