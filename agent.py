"""Dependency-free participant agent for HAICK26 Drone Rescue Run.

Supports both `mission` (`select` / `hold`) and `direct_control`
(`control`) contracts depending on `config["action_mode"]`.
"""

from __future__ import annotations

import math
from typing import Any


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


class Agent:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.version = "starter-v1"
        self.action_mode = str(config.get("action_mode", "direct_control"))
        limits = config.get("drone_limits", {})
        self.max_speed = max(0.1, float(limits.get("max_speed_mps", 12.0)))
        self.cruise_altitude = float(config.get("cruise_altitude_m", 5.0))
        self.target_id: int | None = None
        self._avoid_dir: float = 0.0
        self._last_pos: tuple[float, float] | None = None
        self._stuck_steps: int = 0

    def reset(self) -> None:
        self.target_id = None
        self._avoid_dir = 0.0
        self._last_pos = None
        self._stuck_steps = 0

    def _task_distance(self, task: dict[str, Any]) -> float:
        relative = task.get("relative_position", (0.0, 0.0))
        dx, dy = float(relative[0]), float(relative[1])
        return math.hypot(dx, dy)

    def _choose_target(
        self, pending: list[dict[str, Any]], elapsed: float
    ) -> int:
        def rank(task: dict[str, Any]) -> tuple[float, int, float, float, int]:
            task_id = int(task["id"])
            eta = self._task_distance(task) / self.max_speed
            projected_tension = min(
                float(task.get("max_tension", 100.0)),
                float(task.get("initial_tension", task.get("tension", 0.0)))
                + float(task.get("escalation_rate", 0.0))
                * max(
                    0.0,
                    elapsed + eta - float(task.get("activation_time", 0.0)),
                ),
            )
            return (
                projected_tension,
                int(bool(task.get("mandatory", False))),
                float(task.get("priority", 0.0)),
                -eta,
                -task_id,
            )

        return int(max(pending, key=rank)["id"])

    def _steer_toward(
        self,
        observation: dict[str, Any],
        dx: float,
        dy: float,
        target_altitude: float,
        slow_radius: float = 5.0,
    ) -> list[float]:
        drone = observation["drone"]
        altitude = float(drone["position"][2])
        climb = _clip((target_altitude - altitude) / 2.5)

        dist = math.hypot(dx, dy)
        desired_yaw = math.atan2(dy, dx) if dist > 1e-3 else float(drone["yaw"])
        yaw = float(drone["yaw"])
        error = (desired_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
        turn = _clip(error / (0.6 * math.pi))

        if abs(error) >= math.pi / 2.5:
            speed = 0.15
        else:
            speed = _clip(dist / slow_radius, 0.15, 0.85)

        lidar = observation.get("sensors", {}).get("lidar", [])
        if isinstance(lidar, list) and len(lidar) >= 8:
            count = len(lidar)
            front_ids = [
                i for i in range(count) if min(i, count - i) <= max(1, count // 10)
            ]
            front = min(float(lidar[i]) for i in front_ids)
            if front < 8.0:
                if self.avoid_dir == 0.0:
                    side_count = max(1, count // 6)
                    left = [float(lidar[i % count]) for i in range(1, side_count + 1)]
                    right = [float(lidar[-i % count]) for i in range(1, side_count + 1)]
                    self.avoid_dir = 1.0 if sum(left) >= sum(right) else -1.0
                turn = _clip(turn + 0.55 * self.avoid_dir)
                speed *= _clip(front / 8.0, 0.1, 1.0)
            else:
                self.avoid_dir = 0.0

        return [_clip(speed), _clip(turn), climb]

    def _command(
        self, observation: dict[str, Any], target: dict[str, Any] | None
    ) -> list[float]:
        drone = observation["drone"]
        x, y, altitude = map(float, drone["position"][:3])
        climb = _clip((self.cruise_altitude - altitude) / 2.5)

        if target is None:
            return [-1.0, 0.0, climb]

        if self._last_pos is not None and math.hypot(x - self._last_pos[0], y - self._last_pos[1]) < 0.08:
            self._stuck_steps += 1
        else:
            self._stuck_steps = 0
        self._last_pos = (x, y)

        dx, dy = map(float, target["relative_position"][:2])
        desired_yaw = math.atan2(dy, dx)
        yaw = float(drone["yaw"])
        error = (desired_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi

        # TODO: Replace reactive LiDAR avoidance with a full obstacle-aware path planner.
        lidar = observation.get("sensors", {}).get("lidar", [])
        if hasattr(lidar, "tolist"):
            lidar = lidar.tolist()

        if isinstance(lidar, list) and len(lidar) >= 8:
            count = len(lidar)
            front_cone = max(2, count // 6)
            front_ids = [i for i in range(count) if min(i, count - i) <= front_cone]
            front_min = min(float(lidar[i]) for i in front_ids)

            if self._stuck_steps >= 6:
                if self._avoid_dir == 0.0:
                    self._avoid_dir = 1.0
                return [-0.6, self._avoid_dir, climb]

            if front_min < 10.0:
                if self._avoid_dir == 0.0:
                    half = count // 2
                    left_clear = sum(float(lidar[i]) for i in range(1, half))
                    right_clear = sum(float(lidar[i]) for i in range(half + 1, count))
                    self._avoid_dir = 1.0 if left_clear >= right_clear else -1.0
                turn = _clip(self._avoid_dir * (1.0 if front_min < 5.0 else 0.75))
                speed = -0.35 if front_min < 2.2 else max(0.15, 0.7 * (front_min / 10.0))
                return [speed, turn, climb]

        self._avoid_dir = 0.0
        turn = _clip(error / (math.pi / 3.0))
        speed = 0.95 if abs(error) < math.pi / 4.0 else 0.3
        return [speed, turn, climb]

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        mission = observation.get("mission", {})
        deliveries = mission.get("deliveries", [])
        pending = [
            task
            for task in deliveries
            if isinstance(task, dict)
            and task.get("status") == "pending"
            and isinstance(task.get("id"), int)
            and not isinstance(task.get("id"), bool)
            and task["id"] >= 0
        ]
        by_id = {int(task["id"]): task for task in pending}
        if self.target_id not in by_id:
            elapsed = float(mission.get("elapsed_time", 0.0))
            self.target_id = self._choose_target(pending, elapsed) if pending else None

        if self.action_mode == "mission":
            if self.target_id is not None:
                return {"type": "select", "task_id": self.target_id}
            return {"type": "hold"}

        return {
            "type": "control",
            "task_id": self.target_id,
            "command": self._command(
                observation,
                by_id.get(self.target_id) if self.target_id is not None else None,
            ),
        }