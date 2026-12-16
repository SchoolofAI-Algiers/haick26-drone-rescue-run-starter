"""Bounded LiDAR-guided recovery for autonomous rescue flight policies.

The supervisor is shared by deployment and the PPO Gym adapter so both paths
execute the same safety overlay. It only takes control after sustained lack of
horizontal progress while a pending target exists and LiDAR confirms close
obstacle geometry.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


_EVENT_TYPES = {
    "recovery_start": "RECOVERY_STARTED",
    "recovery_retry": "RECOVERY_RETRY",
    "recovery_move_phase": "RECOVERY_MOVE_PHASE",
    "recovery_success": "RECOVERY_SUCCEEDED",
    "recovery_attempt_timeout": "RECOVERY_ATTEMPT_TIMEOUT",
    "recovery_exhausted": "RECOVERY_EXHAUSTED",
    "recovery_start_failed": "RECOVERY_START_FAILED",
}


class LidarRecoverySupervisor:
    """Temporarily override PPO controls to escape a persistent obstacle contact.

    Recovery policy v2: select a clear corridor in the half-plane opposite the
    nearest LiDAR obstacle, rotate in place, then translate at a 3 m/s target
    speed. At most ``max_attempts`` starts/retries are allowed per episode.
    """

    def __init__(self, max_attempts: int = 3) -> None:
        if (
            isinstance(max_attempts, (bool, np.bool_))
            or not isinstance(max_attempts, (int, np.integer))
            or max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer")
        self.max_attempts = int(max_attempts)
        self.reset()

    def reset(self) -> None:
        self.history: deque[tuple[float, float, float, float]] = deque(maxlen=16)
        self.phase: str | None = None
        self.escape_heading: float | None = None
        self.escape_origin: tuple[float, float] | None = None
        self.phase_started: float | None = None
        self.total_attempts = 0
        self.incident_attempts = 0
        self.failed_for_episode = False
        self.events: list[dict[str, Any]] = []
        self._pending_events: list[dict[str, Any]] = []

    def drain_events(self) -> list[dict[str, Any]]:
        events = self._pending_events
        self._pending_events = []
        return events

    def _emit(self, event: dict[str, Any]) -> None:
        item = dict(event)
        self.events.append(item)
        self._pending_events.append(item)

    @staticmethod
    def _pending_target(obs: dict[str, Any], target_id: int | None) -> dict[str, Any] | None:
        if target_id is None:
            return None
        for task in obs.get("mission", {}).get("deliveries", ()):
            if int(task.get("id", -1)) == int(target_id) and task.get("status") == "pending":
                return task
        return None

    def _choose_escape_heading(
        self,
        obs: dict[str, Any],
        *,
        exclude_heading: float | None = None,
    ) -> tuple[float, float, int, int]:
        yaw = float(obs["drone"]["yaw"])
        ranges = np.asarray(obs["sensors"]["lidar"], dtype=float).reshape(-1)
        if ranges.size < 8 or not np.isfinite(ranges).all():
            raise ValueError("Expected at least 8 finite LiDAR ranges.")

        n = int(ranges.size)
        step = 2.0 * math.pi / n
        nearest_index = int(np.argmin(ranges))
        away_bearing_body = wrap_angle(nearest_index * step + math.pi)
        candidates: list[tuple[float, float, float, int, float]] = []

        for index in range(n):
            ray_bearing_body = index * step
            away_error = abs(wrap_angle(ray_bearing_body - away_bearing_body))
            if away_error > math.pi / 2.0:
                continue

            world_heading = wrap_angle(yaw + ray_bearing_body)
            if (
                exclude_heading is not None
                and abs(wrap_angle(world_heading - exclude_heading)) < math.radians(35.0)
            ):
                continue

            corridor = min(
                float(ranges[(index - 1) % n]),
                float(ranges[index]),
                float(ranges[(index + 1) % n]),
            )
            turn_cost = abs(wrap_angle(world_heading - yaw))
            candidates.append((corridor, -away_error, -turn_cost, index, world_heading))

        if not candidates:
            raise RuntimeError("No escape corridor in the half-plane away from the nearest obstacle.")

        clearance, _, _, ray_index, heading = max(candidates)
        return float(heading), float(clearance), int(ray_index), nearest_index

    def _start_recovery(
        self,
        obs: dict[str, Any],
        now: float,
        *,
        exclude_heading: float | None = None,
    ) -> None:
        heading, clearance, ray_index, nearest_index = self._choose_escape_heading(
            obs, exclude_heading=exclude_heading
        )
        position = obs["drone"]["position"]
        self.escape_heading = heading
        self.escape_origin = (float(position[0]), float(position[1]))
        self.phase = "turn"
        self.phase_started = now
        self.total_attempts += 1
        self.incident_attempts += 1
        self._emit({
            "time": now,
            "event": "recovery_start" if self.incident_attempts == 1 else "recovery_retry",
            "escape_ray_index": ray_index,
            "nearest_obstacle_ray_index": nearest_index,
            "escape_heading": heading,
            "corridor_clearance_lower_bound_m": clearance,
            "attempt": self.total_attempts,
        })

    def _clear_incident(self) -> None:
        self.phase = None
        self.escape_heading = None
        self.escape_origin = None
        self.phase_started = None
        self.incident_attempts = 0
        self.history.clear()

    def apply(self, obs: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
        """Return the PPO action unchanged, or an emergency recovery override."""
        now = float(obs["mission"].get("elapsed_time", 0.0))
        position = obs["drone"]["position"]
        x, y = float(position[0]), float(position[1])
        yaw = float(obs["drone"]["yaw"])
        ranges = np.asarray(obs["sensors"]["lidar"], dtype=float).reshape(-1)
        min_lidar = float(np.min(ranges)) if ranges.size else math.inf
        target_id = action.get("task_id")
        target = self._pending_target(obs, target_id)
        command = np.asarray(action.get("command", ()), dtype=float).reshape(-1)
        if command.size < 2:
            return action

        if self.phase is None:
            if self.failed_for_episode:
                return action
            self.history.append((now, x, y, min_lidar))
            if target is None or len(self.history) < 9:
                return action
            first = self.history[0]
            duration = now - first[0]
            displacement = math.hypot(x - first[1], y - first[2])
            if duration >= 0.75 and displacement <= 0.20 and min_lidar <= 0.85:
                if self.total_attempts >= self.max_attempts:
                    self.failed_for_episode = True
                    self._emit({"time": now, "event": "recovery_exhausted", "attempts": self.total_attempts})
                    return action
                try:
                    self._start_recovery(obs, now)
                except (ValueError, RuntimeError) as exc:
                    self.failed_for_episode = True
                    self._emit({"time": now, "event": "recovery_start_failed", "reason": str(exc)})
                    return action
            else:
                return action

        assert self.phase is not None
        assert self.escape_heading is not None
        assert self.escape_origin is not None
        assert self.phase_started is not None

        age = now - self.phase_started
        angle_error = wrap_angle(self.escape_heading - yaw)
        displacement = math.hypot(x - self.escape_origin[0], y - self.escape_origin[1])

        if displacement >= 1.5 and min_lidar >= 1.0:
            self._emit({
                "time": now,
                "event": "recovery_success",
                "attempt": self.total_attempts,
                "displacement_m": displacement,
                "min_lidar_m": min_lidar,
            })
            self._clear_incident()
            return action

        if age >= 4.5:
            self._emit({
                "time": now,
                "event": "recovery_attempt_timeout",
                "attempt": self.total_attempts,
                "displacement_m": displacement,
                "min_lidar_m": min_lidar,
            })
            previous_heading = self.escape_heading
            if self.total_attempts < self.max_attempts:
                try:
                    self._start_recovery(obs, now, exclude_heading=previous_heading)
                except (ValueError, RuntimeError) as exc:
                    self.failed_for_episode = True
                    self._clear_incident()
                    self._emit({"time": now, "event": "recovery_exhausted", "reason": str(exc)})
                    return action
            else:
                self.failed_for_episode = True
                self._clear_incident()
                self._emit({"time": now, "event": "recovery_exhausted", "attempts": self.total_attempts})
                return action

        angle_error = wrap_angle(self.escape_heading - yaw)
        if self.phase == "turn":
            if abs(angle_error) <= math.radians(10.0):
                self.phase = "move"
                self._emit({"time": now, "event": "recovery_move_phase", "attempt": self.total_attempts})
            else:
                turn = float(np.clip(angle_error / math.radians(35.0), -1.0, 1.0))
                return {**action, "command": [-1.0, turn, 0.0]}

        turn = float(np.clip(angle_error / math.radians(25.0), -0.35, 0.35))
        return {**action, "command": [-0.5, turn, 0.0]}


def record_recovery_events(environment: Any, events: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> None:
    """Append supervisor events to the underlying Environment episode record."""
    if not events:
        return
    target = environment
    recorder = getattr(target, "_record_event", None)
    if not callable(recorder):
        target = getattr(environment, "_env", None)
        recorder = getattr(target, "_record_event", None)
    if not callable(recorder):
        raise TypeError("Environment does not expose its episode event recorder.")

    for raw in events:
        event = dict(raw)
        name = str(event.pop("event", ""))
        source_time = event.pop("time", None)
        event_type = _EVENT_TYPES.get(name)
        if event_type is None:
            continue
        if source_time is not None:
            event["supervisor_time"] = float(source_time)
        recorder(event_type, **event)
