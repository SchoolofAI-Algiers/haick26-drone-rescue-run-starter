"""Deterministic agent-side task selection for autonomous flight policies."""

from __future__ import annotations

import math
from typing import Any

from rescue_run.common.config import SimulationConfig


class UrgencyTargetSelector:
    """Keep the active task until served, then select the most urgent pending task.

    Urgency is estimated at arrival using maximum-speed travel time. Ties are
    resolved by mandatory status, priority, shorter ETA, then task ID. Keeping a
    target until service avoids rapid mid-flight target switching.
    """

    def __init__(self, max_speed: float | None = None) -> None:
        speed = SimulationConfig().drone.max_speed if max_speed is None else max_speed
        self.max_speed = float(speed)
        if not math.isfinite(self.max_speed) or self.max_speed <= 0.0:
            raise ValueError("max_speed must be finite and positive")
        self.current_target_id: int | None = None

    def reset(self) -> None:
        self.current_target_id = None

    def select(self, observation: dict[str, Any]) -> int | None:
        mission = observation["mission"]
        pending = [
            task for task in mission.get("deliveries", ())
            if task.get("status") == "pending"
        ]
        pending_by_id = {int(task["id"]): task for task in pending}

        if not pending:
            self.current_target_id = None
            return None

        # Respect a still-valid target selected on a previous decision. On the
        # first call, also honour a target already present in the observation.
        existing = self.current_target_id
        if existing is None:
            observed = mission.get("current_target")
            if observed is not None:
                existing = int(observed)
        if existing in pending_by_id:
            self.current_target_id = int(existing)
            return self.current_target_id

        elapsed = float(mission.get("elapsed_time", 0.0))

        def rank(task: dict[str, Any]) -> tuple[float, int, float, float, int]:
            task_id = int(task["id"])
            rx, ry = task["relative_position"]
            distance = math.hypot(float(rx), float(ry))
            eta = distance / self.max_speed
            arrival_time = elapsed + eta

            initial = float(task.get("initial_tension", task.get("tension", 0.0)))
            rate = float(task.get("escalation_rate", 0.0))
            activation = float(task.get("activation_time", 0.0))
            cap = float(task.get("max_tension", 100.0))
            projected_tension = min(
                cap,
                initial + rate * max(0.0, arrival_time - activation),
            )
            return (
                projected_tension,
                int(bool(task.get("mandatory", False))),
                float(task.get("priority", 0.0)),
                -eta,
                -task_id,
            )

        chosen = max(pending, key=rank)
        self.current_target_id = int(chosen["id"])
        return self.current_target_id
