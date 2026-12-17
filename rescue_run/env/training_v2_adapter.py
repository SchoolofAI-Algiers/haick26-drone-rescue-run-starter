"""Algorithm-neutral bridge from a V2 vector policy to the participant API.

The supplied ``policy`` is a callable accepting one float32 observation vector
and returning one 10-value action vector. Participants adapt any model or
hybrid controller to that small interface in their own ``agent.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from rescue_run.common.constants import LIDAR_MAX_RANGE, V_MAX, VZ_MAX
from rescue_run.env.control_env import CRUISE_ALTITUDE
from rescue_run.env.gym_training_v2 import (
    CONTROL_FEATURES,
    N_TASKS,
    decode_training_v2_action,
    encode_training_v2_observation,
)

VectorPolicy = Callable[[np.ndarray], Any]


class TrainingV2ActionAdapter:
    """Adapt an arbitrary vector policy to ``Agent.act`` direct-control output.

    The adapter owns no model loading or algorithm-specific dependencies. The
    caller supplies a callable that maps the V2 observation vector to the V2
    action vector. The submission archive keeps its normal root ``agent.py``
    and optional model/helper files.
    """

    def __init__(self, policy: VectorPolicy, config: Mapping[str, Any] | None = None) -> None:
        if not callable(policy):
            raise TypeError("policy must be a callable mapping one observation vector to one action vector")
        self.policy = policy
        self.config = dict(config or {})
        limits = self.config.get("drone_limits", {})
        lidar = self.config.get("lidar", {})
        self.horizon = float(self.config.get("mission_horizon_seconds", 120.0))
        self.max_speed = float(limits.get("max_speed_mps", V_MAX))
        self.max_vertical_speed = float(limits.get("max_vertical_speed_mps", VZ_MAX))
        self.lidar_max_range = float(lidar.get("max_range_m", LIDAR_MAX_RANGE))
        self.cruise_altitude = float(self.config.get("cruise_altitude_m", CRUISE_ALTITUDE))
        scales = (self.horizon, self.max_speed, self.max_vertical_speed, self.lidar_max_range)
        if any(not np.isfinite(value) or value <= 0.0 for value in scales):
            raise ValueError("public simulator normalization scales must be finite and positive")
        self.previous_command = np.zeros(CONTROL_FEATURES, dtype=np.float32)

    def reset(self) -> None:
        self.previous_command = np.zeros(CONTROL_FEATURES, dtype=np.float32)

    def act(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        deliveries = observation.get("mission", {}).get("deliveries", ())
        task_ids = sorted(int(task["id"]) for task in deliveries)
        if len(task_ids) != N_TASKS:
            raise ValueError(f"V2 expects {N_TASKS} stable task IDs, received {len(task_ids)}")
        max_tension = max(
            (float(task.get("max_tension", 100.0)) for task in deliveries),
            default=100.0,
        )
        action_vector = encode_training_v2_observation(
            observation,
            task_ids,
            self.previous_command,
            horizon=self.horizon,
            max_tension=max_tension,
            max_escalation_rate=None,
            max_speed=self.max_speed,
            max_vertical_speed=self.max_vertical_speed,
            lidar_max_range=self.lidar_max_range,
            cruise_altitude=self.cruise_altitude,
        )
        policy_action = self.policy(action_vector)
        task_id, command = decode_training_v2_action(policy_action, task_ids, observation)
        self.previous_command = command.copy()
        return {"type": "control", "task_id": task_id, "command": command.tolist()}
