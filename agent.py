"""Starter submission template for HAICK26 Drone Rescue Run Challenge.

Each team must implement an Agent class at the root of `agent.py` exposing:
  - `__init__(self)`
  - `reset(self) -> None`
  - `act(self, observation: dict) -> dict`

Valid return actions:
  - `{"type": "select", "task_id": int}` : assign/keep a pending delivery task
  - `{"type": "hold"}`                   : hold current position / wait
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


class Agent:
    """Baseline heuristic agent: serves mandatory tasks first, then optional tasks,
    ranking candidates by Euclidean distance divided by task priority.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.submission_dir = Path(__file__).resolve().parent
        # Example: load optional weights packaged alongside agent.py in your .zip
        # weights_path = self.submission_dir / "model_weights.pt"
        # if weights_path.exists():
        #     self.model = ...

    def reset(self) -> None:
        """Called at the beginning of each evaluation episode."""
        pass

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Choose the next mission-level action given the current observation."""
        mission = observation["mission"]
        tasks = mission["deliveries"]
        pending = [task for task in tasks if task["status"] == "pending"]

        if not pending:
            return {"type": "hold"}

        # Keep pursuing the currently selected target while it remains pending
        current_id = mission.get("current_target")
        if current_id is not None:
            if any(task["id"] == current_id for task in pending):
                return {"type": "select", "task_id": int(current_id)}

        # Prioritize mandatory tasks before optional tasks
        mandatory = [task for task in pending if task["mandatory"]]
        candidates = mandatory if mandatory else pending

        def score_candidate(task: dict[str, Any]) -> tuple[float, float, int]:
            rx, ry = task["relative_position"]
            distance = math.hypot(float(rx), float(ry))
            priority = max(1, int(task["priority"]))
            return (distance / priority, distance, int(task["id"]))

        selected = min(candidates, key=score_candidate)
        return {"type": "select", "task_id": int(selected["id"])}