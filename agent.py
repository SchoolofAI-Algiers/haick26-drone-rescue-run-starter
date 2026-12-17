"""Algorithm-neutral participant entry point template.

Implement ``load_policy`` and make the learned policy callable with one V2
observation vector. It must return one V2 action vector. Model format, framework,
and policy state are participant choices within the published runtime limits.
"""

from __future__ import annotations

from typing import Any

from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter


class Agent:
    def __init__(self, config: dict[str, Any]) -> None:
        self.policy = self.load_policy(config)
        if not callable(self.policy):
            raise TypeError("load_policy must return a callable V2 policy")
        self.adapter = TrainingV2ActionAdapter(self.policy, config)

    def load_policy(self, config: dict[str, Any]):
        """Load your trained model and return observation-vector -> action-vector."""
        raise NotImplementedError("Implement a loader for your trained policy")

    def reset(self) -> None:
        self.adapter.reset()
        reset = getattr(self.policy, "reset", None)
        if callable(reset):
            reset()

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        return self.adapter.act(observation)
