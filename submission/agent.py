"""HAICK26 Rescue Run submission: learned actor-critic policy (PPO-trained MLP), pure NumPy inference.
The network alone picks the task (or HOLD) and outputs speed/turn/climb; no hand-coded selector or controller."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter
from helpers import greedy_action_vector


class Agent:
    def __init__(self, config: dict[str, Any]) -> None:
        self.policy = self.load_policy(config)
        self.adapter = TrainingV2ActionAdapter(self.policy, config)

    def load_policy(self, config: dict[str, Any]):
        z = np.load(Path(__file__).resolve().parent / "best_weights" / "policy.npz")
        params = {k: z[k].astype(np.float32) for k in z.files}
        return lambda obs: greedy_action_vector(params, obs)

    def reset(self) -> None:
        self.adapter.reset()

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        return self.adapter.act(observation)
