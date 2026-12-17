from __future__ import annotations

import sys
from pathlib import Path

# When invoked as `python scripts/smoke_test_gym_training_v2.py`, Python adds
# `scripts/` rather than the repository root to sys.path. Add the project root
# so the source package can be imported without requiring an editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env


env = DroneRescueTrainingV2Env(split="train")
observation, reset_info = env.reset(seed=123)
action = env.action_space.sample()
next_observation, reward, terminated, truncated, step_info = env.step(action)
print(f"observation: {observation.shape} {observation.dtype}")
print(f"action: {action.shape} {action.dtype}")
print(f"reward: {reward:.6f}; terminated={terminated}; truncated={truncated}")
print(f"next observation: {next_observation.shape}; info keys={sorted(step_info)}")
env.close()
