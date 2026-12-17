from __future__ import annotations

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
