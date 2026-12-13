#!/usr/bin/env python3
"""Local evaluation script for HAICK26 Drone Rescue Run.

Runs `Agent` from `agent.py` across the scenarios in `sample_seeds.json`
and prints per-episode feasibility and official score J (lower is better).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent import Agent
from rescue_run.common.config import LidarConfig, SimulationConfig
from rescue_run.env import Environment
from rescue_run.env.mission import MissionConfig
from rescue_run.eval.evaluator import evaluate_episode
from rescue_run.eval.records import episode_record_from_info
from rescue_run.eval.scoring import aggregate, score_episode


def run_seed(agent: Agent, seed: int, difficulty: str) -> tuple[bool, float, str]:
    config = SimulationConfig(
        difficulty=difficulty,
        physics_dt=0.05,
        agent_decision_interval=0.5,
        max_episode_time=120.0,
        lidar=LidarConfig(num_rays=32, max_range=30.0, noise_std=0.0),
    )
    mission_config = MissionConfig(mandatory_task_count=2)
    env = Environment(config=config, seed=seed, mission_config=mission_config)

    obs = env.observe()
    agent.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = agent.act(obs)
        obs, _reward, terminated, truncated, _step_info = env.step(action)

    info = env.get_info()
    record = episode_record_from_info(info)
    eval_result = evaluate_episode(record, warn_on_discrepancy=False)
    j_score = score_episode(record, eval_result)

    return eval_result.feasible, j_score, eval_result.status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds-file", type=Path, default=Path("sample_seeds.json"))
    args = parser.parse_args()

    payload = json.loads(args.seeds_file.read_text(encoding="utf-8"))
    scenarios = payload["scenarios"]

    agent = Agent()
    scores: list[float] = []
    feasible_count = 0

    print(f"{'Seed':>6} | {'Difficulty':<8} | {'Status':<16} | {'Feasible':<8} | {'Score J':>8}")
    print("-" * 58)

    for item in scenarios:
        seed = int(item["seed"])
        difficulty = str(item["difficulty"])
        feasible, j_score, status = run_seed(agent, seed, difficulty)
        scores.append(j_score)
        if feasible:
            feasible_count += 1
        print(f"{seed:>6} | {difficulty:<8} | {status:<16} | {str(feasible):<8} | {j_score:>8.4f}")

    mean_j = aggregate(scores)
    feasibility_rate = feasible_count / len(scenarios) if scenarios else 0.0

    print("-" * 58)
    print(f"Feasibility Rate: {feasibility_rate * 100:.1f}% ({feasible_count}/{len(scenarios)})")
    print(f"Mean Objective J: {mean_j:.4f} (lower is better)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())