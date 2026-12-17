"""Evaluate agent.py on public maps using the official direct-control API."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

from rescue_run.common.config import DroneConfig, LidarConfig, SimulationConfig
from rescue_run.env.control_env import ControlEnvironment, PassthroughController
from rescue_run.env.environment import Environment
from rescue_run.env.mission import MissionConfig
from rescue_run.eval.evaluator import evaluate_episode
from rescue_run.eval.records import episode_record_from_info
from rescue_run.eval.scoring import score_episode
from rescue_run.bench.splits import load_split

ROOT = Path(__file__).resolve().parent


def load_agent(path: Path):
    sys.path.insert(0, str(path.resolve().parent))
    spec = importlib.util.spec_from_file_location("participant_agent", path.resolve())
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load agent module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "Agent"):
        raise TypeError("agent.py must define class Agent")
    return module.Agent


def read_config() -> tuple[dict[str, Any], MissionConfig]:
    raw = yaml.safe_load((ROOT / "configs" / "public_eval.yaml").read_text(encoding="utf-8"))
    simulation = dict(raw["simulation"])
    drone = DroneConfig(**simulation.pop("drone"))
    lidar = LidarConfig(**simulation.pop("lidar"))
    simulation["difficulty"] = "easy"
    simulation["drone"] = drone
    simulation["lidar"] = lidar
    mission_raw = dict(raw.get("mission", {}))
    for key in ("initial_tension_range", "escalation_rate_range", "activation_time_range"):
        if key in mission_raw:
            mission_raw[key] = tuple(mission_raw[key])
    return raw, MissionConfig(**mission_raw)


def make_participant_config(raw: dict[str, Any], difficulty: str) -> dict[str, Any]:
    sim = raw["simulation"]
    drone = sim["drone"]
    lidar = sim["lidar"]
    return {
        "api_version": 2,
        "observation_version": 2,
        "action_mode": "direct_control",
        "difficulty": difficulty,
        "decision_interval_seconds": float(sim["agent_decision_interval"]),
        "physics_timestep_seconds": float(sim["physics_dt"]),
        "mission_horizon_seconds": float(sim["max_episode_time"]),
        "cruise_altitude_m": 5.0,
        "map_dimensions_m": [float(sim["map_size_x"]), float(sim["map_size_y"])],
        "drone_limits": {
            "max_speed_mps": float(drone["max_speed"]),
            "max_vertical_speed_mps": float(drone["max_vertical_speed"]),
            "max_turn_rate_radps": float(drone["max_turn_rate"]),
        },
        "lidar": {"ray_count": int(lidar["num_rays"]), "max_range_m": float(lidar["max_range"])},
        "actions": {"mode": "direct_control"},
    }


def public_seeds(name: str) -> list[tuple[int, str]]:
    if name in ("train", "val"):
        return load_split(name)
    raw = json.loads((ROOT / "configs" / "sample_seeds.json").read_text(encoding="utf-8"))
    return [(int(seed), difficulty) for difficulty, seeds in raw["seed_sets"].items() for seed in seeds]


def evaluate_one(agent_class: Any, raw: dict[str, Any], mission_config: MissionConfig,
                 seed: int, difficulty: str) -> tuple[bool, float, str]:
    sim = dict(raw["simulation"])
    drone = DroneConfig(**sim.pop("drone"))
    lidar = LidarConfig(**sim.pop("lidar"))
    sim["difficulty"] = difficulty
    sim["drone"] = drone
    sim["lidar"] = lidar
    env_config = SimulationConfig(**sim)
    base_env = Environment(config=env_config, mission_config=mission_config)
    env = ControlEnvironment(base_env, PassthroughController(hold_altitude=False))
    observation, _ = env.reset(seed=seed)
    agent = agent_class(make_participant_config(raw, difficulty))
    if hasattr(agent, "reset"):
        agent.reset()
    terminated = truncated = False
    decisions = 0
    max_decisions = math.ceil(env_config.max_episode_time / env_config.agent_decision_interval) + 2
    while not (terminated or truncated):
        if decisions >= max_decisions:
            raise RuntimeError("episode exceeded the safety decision limit")
        action = agent.act(observation)
        if not isinstance(action, dict) or action.get("type") != "control":
            raise ValueError("V2 submissions must return a direct-control action")
        command = action.get("command")
        if not isinstance(command, (list, tuple)) or len(command) != 3:
            raise ValueError("command must be [speed, turn, climb]")
        if any(not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not -1 <= float(value) <= 1 for value in command):
            raise ValueError("command values must be finite and in [-1, 1]")
        task_id = action.get("task_id")
        if task_id is not None and (isinstance(task_id, bool) or not isinstance(task_id, int)):
            raise ValueError("task_id must be an integer or None")
        observation, _, terminated, truncated, _ = env.step(action)
        decisions += 1
    record = episode_record_from_info(env.get_info())
    result = evaluate_episode(record, warn_on_discrepancy=False)
    return bool(result.feasible), float(score_episode(record, result)), result.status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-file", type=Path, default=ROOT / "agent.py")
    parser.add_argument("--seed-set", choices=("sample", "val", "train"), default="sample")
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"))
    parser.add_argument("--max-seeds", type=int)
    args = parser.parse_args()

    seeds = public_seeds(args.seed_set)
    if args.difficulty:
        seeds = [(seed, diff) for seed, diff in seeds if diff == args.difficulty]
    if args.max_seeds is not None:
        seeds = seeds[:args.max_seeds]
    if not seeds:
        parser.error("no maps selected")
    raw, mission_config = read_config()
    agent_class = load_agent(args.agent_file)
    scores: list[float] = []
    feasible = 0
    print(f"Public seed set: {args.seed_set}")
    print(f"{'Seed':>6} | {'Difficulty':<8} | {'Status':<20} | {'Feasible':<8} | {'J':>8}")
    for seed, difficulty in seeds:
        ok, score, status = evaluate_one(agent_class, raw, mission_config, seed, difficulty)
        feasible += int(ok)
        scores.append(score)
        print(f"{seed:>6} | {difficulty:<8} | {status:<20} | {str(ok):<8} | {score:8.4f}")
    completed = len(scores)
    print(f"Mean J: {statistics.fmean(scores):.4f}")
    print(f"Std J: {statistics.pstdev(scores):.4f}")
    print(f"Completed: {completed}/{len(seeds)}")
    print(f"Feasibility rate: {feasible / len(seeds):.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
