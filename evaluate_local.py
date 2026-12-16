"""Run your agent locally and print feasibility and the score J (lower is better) for every seed.

    python evaluate_local.py                                  # agent.py next to this file, sample_seeds.json
    python evaluate_local.py --action-mode mission            # for an agent that returns select / hold actions
    python evaluate_local.py --agent-file my_dir/agent.py --difficulty hard --max-seeds 3
    python evaluate_local.py --safe                           # an exception in your agent ends the episode
                                                              # instead of stopping the script

A new Agent(config) is created for every episode, exactly like in the final evaluation.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import numbers
import sys
import time
from pathlib import Path
from typing import Any

from rescue_run.common.config import LidarConfig, SimulationConfig
from rescue_run.env import Environment
from rescue_run.env.mission import MissionConfig
from rescue_run.eval.evaluator import evaluate_episode
from rescue_run.eval.records import episode_record_from_info
from rescue_run.eval.scoring import aggregate, score_episode

API_VERSION = 2
ACTION_MODES = ("mission", "direct_control")

PHYSICS_DT = 0.05
DECISION_INTERVAL = 0.5          # seconds between two calls of agent.act()
MAX_EPISODE_TIME = 120.0         # seconds
LIDAR_RAYS, LIDAR_RANGE, LIDAR_NOISE = 32, 30.0, 0.0
MANDATORY_TASKS = 2
CRUISE_ALTITUDE = 5.0            # metres; passed to the agent as config["cruise_altitude_m"]


def make_sim_config(difficulty: str) -> SimulationConfig:
    return SimulationConfig(
        difficulty=difficulty,
        physics_dt=PHYSICS_DT,
        agent_decision_interval=DECISION_INTERVAL,
        max_episode_time=MAX_EPISODE_TIME,
        lidar=LidarConfig(num_rays=LIDAR_RAYS, max_range=LIDAR_RANGE, noise_std=LIDAR_NOISE),
    )


def build_participant_config(sim_config: SimulationConfig, action_mode: str) -> dict[str, Any]:
    """The dictionary passed to Agent(config)."""
    return {
        "api_version": API_VERSION,
        "action_mode": action_mode,
        "difficulty": sim_config.difficulty,
        "max_episode_time": float(sim_config.max_episode_time),
        "physics_dt": float(sim_config.physics_dt),
        "agent_decision_interval": float(sim_config.agent_decision_interval),
        "cruise_altitude_m": CRUISE_ALTITUDE,
        "drone_limits": {
            "max_speed_mps": float(sim_config.drone.max_speed),
            "max_acceleration_mps2": float(sim_config.drone.max_acceleration),
            "max_turn_rate_radps": float(sim_config.drone.max_turn_rate),
            "max_altitude_m": float(sim_config.drone.max_altitude),
        },
    }


def make_environment(sim_config: SimulationConfig, seed: int, action_mode: str) -> Environment:
    kwargs: dict[str, Any] = {
        "config": sim_config,
        "seed": seed,
        "mission_config": MissionConfig(mandatory_task_count=MANDATORY_TASKS),
    }
    if "action_mode" in inspect.signature(Environment.__init__).parameters:
        kwargs["action_mode"] = action_mode
    elif action_mode != "mission":
        raise SystemExit(
            f"This version of rescue_run does not support --action-mode {action_mode}. "
            "Run with --action-mode mission or update the repository."
        )
    return Environment(**kwargs)


def _validate_direct_control(action: dict[str, Any]) -> None:
    """direct_control: {"type": "control", "task_id": int or None, "command": [speed, turn, climb]}."""
    if action["type"] != "control":
        raise ValueError(f"direct_control actions must have type 'control', got {action['type']!r}.")
    command = action.get("command")
    if not isinstance(command, (list, tuple)) or len(command) != 3:
        raise ValueError("'command' must be a list [speed, turn, climb] of three numbers.")
    for value in command:
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
            raise ValueError(f"'command' values must be finite numbers, got {command!r}.")
    task_id = action.get("task_id")
    if task_id is not None and (isinstance(task_id, bool) or not isinstance(task_id, numbers.Integral)):
        raise ValueError(f"'task_id' must be an integer or None, got {task_id!r}.")


def validate_action(action: Any, observation: dict[str, Any], action_mode: str) -> None:
    """Raise ValueError with a clear message if the action would be rejected."""
    if not isinstance(action, dict) or "type" not in action:
        raise ValueError("act() must return a dict with a 'type' key, e.g. {'type': 'select', 'task_id': 3}.")
    if action_mode == "direct_control":
        _validate_direct_control(action)
        return
    kind = action["type"]
    if kind in ("hold", "abort"):
        return
    if kind != "select":
        raise ValueError(f"Unknown action type {kind!r}; use 'select', 'hold' or 'abort'.")
    task_id = action.get("task_id")
    if isinstance(task_id, bool) or not isinstance(task_id, numbers.Integral):
        raise ValueError(f"'select' needs an integer task_id, got {task_id!r}.")
    pending = {t["id"] for t in observation["mission"]["deliveries"] if t["status"] == "pending"}
    if int(task_id) not in pending:
        raise ValueError(f"Task {task_id} is not pending (pending tasks: {sorted(pending)}).")


def load_agent_class(path: Path):
    path = path.resolve()
    if not path.exists():
        raise SystemExit(f"Agent file not found: {path}")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("submission_agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "Agent"):
        raise SystemExit(f"{path.name} must define a class named Agent.")
    return module.Agent


def build_agent(agent_class: Any, participant_config: dict[str, Any]) -> Any:
    try:
        n_params = len(inspect.signature(agent_class).parameters)
    except (TypeError, ValueError):
        n_params = 1
    if n_params == 0:
        raise SystemExit("Agent.__init__ must accept the config dictionary: def __init__(self, config: dict): ...")
    return agent_class(participant_config)


def play_episode(agent: Any, env: Environment, action_mode: str, safe: bool) -> tuple[str | None, float]:
    """Returns (error message or None, slowest act() call in seconds)."""
    observation = env.observe()
    if hasattr(agent, "reset"):
        agent.reset()
    terminated = truncated = False
    slowest = 0.0
    while not (terminated or truncated):
        try:
            start = time.perf_counter()
            action = agent.act(observation)
            slowest = max(slowest, time.perf_counter() - start)
            validate_action(action, observation, action_mode)
            observation, _, terminated, truncated, _ = env.step(action)
        except Exception as exc:  # noqa: BLE001
            if not safe:
                raise
            return f"{type(exc).__name__}: {exc}", slowest
    return None, slowest


def run_seed(agent_class: Any, seed: int, difficulty: str, action_mode: str, safe: bool) -> dict[str, Any]:
    start = time.perf_counter()
    sim_config = make_sim_config(difficulty)
    env = make_environment(sim_config, seed, action_mode)
    agent = build_agent(agent_class, build_participant_config(sim_config, action_mode))
    error, slowest = play_episode(agent, env, action_mode, safe)

    record = episode_record_from_info(env.get_info())
    result = evaluate_episode(record, warn_on_discrepancy=False)
    return {
        "feasible": bool(result.feasible),
        "j": float(score_episode(record, result)),
        "status": str(result.status),
        "error": error,
        "slowest": slowest,
        "seconds": time.perf_counter() - start,
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent-file", type=Path, default=here / "agent.py")
    parser.add_argument("--seeds-file", type=Path, default=here / "config" / "sample_seeds.json")
    parser.add_argument("--action-mode", choices=ACTION_MODES, default="direct_control", help="participant action contract to evaluate (default: direct_control)",)
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default=None)
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--safe", action="store_true", help="a crash ends the episode instead of the script")
    args = parser.parse_args()

    # scenarios = json.loads(args.seeds_file.read_text(encoding="utf-8")).get("scenarios", [])
    raw_seeds = json.loads(args.seeds_file.read_text(encoding="utf-8"))
    if "seed_sets" in raw_seeds:
        scenarios = [
            {"seed": int(seed), "difficulty": str(diff)}
            for diff, seed_list in raw_seeds["seed_sets"].items()
            for seed in seed_list
        ]
    else:
        scenarios = raw_seeds.get("scenarios", [])

        
    if args.difficulty:
        scenarios = [s for s in scenarios if s["difficulty"] == args.difficulty]
    if args.max_seeds is not None:
        scenarios = scenarios[: args.max_seeds]
    if not scenarios:
        raise SystemExit("No scenarios to run.")

    agent_class = load_agent_class(args.agent_file)

    print(f"Action mode: {args.action_mode}")
    print(f"{'Seed':>6} | {'Difficulty':<10} | {'Status':<16} | {'Feasible':<8} | {'Score J':>8} | {'Time (s)':>8}")
    print("-" * 72)
    scores: list[float] = []
    feasible_count, slowest_overall = 0, 0.0
    for item in scenarios:
        seed, difficulty = int(item["seed"]), str(item["difficulty"])
        row = run_seed(agent_class, seed, difficulty, args.action_mode, args.safe)
        scores.append(row["j"])
        feasible_count += int(row["feasible"])
        slowest_overall = max(slowest_overall, row["slowest"])
        print(
            f"{seed:>6} | {difficulty:<10} | {row['status']:<16} | {str(row['feasible']):<8} | "
            f"{row['j']:8.4f} | {row['seconds']:8.1f}",
            flush=True,
        )
        if row["error"]:
            print(f"        agent error: {row['error']}")

    print("-" * 72)
    print(f"Feasibility rate: {100 * feasible_count / len(scenarios):.1f}% ({feasible_count}/{len(scenarios)})")
    print(f"Mean score J:     {float(aggregate(scores)):.4f} (lower is better)")
    print(f"Slowest act() call: {slowest_overall * 1000:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
