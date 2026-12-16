"""Data models and telemetry adapters for independent episode evaluation.

These dataclasses decouple the evaluator from internal Environment state.
Even when adapting an ``Environment.get_info()`` dictionary, simulator-reported
flags (``reported_status``, ``reported_feasible``) are stored solely for
discrepancy logging and are never used to compute feasibility or metrics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

from rescue_run.common.config import DroneConfig, LidarConfig, SimulationConfig
from rescue_run.world.models import DeliveryPoint, Obstacle, Point2D, WorldMap


class FailureType(str, Enum):
    """Hard physical or mission-horizon constraint violations."""

    COLLISION = "COLLISION"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    ALTITUDE_OUT_OF_BOUNDS = "ALTITUDE_OUT_OF_BOUNDS"
    BATTERY_DEPLETED = "BATTERY_DEPLETED"
    TIME_LIMIT_EXCEEDED = "TIME_LIMIT_EXCEEDED"


@dataclass(frozen=True, slots=True)
class TrajectorySample:
    """Single physical state sample along an episode trajectory."""

    time: float
    x: float
    y: float
    z: float
    battery: float
    heading: float = 0.0

    def __post_init__(self) -> None:
        values = (self.time, self.x, self.y, self.z, self.battery, self.heading)
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("All TrajectorySample numeric fields must be finite.")
        if self.time < 0.0:
            raise ValueError("TrajectorySample time must be non-negative.")


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """Immutable task specification needed for independent evaluation."""

    task_id: int
    x: float
    y: float
    radius: float
    mandatory: bool
    priority: float
    activation_time: float = 0.0
    initial_tension: float = 0.0
    escalation_rate: float = 0.0
    max_tension: float = 100.0

    def __post_init__(self) -> None:
        if isinstance(self.task_id, bool) or not isinstance(self.task_id, int) or self.task_id < 0:
            raise ValueError("task_id must be a non-negative integer.")
        numeric = (
            self.x,
            self.y,
            self.radius,
            self.priority,
            self.activation_time,
            self.initial_tension,
            self.escalation_rate,
            self.max_tension,
        )
        if not all(math.isfinite(float(v)) for v in numeric):
            raise ValueError("TaskSpec numeric fields must be finite.")
        if self.radius <= 0.0:
            raise ValueError("TaskSpec radius must be positive.")
        if self.priority < 0.0:
            raise ValueError("TaskSpec priority must be non-negative.")
        if self.activation_time < 0.0:
            raise ValueError("TaskSpec activation_time must be non-negative.")
        if self.initial_tension < 0.0 or self.escalation_rate < 0.0:
            raise ValueError("TaskSpec tension and escalation_rate must be non-negative.")
        if self.max_tension <= 0.0 or self.initial_tension > self.max_tension:
            raise ValueError("TaskSpec max_tension must be positive and >= initial_tension.")


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """Self-contained episode record for independent evaluation.

    ``reported_status`` and ``reported_feasible`` capture what the simulator
    claimed, so the evaluator can warn on discrepancies without trusting them.
    """

    world: WorldMap
    config: SimulationConfig
    tasks: tuple[TaskSpec, ...]
    trajectory: tuple[TrajectorySample, ...]
    reported_status: str | None = None
    reported_feasible: bool | None = None
    events: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.world, WorldMap):
            raise TypeError("world must be a WorldMap instance.")
        if not isinstance(self.config, SimulationConfig):
            raise TypeError("config must be a SimulationConfig instance.")

        tasks = tuple(self.tasks)
        trajectory = tuple(self.trajectory)
        events = tuple(self.events)
        if any(not isinstance(event, Mapping) for event in events):
            raise TypeError("EpisodeRecord events must contain mappings.")

        object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "trajectory", trajectory)
        object.__setattr__(self, "events", tuple(dict(event) for event in events))

        if not trajectory:
            raise ValueError("EpisodeRecord trajectory must contain at least one sample.")
        for prev, curr in zip(trajectory, trajectory[1:]):
            if curr.time < prev.time - 1e-12:
                raise ValueError("Trajectory timestamps must be non-decreasing.")

        if len({t.task_id for t in tasks}) != len(tasks):
            raise ValueError("Task IDs must be unique within an EpisodeRecord.")


@dataclass(frozen=True, slots=True)
class ViolationEvent:
    """Hard constraint violation detected independently by the evaluator."""

    event_type: FailureType
    time: float
    position: tuple[float, float, float]
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DeliveryEvent:
    """Task service event detected independently by the evaluator."""

    task_id: int
    time: float
    position: tuple[float, float, float]
    mandatory: bool
    priority: float


@dataclass(frozen=True, slots=True)
class SoftMetrics:
    """Episode-level soft metrics comput (altitude-independent, at-most-once, preserving the documented start-inside reset edge case).
ed independently from the trajectory."""

    coverage_p: float
    mandatory_mean_response: float | None
    mandatory_max_response: float | None
    energy_consumed: float
    distance_2d: float
    distance_3d: float
    urgency_cost: float


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Complete independent evaluation verdict and diagnostics."""

    feasible: bool
    hard_failure: bool
    status: str
    t_end: float
    terminal_battery: float
    served_task_ids: tuple[int, ...]
    unserved_mandatory_ids: tuple[int, ...]
    deliveries: tuple[DeliveryEvent, ...]
    violations: tuple[ViolationEvent, ...]
    soft_metrics: SoftMetrics
    discrepancies: tuple[str, ...] = ()

def _point_from_raw(raw: Any, nested_key: str | None = None) -> Point2D:
    """Parse a Point2D from {'x': ..., 'y': ...}, a nested sub-dict, or [x, y]."""
    if nested_key and isinstance(raw, Mapping) and nested_key in raw:
        raw = raw[nested_key]
    if isinstance(raw, Mapping):
        return Point2D(float(raw["x"]), float(raw["y"]))
    return Point2D(float(raw[0]), float(raw[1]))


def _xy_from_mapping_or_sequence(raw: Any) -> tuple[float, float]:
    """Read 2D coordinates from either {x, y} or [x, y]."""
    if isinstance(raw, Mapping):
        return float(raw["x"]), float(raw["y"])
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return float(raw[0]), float(raw[1])
    raise ValueError(f"Unsupported coordinate representation: {raw!r}")


def _world_from_mapping(raw: Mapping[str, Any]) -> WorldMap:
    """Reconstruct a WorldMap from supported telemetry formats."""
    delivery_points = tuple(
        DeliveryPoint(
            id=int(dp["id"]),
            position=Point2D(*_xy_from_mapping_or_sequence(dp.get("position", dp))),
            radius=float(dp["radius"]),
        )
        for dp in raw["delivery_points"]
    )
    obstacles = tuple(
        Obstacle(
            id=int(obs["id"]),
            center=Point2D(*_xy_from_mapping_or_sequence(obs.get("center", obs))),
            width=float(obs["width"]),
            length=float(obs["length"]),
            height=float(obs["height"]),
            base_z=float(obs.get("base_z", 0.0)),
            cluster_id=obs.get("cluster_id"),
            form=str(obs.get("form", "block")),
        )
        for obs in raw["obstacles"]
    )
    return WorldMap(
        size_x=float(raw["size_x"]),
        size_y=float(raw["size_y"]),
        max_altitude=float(raw["max_altitude"]),
        seed=int(raw["seed"]),
        difficulty=str(raw["difficulty"]),
        start=Point2D(*_xy_from_mapping_or_sequence(raw["start"])),
        delivery_points=delivery_points,
        obstacles=obstacles,
    )


def _config_from_snapshot(snapshot: Mapping[str, Any] | None) -> SimulationConfig:
    """Reconstruct SimulationConfig from an info configuration_snapshot."""
    if not snapshot or "simulation" not in snapshot:
        return SimulationConfig()
    sim = snapshot["simulation"]
    drone_raw = sim.get("drone", {})
    lidar_raw = sim.get("lidar", {})
    return SimulationConfig(
        map_size_x=float(sim.get("map_size_x", 240.0)),
        map_size_y=float(sim.get("map_size_y", 180.0)),
        difficulty=str(sim.get("difficulty", "medium")),
        physics_dt=float(sim.get("physics_dt", 0.05)),
        agent_decision_interval=float(sim.get("agent_decision_interval", 0.5)),
        max_episode_time=float(sim.get("max_episode_time", 120.0)),
        lidar=LidarConfig(**lidar_raw) if lidar_raw else LidarConfig(),
        drone=DroneConfig(**drone_raw) if drone_raw else DroneConfig(),
    )


def episode_record_from_info(info: Mapping[str, Any]) -> EpisodeRecord:
    """Build an EpisodeRecord from ``Environment.get_info()`` or telemetry JSON.

    Only raw geometry, configuration, initial task definitions, and trajectory
    samples are used for evaluation. ``status`` and ``feasible`` are copied
    only into ``reported_status`` / ``reported_feasible`` for mismatch checks.
    """
    raw_world = info["world"]
    world = raw_world if isinstance(raw_world, WorldMap) else _world_from_mapping(raw_world)
    config_snapshot = info.get("configuration_snapshot") or info.get("config")
    config = _config_from_snapshot(config_snapshot)

    point_by_id = {pt.id: pt for pt in world.delivery_points}
    raw_tasks = info.get("initial_tasks")
    if raw_tasks:
        tasks = tuple(
            TaskSpec(
                task_id=int(t["task_id"]),
                x=float(point_by_id[int(t["delivery_point_id"])].position.x),
                y=float(point_by_id[int(t["delivery_point_id"])].position.y),
                radius=float(point_by_id[int(t["delivery_point_id"])].radius),
                mandatory=bool(t["mandatory"]),
                priority=float(t["priority"]),
                activation_time=float(t.get("activation_time", 0.0)),
                initial_tension=float(t.get("initial_tension", 0.0)),
                escalation_rate=float(t.get("escalation_rate", 0.0)),
                max_tension=float(t.get("max_tension", 100.0)),
            )
            for t in raw_tasks
        )
    else:
        task_states = info.get("task_states", {})
        tasks = tuple(
            TaskSpec(
                task_id=int(tid),
                x=float(point_by_id[int(tid)].position.x),
                y=float(point_by_id[int(tid)].position.y),
                radius=float(point_by_id[int(tid)].radius),
                mandatory=bool(state["mandatory"]),
                priority=float(state["priority"]),
                activation_time=float(state.get("activation_time", 0.0)),
                initial_tension=float(state.get("initial_tension", 0.0)),
                escalation_rate=float(state.get("escalation_rate", 0.0)),
                max_tension=float(state.get("max_tension", 100.0)),
            )
            for tid, state in sorted(task_states.items(), key=lambda item: int(item[0]))
        )

    trajectory = tuple(
        TrajectorySample(
            time=float(sample["time"]),
            x=float(sample["position"][0]),
            y=float(sample["position"][1]),
            z=float(sample["position"][2]),
            battery=float(sample["battery"]),
            heading=float(sample.get("heading", 0.0)),
        )
        for sample in info["trajectory"]
    )

    summary = info.get("summary") or {}
    reported_status = info.get("status") if info.get("status") is not None else summary.get("status")
    reported_feasible = info.get("feasible") if info.get("feasible") is not None else summary.get("feasible")

    return EpisodeRecord(
        world=world,
        config=config,
        tasks=tasks,
        trajectory=trajectory,
        reported_status=reported_status,
        reported_feasible=reported_feasible,
        events=tuple(info.get("events", ()) or ()),
    )