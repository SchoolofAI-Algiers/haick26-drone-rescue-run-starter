"""Centralized configuration for the HAICK26 drone rescue simulation."""

from dataclasses import dataclass, field
import math


@dataclass(frozen=True, slots=True)
class DroneConfig:
    """Physical, battery and damage parameters of the drone."""

    # Flight envelope
    max_speed: float = 12.0
    max_acceleration: float = 4.0
    max_turn_rate: float = math.radians(90.0)
    max_vertical_speed: float = 3.0
    min_altitude: float = 0.0
    max_altitude: float = 25.0
    radius: float = 0.5

    # Battery model
    battery_base_drain: float = 0.0031
    battery_speed_drain: float = 0.0080
    battery_climb_drain: float = 0.0100
    battery_damage_penalty: float = 1.5

    # Damage model
    body_damage_ratio: float = 0.5
    rear_acceleration_penalty_max: float = 0.6
    side_drift_scale: float = 2.0
    min_acceleration_factor: float = 0.1

    # Destruction thresholds
    critical_body_damage: float = 1.0
    critical_average_damage: float = 0.85

    def __post_init__(self) -> None:
        positive = (
            self.max_speed,
            self.max_acceleration,
            self.max_turn_rate,
            self.max_vertical_speed,
            self.radius,
        )

        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Drone physical limits and radius must be positive.")

        if not (
            math.isfinite(self.min_altitude)
            and math.isfinite(self.max_altitude)
            and self.min_altitude < self.max_altitude
        ):
            raise ValueError("Invalid drone altitude limits.")

        non_negative = (
            self.battery_base_drain,
            self.battery_speed_drain,
            self.battery_climb_drain,
            self.battery_damage_penalty,
            self.body_damage_ratio,
            self.rear_acceleration_penalty_max,
            self.side_drift_scale,
        )

        if not all(math.isfinite(v) and v >= 0 for v in non_negative):
            raise ValueError("Battery and damage parameters must be non-negative.")

        bounded = (
            self.min_acceleration_factor,
            self.critical_body_damage,
            self.critical_average_damage,
        )

        if not all(math.isfinite(v) and 0 <= v <= 1 for v in bounded):
            raise ValueError("Acceleration and destruction thresholds must be in [0, 1].")


@dataclass(frozen=True, slots=True)
class LidarConfig:
    """Configuration of the simulated LiDAR sensor."""

    num_rays: int = 32
    max_range: float = 30.0
    noise_std: float = 0.0
    front_impact_max_reduction: float = 0.75
    minimum_range_ratio: float = 0.10

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_rays, bool)
            or not isinstance(self.num_rays, int)
            or self.num_rays < 1
        ):
            raise ValueError("LiDAR ray count must be a positive integer.")

        if not math.isfinite(self.max_range) or self.max_range <= 0:
            raise ValueError("LiDAR range must be positive and finite.")

        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("LiDAR noise must be finite and non-negative.")

        if (
            not math.isfinite(self.front_impact_max_reduction)
            or not 0.0 <= self.front_impact_max_reduction <= 1.0
        ):
            raise ValueError(
                "Front-impact LiDAR reduction must be finite and in [0, 1]."
            )

        if (
            not math.isfinite(self.minimum_range_ratio)
            or not 0.0 < self.minimum_range_ratio <= 1.0
        ):
            raise ValueError(
                "Minimum LiDAR range ratio must be finite and in (0, 1]."
            )


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Configuration of the World and simulation execution."""

    # World generation
    map_size_x: float = 240.0
    map_size_y: float = 180.0
    difficulty: str = "medium"

    # Simulation timing
    physics_dt: float = 0.05
    agent_decision_interval: float = 0.5
    max_episode_time: float = 120.0

    # Sensor configuration
    lidar: LidarConfig = field(default_factory=LidarConfig)

    # Drone configuration
    drone: DroneConfig = field(default_factory=DroneConfig)

    def __post_init__(self) -> None:
        dimensions = (self.map_size_x, self.map_size_y)

        if not all(math.isfinite(v) and v > 0 for v in dimensions):
            raise ValueError("Map dimensions must be positive and finite.")

        if not isinstance(self.difficulty, str) or not self.difficulty.strip():
            raise ValueError("Difficulty must be a non-empty string.")

        timing = (
            self.physics_dt,
            self.agent_decision_interval,
            self.max_episode_time,
        )

        if not all(math.isfinite(v) and v > 0 for v in timing):
            raise ValueError("Simulation timing values must be positive and finite.")

        ratio = self.agent_decision_interval / self.physics_dt

        if not math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                "Agent decision interval must be an integer multiple "
                "of the physics timestep."
            )

        if not isinstance(self.lidar, LidarConfig):
            raise TypeError("lidar must be a LidarConfig instance.")

        if not isinstance(self.drone, DroneConfig):
            raise TypeError("drone must be a DroneConfig instance.")