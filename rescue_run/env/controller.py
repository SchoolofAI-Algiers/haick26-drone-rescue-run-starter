"""Obstacle-aware local waypoint navigation controller."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from rescue_run.common.config import SimulationConfig
from rescue_run.drone.state import DroneState
from rescue_run.world.models import Point2D


def _wrap_angle(angle: float) -> float:
    """Wrap an angle into [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _coerce_target(
    target: Point2D | Sequence[float],
) -> tuple[float, float]:
    """Convert a target into finite horizontal coordinates."""

    if isinstance(target, Point2D):
        x, y = target.x, target.y
    else:
        try:
            if len(target) != 2:
                raise ValueError("Target must contain exactly two coordinates.")
            x, y = float(target[0]), float(target[1])
        except (TypeError, IndexError) as exc:
            raise ValueError(
                "Target must be a Point2D or an (x, y) pair."
            ) from exc

    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Target coordinates must be finite.")

    return float(x), float(y)


class ObstacleAwareWaypointController:
    """Convert a horizontal waypoint into safe low-level drone commands.

    The controller uses:
        - Current drone state.
        - A horizontal LiDAR scan.
        - Known map dimensions.
        - A configurable safety margin.

    It does not access obstacle geometry.

    Returned action:
        [speed, turn, climb], with every component in [-1, 1].

    Navigation is reactive and local. It does not guarantee a globally
    feasible route or escape from every possible local minimum.
    """

    def __init__(
        self,
        config: SimulationConfig | None = None,
        *,
        safety_margin: float = 1.5,
        goal_tolerance: float = 2.0,
        turn_gain: float = 2.0,
        alignment_weight: float = 0.8,
        cruise_altitude: float = 5.0,
        altitude_control_distance: float = 3.0,
    ) -> None:
        self.config = config if config is not None else SimulationConfig()

        if not isinstance(self.config, SimulationConfig):
            raise TypeError("config must be a SimulationConfig instance.")

        numeric_parameters = (
            safety_margin,
            goal_tolerance,
            turn_gain,
            alignment_weight,
            cruise_altitude,
            altitude_control_distance,
        )

        if not all(math.isfinite(v) for v in numeric_parameters):
            raise ValueError("Controller parameters must be finite.")

        if safety_margin < 0:
            raise ValueError("safety_margin cannot be negative.")

        if goal_tolerance <= 0:
            raise ValueError("goal_tolerance must be positive.")

        if turn_gain <= 0:
            raise ValueError("turn_gain must be positive.")

        if not 0.0 <= alignment_weight <= 1.0:
            raise ValueError("alignment_weight must be between 0 and 1.")

        if altitude_control_distance <= 0:
            raise ValueError("altitude_control_distance must be positive.")

        drone_config = self.config.drone

        if not drone_config.min_altitude <= cruise_altitude <= drone_config.max_altitude:
            raise ValueError("Cruise altitude must lie inside the drone flight envelope.")

        self.safety_margin = float(safety_margin)
        self.goal_tolerance = float(goal_tolerance)
        self.turn_gain = float(turn_gain)
        self.alignment_weight = float(alignment_weight)
        self.clearance_weight = 1.0 - self.alignment_weight
        self.cruise_altitude = float(cruise_altitude)
        self.altitude_control_distance = float(altitude_control_distance)

        self._clearance_margin = drone_config.radius + self.safety_margin

        if (
            self.config.map_size_x <= 2.0 * self._clearance_margin
            or self.config.map_size_y <= 2.0 * self._clearance_margin
        ):
            raise ValueError("Map is too small for the configured safety margin.")

    def _boundary_clearance(
        self,
        x: float,
        y: float,
        direction_x: float,
        direction_y: float,
        max_range: float | None = None,
    ) -> float:
        """Distance before the drone center reaches the safe map boundary."""
        range_limit = (
            float(self.config.lidar.max_range)
            if max_range is None
            else float(max_range)
        )

        x_min = self._clearance_margin
        x_max = self.config.map_size_x - self._clearance_margin
        y_min = self._clearance_margin
        y_max = self.config.map_size_y - self._clearance_margin

        epsilon = 1e-10
        distances: list[float] = []

        if direction_x > epsilon:
            distances.append((x_max - x) / direction_x)
        elif direction_x < -epsilon:
            distances.append((x_min - x) / direction_x)

        if direction_y > epsilon:
            distances.append((y_max - y) / direction_y)
        elif direction_y < -epsilon:
            distances.append((y_min - y) / direction_y)

        if not distances:
            return range_limit

        # A negative distance means this direction moves farther outside
        # the safe rectangle.
        if any(distance < 0.0 for distance in distances):
            return 0.0

        return min(
            range_limit,
            min(distances),
        )

    def _candidate_clearances(
        self,
        state: DroneState,
        ranges: np.ndarray,
        max_range: float | None = None,
    ) -> np.ndarray:
        """Calculate conservative free travel distance for each LiDAR heading."""
        range_limit = (
            float(self.config.lidar.max_range)
            if max_range is None
            else float(max_range)
        )

        number_of_rays = self.config.lidar.num_rays
        angle_step = 2.0 * math.pi / number_of_rays

        ray_clearances = np.empty(number_of_rays, dtype=np.float64)

        for index in range(number_of_rays):
            angle = state.heading + index * angle_step

            dx = math.cos(angle)
            dy = math.sin(angle)

            boundary_distance = self._boundary_clearance(
                state.x,
                state.y,
                dx,
                dy,
                max_range=range_limit,
            )

            # LiDAR measures distance to the obstacle surface.
            # Reserve space for the physical drone radius and safety margin.
            obstacle_free_distance = max(
                0.0,
                float(ranges[index]) - self._clearance_margin,
            )

            ray_clearances[index] = min(
                obstacle_free_distance,
                boundary_distance,
            )

        # Use adjacent rays conservatively to account for the angular width
        # of obstacles and avoid relying on a single clear beam.
        sector_clearances = np.empty_like(ray_clearances)

        for index in range(number_of_rays):
            sector_clearances[index] = min(
                ray_clearances[(index - 1) % number_of_rays],
                ray_clearances[index],
                ray_clearances[(index + 1) % number_of_rays],
            )

        return sector_clearances

    def _select_heading(
        self,
        state: DroneState,
        target_angle: float,
        clearances: np.ndarray,
        max_range: float | None = None,
    ) -> tuple[float, float, bool]:
        """Select a candidate heading using alignment and clearance.

        Returns:
            Relative heading error, available clearance, emergency flag.
        """
        range_limit = (
            float(self.config.lidar.max_range)
            if max_range is None
            else float(max_range)
        )

        number_of_rays = self.config.lidar.num_rays
        angle_step = 2.0 * math.pi / number_of_rays

        speed = max(0.0, state.speed)
        cfg = self.config.drone

        # Approximate stopping distance plus one physics step of reaction.
        stopping_distance = (
            speed**2 / (2.0 * cfg.max_acceleration)
            + speed * self.config.physics_dt
        )

        # A direction with zero available clearance is not safe,
        # even when the drone is stationary.
        safe_mask = clearances > stopping_distance + 1e-6

        candidate_angles = np.arange(
            number_of_rays,
            dtype=np.float64,
        ) * angle_step

        alignment = np.cos(candidate_angles - target_angle)

        normalized_clearance = np.clip(
            clearances / range_limit,
            0.0,
            1.0,
        )

        emergency = not bool(np.any(safe_mask))

        if emergency:
            # If no direction currently offers enough stopping distance,
            # prioritize the clearest direction and brake.
            alignment_weight = 0.35
            clearance_weight = 0.65
        else:
            alignment_weight = self.alignment_weight
            clearance_weight = self.clearance_weight

        scores = (
            alignment_weight * alignment
            + clearance_weight * normalized_clearance
        )

        if not emergency:
            scores = np.where(safe_mask, scores, -np.inf)

        selected_index = int(np.argmax(scores))

        relative_heading = _wrap_angle(
            float(candidate_angles[selected_index])
        )

        return (
            relative_heading,
            float(clearances[selected_index]),
            emergency,
        )

    def compute_action(
        self,
        state: DroneState,
        target: Point2D | Sequence[float],
        lidar_readings: Sequence[float] | np.ndarray,
        *,
        lidar_max_range: float | None = None,
    ) -> np.ndarray:
        """Calculate normalized [speed, turn, climb] commands."""

        if not isinstance(state, DroneState):
            raise TypeError("state must be a DroneState instance.")

        state_values = (
            state.x,
            state.y,
            state.z,
            state.heading,
            state.speed,
        )

        if not all(math.isfinite(value) for value in state_values):
            raise ValueError("Drone state contains non-finite values.")

        target_x, target_y = _coerce_target(target)

        if not (
            0.0 <= target_x <= self.config.map_size_x
            and 0.0 <= target_y <= self.config.map_size_y
        ):
            raise ValueError("Target lies outside the map boundaries.")

        if lidar_max_range is None:
            range_limit = float(self.config.lidar.max_range)
        else:
            try:
                range_limit = float(lidar_max_range)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "lidar_max_range must be a finite positive number."
                ) from exc

        if (
            not math.isfinite(range_limit)
            or range_limit <= 0.0
            or range_limit > self.config.lidar.max_range + 1e-6
        ):
            raise ValueError(
                "lidar_max_range must be positive and no greater than "
                "the configured LiDAR maximum."
            )

        ranges = np.asarray(lidar_readings, dtype=np.float64)

        expected_shape = (self.config.lidar.num_rays,)

        if ranges.shape != expected_shape:
            raise ValueError(
                f"Expected {expected_shape[0]} LiDAR readings, "
                f"received shape {ranges.shape}."
            )

        if not np.all(np.isfinite(ranges)):
            raise ValueError("LiDAR readings must be finite.")

        if np.any(ranges < 0.0) or np.any(
            ranges > range_limit + 1e-6
        ):
            raise ValueError("LiDAR readings exceed the configured range.")

        ranges = np.clip(
            ranges,
            0.0,
            range_limit,
        )

        dx = target_x - state.x
        dy = target_y - state.y
        target_distance = math.hypot(dx, dy)

        # Altitude is controlled independently of horizontal navigation.
        altitude_error = self.cruise_altitude - state.z

        climb_action = _clip(
            altitude_error / self.altitude_control_distance,
            -1.0,
            1.0,
        )

        # Brake when the waypoint has been reached.
        if target_distance <= self.goal_tolerance:
            return np.array(
                [-1.0, 0.0, climb_action],
                dtype=np.float32,
            )

        target_angle = _wrap_angle(
            math.atan2(dy, dx) - state.heading
        )

        clearances = self._candidate_clearances(
            state,
            ranges,
            range_limit,
        )

        selected_heading, selected_clearance, emergency = (
            self._select_heading(
                state,
                target_angle,
                clearances,
                range_limit,
            )
        )

        # Desired turn rate is proportional to heading error.
        desired_turn_rate = self.turn_gain * selected_heading

        turn_action = _clip(
            desired_turn_rate / self.config.drone.max_turn_rate,
            -1.0,
            1.0,
        )

        if emergency:
            desired_speed = 0.0
            # Turn in place until sufficiently aligned with the
            # selected safe direction.
        elif abs(selected_heading) > math.radians(15.0):
            desired_speed = 0.0

        else:
            # Use clearance along the selected direction,
            # not the blocked direction directly ahead.
            available_distance = selected_clearance

            obstacle_speed_limit = math.sqrt(
                2.0
                * self.config.drone.max_acceleration
                * max(0.0, available_distance)
            )

            waypoint_speed_limit = math.sqrt(
                2.0
                * self.config.drone.max_acceleration
                * max(0.0, target_distance - self.goal_tolerance)
            )

            desired_speed = min(
                self.config.drone.max_speed,
                obstacle_speed_limit,
                waypoint_speed_limit,
            )

        # Convert desired physical speed into the Drone's normalized action.
        speed_action = (
            2.0 * desired_speed / self.config.drone.max_speed
        ) - 1.0

        return np.array(
            [
                _clip(speed_action, -1.0, 1.0),
                turn_action,
                climb_action,
            ],
            dtype=np.float32,
        )
