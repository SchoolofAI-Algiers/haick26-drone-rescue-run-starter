"""Configurable physical dynamics of the rescue drone."""

from __future__ import annotations

import math

from rescue_run.common.config import DroneConfig
from .state import DroneState


TAU = 0.3  # Response time of turn and climb rates (seconds)


def approach(current: float, target: float, max_change: float) -> float:
    """Move current toward target by at most max_change."""
    delta = target - current
    delta = max(-max_change, min(max_change, delta))
    return current + delta


def wrap_angle(angle: float) -> float:
    """Wrap an angle into [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clip(value: float, low: float, high: float) -> float:
    """Clip a value between lower and upper limits."""
    return max(low, min(high, value))


class Drone:
    """Drone with configurable physical limits and flight dynamics.

    Action = [speed, turn, climb]

    Each action component is normalized to [-1, 1]:
        speed: -1 = stop, +1 = maximum forward speed
        turn:  -1 = maximum right turn, +1 = maximum left turn
        climb: -1 = maximum descent, +1 = maximum climb
    """

    def __init__(
        self,
        state: DroneState | None = None,
        config: DroneConfig | None = None,
    ) -> None:
        self.config = config if config is not None else DroneConfig()
        self.state = state if state is not None else DroneState()
        self.accel = 0.0

        if not isinstance(self.state, DroneState):
            raise TypeError("state must be a DroneState instance.")

        self._validate_altitude(self.state.z)

    def _validate_altitude(self, altitude: float) -> None:
        if not math.isfinite(altitude):
            raise ValueError("Drone altitude must be finite.")

        if not (
            self.config.min_altitude
            <= altitude
            <= self.config.max_altitude
        ):
            raise ValueError(
                f"Altitude must be between {self.config.min_altitude} "
                f"and {self.config.max_altitude} m."
            )

    def reset(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        heading: float = 0.0,
    ) -> DroneState:
        """Reset drone state while retaining its configuration."""

        values = (x, y, z, heading)

        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Drone reset values must be finite.")

        self._validate_altitude(float(z))

        self.state = DroneState(
            x=float(x),
            y=float(y),
            z=float(z),
            heading=wrap_angle(float(heading)),
        )

        self.accel = 0.0
        return self.state

    def step(
        self,
        action,
        dt: float,
        accel_scale: float = 1.0,
        drift: float = 0.0,
    ) -> DroneState:
        """Advance the drone by one physics timestep.

        accel_scale:
            Multiplier applied to the acceleration limit.

        drift:
            Sideways speed in m/s, positive toward the left.
        """

        dt = float(dt)

        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite.")

        accel_scale = float(accel_scale)
        drift = float(drift)

        if not math.isfinite(accel_scale) or accel_scale < 0:
            raise ValueError("accel_scale must be finite and non-negative.")

        if not math.isfinite(drift):
            raise ValueError("drift must be finite.")

        try:
            values = [float(value) for value in action]
        except (TypeError, ValueError) as exc:
            raise ValueError("Action must contain three finite values.") from exc

        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError(
                "Action must contain three finite values: "
                "[speed, turn, climb]."
            )

        a_speed, a_turn, a_climb = (
            clip(value, -1.0, 1.0) for value in values
        )

        s = self.state
        cfg = self.config

        # Desired physical commands
        target_speed = (a_speed + 1.0) / 2.0 * cfg.max_speed
        target_turn = a_turn * cfg.max_turn_rate
        target_vz = a_climb * cfg.max_vertical_speed

        # Gradual acceleration
        old_speed = s.speed

        s.speed = approach(
            s.speed,
            target_speed,
            cfg.max_acceleration * accel_scale * dt,
        )

        self.accel = (s.speed - old_speed) / dt

        # Gradual response to turning and climbing commands
        alpha = min(1.0, dt / TAU)

        s.turn_rate += (target_turn - s.turn_rate) * alpha
        s.vz += (target_vz - s.vz) * alpha

        # Update horizontal position and heading
        s.heading = wrap_angle(s.heading + s.turn_rate * dt)

        c = math.cos(s.heading)
        sn = math.sin(s.heading)

        s.x += (s.speed * c - drift * sn) * dt
        s.y += (s.speed * sn + drift * c) * dt

        # Update altitude and enforce flight envelope
        s.z += s.vz * dt

        if s.z <= cfg.min_altitude or s.z >= cfg.max_altitude:
            s.z = clip(
                s.z,
                cfg.min_altitude,
                cfg.max_altitude,
            )
            s.vz = 0.0

        return s