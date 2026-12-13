"""Battery consumption model for the rescue drone."""

import math

from rescue_run.common.config import DroneConfig
from .state import DroneState, DamageState


def battery_drain_rate(
    state: DroneState,
    damage: DamageState,
    config: DroneConfig | None = None,
) -> float:
    """Return the normalized battery drain rate for the supplied state.

    This is the same rate used by :func:`update_battery`. The Environment uses
    it to locate battery depletion within a physics substep.
    """
    cfg = config if config is not None else DroneConfig()
    speed_ratio = state.speed / cfg.max_speed
    base_drain = cfg.battery_base_drain
    speed_drain = cfg.battery_speed_drain * speed_ratio**2
    climb_drain = cfg.battery_climb_drain * max(0.0, state.vz)
    damage_multiplier = 1.0 + damage.body * cfg.battery_damage_penalty
    return float((base_drain + speed_drain + climb_drain) * damage_multiplier)


def update_battery(
    state: DroneState,
    damage: DamageState,
    dt: float,
    config: DroneConfig | None = None,
) -> float:
    """Calculate remaining battery after one timestep.

    Consumption depends on:
        - Base power consumption.
        - Horizontal speed.
        - Positive vertical climb rate.
        - Structural damage.
    """

    cfg = config if config is not None else DroneConfig()

    dt = float(dt)

    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite.")

    total_drain_rate = battery_drain_rate(state, damage, cfg)

    return max(
        0.0,
        state.battery - total_drain_rate * dt,
    )