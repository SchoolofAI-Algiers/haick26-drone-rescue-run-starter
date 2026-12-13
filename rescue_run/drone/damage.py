"""Damage and physical degradation model for the rescue drone."""

import math

from rescue_run.common.config import DroneConfig
from .state import DamageState


VALID_HIT_SIDES = {
    "front",
    "left",
    "right",
    "rear",
}


def apply_impact(
    damage: DamageState,
    hit_side: str,
    severity: float = 0.2,
    config: DroneConfig | None = None,
) -> DamageState:
    """Apply an impact to the drone.

    Hit sides:
        front, left, right, rear

    Severity must be between 0 and 1.
    """

    cfg = config if config is not None else DroneConfig()

    severity = float(severity)

    if hit_side not in VALID_HIT_SIDES:
        raise ValueError(f"Invalid impact side: {hit_side}")

    if not math.isfinite(severity) or not 0.0 <= severity <= 1.0:
        raise ValueError("Severity must be between 0 and 1.")

    if hit_side == "front":
        damage.front = min(1.0, damage.front + severity)

    elif hit_side in ("left", "right"):
        damage.side = min(1.0, damage.side + severity)

        damage.side_sign = (
            1.0 if hit_side == "left" else -1.0
        )

    elif hit_side == "rear":
        damage.rear = min(1.0, damage.rear + severity)

    damage.body = min(
        1.0,
        damage.body + severity * cfg.body_damage_ratio,
    )

    return damage


def is_drone_destroyed(
    damage: DamageState,
    config: DroneConfig | None = None,
) -> bool:
    """Determine whether the drone has sustained critical damage."""

    cfg = config if config is not None else DroneConfig()

    average_damage = (
        damage.front
        + damage.rear
        + damage.side
        + damage.body
    ) / 4.0

    return (
        damage.body >= cfg.critical_body_damage
        or average_damage >= cfg.critical_average_damage
    )


def get_modified_acceleration(
    base_accel: float,
    damage: DamageState,
    config: DroneConfig | None = None,
) -> float:
    """Reduce forward acceleration according to rear damage."""

    cfg = config if config is not None else DroneConfig()

    base_accel = float(base_accel)

    if not math.isfinite(base_accel) or base_accel < 0:
        raise ValueError("base_accel must be finite and non-negative.")

    penalty = 1.0 - (
        cfg.rear_acceleration_penalty_max * damage.rear
    )

    return base_accel * max(
        cfg.min_acceleration_factor,
        penalty,
    )


def get_sideways_drift(
    damage: DamageState,
    config: DroneConfig | None = None,
) -> float:
    """Calculate lateral drift caused by side damage."""

    cfg = config if config is not None else DroneConfig()

    return (
        damage.side
        * cfg.side_drift_scale
        * damage.side_sign
    )