"""Independent swept hard-constraint, delivery, and tie-breaking checks.

All geometric and resource checks operate directly on consecutive
``TrajectorySample`` pairs, ``WorldMap`` geometry, ``TaskSpec`` definitions,
and ``SimulationConfig`` / ``DroneConfig`` bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from rescue_run.eval.records import (
    DeliveryEvent,
    EpisodeRecord,
    FailureType,
    TrajectorySample,
    ViolationEvent,
)
from rescue_run.world.collisions import CollisionDetector
from rescue_run.world.models import Point2D

# Explicit tolerance for comparing event timestamps / segment fractions.
# Matches Environment's 1e-10 tie-breaking window so exact simultaneous events
# are resolved deterministically rather than by floating-point noise.
EVENT_TIME_TOLERANCE: float = 1e-10

# Deterministic precedence for simultaneous hard physical failures:
# COLLISION > OUT_OF_BOUNDS > ALTITUDE_OUT_OF_BOUNDS > BATTERY_DEPLETED.
HARD_FAILURE_PRECEDENCE: dict[FailureType, int] = {
    FailureType.COLLISION: 0,
    FailureType.OUT_OF_BOUNDS: 1,
    FailureType.ALTITUDE_OUT_OF_BOUNDS: 2,
    FailureType.BATTERY_DEPLETED: 3,
    FailureType.TIME_LIMIT_EXCEEDED: 4,
}


@dataclass(frozen=True, slots=True)
class SweepResult:
    """Output of sweeping an episode trajectory for events and termination."""

    deliveries: tuple[DeliveryEvent, ...]
    violations: tuple[ViolationEvent, ...]
    effective_trajectory: tuple[TrajectorySample, ...]
    t_end: float
    terminal_battery: float


def segment_bounds_exit_fraction(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    size_x: float,
    size_y: float,
    radius: float,
) -> float | None:
    """Return the first fraction in [0, 1] where the drone exits legal XY bounds.

    The legal center region is the closed rectangle [r_d, L_x - r_d] x [r_d, L_y - r_d].
    """
    x0, y0 = float(start_xy[0]), float(start_xy[1])
    x1, y1 = float(end_xy[0]), float(end_xy[1])
    lower = float(radius)
    upper_x = float(size_x) - lower
    upper_y = float(size_y) - lower

    if not (lower <= x0 <= upper_x and lower <= y0 <= upper_y):
        return 0.0
    if lower <= x1 <= upper_x and lower <= y1 <= upper_y:
        return None

    candidates: list[float] = []
    dx = x1 - x0
    dy = y1 - y0
    if x1 < lower and dx < 0.0:
        candidates.append((lower - x0) / dx)
    elif x1 > upper_x and dx > 0.0:
        candidates.append((upper_x - x0) / dx)

    if y1 < lower and dy < 0.0:
        candidates.append((lower - y0) / dy)
    elif y1 > upper_y and dy > 0.0:
        candidates.append((upper_y - y0) / dy)

    valid = [min(1.0, max(0.0, val)) for val in candidates if -1e-12 <= val <= 1.0 + 1e-12]
    return min(valid) if valid else None


def segment_altitude_exit_fraction(
    z0: float,
    z1: float,
    z_min: float,
    z_max: float,
) -> float | None:
    """Return the first fraction in [0, 1] where z(t) exits [z_min, z_max]."""
    if not (z_min <= z0 <= z_max):
        return 0.0
    if z_min <= z1 <= z_max:
        return None

    dz = z1 - z0
    if abs(dz) <= 1e-15:
        return None

    if z1 < z_min:
        fraction = (z_min - z0) / dz
    else:
        fraction = (z_max - z0) / dz
    return float(min(1.0, max(0.0, fraction)))


def segment_battery_depletion_fraction(b0: float, b1: float) -> float | None:
    """Return the first fraction in [0, 1] where battery reaches <= 0."""
    if b0 <= 1e-12:
        return 0.0
    if b1 > 1e-12:
        return None
    drain = b0 - b1
    if drain <= 1e-15:
        return 1.0
    return float(min(1.0, max(0.0, b0 / drain)))


def segment_circle_entry_fraction(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    center_xy: tuple[float, float],
    radius: float,
) -> float | None:
    """Return the first segment fraction entering a horizontal delivery circle.

    Preserves the documented reset edge case: if the drone starts inside the
    circle and remains inside at the segment end, service is recorded at
    fraction 1.0 (end of substep); if it starts inside and exits, at 0.0.
    """
    x0, y0 = float(start_xy[0]), float(start_xy[1])
    x1, y1 = float(end_xy[0]), float(end_xy[1])
    cx, cy = float(center_xy[0]), float(center_xy[1])
    dx = x1 - x0
    dy = y1 - y0
    ox = x0 - cx
    oy = y0 - cy
    r_sq = float(radius) * float(radius)

    start_inside = ox * ox + oy * oy <= r_sq + 1e-12
    if start_inside:
        ex, ey = x1 - cx, y1 - cy
        end_inside = ex * ex + ey * ey <= r_sq + 1e-12
        return 1.0 if end_inside else 0.0

    qa = dx * dx + dy * dy
    if qa <= 1e-15:
        return None

    qb = 2.0 * (ox * dx + oy * dy)
    qc = ox * ox + oy * oy - r_sq
    discriminant = qb * qb - 4.0 * qa * qc
    if discriminant < -1e-12:
        return None

    root_delta = math.sqrt(max(0.0, discriminant))
    entry = (-qb - root_delta) / (2.0 * qa)
    exit_ = (-qb + root_delta) / (2.0 * qa)

    if exit_ < -1e-12 or entry > 1.0 + 1e-12:
        return None
    if max(0.0, entry) > min(1.0, exit_) + 1e-12:
        return None

    return float(min(1.0, max(0.0, entry)))


def _interpolate_sample(
    s0: TrajectorySample,
    s1: TrajectorySample,
    fraction: float,
    *,
    battery_override: float | None = None,
) -> TrajectorySample:
    """Linearly interpolate position, time, battery, and wrapped heading."""
    t = float(min(1.0, max(0.0, fraction)))
    heading_delta = (s1.heading - s0.heading + math.pi) % (2.0 * math.pi) - math.pi
    heading = (s0.heading + heading_delta * t + math.pi) % (2.0 * math.pi) - math.pi
    battery = (
        float(battery_override)
        if battery_override is not None
        else float(s0.battery + (s1.battery - s0.battery) * t)
    )
    return TrajectorySample(
        time=float(s0.time + (s1.time - s0.time) * t),
        x=float(s0.x + (s1.x - s0.x) * t),
        y=float(s0.y + (s1.y - s0.y) * t),
        z=float(s0.z + (s1.z - s0.z) * t),
        battery=battery,
        heading=float(heading),
    )


def _check_initial_sample(
    sample: TrajectorySample,
    record: EpisodeRecord,
    detector: CollisionDetector,
) -> ViolationEvent | None:
    """Verify hard constraints at the initial sample (t_0)."""
    drone_cfg = record.config.drone
    world = record.world
    pos = (sample.x, sample.y, sample.z)

    candidates: list[ViolationEvent] = []

    collision = detector.check_collision(world, pos, sample.heading)
    if collision.collided:
        candidates.append(
            ViolationEvent(
                event_type=FailureType.COLLISION,
                time=sample.time,
                position=pos,
                details={
                    "obstacle_id": collision.obstacle_id,
                    "penetration_depth": float(collision.penetration_depth),
                },
            )
        )

    if not (
        drone_cfg.radius <= sample.x <= world.size_x - drone_cfg.radius
        and drone_cfg.radius <= sample.y <= world.size_y - drone_cfg.radius
    ):
        candidates.append(
            ViolationEvent(
                event_type=FailureType.OUT_OF_BOUNDS,
                time=sample.time,
                position=pos,
            )
        )

    if not (drone_cfg.min_altitude <= sample.z <= drone_cfg.max_altitude):
        candidates.append(
            ViolationEvent(
                event_type=FailureType.ALTITUDE_OUT_OF_BOUNDS,
                time=sample.time,
                position=pos,
            )
        )

    if sample.battery <= 1e-12 or not math.isclose(sample.battery, 1.0, abs_tol=1e-9):
        candidates.append(
            ViolationEvent(
                event_type=FailureType.BATTERY_DEPLETED,
                time=sample.time,
                position=pos,
                details={"initial_battery": float(sample.battery)},
            )
        )

    if sample.time > record.config.max_episode_time + EVENT_TIME_TOLERANCE:
        candidates.append(
            ViolationEvent(
                event_type=FailureType.TIME_LIMIT_EXCEEDED,
                time=sample.time,
                position=pos,
            )
        )

    if not candidates:
        return None
    return min(candidates, key=lambda ev: HARD_FAILURE_PRECEDENCE[ev.event_type])


def _position_touches_obstacle(
    position: tuple[float, float, float],
    obstacle_id: int | str,
    record: EpisodeRecord,
) -> bool:
    """Check whether the drone remains geometrically in contact with an obstacle."""
    obstacle = next(
        (item for item in record.world.obstacles if item.id == obstacle_id),
        None,
    )
    if obstacle is None:
        return False

    x, y, z = map(float, position)
    if not obstacle.base_z <= z < obstacle.top_z:
        return False

    dx = max(obstacle.x_min - x, 0.0, x - obstacle.x_max)
    dy = max(obstacle.y_min - y, 0.0, y - obstacle.y_max)
    radius = record.config.drone.radius
    tolerance = max(1e-6, radius * 1e-5)
    return abs(math.hypot(dx, dy) - radius) <= tolerance


def _matching_nonterminal_collision_event(
    record: EpisodeRecord,
    collision,
    collision_time: float,
    used_event_indices: set[int],
) -> int | None:
    """Match a continued noncritical impact to independently detected geometry."""
    detected_position = collision.contact_position
    if detected_position is None:
        return None

    try:
        detected_position = tuple(float(value) for value in detected_position)
    except (TypeError, ValueError):
        return None

    if len(detected_position) != 3:
        return None

    time_tolerance = max(EVENT_TIME_TOLERANCE, 1e-6)
    position_tolerance = max(1e-6, record.config.drone.radius * 1e-5)

    for index, event in enumerate(record.events):
        if index in used_event_indices:
            continue
        if event.get("type") not in {"COLLISION", "COLLISION_CONTACT"}:
            continue
        if event.get("collision_continued") is not True:
            continue
        if event.get("drone_destroyed") is not False:
            continue
        if event.get("obstacle_id") != collision.obstacle_id:
            continue

        try:
            event_time = float(event["time"])
            event_position = tuple(
                float(value) for value in event["contact_position"]
            )
        except (KeyError, TypeError, ValueError):
            continue

        if len(event_position) != 3:
            continue
        if abs(event_time - collision_time) > time_tolerance:
            continue
        if any(
            abs(actual - recorded) > position_tolerance
            for actual, recorded in zip(detected_position, event_position)
        ):
            continue

        return index

    return None


def sweep_episode_trajectory(record: EpisodeRecord) -> SweepResult:
    """Sweep the trajectory segments to detect deliveries and hard failures.

    At any exact timestamp tie (within ``EVENT_TIME_TOLERANCE``), events are
    resolved in strict precedence:
        COLLISION > OUT_OF_BOUNDS > ALTITUDE_OUT_OF_BOUNDS > BATTERY_DEPLETED > DELIVERY.
    Hard physical failures terminate the sweep immediately at the interpolated
    event timestamp, and the returned ``effective_trajectory`` ends there.
    """
    world = record.world
    drone_cfg = record.config.drone
    t_max = record.config.max_episode_time
    detector = CollisionDetector(drone_config=drone_cfg)

    samples = record.trajectory
    s_init = samples[0]

    initial_violation = _check_initial_sample(s_init, record, detector)
    if initial_violation is not None:
        return SweepResult(
            deliveries=(),
            violations=(initial_violation,),
            effective_trajectory=(s_init,),
            t_end=float(s_init.time),
            terminal_battery=float(max(0.0, s_init.battery)),
        )

    effective_trajectory: list[TrajectorySample] = [s_init]
    deliveries: list[DeliveryEvent] = []
    served_ids: set[int] = set()
    used_collision_event_indices: set[int] = set()
    active_contact_obstacle_id: int | str | None = None
    task_by_id = {task.task_id: task for task in record.tasks}

    for s0, s1 in zip(samples, samples[1:]):
        dt = s1.time - s0.time
        # Check whether the segment exceeds the configured mission horizon T_max.
        exceeds_horizon = s1.time > t_max + EVENT_TIME_TOLERANCE
        if exceeds_horizon and dt > 1e-15:
            horizon_fraction = max(0.0, min(1.0, (t_max - s0.time) / dt))
        else:
            horizon_fraction = 1.0

        # 1. Gather hard-failure candidates in [0, horizon_fraction].
        hard_candidates: list[tuple[float, FailureType, dict]] = []

        collision = detector.check_segment_collision(
            world,
            (s0.x, s0.y, s0.z),
            (s1.x, s1.y, s1.z),
            s0.heading,
            s1.heading,
        )
        if collision.collided:
            c_frac = float(
                collision.time_fraction
                if collision.time_fraction is not None else 1.0
            )
            if c_frac <= horizon_fraction + EVENT_TIME_TOLERANCE:
                continuing_contact = (
                    active_contact_obstacle_id == collision.obstacle_id
                    and c_frac <= 1e-10
                )

                if continuing_contact:
                    contact_position = collision.contact_position
                    endpoint = (s1.x, s1.y, s1.z)
                    tolerance = max(
                        1e-6,
                        record.config.drone.radius * 1e-5,
                    )
                    try:
                        endpoint_matches_contact = (
                            contact_position is not None
                            and len(contact_position) == 3
                            and all(
                                abs(float(contact_position[i]) - endpoint[i])
                                <= tolerance
                                for i in range(3)
                            )
                        )
                    except (TypeError, ValueError):
                        endpoint_matches_contact = False

                    if (
                        collision.penetration_depth > tolerance
                        or not endpoint_matches_contact
                    ):
                        hard_candidates.append(
                            (
                                c_frac,
                                FailureType.COLLISION,
                                {
                                    "obstacle_id": collision.obstacle_id,
                                    "penetration_depth": float(
                                        collision.penetration_depth
                                    ),
                                },
                            )
                        )
                else:
                    collision_time = float(s0.time + c_frac * dt)
                    matched_event_index = _matching_nonterminal_collision_event(
                        record,
                        collision,
                        collision_time,
                        used_collision_event_indices,
                    )

                    # A permitted impact must end this segment at contact.
                    if matched_event_index is not None:
                        contact_position = collision.contact_position
                        endpoint = (s1.x, s1.y, s1.z)
                        tolerance = max(
                            1e-6,
                            record.config.drone.radius * 1e-5,
                        )
                        try:
                            contact_matches_endpoint = (
                                contact_position is not None
                                and len(contact_position) == 3
                                and all(
                                    abs(float(contact_position[i]) - endpoint[i])
                                    <= tolerance
                                    for i in range(3)
                                )
                            )
                        except (TypeError, ValueError):
                            contact_matches_endpoint = False

                        if not contact_matches_endpoint:
                            matched_event_index = None

                    if matched_event_index is None:
                        hard_candidates.append(
                            (
                                c_frac,
                                FailureType.COLLISION,
                                {
                                    "obstacle_id": collision.obstacle_id,
                                    "penetration_depth": float(
                                        collision.penetration_depth
                                    ),
                                },
                            )
                        )
                    else:
                        used_collision_event_indices.add(matched_event_index)
                        active_contact_obstacle_id = collision.obstacle_id
        elif active_contact_obstacle_id is not None:
            endpoint = (s1.x, s1.y, s1.z)
            if not _position_touches_obstacle(
                endpoint,
                active_contact_obstacle_id,
                record,
            ):
                active_contact_obstacle_id = None

        bounds_frac = segment_bounds_exit_fraction(
            (s0.x, s0.y),
            (s1.x, s1.y),
            world.size_x,
            world.size_y,
            drone_cfg.radius,
        )
        if bounds_frac is not None and bounds_frac <= horizon_fraction + EVENT_TIME_TOLERANCE:
            hard_candidates.append((bounds_frac, FailureType.OUT_OF_BOUNDS, {}))

        alt_frac = segment_altitude_exit_fraction(
            s0.z, s1.z, drone_cfg.min_altitude, drone_cfg.max_altitude
        )
        if alt_frac is not None and alt_frac <= horizon_fraction + EVENT_TIME_TOLERANCE:
            hard_candidates.append((alt_frac, FailureType.ALTITUDE_OUT_OF_BOUNDS, {}))

        bat_frac = segment_battery_depletion_fraction(s0.battery, s1.battery)
        if bat_frac is not None and bat_frac <= horizon_fraction + EVENT_TIME_TOLERANCE:
            hard_candidates.append((bat_frac, FailureType.BATTERY_DEPLETED, {}))

        if exceeds_horizon:
            hard_candidates.append((horizon_fraction, FailureType.TIME_LIMIT_EXCEEDED, {"t_max": t_max}))

        # Resolve earliest hard failure using strict precedence on ties.
        hard_frac: float | None = None
        hard_type: FailureType | None = None
        hard_details: dict = {}
        if hard_candidates:
            earliest_frac = min(item[0] for item in hard_candidates)
            # Convert fraction tolerance to time-compatible tolerance on this segment.
            frac_tol = EVENT_TIME_TOLERANCE / dt if dt > 1e-15 else EVENT_TIME_TOLERANCE
            tied = [item for item in hard_candidates if abs(item[0] - earliest_frac) <= frac_tol]
            hard_frac, hard_type, hard_details = min(
                tied, key=lambda item: HARD_FAILURE_PRECEDENCE[item[1]]
            )

        # 2. Gather pending delivery candidates in this segment.
        delivery_candidates: list[tuple[float, int]] = []
        for task_id, task in sorted(task_by_id.items()):
            if task_id in served_ids:
                continue
            d_frac = segment_circle_entry_fraction(
                (s0.x, s0.y), (s1.x, s1.y), (task.x, task.y), task.radius
            )
            if d_frac is None:
                continue
            # Tasks are available from mission start. activation_time only
            # controls tension escalation and must not gate delivery eligibility.
            if d_frac > horizon_fraction + EVENT_TIME_TOLERANCE:
                continue
            delivery_candidates.append((d_frac, task_id))

        delivery_candidates.sort(key=lambda item: (item[0], item[1]))

        # 3. Record deliveries strictly before any hard failure.
        # At an exact tie, hard physical failure takes precedence over delivery.
        frac_tol = EVENT_TIME_TOLERANCE / dt if dt > 1e-15 else EVENT_TIME_TOLERANCE
        for d_frac, task_id in delivery_candidates:
            if hard_frac is not None and d_frac >= hard_frac - frac_tol:
                break
            task = task_by_id[task_id]
            d_sample = _interpolate_sample(s0, s1, d_frac)
            served_ids.add(task_id)
            deliveries.append(
                DeliveryEvent(
                    task_id=task_id,
                    time=d_sample.time,
                    position=(d_sample.x, d_sample.y, d_sample.z),
                    mandatory=task.mandatory,
                    priority=task.priority,
                )
            )

        # 4. If a hard failure occurred, truncate trajectory at the exact failure point.
        if hard_type is not None and hard_frac is not None:
            bat_override = 0.0 if hard_type is FailureType.BATTERY_DEPLETED else None
            terminal_sample = _interpolate_sample(
                s0, s1, hard_frac, battery_override=bat_override
            )
            if terminal_sample.time > effective_trajectory[-1].time + 1e-15 or hard_frac > 0.0:
                effective_trajectory.append(terminal_sample)
            violation = ViolationEvent(
                event_type=hard_type,
                time=terminal_sample.time,
                position=(terminal_sample.x, terminal_sample.y, terminal_sample.z),
                details=hard_details,
            )
            return SweepResult(
                deliveries=tuple(deliveries),
                violations=(violation,),
                effective_trajectory=tuple(effective_trajectory),
                t_end=float(terminal_sample.time),
                terminal_battery=float(max(0.0, terminal_sample.battery)),
            )

        effective_trajectory.append(s1)

    last = effective_trajectory[-1]
    return SweepResult(
        deliveries=tuple(deliveries),
        violations=(),
        effective_trajectory=tuple(effective_trajectory),
        t_end=float(last.time),
        terminal_battery=float(max(0.0, last.battery)),
    )
