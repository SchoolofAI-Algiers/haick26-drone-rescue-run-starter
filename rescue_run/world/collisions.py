"""Collision detection for the 2.5D world.

Simulates physical collision checks between a cylindrical/circular drone footprint
and axis-aligned bounding box (AABB) obstacles with 3D height limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from rescue_run.common.config import DroneConfig
from rescue_run.world.models import Obstacle, WorldMap


class CollisionSide(str, Enum):
    """Impact sector on the drone's horizontal perimeter."""

    FRONT = "front"
    LEFT = "left"
    RIGHT = "right"
    REAR = "rear"


@dataclass
class CollisionInfo:
    """Detailed result of a collision check.

    Attributes:
        collided: Whether a collision occurred.
        side: Impact sector in drone body frame (FRONT, LEFT, RIGHT, REAR).
        normal: Unit contact normal (nx, ny) pointing away from the obstacle.
        penetration_depth: Overlap depth in meters (> 0 when collided).
        obstacle_id: Identifier of the collided obstacle, if available.
    """

    collided: bool
    side: CollisionSide | None = None
    normal: tuple[float, float] | None = None
    penetration_depth: float = 0.0
    obstacle_id: str | int | None = None
    time_fraction: float | None = None
    contact_position: tuple[float, float, float] | None = None


def circle_aabb_intersection_2d(
    cx: float,
    cy: float,
    radius: float,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> tuple[bool, float, tuple[float, float]]:
    """Compute 2D circle vs AABB collision.

    Args:
        cx: Circle center X.
        cy: Circle center Y.
        radius: Circle radius (> 0).
        x_min: AABB minimum X.
        y_min: AABB minimum Y.
        x_max: AABB maximum X.
        y_max: AABB maximum Y.

    Returns:
        A tuple of (collided, penetration_depth, normal_away_from_obstacle):
            - collided: True if the circle intersects the AABB footprint.
            - penetration_depth: Depth of penetration in meters.
            - normal_away_from_obstacle: Unit vector (nx, ny) pointing away from the obstacle.
    """
    # Check if circle center is strictly outside the AABB
    clamped_x = max(x_min, min(cx, x_max))
    clamped_y = max(y_min, min(cy, y_max))

    dx = cx - clamped_x
    dy = cy - clamped_y
    dist_sq = dx * dx + dy * dy

    # Circle center is inside or on the edge of the AABB
    if dist_sq < 1e-12:
        # Distance to each of the four bounding edges
        d_left = cx - x_min
        d_right = x_max - cx
        d_bottom = cy - y_min
        d_top = y_max - cy

        min_d = min(d_left, d_right, d_bottom, d_top)
        penetration = radius + min_d

        if min_d == d_left:
            normal = (-1.0, 0.0)
        elif min_d == d_right:
            normal = (1.0, 0.0)
        elif min_d == d_bottom:
            normal = (0.0, -1.0)
        else:
            normal = (0.0, 1.0)

        return True, penetration, normal

    # Circle center is outside the AABB
    if dist_sq < radius * radius:
        dist = math.sqrt(dist_sq)
        penetration = radius - dist
        # Normal points from the closest surface point towards circle center (away from obstacle)
        normal = (dx / dist, dy / dist)
        return True, penetration, normal

    return False, 0.0, (0.0, 0.0)


def classify_collision_side(
    normal_away: tuple[float, float],
    yaw: float,
) -> CollisionSide:
    """Classify the impact sector in the drone's body frame.

    Args:
        normal_away: Contact normal (nx, ny) pointing away from the obstacle.
        yaw: Drone heading in radians (0 = East/+X, pi/2 = North/+Y).

    Returns:
        CollisionSide: FRONT, LEFT, RIGHT, or REAR sector.
    """
    # The relative contact vector pointing from drone to obstacle is -normal
    vx = -normal_away[0]
    vy = -normal_away[1]

    # Rotate vector into drone body frame by -yaw
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    x_b = vx * cos_yaw + vy * sin_yaw
    y_b = -vx * sin_yaw + vy * cos_yaw

    alpha = math.atan2(y_b, x_b)

    # Sectors:
    # FRONT: [-pi/4, pi/4]
    # LEFT:  [pi/4, 3*pi/4]
    # REAR:  [3*pi/4, pi] U [-pi, -3*pi/4]
    # RIGHT: [-3*pi/4, -pi/4]
    pi = math.pi
    if -pi / 4.0 <= alpha <= pi / 4.0:
        return CollisionSide.FRONT
    if pi / 4.0 < alpha <= 3.0 * pi / 4.0:
        return CollisionSide.LEFT
    if -3.0 * pi / 4.0 <= alpha < -pi / 4.0:
        return CollisionSide.RIGHT
    return CollisionSide.REAR



def _segment_aabb_overlap_intervals(
    start: tuple[float, float],
    end: tuple[float, float],
    obstacle: Obstacle,
    radius: float,
) -> list[tuple[float, float]]:
    """Return parameter intervals where a moving circle intersects an AABB.

    The circle center follows a linear segment. Distance to the rectangle is
    piecewise quadratic; splitting at the four rectangle planes gives exact
    contact intervals for a circular footprint (including rounded corners).
    """
    x0, y0 = start
    x1, y1 = end
    dx, dy = x1 - x0, y1 - y0
    breakpoints = [0.0, 1.0]

    for boundary, origin, delta in (
        (obstacle.x_min, x0, dx),
        (obstacle.x_max, x0, dx),
        (obstacle.y_min, y0, dy),
        (obstacle.y_max, y0, dy),
    ):
        if abs(delta) > 1e-15:
            fraction = (boundary - origin) / delta
            if 0.0 < fraction < 1.0:
                breakpoints.append(fraction)

    breakpoints = sorted(set(breakpoints))
    intervals: list[tuple[float, float]] = []
    eps = 1e-12

    for lo, hi in zip(breakpoints[:-1], breakpoints[1:]):
        if hi - lo <= eps:
            continue

        midpoint = 0.5 * (lo + hi)
        xm = x0 + dx * midpoint
        ym = y0 + dy * midpoint

        if xm < obstacle.x_min:
            ax, bx = dx, x0 - obstacle.x_min
        elif xm > obstacle.x_max:
            ax, bx = dx, x0 - obstacle.x_max
        else:
            ax, bx = 0.0, 0.0

        if ym < obstacle.y_min:
            ay, by = dy, y0 - obstacle.y_min
        elif ym > obstacle.y_max:
            ay, by = dy, y0 - obstacle.y_max
        else:
            ay, by = 0.0, 0.0

        # Solve (ax*t + bx)^2 + (ay*t + by)^2 <= radius^2.
        qa = ax * ax + ay * ay
        qb = 2.0 * (ax * bx + ay * by)
        qc = bx * bx + by * by - radius * radius

        if qa <= eps:
            # A zero quadratic coefficient also implies a constant distance.
            if qc <= eps:
                intervals.append((lo, hi))
            continue

        discriminant = qb * qb - 4.0 * qa * qc
        if discriminant < -eps:
            continue

        root_delta = math.sqrt(max(0.0, discriminant))
        root1 = (-qb - root_delta) / (2.0 * qa)
        root2 = (-qb + root_delta) / (2.0 * qa)
        entry = max(lo, root1)
        exit_ = min(hi, root2)

        if entry <= exit_ + eps:
            intervals.append((max(lo, entry), min(hi, exit_)))

    if not intervals:
        return []

    intervals.sort()
    merged = [intervals[0]]
    for lo, hi in intervals[1:]:
        previous_lo, previous_hi = merged[-1]
        if lo <= previous_hi + 1e-10:
            merged[-1] = (previous_lo, max(previous_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _segment_vertical_overlap_interval(
    z0: float,
    z1: float,
    base_z: float,
    top_z: float,
) -> tuple[float, float] | None:
    """Return the interval where z(t) is in the obstacle's [base_z, top_z).

    A returned lower endpoint can be the infimum at top_z when descending;
    the actual trajectory is inside the obstacle immediately after it.
    """
    dz = z1 - z0
    if abs(dz) <= 1e-15:
        return (0.0, 1.0) if base_z <= z0 < top_z else None

    if dz > 0.0:
        lo = max(0.0, (base_z - z0) / dz)
        hi = min(1.0, (top_z - z0) / dz)
    else:
        lo = max(0.0, (top_z - z0) / dz)
        hi = min(1.0, (base_z - z0) / dz)

    if hi < lo - 1e-12:
        return None

    if hi - lo <= 1e-12:
        z = z0 + dz * lo
        if not base_z <= z < top_z:
            return None
    return max(0.0, lo), min(1.0, hi)

class CollisionDetector:
    """Detects collisions between a drone and 2.5D world obstacles."""

    def __init__(
        self,
        drone_radius: float | None = None,
        *,
        drone_config: DroneConfig | None = None,
    ) -> None:
        """Initialize detector with the configured drone collision radius.

        An explicit radius overrides the configuration for diagnostic use.
        """
        config = drone_config if drone_config is not None else DroneConfig()

        if not isinstance(config, DroneConfig):
            raise TypeError("drone_config must be a DroneConfig instance.")

        radius = config.radius if drone_radius is None else float(drone_radius)

        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Drone radius must be positive and finite.")

        self.drone_config = config
        self.drone_radius = radius

    def check_collision(
        self,
        world_map: WorldMap,
        position: tuple[float, float, float] | Sequence[float],
        yaw: float,
    ) -> CollisionInfo:
        """Check for collision between drone and obstacles in the world map.

        Args:
            world_map: Map containing obstacles.
            position: Drone 3D position (x, y, z) in meters.
            yaw: Drone heading angle in radians.

        Returns:
            CollisionInfo detailing collision state, impact side, contact normal,
            penetration depth, and obstacle ID.
        """
        if hasattr(position, "x") and hasattr(position, "y") and hasattr(position, "z"):
            px = float(position.x)
            py = float(position.y)
            pz = float(position.z)
        else:
            px = float(position[0])
            py = float(position[1])
            pz = float(position[2])
        yaw = float(yaw)

        best_collision: CollisionInfo | None = None

        for obstacle in world_map.obstacles:
            # Critical Altitude Filter: collision occurs ONLY if z intersects obstacle vertical span
            base_z = getattr(obstacle, "base_z", 0.0)
            top_z = getattr(obstacle, "top_z", obstacle.height)
            if pz >= top_z or pz < base_z:
                continue

            collided, penetration, normal = circle_aabb_intersection_2d(
                cx=px,
                cy=py,
                radius=self.drone_radius,
                x_min=obstacle.x_min,
                y_min=obstacle.y_min,
                x_max=obstacle.x_max,
                y_max=obstacle.y_max,
            )

            if collided:
                if best_collision is None or penetration > best_collision.penetration_depth:
                    side = classify_collision_side(normal, yaw)
                    best_collision = CollisionInfo(
                        collided=True,
                        side=side,
                        normal=normal,
                        penetration_depth=penetration,
                        obstacle_id=obstacle.id,
                    )

        if best_collision is not None:
            return best_collision

        return CollisionInfo(collided=False)

    def check_segment_collision(
        self,
        world_map: WorldMap,
        start_position: tuple[float, float, float] | Sequence[float],
        end_position: tuple[float, float, float] | Sequence[float],
        start_yaw: float,
        end_yaw: float,
    ) -> CollisionInfo:
        """Detect the first collision along a linear movement segment.

        The horizontal drone footprint is swept continuously against each AABB.
        Vertical overlap uses the existing obstacle convention [base_z, top_z).
        ``time_fraction`` is the first contact parameter in [0, 1], and
        ``contact_position`` is the interpolated drone-center position.
        """
        def coordinates(value: Sequence[float]) -> tuple[float, float, float]:
            if all(hasattr(value, name) for name in ("x", "y", "z")):
                result = (float(value.x), float(value.y), float(value.z))
            else:
                try:
                    if len(value) != 3:
                        raise ValueError
                    result = tuple(float(component) for component in value)
                except (TypeError, ValueError, IndexError) as exc:
                    raise ValueError(
                        "Positions must contain exactly three finite coordinates."
                    ) from exc
            if not all(math.isfinite(component) for component in result):
                raise ValueError("Position coordinates must be finite.")
            return result

        if not isinstance(world_map, WorldMap):
            raise TypeError("world_map must be a WorldMap instance.")

        p0 = coordinates(start_position)
        p1 = coordinates(end_position)
        start_yaw = float(start_yaw)
        end_yaw = float(end_yaw)
        if not math.isfinite(start_yaw) or not math.isfinite(end_yaw):
            raise ValueError("Headings must be finite.")

        heading_delta = (end_yaw - start_yaw + math.pi) % (2.0 * math.pi) - math.pi
        best_collision: CollisionInfo | None = None
        best_fraction: float | None = None
        best_obstacle_id: int | None = None

        for obstacle in world_map.obstacles:
            horizontal_intervals = _segment_aabb_overlap_intervals(
                (p0[0], p0[1]),
                (p1[0], p1[1]),
                obstacle,
                self.drone_radius,
            )
            if not horizontal_intervals:
                continue

            vertical_interval = _segment_vertical_overlap_interval(
                p0[2], p1[2], obstacle.base_z, obstacle.top_z
            )
            if vertical_interval is None:
                continue

            vertical_lo, vertical_hi = vertical_interval
            contact_fraction: float | None = None
            for horizontal_lo, horizontal_hi in horizontal_intervals:
                overlap_lo = max(horizontal_lo, vertical_lo)
                overlap_hi = min(horizontal_hi, vertical_hi)
                if overlap_lo > overlap_hi + 1e-10:
                    continue

                # A zero-duration overlap is valid only if its exact altitude
                # satisfies the half-open vertical interval.
                if overlap_hi - overlap_lo <= 1e-12:
                    contact_z = p0[2] + (p1[2] - p0[2]) * overlap_lo
                    if not obstacle.base_z <= contact_z < obstacle.top_z:
                        continue

                contact_fraction = min(1.0, max(0.0, overlap_lo))
                break

            if contact_fraction is None:
                continue

            t = contact_fraction
            x = p0[0] + (p1[0] - p0[0]) * t
            y = p0[1] + (p1[1] - p0[1]) * t
            z = p0[2] + (p1[2] - p0[2]) * t
            yaw = start_yaw + heading_delta * t
            contact_position = (float(x), float(y), float(z))

            closest_x = max(obstacle.x_min, min(x, obstacle.x_max))
            closest_y = max(obstacle.y_min, min(y, obstacle.y_max))
            nx, ny = x - closest_x, y - closest_y
            normal_length = math.hypot(nx, ny)
            if normal_length > 1e-12:
                normal = (nx / normal_length, ny / normal_length)
            else:
                # The center is inside/on the rectangle: use its nearest face.
                face_distances = (
                    (x - obstacle.x_min, (-1.0, 0.0)),
                    (obstacle.x_max - x, (1.0, 0.0)),
                    (y - obstacle.y_min, (0.0, -1.0)),
                    (obstacle.y_max - y, (0.0, 1.0)),
                )
                normal = min(face_distances, key=lambda item: item[0])[1]

            penetration = 0.0
            if t <= 1e-10:
                static = self.check_collision(world_map, contact_position, yaw)
                if static.collided and static.obstacle_id == obstacle.id:
                    penetration = static.penetration_depth
                    if static.normal is not None:
                        normal = static.normal

            # Ignore zero-time tangential or outward movement from
            # exact contact. Inward movement remains a collision.
            if t <= 1e-10 and penetration <= 1e-10:
                dx = p1[0] - p0[0]
                dy = p1[1] - p0[1]
                normal_motion = normal[0] * dx + normal[1] * dy

                vertical_entry_at_start = (
                    (
                        p0[2] >= obstacle.top_z - 1e-10
                        and p1[2] < p0[2] - 1e-10
                    )
                    or (
                        p0[2] <= obstacle.base_z + 1e-10
                        and p1[2] > p0[2] + 1e-10
                    )
                )

                if (
                    normal_motion >= -1e-10
                    and not vertical_entry_at_start
                ):
                    continue

            candidate = CollisionInfo(
                collided=True,
                side=classify_collision_side(normal, yaw),
                normal=normal,
                penetration_depth=float(penetration),
                obstacle_id=obstacle.id,
                time_fraction=float(t),
                contact_position=contact_position,
            )

            if (
                best_fraction is None
                or t < best_fraction - 1e-10
                or (
                    abs(t - best_fraction) <= 1e-10
                    and obstacle.id < best_obstacle_id
                )
            ):
                best_fraction = t
                best_obstacle_id = obstacle.id
                best_collision = candidate

        return best_collision if best_collision is not None else CollisionInfo(collided=False)
