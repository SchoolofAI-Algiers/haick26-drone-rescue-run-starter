"""LiDAR sensing simulation for the 2.5D world.

Simulates planar rangefinder beams emitting uniformly around the drone.
Uses 2D ray-AABB intersection with an altitude filter against 3D obstacles.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from rescue_run.common.config import LidarConfig
from rescue_run.world.models import Obstacle, WorldMap




def ray_aabb_intersection_2d(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    max_range: float,
) -> float | None:
    """Compute the distance from ray origin (ox, oy) along direction (dx, dy) to an AABB.

    Uses the slab method in 2D. Safely handles parallel rays without division by zero.

    Args:
        ox: Ray origin X.
        oy: Ray origin Y.
        dx: Normalized ray direction X.
        dy: Normalized ray direction Y.
        x_min: Box minimum X.
        y_min: Box minimum Y.
        x_max: Box maximum X.
        y_max: Box maximum Y.
        max_range: Maximum search distance.

    Returns:
        Intersection distance t >= 0.0 if hit occurs within max_range, else None.
    """
    b_x_min = min(x_min, x_max)
    b_x_max = max(x_min, x_max)
    b_y_min = min(y_min, y_max)
    b_y_max = max(y_min, y_max)

    # X-slab intersection
    if abs(dx) < 1e-12:
        if ox < b_x_min or ox > b_x_max:
            return None
        tx_min = -math.inf
        tx_max = math.inf
    else:
        inv_dx = 1.0 / dx
        t1 = (b_x_min - ox) * inv_dx
        t2 = (b_x_max - ox) * inv_dx
        tx_min = min(t1, t2)
        tx_max = max(t1, t2)

    # Y-slab intersection
    if abs(dy) < 1e-12:
        if oy < b_y_min or oy > b_y_max:
            return None
        ty_min = -math.inf
        ty_max = math.inf
    else:
        inv_dy = 1.0 / dy
        t1 = (b_y_min - oy) * inv_dy
        t2 = (b_y_max - oy) * inv_dy
        ty_min = min(t1, t2)
        ty_max = max(t1, t2)

    t_enter = max(tx_min, ty_min)
    t_exit = min(tx_max, ty_max)

    # Miss conditions: slabs do not overlap, or box is entirely behind the origin
    if t_enter > t_exit or t_exit <= 0.0:
        return None

    # If origin is inside the box, distance to obstacle is 0.0
    hit_dist = max(0.0, t_enter)
    if hit_dist > max_range:
        return None

    return hit_dist


class LidarSensor:
    """Simulated 2.5D LiDAR sensor.

    Emits rays uniformly around the drone on the horizontal plane.
    An obstacle is detected only if the drone's altitude is strictly below
    the obstacle's height (z < obstacle.height).
    """

    def __init__(
        self,
        config: LidarConfig | None = None,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialize the LiDAR sensor.

        Args:
            config: Sensor configuration. Defaults to LidarConfig().
            seed: Optional seed for Gaussian noise random number generator.
            rng: Optional custom numpy Generator instance.
        """
        self.config = config if config is not None else LidarConfig()
        if rng is not None:
            self.rng = rng
        else:
            self.rng = np.random.default_rng(seed)

    def get_ray_angles(self, yaw: float = 0.0) -> np.ndarray:
        """Return the absolute horizontal angles (in radians) of all rays.

        Args:
            yaw: Drone heading angle in radians.

        Returns:
            np.ndarray of shape (num_rays,) containing angles in radians.
        """
        num_rays = self.config.num_rays
        increments = np.arange(num_rays, dtype=np.float64) * (2.0 * np.pi / num_rays)
        return yaw + increments

    def measure(
        self,
        world_map: WorldMap,
        position: tuple[float, float, float] | Sequence[float],
        yaw: float,
        *,
        max_range: float | None = None,
    ) -> np.ndarray:
        """Measure distances to obstacles in the world map.

        Spans rays uniformly across 360 degrees (2*pi / num_rays increments
        relative to the drone's yaw). An obstacle is only detected if the
        drone's altitude (position[2]) is strictly BELOW the obstacle's height
        (z < obstacle.height).

        Args:
            world_map: WorldMap instance containing obstacles.
            position: Drone 3D position (x, y, z) in ENU coordinates.
            yaw: Drone orientation yaw in radians.

        Returns:
            np.ndarray of shape (num_rays,) with float distances in meters.
            Unobstructed rays return max_range.
        """
        if hasattr(position, "x") and hasattr(position, "y") and hasattr(position, "z"):
            px = float(position.x)
            py = float(position.y)
            pz = float(position.z)
        else:
            px = float(position[0])
            py = float(position[1])
            pz = float(position[2])
        yaw_rad = float(yaw)

        num_rays = self.config.num_rays
        configured_max_range = float(self.config.max_range)

        if max_range is None:
            max_range = configured_max_range
        else:
            max_range = float(max_range)
            if (
                not math.isfinite(max_range)
                or max_range <= 0.0
                or max_range > configured_max_range + 1e-9
            ):
                raise ValueError(
                    "Effective LiDAR range must be finite, positive, "
                    "and no greater than the configured maximum."
                )
            max_range = min(max_range, configured_max_range)

        distances = np.full(num_rays, max_range, dtype=np.float64)

        # Critical Altitude Filter: obstacle is only detected if drone altitude intersects obstacle vertical span
        candidate_obstacles = [
            obs
            for obs in world_map.obstacles
            if getattr(obs, "base_z", 0.0) <= pz < getattr(obs, "top_z", obs.height)
        ]

        if candidate_obstacles:
            angle_step = (2.0 * math.pi) / num_rays
            for i in range(num_rays):
                angle = yaw_rad + i * angle_step
                dx = math.cos(angle)
                dy = math.sin(angle)

                closest_dist = max_range
                for obs in candidate_obstacles:
                    hit = ray_aabb_intersection_2d(
                        ox=px,
                        oy=py,
                        dx=dx,
                        dy=dy,
                        x_min=obs.x_min,
                        y_min=obs.y_min,
                        x_max=obs.x_max,
                        y_max=obs.y_max,
                        max_range=closest_dist,
                    )
                    if hit is not None and hit < closest_dist:
                        closest_dist = hit

                distances[i] = closest_dist

        # Optional Gaussian noise
        if self.config.noise_std > 0.0:
            noise = self.rng.normal(0.0, self.config.noise_std, size=num_rays)
            distances = np.clip(distances + noise, 0.0, max_range)

        return distances
