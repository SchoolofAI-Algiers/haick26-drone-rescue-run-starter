"""Shared data models for the rescue run world."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Tuple


@dataclass(frozen=True, slots=True)
class Point2D:
    """Point on the horizontal ground plane, in metres."""

    x: float
    y: float

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.x, self.y)):
            raise ValueError("Point2D coordinates must be finite numbers")

    def distance_to(self, other: Point2D) -> float:
        """Euclidean distance to another point."""
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5

    def __iter__(self):
        yield self.x
        yield self.y

    def to_tuple(self) -> tuple[float, float]:
        """Return (x, y) coordinates as a tuple."""
        return (self.x, self.y)

    def as_tuple(self) -> tuple[float, float]:
        """Alias for to_tuple()."""
        return (self.x, self.y)


@dataclass(frozen=True, slots=True)
class DeliveryPoint:
    """Possible first aid dropoff site on the ground plane.

    The generated map can contain multiple delivery sites.
    """

    id: int
    position: Point2D
    radius: float = 5.0

    def __post_init__(self) -> None:
        if isinstance(self.id, bool) or not isinstance(self.id, int) or self.id < 0:
            raise ValueError("DeliveryPoint id must be a non-negative integer")
        if not isinstance(self.position, Point2D):
            raise ValueError("DeliveryPoint position must be a Point2D")
        if not isinstance(self.radius, (int, float)) or not isfinite(self.radius) or self.radius <= 0:
            raise ValueError("DeliveryPoint radius must be a positive number")


@dataclass(frozen=True, slots=True)
class Obstacle:
    """Axis aligned rectangular obstacle with vertical extent.

    cluster_id=None refers to an individually scattered obstacle.
    non negative ids refer to a cluster of obstacles that are close together (belong to one island).
    """

    id: int
    center: Point2D
    width: float
    length: float
    height: float
    base_z: float = 0.0
    cluster_id: int | None = None
    form: str = "block"

    def __post_init__(self) -> None:
        if isinstance(self.id, bool) or not isinstance(self.id, int) or self.id < 0:
            raise ValueError("Obstacle id must be a non-negative integer")
        if not isinstance(self.center, Point2D):
            raise ValueError("Obstacle center must be a Point2D")
        if self.cluster_id is not None and (
            isinstance(self.cluster_id, bool) or not isinstance(self.cluster_id, int) or self.cluster_id < 0
        ):
            raise ValueError("Obstacle cluster_id must be None or a non-negative integer")

        dimensions = (self.width, self.length, self.height)
        if not all(isfinite(value) and value > 0 for value in dimensions):
            raise ValueError("Obstacle width, length and height must be finite and positive")
        if not isfinite(self.base_z) or self.base_z < 0:
            raise ValueError("Obstacle base_z must be finite and non-negative")
        if not isinstance(self.form, str) or not self.form.strip():
            raise ValueError("Obstacle form must be a non-empty string")

    @classmethod
    def from_bounds(
        cls,
        id: int,
        x_min: float,
        y_min: float,
        x_max: float,
        y_max: float,
        height: float,
        base_z: float = 0.0,
        cluster_id: int | None = None,
        form: str = "block",
    ) -> Obstacle:
        """Create an Obstacle from explicit axis-aligned bounds."""
        width = x_max - x_min
        length = y_max - y_min
        center = Point2D((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)
        return cls(
            id=id,
            center=center,
            width=width,
            length=length,
            height=height,
            base_z=base_z,
            cluster_id=cluster_id,
            form=form,
        )

    @property
    def x_min(self) -> float:
        return self.center.x - self.width / 2.0

    @property
    def x_max(self) -> float:
        return self.center.x + self.width / 2.0

    @property
    def y_min(self) -> float:
        return self.center.y - self.length / 2.0

    @property
    def y_max(self) -> float:
        return self.center.y + self.length / 2.0

    @property
    def top_z(self) -> float:
        """Upper z coordinate of the obstacle."""
        return self.base_z + self.height

    @property
    def footprint(self) -> Tuple[float, float, float, float]:
        """Returns (x_min, x_max, y_min, y_max)."""
        return (self.x_min, self.x_max, self.y_min, self.y_max)

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        """Returns bounding box as (x_min, y_min, x_max, y_max)."""
        return (self.x_min, self.y_min, self.x_max, self.y_max)

    def contains_point_2d(self, px: float, py: float) -> bool:
        """Check if 2D coordinate (px, py) lies inside the obstacle footprint."""
        return self.x_min <= px <= self.x_max and self.y_min <= py <= self.y_max


@dataclass(frozen=True, slots=True)
class WorldMap:
    """The generated 2.5D world.

    max_altitude is the drone's nominal vertical operating limit
    with obstacles being allowed to extend above it.
    """

    size_x: float
    size_y: float
    max_altitude: float
    seed: int
    difficulty: str
    start: Point2D
    delivery_points: tuple[DeliveryPoint, ...]
    obstacles: tuple[Obstacle, ...]

    def __post_init__(self) -> None:
        if not all(isfinite(value) and value > 0 for value in (self.size_x, self.size_y, self.max_altitude)):
            raise ValueError("World dimensions and max_altitude must be finite and positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("WorldMap seed must be an integer")
        if not isinstance(self.difficulty, str) or not self.difficulty.strip():
            raise ValueError("WorldMap difficulty must be a non-empty string")
        if not isinstance(self.start, Point2D):
            raise TypeError("WorldMap start must be a Point2D")

        deliveries = tuple(self.delivery_points)
        obstacles = tuple(self.obstacles)
        object.__setattr__(self, "delivery_points", deliveries)
        object.__setattr__(self, "obstacles", obstacles)

        if not self.contains(self.start):
            raise ValueError("Start must lie inside the map")
        if not deliveries:
            raise ValueError("WorldMap must contain at least one delivery point")
        if any(not isinstance(point, DeliveryPoint) for point in deliveries):
            raise TypeError("delivery_points must contain DeliveryPoint objects")
        if any(not isinstance(obstacle, Obstacle) for obstacle in obstacles):
            raise TypeError("obstacles must contain Obstacle objects")
        if any(not self.contains(point.position) for point in deliveries):
            raise ValueError("All delivery points must lie inside the map")
        if len({point.id for point in deliveries}) != len(deliveries):
            raise ValueError("Delivery point IDs must be unique within a map")
        if len({obstacle.id for obstacle in obstacles}) != len(obstacles):
            raise ValueError("Obstacle IDs must be unique within a map")

        for obstacle in obstacles:
            if (
                obstacle.x_min < 0
                or obstacle.y_min < 0
                or obstacle.x_max > self.size_x
                or obstacle.y_max > self.size_y
            ):
                raise ValueError(f"Obstacle {obstacle.id} lies outside the map boundaries")

    def contains(self, point: Point2D | tuple[float, float]) -> bool:
        """Check if a point lies inside the map boundaries."""
        px = point.x if isinstance(point, Point2D) else float(point[0])
        py = point.y if isinstance(point, Point2D) else float(point[1])
        return 0.0 <= px <= self.size_x and 0.0 <= py <= self.size_y

    @property
    def width(self) -> float:
        return self.size_x

    @property
    def depth(self) -> float:
        return self.size_y

    @property
    def bounds(self) -> tuple[float, float]:
        """Dimensions as (width, depth)."""
        return (self.size_x, self.size_y)

    @property
    def delivery_positions(self) -> tuple[Point2D, ...]:
        """Return the delivery point positions as a tuple."""
        return tuple(site.position for site in self.delivery_points)

    @property
    def clustered_obstacles(self) -> tuple[Obstacle, ...]:
        """All obstacles that belong to a named architectural cluster."""
        return tuple(obstacle for obstacle in self.obstacles if obstacle.cluster_id is not None)

    @property
    def scattered_obstacles(self) -> tuple[Obstacle, ...]:
        """All obstacles that are individually scattered."""
        return tuple(obstacle for obstacle in self.obstacles if obstacle.cluster_id is None)
