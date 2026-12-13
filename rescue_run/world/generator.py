""" seeded procedural generator in 2.5d

large XY play area, one starting base, several potential aid dropoff sites,
clustered brutalist style obstacles, additional isolated obstacles distributed
across the map, and that's pretty much it!
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, pi, sin, sqrt
import random
from typing import Sequence

from .models import DeliveryPoint, Obstacle, Point2D, WorldMap

@dataclass(frozen=True, slots=True)
class DifficultyConfig:
    """basically a set of parameters that control the procedural map density and obstacle character
    
    deterministic so the same config, dimensions and seed will always produce the same map
    """
    
    name: str
    cluster_count: tuple[int, int]
    obstacles_per_cluster: tuple[int, int]
    scattered_obstacles: tuple[int, int]
    cluster_spread: tuple[float, float]
    min_cluster_separation: float
    obstacle_gap: float
    inter_cluster_gap: float
    footprint_scale: tuple[float, float]
    height_scale: tuple[float, float]
    delivery_point_count: int = 6
    delivery_radius: float = 5.0
    start_clearance: float = 13.0
    delivery_clearance: float = 8.0
    max_attempts_per_obstacle: int = 10000
    
    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("DifficultyConfig name must not be empty")
        _validate_int_range("cluster_count", self.cluster_count, minimum=1)
        _validate_int_range("obstacles_per_cluster", self.obstacles_per_cluster, minimum=1)
        _validate_int_range("scattered_obstacles", self.scattered_obstacles, minimum=0)
        _validate_float_range("cluster_spread", self.cluster_spread, minimum=1e-6)
        _validate_float_range("footprint_scale", self.footprint_scale, minimum=1e-6)
        _validate_float_range("height_scale", self.height_scale, minimum=1e-6)
        for name, value in (
            ("min_cluster_separation", self.min_cluster_separation),
            ("obstacle_gap", self.obstacle_gap),
            ("inter_cluster_gap", self.inter_cluster_gap),
            ("delivery_radius", self.delivery_radius),
            ("start_clearance", self.start_clearance),
            ("delivery_clearance", self.delivery_clearance),
        ):
            if not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if value < 0 or (name != "obstacle_gap" and value == 0):
                raise ValueError(
                    f"{name} must be positive" if name != "obstacle_gap"
                    else f"{name} must be non-negative"
                )
        if (
            isinstance(self.delivery_point_count, bool)
            or not isinstance(self.delivery_point_count, int)
            or not 1 <= self.delivery_point_count <= 12
        ):
            raise ValueError("delivery_point_count must be an integer between 1 and 12")
        if (
            isinstance(self.max_attempts_per_obstacle, bool)
            or not isinstance(self.max_attempts_per_obstacle, int)
            or self.max_attempts_per_obstacle < 1
        ):
            raise ValueError("max_attempts_per_obstacle must be a positive integer")
        

def _validate_int_range(name: str, value: tuple[int, int], minimum: int) -> None:
    if (
        len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or value[0] < minimum
        or value[1] < value[0]
    ):
        raise ValueError(f"{name} must be an integer (min, max) range with min >= {minimum}")
    
def _validate_float_range(name: str, value: tuple[float, float], minimum: float) -> None:
    if (
        len(value) != 2
        or not all(isinstance(item, (int, float)) and isfinite(item) and minimum <= item for item in value)
        or value[1] < value[0]
    ):
        raise ValueError(f"{name} must be a valid positive (min, max) range")
    
# so the footprint gives each island a recognizable brutalist silhouette,
# narrow/tall pillars, heavy monoliths, broad blocks and horizontal slabs
_FORM_SPECS: dict[str, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = {
    "pillar": ((2.4, 4.8), (2.4, 4.8), (12.0, 30.0)),
    "monolith": ((4.0, 8.0), (4.0, 8.0), (18.0, 42.0)),
    "block": ((5.0, 11.0), (4.0, 10.0), (5.0, 18.0)),
    "slab": ((10.0, 18.0), (3.0, 7.0), (3.0, 10.0)),
}
_FORM_WEIGHTS = (0.30, 0.25, 0.30, 0.15)
_FORM_NAMES = tuple(_FORM_SPECS)

DIFFICULTY_PROFILES: dict[str, DifficultyConfig] = {
    "easy": DifficultyConfig(
        name="easy",
        cluster_count=(4, 5),
        obstacles_per_cluster=(5, 7),
        scattered_obstacles=(24, 32),
        cluster_spread=(13.0, 16.0),
        min_cluster_separation=30.0,
        obstacle_gap=1.4,
        inter_cluster_gap=6.0,
        footprint_scale=(0.78, 0.98),
        height_scale=(0.72, 0.98),
        delivery_point_count=6,
        delivery_clearance=9.0,
    ),
    "medium": DifficultyConfig(
        name="medium",
        cluster_count=(5, 7),
        obstacles_per_cluster=(6, 8),
        scattered_obstacles=(36, 48),
        cluster_spread=(14.0, 18.0),
        min_cluster_separation=29.0,
        obstacle_gap=1.1,
        inter_cluster_gap=5.0,
        footprint_scale=(0.90, 1.16),
        height_scale=(0.86, 1.12),
        delivery_point_count=6,
        delivery_clearance=8.0,
    ),
    "hard": DifficultyConfig(
        name="hard",
        cluster_count=(7, 9),
        obstacles_per_cluster=(7, 9),
        scattered_obstacles=(50, 66),
        cluster_spread=(16.0, 20.0),
        min_cluster_separation=28.0,
        obstacle_gap=0.9,
        inter_cluster_gap=4.5,
        footprint_scale=(1.00, 1.32),
        height_scale=(1.00, 1.30),
        delivery_point_count=6,
        delivery_clearance=7.0,
    ),
}

class MapGenerationError(RuntimeError):
    """raised when the requested map cannot be generated within constraints (too many obstacles, too small, etc)"""
    
def generate_map(
    seed: int,
    difficulty: str | DifficultyConfig = "medium",
    *,
    size_x: float = 240.0,
    size_y: float = 180.0,
    max_altitude: float = 25.0,
) -> WorldMap:
    """deterministic map generation
    
    returns a single WorldMap obj with one base, multiple delivery sites,
    grouped obstacles and isolated scattered ones
    """
    
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    for label, value in (("size_x", size_x), ("size_y", size_y), ("max_altitude", max_altitude)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a finite positive number")
    if size_x < 200.0 or size_y < 150.0:
        raise ValueError("Map dimensions must at least 200m x 150m to allow for obstacle clusters and delivery points")
    
    profile = _resolve_profile(difficulty)
    rng = random.Random(seed)
    
    start = _make_start(rng, float(size_x), float(size_y))
    deliveries = _make_delivery_points(
        rng=rng,
        size_x=float(size_x),
        size_y=float(size_y),
        count=profile.delivery_point_count,
        radius=profile.delivery_radius,
    )
    protected_zones = _protected_zones(start, deliveries, profile)
    
    cluster_count = rng.randint(*profile.cluster_count)
    cluster_centers = _place_cluster_centers(
        rng=rng,
        count=cluster_count,
        size_x=float(size_x),
        size_y=float(size_y),
        protected_zones=protected_zones,
        profile=profile,
    )
    
    obstacles: list[Obstacle] = []
    obstacle_id = 0
    # decided to keep the actual centres/spreads uses since an overconstrained island
    # can be relocated before its obstacles are committed
    actual_cluster_centers: list[Point2D] = []
    cluster_spreads: list[float] = []
    
    for cluster_id, preferred_center in enumerate(cluster_centers):
        target_count = rng.randint(*profile.obstacles_per_cluster)
        accepted_cluster: list[Obstacle] | None = None
        selected_center: Point2D | None = None
        selected_spread = 0.0
        last_error: MapGenerationError | None = None

        # we try the main center first. If any weird obstacles mess up the local fit,
        # fall back on set backup centers so bad rng doesn't leave us with half empty clusters
        for relocation_attempt in range(9):
            if relocation_attempt == 0:
                center = preferred_center
            else:
                reserved_centers = (
                    *actual_cluster_centers,
                    *cluster_centers[cluster_id + 1 :],
                )
                center = _sample_replacement_cluster_center(
                    rng=rng,
                    size_x=float(size_x),
                    size_y=float(size_y),
                    protected_zones=protected_zones,
                    reserved_centers=reserved_centers,
                    profile=profile,
                )
            spread = rng.uniform(*profile.cluster_spread)
            try:
                accepted_cluster = _place_obstacles(
                    rng=rng,
                    count=target_count,
                    start_id=obstacle_id,
                    cluster_id=cluster_id,
                    cluster_center=center,
                    cluster_spread=spread,
                    size_x=float(size_x),
                    size_y=float(size_y),
                    max_altitude=float(max_altitude),
                    protected_zones=protected_zones,
                    existing=obstacles,
                    profile=profile,
                    clustered=True,
                )
                selected_center = center
                selected_spread = spread
                break
            except MapGenerationError as exc:
                last_error = exc

        if accepted_cluster is None or selected_center is None:
            raise MapGenerationError(
                f"Could not place cluster {cluster_id} after 9 centre attempts. "
                f"Last placement issue: {last_error}"
            )

        obstacles.extend(accepted_cluster)
        actual_cluster_centers.append(selected_center)
        cluster_spreads.append(selected_spread)
        obstacle_id += len(accepted_cluster)
    
    scatter_count = rng.randint(*profile.scattered_obstacles)
    scattered = _place_obstacles(
        rng=rng,
        count=scatter_count,
        start_id=obstacle_id,
        cluster_id=None,
        cluster_center=None,
        cluster_spread=0.0,
        size_x=float(size_x),
        size_y=float(size_y),
        max_altitude=float(max_altitude),
        protected_zones=protected_zones,
        existing=obstacles,
        profile=profile,
        clustered=False,
        cluster_centers=actual_cluster_centers,
        cluster_spreads=cluster_spreads,
    )
    obstacles.extend(scattered)

    return WorldMap(
        size_x=float(size_x),
        size_y=float(size_y),
        max_altitude=float(max_altitude),
        seed=seed,
        difficulty=profile.name,
        start=start,
        delivery_points=tuple(deliveries),
        obstacles=tuple(obstacles),
    )
    
def _resolve_profile(difficulty: str | DifficultyConfig) -> DifficultyConfig:
    if isinstance(difficulty, DifficultyConfig):
        return difficulty
    if not isinstance(difficulty, str):
        raise TypeError("difficulty must be a preset name or DifficultyConfig")
    try:
        return DIFFICULTY_PROFILES[difficulty.lower()]
    except KeyError as exc:
        valid = ", ".join(DIFFICULTY_PROFILES)
        raise ValueError(f"Unknown difficulty {difficulty!r}; choose {valid}") from exc
    
def _make_start(rng: random.Random, size_x: float, size_y: float) -> Point2D:
    """base is always on the left side of the map, roughly centered vertically, with a bit of random jitter"""

    return Point2D(
        x=size_x * 0.075 + rng.uniform(-1.5, 1.5),
        y=size_y * 0.50 + rng.uniform(-5.0, 5.0),
    )
    
def _make_delivery_points(
    *, rng: random.Random, size_x: float, size_y: float, count: int, radius: float
) -> tuple[DeliveryPoint, ...]:
    """dropoff sites are spreadacross the map so they don't all bunch up in one corner
    Default setup puts 6 sites in a 3x2 grid with a bit of seed jitter
    and custom counts step up to a 4x3 grid for up to 12 sites
    """

    columns, rows = 3, 2
    if count > 6:
        columns, rows = 4, 3
    cells = [(column, row) for row in range(rows) for column in range(columns)]
    rng.shuffle(cells)
    sites: list[DeliveryPoint] = []
    for delivery_id, (column, row) in enumerate(cells[:count]):
        x_fraction = (column + 0.5) / columns
        y_fraction = (row + 0.5) / rows
        # first column shifted away from the base edge while retaining
        # broad distribution over the rest of the map
        x_fraction = 0.19 + x_fraction * 0.77
        x_jitter = size_x * (0.018 if columns == 3 else 0.012)
        y_jitter = size_y * 0.055
        position = Point2D(
            min(size_x - 18.0, max(38.0, size_x * x_fraction + rng.uniform(-x_jitter, x_jitter))),
            min(size_y - 18.0, max(18.0, size_y * y_fraction + rng.uniform(-y_jitter, y_jitter))),
        )
        sites.append(DeliveryPoint(id=delivery_id, position=position, radius=radius))
    return tuple(sites)

def _protected_zones(
    start: Point2D, deliveries: Sequence[DeliveryPoint], profile: DifficultyConfig
) -> tuple[tuple[Point2D, float], ...]:
    zones: list[tuple[Point2D, float]] = [(start, profile.start_clearance)]
    zones.extend(
        (site.position, site.radius + profile.delivery_clearance)
        for site in deliveries
    )
    return tuple(zones)

def _place_cluster_centers(
    *,
    rng: random.Random,
    count: int,
    size_x: float,
    size_y: float,
    protected_zones: Sequence[tuple[Point2D, float]],
    profile: DifficultyConfig,
) -> tuple[Point2D, ...]:
    """sample cluster centers that are not too close to each other or to the base/delivery sites"""

    centers: list[Point2D] = []
    max_spread = profile.cluster_spread[1]
    margin = max_spread + 11.0
    minimum_to_zone = max_spread * 0.45
    attempts = max(5000, count * 1600)

    for _ in range(attempts):
        if len(centers) == count:
            break
        candidate = Point2D(
            rng.uniform(margin, size_x - margin),
            rng.uniform(margin, size_y - margin),
        )
        if any(candidate.distance_to(point) < radius + minimum_to_zone
                for point, radius in protected_zones):
            continue
        if any(candidate.distance_to(other) < profile.min_cluster_separation
                for other in centers):
            continue
        centers.append(candidate)

    if len(centers) != count:
        raise MapGenerationError(
            f"Could place only {len(centers)}/{count} obstacle clusters. "
            "Try a larger map or a less restrictive custom difficulty profile."
        )
    return tuple(centers)

def _sample_replacement_cluster_center(
    *,
    rng: random.Random,
    size_x: float,
    size_y: float,
    protected_zones: Sequence[tuple[Point2D, float]],
    reserved_centers: Sequence[Point2D],
    profile: DifficultyConfig,
) -> Point2D:
    """find a new cluster center that is not too close to the base, delivery sites or other clusters"""

    max_spread = profile.cluster_spread[1]
    margin = max_spread + 11.0
    minimum_to_zone = max_spread * 0.45
    for _ in range(12000):
        candidate = Point2D(
            rng.uniform(margin, size_x - margin),
            rng.uniform(margin, size_y - margin),
        )
        if any(candidate.distance_to(point) < radius + minimum_to_zone
                for point, radius in protected_zones):
            continue
        if any(candidate.distance_to(other) < profile.min_cluster_separation
                for other in reserved_centers):
            continue
        return candidate
    raise MapGenerationError("Could not find a replacement location for an obstacle cluster")

def _sample_form(rng: random.Random) -> str:
    return rng.choices(_FORM_NAMES, weights=_FORM_WEIGHTS, k=1)[0]


def _make_obstacle(
    *, rng: random.Random, obstacle_id: int, cluster_id: int | None,
    center: Point2D, max_altitude: float, profile: DifficultyConfig,
) -> Obstacle:
    form = _sample_form(rng)
    width_range, length_range, height_range = _FORM_SPECS[form]
    footprint_scale = rng.uniform(*profile.footprint_scale)
    height_scale = rng.uniform(*profile.height_scale)
    width = rng.uniform(*width_range) * footprint_scale
    length = rng.uniform(*length_range) * footprint_scale
    # capped most structures around the ceiling, but let giant monoliths poke above it
    # so flying over everything isn't guaranteed
    height = min(
        rng.uniform(*height_range) * height_scale,
        max_altitude * 1.18,
    )
    return Obstacle(
        id=obstacle_id,
        center=center,
        width=width,
        length=length,
        height=height,
        base_z=0.0,
        cluster_id=cluster_id,
        form=form,
    )

def _place_obstacles(
    *,
    rng: random.Random,
    count: int,
    start_id: int,
    cluster_id: int | None,
    cluster_center: Point2D | None,
    cluster_spread: float,
    size_x: float,
    size_y: float,
    max_altitude: float,
    protected_zones: Sequence[tuple[Point2D, float]],
    existing: Sequence[Obstacle],
    profile: DifficultyConfig,
    clustered: bool,
    cluster_centers: Sequence[Point2D] = (),
    cluster_spreads: Sequence[float] = (),
) -> list[Obstacle]:
    """place all obstacles for a single cluster or the scattered ones
    
    returns list of all placed obstacles
    no shortcuts spawning fewer obstacles than the difficulty asked for would mess up game balance
    """

    placed: list[Obstacle] = []
    for local_index in range(count):
        accepted = False
        for _ in range(profile.max_attempts_per_obstacle):
            if clustered:
                assert cluster_center is not None
                angle = rng.uniform(0.0, 2.0 * pi)
                radius = cluster_spread * sqrt(rng.random())
                candidate_center = Point2D(
                    cluster_center.x + radius * cos(angle),
                    cluster_center.y + radius * sin(angle),
                )
            else:
                candidate_center = Point2D(
                    rng.uniform(12.0, size_x - 12.0),
                    rng.uniform(12.0, size_y - 12.0),
                )

            candidate = _make_obstacle(
                rng=rng,
                obstacle_id=start_id + local_index,
                cluster_id=cluster_id,
                center=candidate_center,
                max_altitude=max_altitude,
                profile=profile,
            )
            if not _inside_bounds(candidate, size_x, size_y):
                continue
            if not _clear_of_protected_zones(candidate, protected_zones):
                continue
            violates_spacing = False
            for other in (*existing, *placed):
                required_gap = (
                    profile.obstacle_gap
                    if candidate.cluster_id == other.cluster_id
                    else profile.inter_cluster_gap
                )
                if _rectangle_gap(candidate, other) < required_gap:
                    violates_spacing = True
                    break
            if violates_spacing:
                continue
            if not clustered and _too_close_to_cluster(
                candidate, cluster_centers, cluster_spreads
            ):
                continue
            placed.append(candidate)
            accepted = True
            break

        if not accepted:
            scope = f"cluster {cluster_id}" if clustered else "scattered obstacles"
            raise MapGenerationError(
                f"Could place only {len(placed)}/{count} obstacles in {scope}. "
                "Try a larger map or adjust the custom difficulty constraints."
            )
    return placed


def _inside_bounds(obstacle: Obstacle, size_x: float, size_y: float) -> bool:
    return (
        obstacle.x_min >= 0.0
        and obstacle.y_min >= 0.0
        and obstacle.x_max <= size_x
        and obstacle.y_max <= size_y
    )


def _rectangle_gap(a: Obstacle, b: Obstacle) -> float:
    """shortest XY distance between two rectangle boundaries (zero if touching/overlap)"""

    gap_x = max(a.x_min - b.x_max, b.x_min - a.x_max, 0.0)
    gap_y = max(a.y_min - b.y_max, b.y_min - a.y_max, 0.0)
    return hypot(gap_x, gap_y)


def _clear_of_protected_zones(
    obstacle: Obstacle, zones: Sequence[tuple[Point2D, float]]
) -> bool:
    for point, radius in zones:
        dx = max(obstacle.x_min - point.x, 0.0, point.x - obstacle.x_max)
        dy = max(obstacle.y_min - point.y, 0.0, point.y - obstacle.y_max)
        if hypot(dx, dy) < radius:
            return False
    return True


def _too_close_to_cluster(
    obstacle: Obstacle,
    centers: Sequence[Point2D],
    spreads: Sequence[float],
) -> bool:
    """to keep free standing obstacles outside the immediate island envelopes"""

    for center, spread in zip(centers, spreads):
        clearance = spread + 7.0
        dx = max(abs(obstacle.center.x - center.x) - obstacle.width / 2.0, 0.0)
        dy = max(abs(obstacle.center.y - center.y) - obstacle.length / 2.0, 0.0)
        if hypot(dx, dy) < clearance:
            return True
    return False