"""Team World:
maps, obstacles, what the drone senses (LiDAR) and collisions.
"""

from rescue_run.world.collisions import (
    CollisionDetector,
    CollisionInfo,
    CollisionSide,
    circle_aabb_intersection_2d,
    classify_collision_side,
)
from rescue_run.world.generator import (
    DIFFICULTY_PROFILES,
    DifficultyConfig,
    MapGenerationError,
    generate_map,
)
from rescue_run.world.models import DeliveryPoint, Obstacle, Point2D, WorldMap
from rescue_run.world.sensing import LidarConfig, LidarSensor

__all__ = [
    # Models
    "DeliveryPoint",
    "Obstacle",
    "Point2D",
    "WorldMap",
    # Generator (A1)
    "DIFFICULTY_PROFILES",
    "DifficultyConfig",
    "MapGenerationError",
    "generate_map",
    # Sensing (A2)
    "LidarConfig",
    "LidarSensor",
    # Collisions (A2)
    "CollisionSide",
    "CollisionInfo",
    "CollisionDetector",
    "circle_aabb_intersection_2d",
    "classify_collision_side",
]
