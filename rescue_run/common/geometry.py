""" Three dim geometry primitives

since our world is represented in 2.5d: maps and obstacles are 2d
while drone's pos is a full XYZ point. all coords are in metres
and z is pos upwards
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Point3D:
    """pos in 3d returned in metres"""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.x, self.y, self.z)):
            raise ValueError("Point3D coordinates must be finite numbers")

    @property
    def xy(self) -> tuple[float, float]:
        """horizontal projection as (x,y) pair"""

        return (self.x, self.y)

    def as_tuple(self) -> tuple[float, float, float]:
        """(x,y,z) as tuple"""

        return (self.x, self.y, self.z)