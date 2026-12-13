"""
Builds the 15 numbers the drone reports about itself.

All values are kept small (roughly in [-1, 1]) so that learning agents can use them.
The LiDAR is NOT included here: the environment appends it later (32 + 15 = 47 inputs).

Index  Value
  0    forward speed / V_MAX
  1    lateral speed / V_MAX (nonzero only when side damage makes the drone drift)
  2    climb rate / VZ_MAX
  3,4  sin, cos of the heading
  5    altitude / Z_MAX
  6    battery (1 = full, 0 = empty)
  7-10 damage: front, side, rear, body
  11,12 sin, cos of the direction to the target, relative to the heading
  13   horizontal distance to the target / MAP_SIZE (clipped to 1)
  14   total damage (sum of the four zones, clipped to 1)
"""

import math 
import numpy as np 
from .state import DamageState, DroneState
from rescue_run.common.constants import MAP_SIZE, V_MAX, VZ_MAX, Z_MAX

TELEMETRY_SIZE = 15   # size of the vector this file builds

def build_telemetry (state: DroneState, damage: DamageState, target_xy, lateral_speed=0.0):
    """
    Returns the telemetry vector of size 15 of float32

    target_xy: (x, y) of the delivery zone centre.
    lateral_speed: sideways speed in m/s caused by drift (0 when undamaged).
    """

    dx = target_xy[0] - state.x
    dy = target_xy[1] - state.y
    distance = math.hypot(dx, dy)

    # Direction to the target seen from the drone's own point of view:
    # 0 = straight ahead, positive = to the left.
    relative_angle = math.atan2(dy, dx) - state.heading

    total_damage = min(1.0, damage.front + damage.side + damage.rear + damage.body)

    vector = np.array(
        [
            state.speed / V_MAX,
            lateral_speed / V_MAX,
            state.vz / VZ_MAX,
            math.sin(state.heading),
            math.cos(state.heading),
            state.z / Z_MAX,
            state.battery,
            damage.front,
            damage.side,
            damage.rear,
            damage.body,
            math.sin(relative_angle),
            math.cos(relative_angle),
            min(1.0, distance / MAP_SIZE),
            total_damage,
        ],
        dtype=np.float32,
    )

    return vector





