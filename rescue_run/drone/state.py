"""Shared definition of the drone's state"""

from dataclasses import dataclass

@dataclass
class DroneState:
    x: float = 0.0 # Horizontal position along X (m)
    y: float = 0.0 # Horizontal position along Y (m)
    z: float = 0.0 # Altitude (m)
    heading: float = 0.0 # Orientation angle (rad) (heading 0 points along +x, counter-clockwise is positive)
    speed: float = 0.0 # Forward speed along heading (m/s)
    vz: float = 0.0 # Climb rate (m/s)
    turn_rate: float = 0.0 # Angular velocity (rad/s)
    battery: float = 1.0 # Normalized energy reserve (1.0 = full / 0.0 = empty ) 

@dataclass
class DamageState:
    front: float = 0.0 # Front impact severity (0 to 1)
    side: float = 0.0 # Side impact severity (0 to 1)
    rear: float = 0.0 # Rear impact severity (0 to 1)
    body: float = 0.0 # Body structural degradation (0 to 1)
    side_sign: float = 0.0 # Directional flag (+1 = left side hit / -1 = right side hit)


