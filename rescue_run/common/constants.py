"""Shared conventions. A change here needs the approval of both teams."""

import math

# map and time
MAP_SIZE = 240.0    # m, square map
Z_MIN , Z_MAX = 0.0, 50.0    #m, altitude range
DT = 0.05
T_MAX = 120.0

# drone limits
DRONE_RADIUS = 0.5               # m
V_MAX = 12.0                     # m/s, top horizontal speed
A_MAX = 4.0                      # m/s^2, top acceleration
OMEGA_MAX = math.radians(90.0)   # rad/s, top turn rate
VZ_MAX = 3.0                     # m/s, top climb and descent rate

# sensors
N_RAYS = 32
LIDAR_MAX_RANGE = 30.0           # m

# mission
TARGET_RADIUS = 6.0              # m, the drop happens inside this radius

# battery
BASE_DRAIN = 0.0031              # Base hover energy loss per second
SPEED_DRAIN = 0.0080             # Speed drag loss factor at top speed (V_MAX)
CLIMB_DRAIN = 0.0100             # Altitude gain energy loss per m/s (vz > 0)
BATTERY_DAMAGE_PENALTY = 1.5     # Extra battery burn multiplier per unit body damage

# damage
BODY_DAMAGE_RATIO = 0.5        # Fraction of impact severity transferred to body integrity
REAR_ACCEL_PENALTY_MAX = 0.6   # Max acceleration loss factor from rear damage (60% max loss)
SIDE_DRIFT_SCALE = 2.0         # Max induced lateral drift (m/s) per unit of side damage
MIN_ACCEL_FACTOR = 0.1         # Floor factor for forward acceleration after penalties

# destruction threshold
CRITICAL_BODY_DAMAGE = 1.0     # Body damage level causing complete failure
CRITICAL_AVG_DAMAGE = 0.85     # Average zone damage threshold causing mission failure