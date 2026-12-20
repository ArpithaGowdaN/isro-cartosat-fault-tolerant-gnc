"""Physical, WGS-84 Earth, and 6U Agile Spacecraft baseline constants (strict SI units)."""

import numpy as np

MU_EARTH = 3.986004418e14            # Gravitational parameter [m^3 / s^2]
R_EARTH_EQ = 6378137.0               # Equatorial radius [m]
R_EARTH_POLAR = 6356752.314245       # Polar radius [m]
WGS84_F = 1.0 / 298.257223563        # Earth flattening [-]
WGS84_E2 = WGS84_F * (2.0 - WGS84_F) # Eccentricity squared [-]
J2_EARTH = 1.08262668e-3             # Oblateness J2 harmonic [-]
OMEGA_EARTH = 7.2921150e-5           # Earth rotation rate [rad / s]
AU_METERS = 1.495978707e11           # 1 Astronomical Unit [m]
R_SUN = 6.95700e8                    # Sun radius [m]

DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi
SECONDS_PER_DAY = 86400.0
JD_J2000 = 2451545.0                 # Julian Date of J2000 epoch

SPACECRAFT_MASS_KG = 12.0
SPACECRAFT_INERTIA = np.array([
    [ 0.120, -0.003,  0.002],
    [-0.003,  0.150, -0.002],
    [ 0.002, -0.002,  0.100],
], dtype=float)

PYRAMID_ELEVATION_RAD = np.arctan(1.0 / np.sqrt(2.0))
_cb = np.cos(PYRAMID_ELEVATION_RAD)
_sb = np.sin(PYRAMID_ELEVATION_RAD)

WHEEL_AXIS_MATRIX = np.column_stack([
    np.array([ _cb,  0.0, _sb]),
    np.array([ 0.0,  _cb, _sb]),
    np.array([-_cb,  0.0, _sb]),
    np.array([ 0.0, -_cb, _sb]),
])

WHEEL_MAX_TORQUE_NM = 0.025
WHEEL_MAX_MOMENTUM_NMS = 0.150