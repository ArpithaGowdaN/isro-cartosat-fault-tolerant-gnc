"""Spacecraft coordinate reference frames: ECI, ECEF, WGS-84, ENU, LVLH, and Target."""

from datetime import datetime, timezone
import numpy as np

from gnc_core.constants import (
    DEG2RAD,
    JD_J2000,
    OMEGA_EARTH,
    RAD2DEG,
    R_EARTH_EQ,
    SECONDS_PER_DAY,
    WGS84_E2,
)


def datetime_to_jd(dt_utc):
    """Convert UTC datetime to Julian Date (JD)."""
    if dt_utc.tzinfo is not None:
        dt_utc = dt_utc.astimezone(timezone.utc)
    y, m, d = dt_utc.year, dt_utc.month, dt_utc.day
    if m <= 2:
        y -= 1
        m += 12
    A = y // 100
    B = 2 - A + (A // 4)
    day_frac = (
        dt_utc.hour * 3600.0 + dt_utc.minute * 60.0 + dt_utc.second + dt_utc.microsecond * 1e-6
    ) / SECONDS_PER_DAY
    return float(int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + day_frac + B - 1524.5)


def jd_to_gmst_rad(jd_ut1):
    """Greenwich Mean Sidereal Time (GMST) [rad] from Julian Date (IAU 1982)."""
    T = (jd_ut1 - JD_J2000) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * T
        + 0.093104 * (T**2)
        - 6.2e-6 * (T**3)
    )
    return float(((gmst_sec / 240.0) % 360.0) * DEG2RAD)


def dcm_eci_to_ecef(jd_ut1):
    """3x3 rotation matrix R_ECEF_ECI rotating ECI vectors into ECEF."""
    theta = jd_to_gmst_rad(jd_ut1)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ ct, st, 0.0],
        [-st, ct, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)


def eci_to_ecef_pos_vel(r_eci_m, v_eci_mps, jd_ut1):
    """Transform ECI position [m] & velocity [m/s] to ECEF (using Transport Theorem)."""
    R = dcm_eci_to_ecef(jd_ut1)
    r_eci = np.asarray(r_eci_m, dtype=float).reshape(3)
    v_eci = np.asarray(v_eci_mps, dtype=float).reshape(3)
    omega_vec = np.array([0.0, 0.0, OMEGA_EARTH], dtype=float)
    return R @ r_eci, R @ (v_eci - np.cross(omega_vec, r_eci))


def geodetic_to_ecef(lat_deg, lon_deg, alt_m=0.0):
    """Convert WGS-84 Latitude [deg], Longitude [deg], Altitude [m] to ECEF [m]."""
    lat, lon = lat_deg * DEG2RAD, lon_deg * DEG2RAD
    slat, clat = np.sin(lat), np.cos(lat)
    slon, clon = np.sin(lon), np.cos(lon)
    N = R_EARTH_EQ / np.sqrt(1.0 - WGS84_E2 * slat * slat)
    x = (N + alt_m) * clat * clon
    y = (N + alt_m) * clat * slon
    z = (N * (1.0 - WGS84_E2) + alt_m) * slat
    return np.array([x, y, z], dtype=float)


def ecef_to_enu_dcm(lat_deg, lon_deg):
    """3x3 rotation matrix R_ENU_ECEF at ground station (lat_deg, lon_deg)."""
    lat, lon = lat_deg * DEG2RAD, lon_deg * DEG2RAD
    slat, clat = np.sin(lat), np.cos(lat)
    slon, clon = np.sin(lon), np.cos(lon)
    return np.array([
        [-slon,         clon,        0.0],
        [-slat * clon, -slat * slon, clat],
        [ clat * clon,  clat * slon, slat],
    ], dtype=float)


def compute_az_el_range(r_sat_ecef_m, r_gs_ecef_m, gs_lat_deg, gs_lon_deg):
    """Compute Azimuth [deg], Elevation [deg], and Slant Range [m] from ground site."""
    rho_ecef = np.asarray(r_sat_ecef_m, dtype=float).reshape(3) - np.asarray(r_gs_ecef_m, dtype=float).reshape(3)
    east, north, up = ecef_to_enu_dcm(gs_lat_deg, gs_lon_deg) @ rho_ecef
    rng = float(np.linalg.norm([east, north, up]))
    el_deg = float(np.arcsin(np.clip(up / rng, -1.0, 1.0)) * RAD2DEG)
    az_deg = float((np.arctan2(east, north) * RAD2DEG) % 360.0)
    return az_deg, el_deg, rng


def lvlh_dcm_from_eci(r_eci_m, v_eci_mps):
    """Construct R_ECI_LVLH (+Z = Nadir, +Y = -Orbit Normal, +X = Along-Track)."""
    r = np.asarray(r_eci_m, dtype=float).reshape(3)
    v = np.asarray(v_eci_mps, dtype=float).reshape(3)
    z_lvlh = -r / np.linalg.norm(r)
    h = np.cross(r, v)
    y_lvlh = -h / np.linalg.norm(h)
    x_lvlh = np.cross(y_lvlh, z_lvlh)
    return np.column_stack([x_lvlh / np.linalg.norm(x_lvlh), y_lvlh, z_lvlh])


def target_pointing_dcm_from_eci(r_sat_eci_m, v_sat_eci_mps, r_target_eci_m):
    """Construct R_ECI_Target locking +Z camera boresight onto ground target LoS."""
    r_sat = np.asarray(r_sat_eci_m, dtype=float).reshape(3)
    v_sat = np.asarray(v_sat_eci_mps, dtype=float).reshape(3)
    r_tgt = np.asarray(r_target_eci_m, dtype=float).reshape(3)

    z_des = (r_tgt - r_sat) / np.linalg.norm(r_tgt - r_sat)
    v_rel = v_sat - np.cross(np.array([0.0, 0.0, OMEGA_EARTH]), r_tgt)
    cross_zv = np.cross(z_des, v_rel)
    y_des = cross_zv / np.linalg.norm(cross_zv)
    x_des = np.cross(y_des, z_des)
    return np.column_stack([x_des / np.linalg.norm(x_des), y_des, z_des])