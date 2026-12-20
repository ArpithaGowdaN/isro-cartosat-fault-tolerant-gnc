"""Solar ephemeris, conical Earth eclipse shadow model, and ISRO target pass kinematics."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from gnc_core.constants import (
    AU_METERS,
    DEG2RAD,
    JD_J2000,
    RAD2DEG,
    R_EARTH_EQ,
    R_SUN,
    SECONDS_PER_DAY,
)
from gnc_core.environment.orbit_propagator import Cartosat3SGP4Propagator
from gnc_core.math_utils.frames import (
    compute_az_el_range,
    dcm_eci_to_ecef,
    eci_to_ecef_pos_vel,
    geodetic_to_ecef,
    lvlh_dcm_from_eci,
    target_pointing_dcm_from_eci,
)
from gnc_core.math_utils.quaternions import dcm_to_quat, quat_conjugate, quat_multiply


@dataclass(frozen=True)
class GroundTarget:
    key: str
    name: str
    lat_deg: float
    lon_deg: float
    alt_m: float
    min_elevation_deg: float = 15.0

    @property
    def r_ecef_m(self):
        return geodetic_to_ecef(self.lat_deg, self.lon_deg, self.alt_m)


@dataclass(frozen=True)
class PassSummary:
    target_key: str
    t_aos_sec: float
    t_tca_sec: float
    t_los_sec: float
    duration_sec: float
    max_elevation_deg: float
    min_slant_range_km: float
    sunlit_at_tca: bool


def load_mission_config(json_path):
    """Load Cartosat-3 propagator and ISRO ground stations from JSON."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    prop = Cartosat3SGP4Propagator.from_json(json_path)
    targets = {
        k: GroundTarget(
            k,
            v["name"],
            float(v["lat_deg"]),
            float(v["lon_deg"]),
            float(v["alt_m"]),
            float(v.get("min_elevation_deg", 15.0)),
        )
        for k, v in raw["ground_targets"].items()
    }
    return prop, targets


def sun_position_eci_m(jd_ut1):
    """Sun position in ECI [m] (uses NASA spiceypy if SPICE kernel loaded, else Vallado)."""
    try:
        import spiceypy as spice
        if spice.ktotal("ALL") > 0:
            et = (jd_ut1 - JD_J2000) * SECONDS_PER_DAY
            pos_km, _ = spice.spkpos("SUN", et, "J2000", "LT+S", "EARTH")
            return np.asarray(pos_km, dtype=float) * 1000.0
    except Exception:
        pass

    T = (jd_ut1 - JD_J2000) / 36525.0
    mean_lon = (280.460 + 36000.771 * T) % 360.0
    M = ((357.5277233 + 35999.05034 * T) % 360.0) * DEG2RAD
    lam = (mean_lon + 1.914666471 * np.sin(M) + 0.019994643 * np.sin(2.0 * M)) * DEG2RAD
    eps = (23.439291 - 0.0130042 * T) * DEG2RAD
    r_m = (1.000140612 - 0.016708617 * np.cos(M) - 0.000139589 * np.cos(2.0 * M)) * AU_METERS
    return np.array([
        r_m * np.cos(lam),
        r_m * np.cos(eps) * np.sin(lam),
        r_m * np.sin(eps) * np.sin(lam),
    ], dtype=float)


def earth_shadow_factor(r_sat_eci_m, r_sun_eci_m):
    """Conical eclipse detector: 1.0 = full sunlight, 0.0 = total Earth umbra shadow."""
    r_sat = np.asarray(r_sat_eci_m, dtype=float).reshape(3)
    s_vec = np.asarray(r_sun_eci_m, dtype=float).reshape(3) - r_sat
    s_dist, sat_dist = float(np.linalg.norm(s_vec)), float(np.linalg.norm(r_sat))

    a = np.arcsin(np.clip(R_SUN / s_dist, -1.0, 1.0))
    b = np.arcsin(np.clip(R_EARTH_EQ / sat_dist, -1.0, 1.0))
    c = np.arccos(np.clip(np.dot(-r_sat, s_vec) / (sat_dist * s_dist), -1.0, 1.0))

    if c >= (a + b):
        return 1.0
    if c <= (b - a) and b >= a:
        return 0.0
    x = (c * c + a * a - b * b) / (2.0 * c)
    y = np.sqrt(max(a * a - x * x, 0.0))
    area = a * a * np.arccos(np.clip(x / a, -1.0, 1.0)) + b * b * np.arccos(np.clip((c - x) / b, -1.0, 1.0)) - c * y
    return float(np.clip(1.0 - area / (np.pi * a * a), 0.0, 1.0))


def find_target_passes(propagator, target, duration_hours=48.0, step_sec=5.0):
    """Scan duration_hours to find every visible overhead pass above target."""
    times = np.arange(0.0, duration_hours * 3600.0 + step_sec, step_sec)
    r_gs = target.r_ecef_m
    els = np.zeros_like(times)
    rngs = np.zeros_like(times)

    for i, t in enumerate(times):
        r_eci, v_eci, jd = propagator.propagate_offset_sec(float(t))
        r_ecef, _ = eci_to_ecef_pos_vel(r_eci, v_eci, jd)
        _, els[i], rngs[i] = compute_az_el_range(r_ecef, r_gs, target.lat_deg, target.lon_deg)

    above = els >= target.min_elevation_deg
    passes, in_pass, s_idx = [], False, 0
    for i, vis in enumerate(above):
        if vis and not in_pass:
            in_pass, s_idx = True, i
        elif (not vis or i == len(above) - 1) and in_pass:
            e_idx = i if vis else i - 1
            in_pass = False
            if e_idx > s_idx:
                pk = s_idx + int(np.argmax(els[s_idx : e_idx + 1]))
                r_pk, _, jd_pk = propagator.propagate_offset_sec(float(times[pk]))
                sunlit = earth_shadow_factor(r_pk, sun_position_eci_m(jd_pk)) > 0.5
                passes.append(PassSummary(
                    target.key, float(times[s_idx]), float(times[pk]), float(times[e_idx]),
                    float(times[e_idx] - times[s_idx]), float(els[pk]), float(rngs[pk] / 1e3), bool(sunlit)
                ))
    return passes


def compute_pass_kinematics(propagator, target, t_start_sec, t_end_sec, dt_sec=0.5):
    """Compute required 3D quaternion attitude q_des(t) and spin rate omega_des(t) during pass."""
    t_arr = np.arange(t_start_sec, t_end_sec + 0.5 * dt_sec, dt_sec)
    n = len(t_arr)
    r_gs = target.r_ecef_m
    el_deg, rng_km, off_nadir_deg = np.zeros(n), np.zeros(n), np.zeros(n)
    q_des = np.zeros((n, 4))

    for k, t in enumerate(t_arr):
        r_eci, v_eci, jd = propagator.propagate_offset_sec(float(t))
        R_ee = dcm_eci_to_ecef(jd)
        r_ecef, _ = eci_to_ecef_pos_vel(r_eci, v_eci, jd)
        _, el_deg[k], rng_m = compute_az_el_range(r_ecef, r_gs, target.lat_deg, target.lon_deg)
        rng_km[k] = rng_m / 1e3

        R_lvlh = lvlh_dcm_from_eci(r_eci, v_eci)
        R_tgt = target_pointing_dcm_from_eci(r_eci, v_eci, R_ee.T @ r_gs)
        qk = dcm_to_quat(R_tgt)
        if k > 0 and np.dot(qk, q_des[k - 1]) < 0.0:
            qk = -qk
        q_des[k] = qk
        off_nadir_deg[k] = float(np.arccos(np.clip(np.dot(R_lvlh[:, 2], R_tgt[:, 2]), -1.0, 1.0)) * RAD2DEG)

    omega_rad_s = np.zeros((n, 3))
    for k in range(n - 1):
        dq = quat_multiply(quat_conjugate(q_des[k]), q_des[k + 1])
        if dq[3] < 0.0:
            dq = -dq
        sh = np.linalg.norm(dq[:3])
        if sh > 1e-12:
            omega_rad_s[k] = (2.0 * np.arctan2(sh, dq[3]) / dt_sec) * (dq[:3] / sh)
    omega_rad_s[-1] = omega_rad_s[-2]

    return {
        "t_sec": t_arr,
        "el_deg": el_deg,
        "slant_range_km": rng_km,
        "off_nadir_deg": off_nadir_deg,
        "q_des": q_des,
        "omega_des_deg_s": omega_rad_s * RAD2DEG,
    }