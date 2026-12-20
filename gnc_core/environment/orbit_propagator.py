"""Orbital propagation using real ISRO Cartosat-3 SGP4 TLEs and analytical J2 RK4 dynamics."""

import json
from pathlib import Path
import numpy as np
from sgp4.api import Satrec

from gnc_core.constants import J2_EARTH, MU_EARTH, R_EARTH_EQ, SECONDS_PER_DAY


class Cartosat3SGP4Propagator:
    """Real TLE SGP4 propagator for ISRO's Cartosat-3 (NORAD ID 44804)."""

    def __init__(self, tle_line1, tle_line2, name="CARTOSAT-3"):
        self.name = name
        self.tle_line1 = tle_line1.strip()
        self.tle_line2 = tle_line2.strip()
        self.sat = Satrec.twoline2rv(self.tle_line1, self.tle_line2)
        self.epoch_jd = float(self.sat.jdsatepoch + self.sat.jdsatepochF)

    @classmethod
    def from_json(cls, json_path):
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        sc = data["spacecraft"]
        return cls(sc["tle_line1"], sc["tle_line2"], sc["name"])

    def propagate_jd(self, jd_utc):
        """Return (r_eci_m, v_eci_mps) at Julian Date jd_utc."""
        jd_int = float(np.floor(jd_utc))
        jd_frac = float(jd_utc - jd_int)
        err, r_km, v_kmps = self.sat.sgp4(jd_int, jd_frac)
        if err != 0:
            raise RuntimeError(f"SGP4 error code: {err}")
        return np.asarray(r_km, dtype=float) * 1000.0, np.asarray(v_kmps, dtype=float) * 1000.0

    def propagate_offset_sec(self, t_offset_sec):
        """Propagate t_offset_sec seconds from TLE epoch; returns (r_m, v_mps, jd)."""
        jd = self.epoch_jd + (t_offset_sec / SECONDS_PER_DAY)
        r_m, v_mps = self.propagate_jd(jd)
        return r_m, v_mps, jd


def j2_acceleration_eci(r_eci_m):
    """Two-body Keplerian gravity + Earth J2 oblateness perturbation [m/s^2]."""
    x, y, z = np.asarray(r_eci_m, dtype=float).reshape(3)
    r_sq = x * x + y * y + z * z
    r_norm = np.sqrt(r_sq)

    a_kepler = -(MU_EARTH / (r_norm**3)) * np.array([x, y, z], dtype=float)

    z2_r2 = (z * z) / r_sq
    factor = 1.5 * J2_EARTH * MU_EARTH * (R_EARTH_EQ**2) / (r_norm**5)
    a_j2 = factor * np.array([
        x * (5.0 * z2_r2 - 1.0),
        y * (5.0 * z2_r2 - 1.0),
        z * (5.0 * z2_r2 - 3.0),
    ], dtype=float)
    return a_kepler + a_j2


def propagate_j2_rk4(r0_eci_m, v0_eci_mps, dt_sec, num_steps):
    """4th-order Runge-Kutta (RK4) numerical orbit propagator with J2."""
    r_hist = np.zeros((num_steps + 1, 3), dtype=float)
    v_hist = np.zeros((num_steps + 1, 3), dtype=float)
    r_hist[0] = np.asarray(r0_eci_m, dtype=float).reshape(3)
    v_hist[0] = np.asarray(v0_eci_mps, dtype=float).reshape(3)

    def deriv(state):
        return np.concatenate([state[3:], j2_acceleration_eci(state[:3])])

    state = np.concatenate([r_hist[0], v_hist[0]])
    for k in range(num_steps):
        k1 = deriv(state)
        k2 = deriv(state + 0.5 * dt_sec * k1)
        k3 = deriv(state + 0.5 * dt_sec * k2)
        k4 = deriv(state + dt_sec * k3)
        state = state + (dt_sec / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        r_hist[k + 1], v_hist[k + 1] = state[:3], state[3:]
    return r_hist, v_hist