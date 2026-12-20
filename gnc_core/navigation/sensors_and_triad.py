"""Realistic Noisy Space Sensors (MEMS Gyro, Sun Sensor, Magnetometer) & TRIAD Solver."""

import numpy as np

from gnc_core.constants import DEG2RAD, R_EARTH_EQ
from gnc_core.math_utils.frames import dcm_eci_to_ecef
from gnc_core.math_utils.quaternions import dcm_to_quat, quat_to_dcm


def geomagnetic_dipole_eci(r_sat_eci_m, jd_ut1):
    """Tilted-dipole Earth magnetic field vector B_eci [Tesla] in LEO (~25-45 uT)."""
    r_vec = np.asarray(r_sat_eci_m, dtype=float).reshape(3)
    r_norm = float(np.linalg.norm(r_vec))
    r_hat = r_vec / r_norm

    # Earth's magnetic dipole axis is tilted ~11.5 deg from spin axis in ECEF
    tilt = 11.5 * DEG2RAD
    m_ecef = np.array([np.sin(tilt) * np.cos(-70.0 * DEG2RAD), np.sin(tilt) * np.sin(-70.0 * DEG2RAD), -np.cos(tilt)])
    m_eci = dcm_eci_to_ecef(jd_ut1).T @ m_ecef

    B0 = 3.0e-5  # Equatorial surface field [Tesla]
    B_eci = B0 * ((R_EARTH_EQ / r_norm) ** 3) * (3.0 * np.dot(m_eci, r_hat) * r_hat - m_eci)
    return B_eci


def _add_unit_vector_noise(u_clean, sigma_rad, rng):
    """Perturb a 3D unit vector by isotropic angular Gaussian noise sigma_rad."""
    perturbed = u_clean + rng.normal(0.0, sigma_rad, size=3)
    return perturbed / np.linalg.norm(perturbed)


class SpacecraftSensorSuite:
    """Simulates realistic MEMS Gyro (bias + drift + noise), Sun Sensor (with eclipse dropout), and Magnetometer."""

    def __init__(
        self,
        initial_gyro_bias_deg_s=(0.18, -0.14, 0.10),
        gyro_noise_deg_s=0.03,
        gyro_bias_rw_deg_s2=0.0005,
        sun_noise_deg=0.5,
        mag_noise_deg=1.2,
        seed=42,
    ):
        self.rng = np.random.default_rng(seed)
        self.true_gyro_bias = np.asarray(initial_gyro_bias_deg_s, dtype=float) * DEG2RAD
        self.gyro_sigma = gyro_noise_deg_s * DEG2RAD
        self.bias_rw_sigma = gyro_bias_rw_deg_s2 * DEG2RAD
        self.sun_sigma = sun_noise_deg * DEG2RAD
        self.mag_sigma = mag_noise_deg * DEG2RAD

    def measure(self, q_true, omega_true_rad_s, r_sat_eci_m, r_sun_eci_m, shadow_factor, jd_ut1, dt_sec):
        """Generate realistic noisy onboard sensor measurements at current time step."""
        R_eci_body = quat_to_dcm(q_true)
        R_body_eci = R_eci_body.T

        # 1. MEMS Gyroscope: random-walk bias drift + white rate noise
        self.true_gyro_bias += self.rng.normal(0.0, self.bias_rw_sigma * np.sqrt(dt_sec), size=3)
        omega_meas = omega_true_rad_s + self.true_gyro_bias + self.rng.normal(0.0, self.gyro_sigma, size=3)

        # 2. 3-Axis Magnetometer (always active, even in Earth eclipse!)
        B_eci = geomagnetic_dipole_eci(r_sat_eci_m, jd_ut1)
        b_ref_eci = B_eci / np.linalg.norm(B_eci)
        b_meas_body = _add_unit_vector_noise(R_body_eci @ b_ref_eci, self.mag_sigma, self.rng)

        # 3. Coarse Sun Sensor (DROPS OUT to None during Earth Umbra Eclipse!)
        s_vec_eci = r_sun_eci_m - r_sat_eci_m
        s_ref_eci = s_vec_eci / np.linalg.norm(s_vec_eci)
        if shadow_factor >= 0.15:
            s_meas_body = _add_unit_vector_noise(R_body_eci @ s_ref_eci, self.sun_sigma, self.rng)
        else:
            s_meas_body = None

        return {
            "omega_meas": omega_meas,
            "b_meas_body": b_meas_body,
            "b_ref_eci": b_ref_eci,
            "s_meas_body": s_meas_body,
            "s_ref_eci": s_ref_eci,
            "true_bias": self.true_gyro_bias.copy(),
        }


def triad_attitude(s_ref_eci, b_ref_eci, s_meas_body, b_meas_body):
    """Shuster's deterministic TRIAD attitude estimator (returns q_eci_body or None in eclipse)."""
    if s_meas_body is None or b_meas_body is None:
        return None  # TRIAD fails when Sun sensor is blind in eclipse!

    s_i = s_ref_eci / np.linalg.norm(s_ref_eci)
    b_i = b_ref_eci / np.linalg.norm(b_ref_eci)
    s_b = s_meas_body / np.linalg.norm(s_meas_body)
    b_b = b_meas_body / np.linalg.norm(b_meas_body)

    cross_i = np.cross(s_i, b_i)
    cross_b = np.cross(s_b, b_b)
    if np.linalg.norm(cross_i) < 1e-6 or np.linalg.norm(cross_b) < 1e-6:
        return None

    t1_i = s_i
    t2_i = cross_i / np.linalg.norm(cross_i)
    t3_i = np.cross(t1_i, t2_i)

    t1_b = s_b
    t2_b = cross_b / np.linalg.norm(cross_b)
    t3_b = np.cross(t1_b, t2_b)

    M_eci = np.column_stack([t1_i, t2_i, t3_i])
    M_body = np.column_stack([t1_b, t2_b, t3_b])
    return dcm_to_quat(M_eci @ M_body.T)