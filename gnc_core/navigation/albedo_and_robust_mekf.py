"""6-Photodiode Earth-Albedo Sun Sensor Model & Dual-Layer Chi-Square Robust MEKF."""

import numpy as np

from gnc_core.constants import DEG2RAD
from gnc_core.math_utils.quaternions import quat_multiply, quat_normalize, quat_to_dcm
from gnc_core.navigation.mekf import AttitudeMEKF, skew_symmetric


def measure_6diode_sun_sensor_with_albedo(q_true, r_sat_eci_m, r_sun_eci_m, shadow_factor, t_sec, rng):
    """Simulate 6-face (+X,-X,+Y,-Y,+Z,-Z) coarse photodiode array corrupted by Earth Albedo & Ocean Glints.

    Returns:
        s_meas_body (3D unit vector or None in eclipse),
        opposing_leakage (float: sum of simultaneous opposing-face currents!),
        true_albedo_bias_deg (float: actual angular corruption injected by Earth glare)
    """
    if shadow_factor < 0.15:
        return None, 0.0, 0.0

    r_sat = np.asarray(r_sat_eci_m, dtype=float).reshape(3)
    r_hat = r_sat / np.linalg.norm(r_sat)
    s_eci = np.asarray(r_sun_eci_m, dtype=float).reshape(3) - r_sat
    s_eci = s_eci / np.linalg.norm(s_eci)

    R_b_i = quat_to_dcm(q_true).T
    s_clean_b = R_b_i @ s_eci
    nadir_b = R_b_i @ (-r_hat)

    # Diffuse Earth Albedo reflects upward along Nadir when sub-satellite Earth is sunlit
    cos_zen = float(np.dot(r_hat, s_eci))
    albedo_flux = max(0.0, 0.28 * (cos_zen + 0.15)) if cos_zen < 0.65 else 0.0
    # Periodic 3-second specular ocean/cloud glint flashes
    ocean_glint = 0.35 if (int(t_sec) % 450 in (0, 1, 2)) else 0.0

    I_pos = np.maximum(0.0, s_clean_b) + (albedo_flux + ocean_glint) * np.maximum(0.0, nadir_b) + rng.normal(0.0, 0.006, 3)
    I_neg = np.maximum(0.0, -s_clean_b) + (albedo_flux + ocean_glint) * np.maximum(0.0, -nadir_b) + rng.normal(0.0, 0.006, 3)
    I_pos = np.maximum(0.0, I_pos)
    I_neg = np.maximum(0.0, I_neg)

    # Opposing-face leakage: physically ~0 for a single pure Sun source, spikes under Earth Albedo!
    opposing_leakage = float(np.sum(np.minimum(I_pos, I_neg)))

    raw_vec = I_pos - I_neg
    s_meas_b = raw_vec / np.linalg.norm(raw_vec)
    albedo_err_deg = float(np.arccos(np.clip(np.dot(s_clean_b, s_meas_b), -1.0, 1.0)) / DEG2RAD)
    return s_meas_b, opposing_leakage, albedo_err_deg


class RobustAlbedoMEKF(AttitudeMEKF):
    """Dual-Layer Albedo-Resistant MEKF combining 6-Diode Opposing-Flux Check + Chi-Square Innovation Gate."""

    def __init__(self, *args, leakage_threshold=0.025, chi2_threshold=9.2, **kwargs):
        super().__init__(*args, **kwargs)
        self.leakage_threshold = float(leakage_threshold)
        self.chi2_threshold = float(chi2_threshold)
        self.rejected_count = 0
        self.last_nis = 0.0

    def update_sun_robust(self, s_meas_body, s_ref_eci, opposing_leakage, sensor_sigma_deg=0.5):
        """Reject Earth-Albedo & specular glint outliers before they corrupt attitude or gyro bias."""
        if s_meas_body is None:
            self.last_nis = 0.0
            return False

        # Layer 1: Hardware 6-Photodiode Opposing-Face Flux Consistency Gate
        if opposing_leakage > self.leakage_threshold:
            self.rejected_count += 1
            self.last_nis = 0.0
            return True

        z = np.asarray(s_meas_body, dtype=float).reshape(3)
        z = z / np.linalg.norm(z)
        v_eci = np.asarray(s_ref_eci, dtype=float).reshape(3)
        v_eci = v_eci / np.linalg.norm(v_eci)

        v_hat_b = quat_to_dcm(self.q_est).T @ v_eci
        H = np.zeros((3, 6), dtype=float)
        H[0:3, 0:3] = skew_symmetric(v_hat_b)

        R_cov = ((sensor_sigma_deg * DEG2RAD) ** 2) * np.eye(3)
        S = H @ self.P @ H.T + R_cov
        S_inv = np.linalg.inv(S)
        y = z - v_hat_b

        # Layer 2: Statistical Mahalanobis Chi-Square Innovation Gate (NIS = y^T * S^{-1} * y)
        nis = float(y.T @ S_inv @ y)
        self.last_nis = nis
        if self.three_sigma_att_deg() < 15.0 and nis > self.chi2_threshold:
            self.rejected_count += 1
            return True

        K = self.P @ H.T @ S_inv
        dx = K @ y
        dq = np.array([0.5 * dx[0], 0.5 * dx[1], 0.5 * dx[2], 1.0], dtype=float)
        self.q_est = quat_normalize(quat_multiply(self.q_est, dq), canonical=True)
        self.b_est = self.b_est + dx[3:6]

        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T
        return False