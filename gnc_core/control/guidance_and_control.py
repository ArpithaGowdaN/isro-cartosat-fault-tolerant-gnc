"""Agile Rate-Constrained Slew Guidance, Feed-Forward Quaternion Control & Pyramid Allocation."""

import numpy as np

from gnc_core.constants import DEG2RAD, SPACECRAFT_INERTIA, WHEEL_AXIS_MATRIX
from gnc_core.math_utils.quaternions import quat_error, quat_to_dcm

# Pyramid 1D Null-Space basis vector: A_w @ NULL_VEC == [0, 0, 0]
PYRAMID_NULL_VEC = np.array([0.5, -0.5, 0.5, -0.5], dtype=float)


class AgileAttitudeController:
    """Cascade rate-limited quaternion controller with moving-target & gyroscopic feed-forward."""

    def __init__(
        self,
        wn_rad_s=0.85,
        zeta=0.92,
        max_slew_rate_deg_s=3.5,
        use_feedforward=True,
    ):
        self.Kd = (2.0 * zeta * wn_rad_s) * SPACECRAFT_INERTIA
        self.k_slew = wn_rad_s / (2.0 * zeta)
        self.max_slew_rad_s = max_slew_rate_deg_s * DEG2RAD
        self.use_feedforward = use_feedforward

    def compute_body_torque(
        self,
        q_des,
        omega_des_rad_s,
        alpha_des_rad_s2,
        q_est,
        omega_est_rad_s,
        h_wheels_nms,
    ):
        """Compute required 3-axis control torque [N*m] in Spacecraft Body frame."""
        # Shortest-arc attitude error q_err = q_des^{-1} (x) q_est (qw >= 0)
        q_err = quat_error(q_des, q_est)
        R_body_des = quat_to_dcm(q_err).T

        # Outer loop: rate-constrained corrective slew command
        omega_corr = -self.k_slew * (2.0 * q_err[0:3])
        corr_norm = float(np.linalg.norm(omega_corr))
        if corr_norm > self.max_slew_rad_s:
            omega_corr = omega_corr * (self.max_slew_rad_s / corr_norm)

        if self.use_feedforward:
            omega_ref_b = R_body_des @ np.asarray(omega_des_rad_s, dtype=float).reshape(3)
            alpha_ref_b = R_body_des @ np.asarray(alpha_des_rad_s2, dtype=float).reshape(3)
            H_total_b = (SPACECRAFT_INERTIA @ omega_est_rad_s) + (WHEEL_AXIS_MATRIX @ h_wheels_nms)
            tau_ff = (SPACECRAFT_INERTIA @ alpha_ref_b) + np.cross(omega_est_rad_s, H_total_b)
        else:
            omega_ref_b = np.zeros(3)
            tau_ff = np.zeros(3)

        omega_cmd_b = omega_ref_b + omega_corr
        tau_fb = -self.Kd @ (omega_est_rad_s - omega_cmd_b)
        return tau_fb + tau_ff


def allocate_pyramid_torques(tau_req_body_nm, h_wheels_nms=None, active_mask=None, k_null=0.08):
    """Allocate 3D body torque across healthy pyramid wheels + null-space momentum balancing.

    Solves: A_active @ tau_w = -tau_req_body_nm
    """
    tau_req = np.asarray(tau_req_body_nm, dtype=float).reshape(3)
    mask = np.ones(4, dtype=float) if active_mask is None else (np.asarray(active_mask) > 0.5).astype(float)

    # Zero out any failed wheel column isolated by FDIR!
    A_active = WHEEL_AXIS_MATRIX * mask[np.newaxis, :]
    tau_w = np.linalg.pinv(A_active) @ (-tau_req)

    # When all 4 wheels are healthy, bleed internal opposing wheel momentum in null space
    if int(np.sum(mask)) == 4 and h_wheels_nms is not None and k_null > 0.0:
        h_arr = np.asarray(h_wheels_nms, dtype=float).reshape(4)
        tau_null = -k_null * float(np.dot(PYRAMID_NULL_VEC, h_arr)) * PYRAMID_NULL_VEC
        tau_w = tau_w + tau_null

    return tau_w * mask