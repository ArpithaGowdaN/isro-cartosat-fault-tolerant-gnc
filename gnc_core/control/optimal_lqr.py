"""Optimal Continuous Algebraic Riccati Equation (CARE) State-Space LQR Attitude Controller."""

import numpy as np
from scipy.linalg import solve_continuous_are

from gnc_core.constants import (
    DEG2RAD,
    SPACECRAFT_INERTIA,
    WHEEL_AXIS_MATRIX,
    WHEEL_MAX_TORQUE_NM,
)
from gnc_core.control.guidance_and_control import PYRAMID_NULL_VEC
from gnc_core.math_utils.quaternions import quat_error, quat_to_dcm


def build_linearized_attitude_plant(inertia=SPACECRAFT_INERTIA):
    """Construct linearized 6-state spacecraft attitude matrices (A_6x6, B_6x3)."""
    A = np.zeros((6, 6), dtype=float)
    A[0:3, 3:6] = np.eye(3)

    B = np.zeros((6, 3), dtype=float)
    B[3:6, 0:3] = np.linalg.inv(inertia)
    return A, B


def kalman_controllability_rank(A, B):
    """Compute rank of the 6x18 Kalman Controllability Matrix C = [B, AB, ..., A^5 B]."""
    n = A.shape[0]
    blocks = [np.linalg.matrix_power(A, k) @ B for k in range(n)]
    C_mat = np.hstack(blocks)
    return int(np.linalg.matrix_rank(C_mat))


class OptimalLQRAttitudeController:
    """Infinite-horizon CARE LQR controller with rate-constrained large-angle slew protection."""

    def __init__(
        self,
        q_angle_weight=10.0,
        q_rate_weight=8.0,
        r_torque_weight=1000.0,
        max_slew_rate_deg_s=3.8,
        inertia=SPACECRAFT_INERTIA,
    ):
        self.inertia = np.asarray(inertia, dtype=float).reshape(3, 3)
        self.A, self.B = build_linearized_attitude_plant(self.inertia)
        self.controllability_rank = kalman_controllability_rank(self.A, self.B)
        if self.controllability_rank < 6:
            raise RuntimeError("Spacecraft state-space plant is not full-rank controllable!")

        self.Q = np.diag([q_angle_weight] * 3 + [q_rate_weight] * 3).astype(float)
        self.R = (float(r_torque_weight) * np.eye(3)).astype(float)

        # Solve Continuous Algebraic Riccati Equation: A^T P + P A - P B R^-1 B^T P + Q = 0
        self.P_are = solve_continuous_are(self.A, self.B, self.Q, self.R)
        self.K = np.linalg.inv(self.R) @ (self.B.T @ self.P_are)  # 3x6 optimal gain [K_theta | K_omega]
        self.K_theta = self.K[:, 0:3]
        self.K_omega = self.K[:, 3:6]
        self.K_omega_inv = np.linalg.inv(self.K_omega)
        self.closed_loop_poles = np.linalg.eigvals(self.A - self.B @ self.K)
        self.max_slew_rad_s = max_slew_rate_deg_s * DEG2RAD

    def compute_body_torque(self, q_des, omega_des_rad_s, alpha_des_rad_s2, q_est, omega_est_rad_s, h_wheels_nms):
        """Compute optimal 3-axis control torque [N*m] reducing identically to -K*x near target."""
        q_err = quat_error(q_des, q_est)
        R_body_des = quat_to_dcm(q_err).T

        theta_err = 2.0 * q_err[0:3]
        omega_ref_b = R_body_des @ np.asarray(omega_des_rad_s, dtype=float).reshape(3)
        alpha_ref_b = R_body_des @ np.asarray(alpha_des_rad_s2, dtype=float).reshape(3)

        # Factorized LQR outer rate command: u_fb = -K_omega * (w_est - (w_ref - K_w^-1 * K_th * theta_err))
        omega_corr = -self.K_omega_inv @ (self.K_theta @ theta_err)
        corr_norm = float(np.linalg.norm(omega_corr))
        if corr_norm > self.max_slew_rad_s:
            omega_corr = omega_corr * (self.max_slew_rad_s / corr_norm)

        tau_lqr_fb = -self.K_omega @ (omega_est_rad_s - (omega_ref_b + omega_corr))

        H_total_b = (self.inertia @ omega_est_rad_s) + (WHEEL_AXIS_MATRIX @ h_wheels_nms)
        tau_ff = (self.inertia @ alpha_ref_b) + np.cross(omega_est_rad_s, H_total_b)
        return tau_lqr_fb + tau_ff


def allocate_pyramid_torques_constrained(tau_req_body_nm, h_wheels_nms=None, active_mask=None, k_null=0.08):
    """Direction-preserving infinity-norm constrained 4-to-3 pyramid wheel torque allocator."""
    tau_req = np.asarray(tau_req_body_nm, dtype=float).reshape(3)
    mask = np.ones(4, dtype=float) if active_mask is None else (np.asarray(active_mask) > 0.5).astype(float)

    A_active = WHEEL_AXIS_MATRIX * mask[np.newaxis, :]
    tau_w = np.linalg.pinv(A_active) @ (-tau_req)

    if int(np.sum(mask)) == 4 and h_wheels_nms is not None and k_null > 0.0:
        h_arr = np.asarray(h_wheels_nms, dtype=float).reshape(4)
        tau_w = tau_w - k_null * float(np.dot(PYRAMID_NULL_VEC, h_arr)) * PYRAMID_NULL_VEC

    tau_w = tau_w * mask
    peak = float(np.max(np.abs(tau_w)))
    if peak > WHEEL_MAX_TORQUE_NM:
        tau_w = tau_w * (WHEEL_MAX_TORQUE_NM / peak)
    return tau_w