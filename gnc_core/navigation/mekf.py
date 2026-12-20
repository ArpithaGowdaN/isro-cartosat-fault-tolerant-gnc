"""6-State Multiplicative Extended Kalman Filter (MEKF) for Attitude & Gyro Bias Estimation."""

import numpy as np

from gnc_core.constants import DEG2RAD
from gnc_core.math_utils.quaternions import (
    quat_kinematics_rhs,
    quat_multiply,
    quat_normalize,
    quat_to_dcm,
)


def skew_symmetric(v):
    """3x3 cross-product matrix [v]_x such that [v]_x @ u = v x u."""
    vx, vy, vz = np.asarray(v, dtype=float).reshape(3)
    return np.array([
        [ 0.0, -vz,   vy],
        [ vz,   0.0, -vx],
        [-vy,   vx,  0.0],
    ], dtype=float)


class AttitudeMEKF:
    """Flight-grade 6-state MEKF estimating q_eci_body [4] and gyro bias b_g [3]."""

    def __init__(
        self,
        q_init=(0.0, 0.0, 0.0, 1.0),
        bias_init_rad_s=(0.0, 0.0, 0.0),
        init_att_sigma_deg=30.0,
        init_bias_sigma_deg_s=0.5,
        gyro_noise_deg_s=0.03,
        gyro_bias_rw_deg_s2=0.0005,
    ):
        self.q_est = quat_normalize(q_init, canonical=True)
        self.b_est = np.asarray(bias_init_rad_s, dtype=float).reshape(3)

        p_att = (init_att_sigma_deg * DEG2RAD) ** 2
        p_bias = (init_bias_sigma_deg_s * DEG2RAD) ** 2
        self.P = np.diag([p_att, p_att, p_att, p_bias, p_bias, p_bias])

        self.sigma_g2 = (gyro_noise_deg_s * DEG2RAD) ** 2
        self.sigma_rw2 = (gyro_bias_rw_deg_s2 * DEG2RAD) ** 2

    def predict(self, omega_meas_rad_s, dt_sec):
        """Propagate quaternion estimate and 6x6 error covariance P using bias-corrected gyro."""
        omega_hat = np.asarray(omega_meas_rad_s, dtype=float).reshape(3) - self.b_est

        # RK4 quaternion propagation
        q = self.q_est
        k1 = quat_kinematics_rhs(q, omega_hat)
        k2 = quat_kinematics_rhs(q + 0.5 * dt_sec * k1, omega_hat)
        k3 = quat_kinematics_rhs(q + 0.5 * dt_sec * k2, omega_hat)
        k4 = quat_kinematics_rhs(q + dt_sec * k3, omega_hat)
        self.q_est = quat_normalize(q + (dt_sec / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), canonical=True)

        # Linearized 6x6 state transition matrix Phi = I + F*dt + 0.5*(F*dt)^2
        F = np.zeros((6, 6), dtype=float)
        F[0:3, 0:3] = -skew_symmetric(omega_hat)
        F[0:3, 3:6] = -np.eye(3)
        Fdt = F * dt_sec
        Phi = np.eye(6) + Fdt + 0.5 * (Fdt @ Fdt)

        # Process noise covariance Q
        Q = np.zeros((6, 6), dtype=float)
        Q[0:3, 0:3] = (self.sigma_g2 * dt_sec + (1.0 / 3.0) * self.sigma_rw2 * (dt_sec ** 3)) * np.eye(3)
        Q[0:3, 3:6] = (-0.5 * self.sigma_rw2 * (dt_sec ** 2)) * np.eye(3)
        Q[3:6, 0:3] = Q[0:3, 3:6]
        Q[3:6, 3:6] = (self.sigma_rw2 * dt_sec) * np.eye(3)

        self.P = Phi @ self.P @ Phi.T + Q

    def update_vector(self, v_meas_body, v_ref_eci, sensor_sigma_deg):
        """Kalman measurement update from a single 3D unit vector (Sun or Magnetometer)."""
        if v_meas_body is None:
            return  # Sensor unavailable (e.g., Sun sensor during eclipse!)

        z = np.asarray(v_meas_body, dtype=float).reshape(3)
        z = z / np.linalg.norm(z)
        v_eci = np.asarray(v_ref_eci, dtype=float).reshape(3)
        v_eci = v_eci / np.linalg.norm(v_eci)

        # Predicted vector in Body frame: v_hat_b = R(q_est)^T @ v_eci
        v_hat_b = quat_to_dcm(self.q_est).T @ v_eci

        # Measurement Jacobian H = [ [v_hat_b]_x , 0_3x3 ]
        H = np.zeros((3, 6), dtype=float)
        H[0:3, 0:3] = skew_symmetric(v_hat_b)

        R_cov = ((sensor_sigma_deg * DEG2RAD) ** 2) * np.eye(3)
        S = H @ self.P @ H.T + R_cov
        K = self.P @ H.T @ np.linalg.inv(S)

        dx = K @ (z - v_hat_b)
        dtheta = dx[0:3]
        dbias = dx[3:6]

        # Multiplicative quaternion reset: q^+ = q^- (x) [0.5*dtheta, 1]
        dq = np.array([0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2], 1.0], dtype=float)
        self.q_est = quat_normalize(quat_multiply(self.q_est, dq), canonical=True)
        self.b_est = self.b_est + dbias

        # Joseph-form covariance update (guarantees P stays symmetric positive-definite!)
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T

    def three_sigma_att_deg(self):
        """Return 3-sigma total attitude uncertainty bound [deg] from P diagonal."""
        rad_1sigma = np.sqrt(np.sum(np.diag(self.P)[0:3]))
        return float(3.0 * rad_1sigma / DEG2RAD)