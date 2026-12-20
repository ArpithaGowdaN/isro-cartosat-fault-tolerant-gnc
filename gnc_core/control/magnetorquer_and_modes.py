"""Magnetorquer B-dot Detumbling, Wheel Momentum Desaturation & Autonomous Mode Supervisor."""

import numpy as np

from gnc_core.constants import DEG2RAD, WHEEL_AXIS_MATRIX


def bdot_detumble_dipole(B_meas_tesla, prev_B_meas_tesla, dt_sec, k_bdot=6.0e4, max_dipole_am2=4.0):
    """Pure magnetometer-derivative B-dot law (backup when gyros are offline)."""
    B_curr = np.asarray(B_meas_tesla, dtype=float).reshape(3)
    if prev_B_meas_tesla is None or dt_sec <= 0.0:
        return np.zeros(3, dtype=float)
    dB_dt = (B_curr - np.asarray(prev_B_meas_tesla, dtype=float).reshape(3)) / dt_sec
    return np.clip(-k_bdot * dB_dt, -max_dipole_am2, max_dipole_am2)


def bdot_cross_product_dipole(B_meas_tesla, omega_est_rad_s, k_bdot=2.5e5, max_dipole_am2=4.0):
    """Zero-phase-lag Rate-Aided B-dot law: m = -k_bdot * (B_body x omega_body)."""
    B_b = np.asarray(B_meas_tesla, dtype=float).reshape(3)
    w_b = np.asarray(omega_est_rad_s, dtype=float).reshape(3)
    dB_dt = np.cross(B_b, w_b)
    return np.clip(-k_bdot * dB_dt, -max_dipole_am2, max_dipole_am2)


def momentum_dump_dipole(h_wheels_nms, B_meas_tesla, k_dump=0.003, max_dipole_am2=4.0):
    """Cross-product wheel momentum desaturation law: m = (k_dump / |B|^2) * ((A_w * h_w) x B_b)."""
    B_b = np.asarray(B_meas_tesla, dtype=float).reshape(3)
    B_norm_sq = float(np.dot(B_b, B_b))
    if B_norm_sq < 1e-18:
        return np.zeros(3, dtype=float)
    h_net_body = WHEEL_AXIS_MATRIX @ np.asarray(h_wheels_nms, dtype=float).reshape(4)
    return np.clip((k_dump / B_norm_sq) * np.cross(h_net_body, B_b), -max_dipole_am2, max_dipole_am2)


def magnetorquer_torque_body(dipole_am2, B_true_body_tesla):
    """Physical magnetic torque tau_mtq = m x B_body [N*m] applied to the spacecraft."""
    return np.cross(
        np.asarray(dipole_am2, dtype=float).reshape(3),
        np.asarray(B_true_body_tesla, dtype=float).reshape(3),
    )


class AutonomousModeSupervisor:
    """URSC-style onboard flight-mode state machine from PSLV separation to agile imaging."""

    def __init__(self, detumble_exit_deg_s=1.0, safe_hold_sec=180.0):
        self.mode = 0
        self.exit_rad_s = detumble_exit_deg_s * DEG2RAD
        self.safe_hold_sec = safe_hold_sec
        self.safe_timer_sec = 0.0
        self.quiet_rate_timer = 0.0

    def update(self, omega_est_rad_s, target_visible, dt_sec):
        w_mag = float(np.linalg.norm(omega_est_rad_s))
        if self.mode == 0:
            if w_mag < self.exit_rad_s:
                self.quiet_rate_timer += dt_sec
                if self.quiet_rate_timer >= 15.0:
                    self.mode = 1
                    self.safe_timer_sec = 0.0
            else:
                self.quiet_rate_timer = 0.0
        elif self.mode == 1:
            self.safe_timer_sec += dt_sec
            if self.safe_timer_sec >= self.safe_hold_sec:
                self.mode = 3 if target_visible else 2
        else:
            if w_mag > 12.0 * DEG2RAD:
                self.mode = 0
                self.quiet_rate_timer = 0.0
            else:
                self.mode = 3 if target_visible else 2
        return self.mode