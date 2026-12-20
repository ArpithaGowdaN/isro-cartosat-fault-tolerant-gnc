"""Autonomous Fault Detection, Isolation, and Recovery (FDIR) for Pyramid Reaction Wheels."""

import numpy as np

from gnc_core.constants import WHEEL_MAX_MOMENTUM_NMS, WHEEL_MAX_TORQUE_NM


class ReactionWheelFDIR:
    """Sub-second momentum-residual fault detector & isolator with persistence filtering."""

    def __init__(self, threshold_nm=0.003, persistence_steps=3):
        self.threshold_nm = float(threshold_nm)
        self.persistence_steps = int(persistence_steps)
        self.active_mask = np.ones(4, dtype=float)
        self.fault_counters = np.zeros(4, dtype=int)
        self.prev_h_meas = None
        self.isolated_wheel = None
        self.detection_time_sec = None

    def step(self, t_sec, dt_sec, tau_cmd_prev_nm, h_meas_nms):
        """Evaluate per-wheel torque execution residuals and isolate any failed wheel."""
        h_curr = np.asarray(h_meas_nms, dtype=float).reshape(4)
        if self.prev_h_meas is None:
            self.prev_h_meas = h_curr.copy()
            return self.active_mask.copy(), np.zeros(4)

        # Compute expected torque accounting for normal physical saturation limits
        tau_exp = np.clip(np.asarray(tau_cmd_prev_nm, dtype=float).reshape(4), -WHEEL_MAX_TORQUE_NM, WHEEL_MAX_TORQUE_NM)
        tau_exp = tau_exp * self.active_mask
        for i in range(4):
            if (self.prev_h_meas[i] >= WHEEL_MAX_MOMENTUM_NMS and tau_exp[i] > 0.0) or (
                self.prev_h_meas[i] <= -WHEEL_MAX_MOMENTUM_NMS and tau_exp[i] < 0.0
            ):
                tau_exp[i] = 0.0

        dh_dt_obs = (h_curr - self.prev_h_meas) / dt_sec
        residuals_nm = np.abs(dh_dt_obs - tau_exp)
        self.prev_h_meas = h_curr.copy()

        for i in range(4):
            if self.active_mask[i] > 0.5:
                if residuals_nm[i] > self.threshold_nm:
                    self.fault_counters[i] += 1
                    if self.fault_counters[i] >= self.persistence_steps:
                        self.active_mask[i] = 0.0
                        self.isolated_wheel = i
                        self.detection_time_sec = float(t_sec)
                else:
                    self.fault_counters[i] = 0

        return self.active_mask.copy(), residuals_nm