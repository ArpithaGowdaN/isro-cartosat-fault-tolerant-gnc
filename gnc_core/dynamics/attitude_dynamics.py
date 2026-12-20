"""Coupled 3D Rigid-Body + 4-Reaction-Wheel Pyramid Rotational Dynamics & Disturbances.

State vector x (11 states):
    x[0:4]  = q_eci_body  [qx, qy, qz, qw]  (Attitude quaternion: Body -> ECI)
    x[4:7]  = omega_body  [wx, wy, wz]      (Body angular velocity [rad/s])
    x[7:11] = h_wheels    [h1, h2, h3, h4]  (Stored wheel angular momentum [N*m*s])
"""

import numpy as np

from gnc_core.constants import (
    MU_EARTH,
    SPACECRAFT_INERTIA,
    WHEEL_AXIS_MATRIX,
    WHEEL_MAX_MOMENTUM_NMS,
    WHEEL_MAX_TORQUE_NM,
)
from gnc_core.math_utils.quaternions import (
    quat_kinematics_rhs,
    quat_normalize,
    quat_to_dcm,
)

INERTIA_INV = np.linalg.inv(SPACECRAFT_INERTIA)


def gravity_gradient_torque_body(q_eci_body, r_sat_eci_m, inertia=SPACECRAFT_INERTIA):
    """Gravity-gradient disturbance torque [N*m] in Body frame: (3*mu/r^3) * n_b x (I * n_b)."""
    r_vec = np.asarray(r_sat_eci_m, dtype=float).reshape(3)
    r_norm = float(np.linalg.norm(r_vec))
    R_eci_body = quat_to_dcm(q_eci_body)

    # Nadir unit vector expressed in Body frame
    n_eci = -r_vec / r_norm
    n_body = R_eci_body.T @ n_eci

    coeff = 3.0 * MU_EARTH / (r_norm ** 3)
    return coeff * np.cross(n_body, inertia @ n_body)


def apply_wheel_limits_and_faults(tau_cmd_nm, h_wheels_nms, wheel_health=None):
    """Enforce motor torque saturation, wheel speed saturation, and wheel fault injection!

    Args:
        tau_cmd_nm: Commanded 4-wheel motor torques [N*m].
        h_wheels_nms: Current 4-wheel angular momenta [N*m*s].
        wheel_health: Optional 4-element array (1.0 = healthy, 0.0 = dead/jammed wheel).
    """
    tau = np.clip(np.asarray(tau_cmd_nm, dtype=float).reshape(4), -WHEEL_MAX_TORQUE_NM, WHEEL_MAX_TORQUE_NM)
    h = np.asarray(h_wheels_nms, dtype=float).reshape(4)

    # Apply fault mask (if a wheel fails, it produces 0 motor torque!)
    if wheel_health is not None:
        tau = tau * np.asarray(wheel_health, dtype=float).reshape(4)

    # Prevent accelerating further past max wheel speed (momentum saturation)
    for i in range(4):
        if (h[i] >= WHEEL_MAX_MOMENTUM_NMS and tau[i] > 0.0) or (
            h[i] <= -WHEEL_MAX_MOMENTUM_NMS and tau[i] < 0.0
        ):
            tau[i] = 0.0

    return tau


def dynamics_rhs(state, tau_actual_nm, tau_disturb_body_nm):
    """Time derivative dx/dt = [dq/dt, d(omega)/dt, dh_w/dt] of the 11-state spacecraft."""
    q = state[0:4]
    omega = state[4:7]
    h_w = state[7:11]

    # 1. Quaternion kinematics: dq/dt = 0.5 * q (x) [omega, 0]
    dq_dt = quat_kinematics_rhs(q, omega)

    # 2. Euler's coupled rotational dynamics:
    #    I * d(omega)/dt = tau_disturb - A_w * tau_w - omega x (I * omega + A_w * h_w)
    H_total_body = (SPACECRAFT_INERTIA @ omega) + (WHEEL_AXIS_MATRIX @ h_w)
    gyro_coupling = np.cross(omega, H_total_body)
    net_torque = tau_disturb_body_nm - (WHEEL_AXIS_MATRIX @ tau_actual_nm) - gyro_coupling
    domega_dt = INERTIA_INV @ net_torque

    # 3. Wheel momentum derivative: dh_w/dt = tau_w
    dh_dt = tau_actual_nm

    return np.concatenate([dq_dt, domega_dt, dh_dt])


def step_spacecraft_rk4(state, tau_cmd_nm, dt_sec, r_sat_eci_m=None, tau_ext_body_nm=None, wheel_health=None):
    """Advance 11-state spacecraft truth physics by dt_sec using 4th-order Runge-Kutta (RK4)."""
    x = np.asarray(state, dtype=float).reshape(11)
    tau_act = apply_wheel_limits_and_faults(tau_cmd_nm, x[7:11], wheel_health)

    tau_dist = np.zeros(3, dtype=float)
    if r_sat_eci_m is not None:
        tau_dist += gravity_gradient_torque_body(x[0:4], r_sat_eci_m)
    if tau_ext_body_nm is not None:
        tau_dist += np.asarray(tau_ext_body_nm, dtype=float).reshape(3)

    k1 = dynamics_rhs(x, tau_act, tau_dist)
    k2 = dynamics_rhs(x + 0.5 * dt_sec * k1, tau_act, tau_dist)
    k3 = dynamics_rhs(x + 0.5 * dt_sec * k2, tau_act, tau_dist)
    k4 = dynamics_rhs(x + dt_sec * k3, tau_act, tau_dist)

    x_next = x + (dt_sec / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    x_next[0:4] = quat_normalize(x_next[0:4])
    x_next[7:11] = np.clip(x_next[7:11], -WHEEL_MAX_MOMENTUM_NMS, WHEEL_MAX_MOMENTUM_NMS)
    return x_next, tau_act