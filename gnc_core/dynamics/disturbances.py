"""Complete 4-Source LEO Environmental Disturbance Torque Suite (SI Units: N*m)."""

import numpy as np

from gnc_core.constants import OMEGA_EARTH, R_EARTH_EQ, SPACECRAFT_INERTIA
from gnc_core.dynamics.attitude_dynamics import gravity_gradient_torque_body
from gnc_core.math_utils.quaternions import quat_to_dcm

P_SOLAR_1AU_N_M2 = 4.56e-6  # Solar radiation momentum flux at 1 AU [N / m^2]


def aerodynamic_drag_torque_body(
    q_eci_body,
    r_sat_eci_m,
    v_sat_eci_mps,
    cd=2.2,
    area_m2=0.28,
    cp_offset_body_m=(0.025, -0.020, 0.035),
):
    """Upper-thermosphere aerodynamic drag torque r_cp x F_drag [N*m] in Body frame."""
    r_eci = np.asarray(r_sat_eci_m, dtype=float).reshape(3)
    v_eci = np.asarray(v_sat_eci_mps, dtype=float).reshape(3)
    alt_km = (np.linalg.norm(r_eci) - R_EARTH_EQ) / 1000.0

    # Exponential thermosphere density around 500 km LEO (~7e-13 kg/m^3 at 514 km)
    rho = 7.5e-13 * np.exp(-(alt_km - 500.0) / 63.0)

    # Atmosphere co-rotates with Earth
    v_rel_eci = v_eci - np.cross(np.array([0.0, 0.0, OMEGA_EARTH]), r_eci)
    v_rel_body = quat_to_dcm(q_eci_body).T @ v_rel_eci
    v_mag = float(np.linalg.norm(v_rel_body))

    f_drag_body = -0.5 * rho * cd * area_m2 * v_mag * v_rel_body
    return np.cross(np.asarray(cp_offset_body_m, dtype=float), f_drag_body)


def solar_radiation_pressure_torque_body(
    q_eci_body,
    r_sat_eci_m,
    r_sun_eci_m,
    shadow_factor,
    cr=1.45,
    area_m2=0.28,
    srp_cp_offset_body_m=(-0.020, 0.030, 0.025),
):
    """Solar Radiation Pressure (SRP) photon torque [N*m] (vanishes in Earth eclipse!)."""
    if shadow_factor <= 0.01:
        return np.zeros(3, dtype=float)
    s_eci = np.asarray(r_sun_eci_m, dtype=float) - np.asarray(r_sat_eci_m, dtype=float)
    s_hat_body = quat_to_dcm(q_eci_body).T @ (s_eci / np.linalg.norm(s_eci))
    f_srp_body = -float(shadow_factor) * P_SOLAR_1AU_N_M2 * cr * area_m2 * s_hat_body
    return np.cross(np.asarray(srp_cp_offset_body_m, dtype=float), f_srp_body)


def residual_dipole_torque_body(B_true_body_tesla, residual_dipole_am2=(0.025, -0.020, 0.020)):
    """Parasitic spacecraft magnetic loop disturbance m_res x B_body [N*m]."""
    return np.cross(
        np.asarray(residual_dipole_am2, dtype=float).reshape(3),
        np.asarray(B_true_body_tesla, dtype=float).reshape(3),
    )


def compute_leo_disturbance_budget(q_eci_body, r_sat_eci_m, v_sat_eci_mps, r_sun_eci_m, shadow_factor, B_body_tesla):
    """Return individual and total LEO environmental disturbance torques [N*m] in Body frame."""
    t_gg = gravity_gradient_torque_body(q_eci_body, r_sat_eci_m, SPACECRAFT_INERTIA)
    t_aero = aerodynamic_drag_torque_body(q_eci_body, r_sat_eci_m, v_sat_eci_mps)
    t_srp = solar_radiation_pressure_torque_body(q_eci_body, r_sat_eci_m, r_sun_eci_m, shadow_factor)
    t_mag = residual_dipole_torque_body(B_body_tesla)
    return {
        "gg": t_gg,
        "aero": t_aero,
        "srp": t_srp,
        "mag": t_mag,
        "total": t_gg + t_aero + t_srp + t_mag,
    }