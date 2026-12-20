"""Milestone 8: 4-Source LEO Disturbance Torque Budget & Albedo-Resistant Chi-Square MEKF Benchmark."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gnc_core.constants import RAD2DEG
from gnc_core.dynamics.attitude_dynamics import step_spacecraft_rk4
from gnc_core.dynamics.disturbances import compute_leo_disturbance_budget
from gnc_core.environment.sun_and_targets import earth_shadow_factor, load_mission_config, sun_position_eci_m
from gnc_core.math_utils.quaternions import angle_error_deg, quat_normalize, quat_to_dcm
from gnc_core.navigation.albedo_and_robust_mekf import RobustAlbedoMEKF, measure_6diode_sun_sensor_with_albedo
from gnc_core.navigation.mekf import AttitudeMEKF
from gnc_core.navigation.sensors_and_triad import SpacecraftSensorSuite, geomagnetic_dipole_eci


def main():
    prop, _ = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")

    # Start in clean sunlight (t_offset = 28 min) so both filters converge before hitting Earth Albedo & Eclipse!
    t0_offset = 28.0 * 60.0
    dt = 1.0
    t_arr = np.arange(0.0, 95.0 * 60.0 + dt, dt)
    n = len(t_arr)

    x_true = np.array([0.0, 0.0, 0.0, 1.0,  0.001, -0.0015, 0.001,  0.0, 0.0, 0.0, 0.0])
    q_init = quat_normalize([0.10, -0.08, 0.05, 0.99], canonical=True)

    sensors = SpacecraftSensorSuite(initial_gyro_bias_deg_s=(0.15, -0.12, 0.09), seed=12)
    rng_albedo = np.random.default_rng(12)

    std_mekf = AttitudeMEKF(q_init=q_init, init_att_sigma_deg=15.0)
    rob_mekf = RobustAlbedoMEKF(q_init=q_init, init_att_sigma_deg=15.0)

    tau_gg_uNm, tau_aero_uNm, tau_srp_uNm, tau_mag_uNm = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    albedo_bias_deg = np.zeros(n)
    leak_hist = np.zeros(n)
    err_std = np.zeros(n)
    err_rob = np.zeros(n)
    bias_err_std = np.zeros(n)
    bias_err_rob = np.zeros(n)
    shadow_hist = np.zeros(n)

    for k, t_sec in enumerate(t_arr):
        r_sat, v_sat, jd = prop.propagate_offset_sec(float(t0_offset + t_sec))
        r_sun = sun_position_eci_m(jd)
        shadow = earth_shadow_factor(r_sat, r_sun)
        shadow_hist[k] = shadow

        B_eci = geomagnetic_dipole_eci(r_sat, jd)
        B_body = quat_to_dcm(x_true[0:4]).T @ B_eci

        # 1. Complete 4-Source LEO Space Disturbance Torque Budget
        budget = compute_leo_disturbance_budget(x_true[0:4], r_sat, v_sat, r_sun, shadow, B_body)
        tau_gg_uNm[k] = np.linalg.norm(budget["gg"]) * 1e6
        tau_aero_uNm[k] = np.linalg.norm(budget["aero"]) * 1e6
        tau_srp_uNm[k] = np.linalg.norm(budget["srp"]) * 1e6
        tau_mag_uNm[k] = np.linalg.norm(budget["mag"]) * 1e6

        # 2. Sensor Measurements with Realistic 6-Diode Earth Albedo & Ocean Glints
        meas = sensors.measure(x_true[0:4], x_true[4:7], r_sat, r_sun, shadow, jd, dt)
        s_albedo_b, leak, alb_deg = measure_6diode_sun_sensor_with_albedo(
            x_true[0:4], r_sat, r_sun, shadow, t_sec, rng_albedo
        )
        albedo_bias_deg[k] = alb_deg
        leak_hist[k] = leak

        # Standard Textbook MEKF (blindly trusts albedo-corrupted Sun vector!)
        std_mekf.predict(meas["omega_meas"], dt)
        std_mekf.update_vector(meas["b_meas_body"], meas["b_ref_eci"], 1.2)
        std_mekf.update_vector(s_albedo_b, meas["s_ref_eci"], 0.5)

        # Our Dual-Layer Albedo-Resistant Chi-Square MEKF
        rob_mekf.predict(meas["omega_meas"], dt)
        rob_mekf.update_vector(meas["b_meas_body"], meas["b_ref_eci"], 1.2)
        rob_mekf.update_sun_robust(s_albedo_b, meas["s_ref_eci"], leak, 0.5)

        err_std[k] = angle_error_deg(x_true[0:4], std_mekf.q_est)
        err_rob[k] = angle_error_deg(x_true[0:4], rob_mekf.q_est)
        bias_err_std[k] = np.linalg.norm((std_mekf.b_est - meas["true_bias"]) * RAD2DEG)
        bias_err_rob[k] = np.linalg.norm((rob_mekf.b_est - meas["true_bias"]) * RAD2DEG)

        # Step truth dynamics driven by ALL 4 LEO environmental disturbances
        tau_non_gg = budget["aero"] + budget["srp"] + budget["mag"]
        x_true, _ = step_spacecraft_rk4(x_true, np.zeros(4), dt, r_sat_eci_m=r_sat, tau_ext_body_nm=tau_non_gg)

    eval_mask = t_arr >= 300.0
    print("=" * 78)
    print("MILESTONE 8: 4-SOURCE LEO DISTURBANCE BUDGET & ALBEDO-RESISTANT MEKF BENCHMARK")
    print("=" * 78)
    print(f"Mean LEO Torques [uN*m]       : Mag={tau_mag_uNm.mean():.2f} | Aero={tau_aero_uNm.mean():.2f} | SRP={tau_srp_uNm.mean():.2f} | GG={tau_gg_uNm.mean():.2f}")
    print(f"Peak Injected Albedo Glare    : {albedo_bias_deg.max():.2f} deg Sun-Sensor Corruption!")
    print(f"Standard Textbook MEKF Error  : Mean = {err_std[eval_mask].mean():.3f} deg | Peak = {err_std[eval_mask].max():.2f} deg (CORRUPTED!)")
    print(f"Our Dual-Layer Robust MEKF    : Mean = {err_rob[eval_mask].mean():.3f} deg | Peak = {err_rob[eval_mask].max():.2f} deg")
    print(f"Albedo/Glint Frames Rejected  : {rob_mekf.rejected_count} corrupted Sun measurements blocked!")
    print("=" * 78)

    t_min = t_arr / 60.0
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.3))
    fig.suptitle("Milestone 8: 4-Source LEO Disturbance Torque Budget & Earth-Albedo-Resistant Chi-Square MEKF", fontweight="bold")

    def shade_eclipse(ax):
        ax.fill_between(t_min, 0, 1, where=(shadow_hist < 0.15), color="gray", alpha=0.22,
                        transform=ax.get_xaxis_transform(), label="Earth Eclipse")

    ax1 = axes[0, 0]
    shade_eclipse(ax1)
    ax1.plot(t_min, tau_mag_uNm, lw=1.6, label="Residual Magnetic Dipole")
    ax1.plot(t_min, tau_aero_uNm, lw=1.6, label="Thermosphere Aero Drag")
    ax1.plot(t_min, tau_srp_uNm, lw=1.6, label="Solar Radiation Pressure (0 in Eclipse)")
    ax1.plot(t_min, tau_gg_uNm, lw=1.6, label="Gravity-Gradient")
    ax1.set_title("1. Complete 514 km LEO Environmental Disturbance Budget")
    ax1.set_xlabel("Orbit Time [min]"); ax1.set_ylabel("Torque Magnitude [uN*m]"); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    shade_eclipse(ax2)
    ax2.plot(t_min, err_std, "r--", lw=1.6, alpha=0.85, label="Standard Textbook MEKF (Fooled by Albedo!)")
    ax2.plot(t_min, err_rob, color="#00c853", lw=2.1, label="Our Dual-Layer Albedo-Resistant MEKF")
    ax2.set_ylim(0, 28)
    ax2.set_title("2. Attitude Knowledge Error Under Earth Albedo & Ocean Glints")
    ax2.set_xlabel("Orbit Time [min]"); ax2.set_ylabel("Attitude Error [deg]"); ax2.legend(fontsize=8.2); ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 0]
    shade_eclipse(ax3)
    ax3.plot(t_min, albedo_bias_deg, color="#ff9800", lw=1.5, label="Injected Sun-Sensor Albedo/Glint Error [deg]")
    ax3_r = ax3.twinx()
    ax3_r.plot(t_min, leak_hist, color="#2979ff", lw=1.3, ls=":", label="6-Diode Opposing-Face Leakage")
    ax3_r.axhline(0.025, color="blue", ls="--", lw=1.0)
    ax3.set_title("3. Earth Albedo Sun Corruption & 6-Photodiode Leakage Detector")
    ax3.set_xlabel("Orbit Time [min]"); ax3.set_ylabel("Sun Corruption [deg]", color="#e65100")
    ax3_r.set_ylabel("Opposing Diode Flux [-]", color="#2979ff"); ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    shade_eclipse(ax4)
    ax4.plot(t_min, bias_err_std, "r--", lw=1.6, label="Standard MEKF Gyro-Bias Error (Corrupted!)")
    ax4.plot(t_min, bias_err_rob, color="#00c853", lw=2.1, label="Our Robust MEKF Gyro-Bias Error (Protected!)")
    ax4.set_title("4. Protecting Online MEMS Gyro-Bias Calibration From Albedo Glare")
    ax4.set_xlabel("Orbit Time [min]"); ax4.set_ylabel("Gyro Bias Error |b_est - b_true| [deg/s]")
    ax4.legend(fontsize=8.2); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = PROJECT_ROOT / "outputs" / "milestone8_disturbances_and_albedo_mekf.png"
    fig.savefig(out_path, dpi=160)
    print(f"Saved Milestone 8 plot -> {out_path}")
    plt.show()


if __name__ == "__main__":
    main()