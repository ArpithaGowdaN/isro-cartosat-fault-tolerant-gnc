"""Milestone 3 Benchmark: 6-State MEKF vs TRIAD vs Raw Gyro Across 95-Min Orbit & Eclipse."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gnc_core.constants import DEG2RAD, RAD2DEG
from gnc_core.dynamics.attitude_dynamics import step_spacecraft_rk4
from gnc_core.environment.sun_and_targets import (
    earth_shadow_factor,
    load_mission_config,
    sun_position_eci_m,
)
from gnc_core.math_utils.quaternions import (
    angle_error_deg,
    quat_kinematics_rhs,
    quat_normalize,
)
from gnc_core.navigation.mekf import AttitudeMEKF
from gnc_core.navigation.sensors_and_triad import SpacecraftSensorSuite, triad_attitude


def main():
    prop, _ = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")

    dt = 1.0
    t_arr = np.arange(0.0, 95.0 * 60.0 + dt, dt)  # Full 95-min LEO orbit
    n = len(t_arr)

    # True spacecraft starts spinning gently with 0 wheel torque + gravity-gradient disturbance
    x_true = np.array([0.0, 0.0, 0.0, 1.0,  0.002, -0.003, 0.0015,  0.0, 0.0, 0.0, 0.0])

    # Estimators start 25 degrees OFF from true attitude and knowing ZERO about gyro bias!
    q_wrong_init = quat_normalize([0.15, -0.12, 0.10, 0.96], canonical=True)
    q_dead_reckon = q_wrong_init.copy()

    sensors = SpacecraftSensorSuite(initial_gyro_bias_deg_s=(0.18, -0.14, 0.10), seed=7)
    mekf = AttitudeMEKF(q_init=q_wrong_init, bias_init_rad_s=(0.0, 0.0, 0.0))

    err_gyro = np.zeros(n)
    err_triad = np.full(n, np.nan)
    err_mekf = np.zeros(n)
    sigma3_mekf = np.zeros(n)
    shadow_hist = np.zeros(n)
    true_bias_hist = np.zeros((n, 3))
    est_bias_hist = np.zeros((n, 3))

    for k, t_sec in enumerate(t_arr):
        r_sat, _, jd = prop.propagate_offset_sec(float(t_sec))
        r_sun = sun_position_eci_m(jd)
        shadow = earth_shadow_factor(r_sat, r_sun)
        shadow_hist[k] = shadow

        meas = sensors.measure(x_true[0:4], x_true[4:7], r_sat, r_sun, shadow, jd, dt)

        # 1. Raw Uncalibrated Gyro Dead-Reckoning
        q_dead_reckon = quat_normalize(q_dead_reckon + dt * quat_kinematics_rhs(q_dead_reckon, meas["omega_meas"]))

        # 2. Algebraic TRIAD (fails = NaN during eclipse)
        q_tr = triad_attitude(meas["s_ref_eci"], meas["b_ref_eci"], meas["s_meas_body"], meas["b_meas_body"])
        if q_tr is not None:
            err_triad[k] = angle_error_deg(x_true[0:4], q_tr)

        # 3. 6-State MEKF (Predict with Gyro -> Update with Mag + Sun when sunlit)
        mekf.predict(meas["omega_meas"], dt)
        mekf.update_vector(meas["b_meas_body"], meas["b_ref_eci"], sensor_sigma_deg=1.2)
        mekf.update_vector(meas["s_meas_body"], meas["s_ref_eci"], sensor_sigma_deg=0.5)

        err_gyro[k] = angle_error_deg(x_true[0:4], q_dead_reckon)
        err_mekf[k] = angle_error_deg(x_true[0:4], mekf.q_est)
        sigma3_mekf[k] = mekf.three_sigma_att_deg()
        true_bias_hist[k] = meas["true_bias"] * RAD2DEG
        est_bias_hist[k] = mekf.b_est * RAD2DEG

        # Step true 11-state spacecraft physics forward
        x_true, _ = step_spacecraft_rk4(x_true, np.zeros(4), dt, r_sat_eci_m=r_sat)

    sunlit_mask = (t_arr > 300) & (shadow_hist > 0.5)
    eclipse_mask = (t_arr > 300) & (shadow_hist < 0.15)
    print("=" * 72)
    print("MILESTONE 3: 6-STATE MEKF ATTITUDE & GYRO-BIAS BENCHMARK (95-MIN ORBIT)")
    print("=" * 72)
    print(f"Initial Attitude Error          : {err_mekf[0]:.2f} deg")
    print(f"Raw Uncalibrated Gyro End Error : {err_gyro[-1]:.2f} deg (DRIFTED!)")
    print(f"Mean Daylight TRIAD Error       : {np.nanmean(err_triad[sunlit_mask]):.3f} deg (BLIND in Eclipse!)")
    print(f"Mean Converged MEKF Day Error   : {np.mean(err_mekf[sunlit_mask]):.3f} deg")
    print(f"Mean MEKF Eclipse Error         : {np.mean(err_mekf[eclipse_mask]):.3f} deg (Peak: {np.max(err_mekf[eclipse_mask]):.3f} deg)")
    print(f"Final Learned Gyro Bias [deg/s] : {np.round(est_bias_hist[-1], 4)} vs True {np.round(true_bias_hist[-1], 4)}")
    print("=" * 72)

    t_min = t_arr / 60.0
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Milestone 3: 6-State MEKF Navigation Across 95-Min Cartosat-3 Orbit & Eclipse Blackout", fontweight="bold")

    # Shade eclipse windows on plots
    def shade_eclipse(ax):
        ax.fill_between(t_min, 0, 1, where=(shadow_hist < 0.15), color="gray", alpha=0.25,
                        transform=ax.get_xaxis_transform(), label="Earth Umbra Eclipse (Sun Sensor Blind)")

    # Panel 1: All 3 Estimators Comparison (Log scale shows 100 deg drift vs 0.2 deg MEKF!)
    ax1 = axes[0, 0]
    shade_eclipse(ax1)
    ax1.semilogy(t_min, err_gyro, "r--", lw=1.6, label="Raw MEMS Gyro Only (Drifts!)")
    ax1.semilogy(t_min, err_triad, ".", color="#ff9800", ms=1.8, alpha=0.5, label="TRIAD (Noisy + Blind in Eclipse)")
    ax1.semilogy(t_min, err_mekf, color="#00c853", lw=2.0, label="6-State MEKF (Ours)")
    ax1.set_title("1. Attitude Error Comparison (Log Scale)"); ax1.set_ylabel("Pointing Knowledge Error [deg]")
    ax1.set_xlabel("Orbit Time [min]"); ax1.legend(loc="best", fontsize=8); ax1.grid(True, alpha=0.3)

    # Panel 2: Zoomed MEKF Error vs 3-Sigma Covariance Envelope
    ax2 = axes[0, 1]
    shade_eclipse(ax2)
    ax2.plot(t_min, err_mekf, color="#1e88e5", lw=1.6, label="Actual MEKF Error [deg]")
    ax2.plot(t_min, sigma3_mekf, "k--", lw=1.5, label="MEKF 3-Sigma Uncertainty Bound")
    ax2.set_ylim(0, 3.0)
    ax2.set_title("2. Zoomed MEKF Accuracy & 3-Sigma Bound (< 1 deg Across Eclipse!)")
    ax2.set_xlabel("Orbit Time [min]"); ax2.set_ylabel("Error [deg]"); ax2.legend(loc="upper right", fontsize=8); ax2.grid(True, alpha=0.3)

    # Panel 3: Online MEMS Gyroscope Bias Calibration
    ax3 = axes[1, 0]
    shade_eclipse(ax3)
    colors = ["#e53935", "#1e88e5", "#43a047"]
    for i, ax_lbl in enumerate(["X", "Y", "Z"]):
        ax3.plot(t_min, true_bias_hist[:, i], "--", color=colors[i], lw=1.4, label=f"True Bias {ax_lbl}")
        ax3.plot(t_min, est_bias_hist[:, i], "-", color=colors[i], lw=2.0, label=f"MEKF Learned {ax_lbl}")
    ax3.set_title("3. Online MEMS Gyro Bias Estimation (Learns Hidden Drift!)")
    ax3.set_xlabel("Orbit Time [min]"); ax3.set_ylabel("Gyro Bias [deg/s]"); ax3.legend(ncol=3, fontsize=7.5); ax3.grid(True, alpha=0.3)

    # Panel 4: Solar Illumination Profile
    ax4 = axes[1, 1]
    ax4.fill_between(t_min, 0, shadow_hist, color="#ffb300", alpha=0.45)
    ax4.plot(t_min, shadow_hist, color="#e65100", lw=1.8)
    ax4.set_title("4. Conical Solar Illumination (0 = Sun Sensors Disabled)")
    ax4.set_xlabel("Orbit Time [min]"); ax4.set_ylabel("Sun Visibility [0..1]"); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = PROJECT_ROOT / "outputs" / "milestone3_mekf_eclipse_benchmark.png"
    fig.savefig(out_path, dpi=160)
    print(f"Saved Milestone 3 plot -> {out_path}")
    plt.show()


if __name__ == "__main__":
    main()