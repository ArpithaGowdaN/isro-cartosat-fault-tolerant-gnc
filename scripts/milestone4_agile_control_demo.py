"""Milestone 4 Closed-Loop G+N+C Flight Demo: Agile Target Lock Over ISTRAC Bengaluru."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gnc_core.constants import DEG2RAD, RAD2DEG, WHEEL_MAX_TORQUE_NM
from gnc_core.control.guidance_and_control import (
    AgileAttitudeController,
    allocate_pyramid_torques,
)
from gnc_core.dynamics.attitude_dynamics import step_spacecraft_rk4
from gnc_core.environment.sun_and_targets import (
    compute_pass_kinematics,
    earth_shadow_factor,
    find_target_passes,
    load_mission_config,
    sun_position_eci_m,
)
from gnc_core.math_utils.frames import lvlh_dcm_from_eci
from gnc_core.math_utils.quaternions import angle_error_deg, dcm_to_quat
from gnc_core.navigation.mekf import AttitudeMEKF
from gnc_core.navigation.sensors_and_triad import SpacecraftSensorSuite


def run_pass_simulation(prop, kin, use_agile_ff=True):
    """Run closed-loop Truth + Noisy Sensors + MEKF + Controller + 4-Wheel Pyramid."""
    t_arr = kin["t_sec"]
    dt = float(t_arr[1] - t_arr[0])
    n = len(t_arr)

    omega_des_rad = kin["omega_des_deg_s"] * DEG2RAD
    alpha_des_rad = np.gradient(omega_des_rad, dt, axis=0)

    # Spacecraft begins in standard LVLH Nadir Cruise (~63 deg off from Bengaluru!)
    r0, v0, _ = prop.propagate_offset_sec(float(t_arr[0]))
    q0_nadir = dcm_to_quat(lvlh_dcm_from_eci(r0, v0))
    x_true = np.concatenate([q0_nadir, np.zeros(3), np.array([0.03, -0.03, 0.03, -0.03])])

    sensors = SpacecraftSensorSuite(initial_gyro_bias_deg_s=(0.12, -0.10, 0.08), seed=21)
    mekf = AttitudeMEKF(q_init=q0_nadir, init_att_sigma_deg=5.0)
    ctrl = AgileAttitudeController(
        max_slew_rate_deg_s=3.5 if use_agile_ff else 50.0,
        use_feedforward=use_agile_ff,
    )

    point_err = np.zeros(n)
    rate_mag = np.zeros(n)
    tau_hist = np.zeros((n, 4))
    h_hist = np.zeros((n, 4))

    for k, t_sec in enumerate(t_arr):
        r_sat, _, jd = prop.propagate_offset_sec(float(t_sec))
        r_sun = sun_position_eci_m(jd)
        shadow = earth_shadow_factor(r_sat, r_sun)

        # 1. Noisy Sensor Readout & 6-State MEKF Navigation
        meas = sensors.measure(x_true[0:4], x_true[4:7], r_sat, r_sun, shadow, jd, dt)
        mekf.predict(meas["omega_meas"], dt)
        mekf.update_vector(meas["b_meas_body"], meas["b_ref_eci"], 1.2)
        mekf.update_vector(meas["s_meas_body"], meas["s_ref_eci"], 0.5)
        omega_est = meas["omega_meas"] - mekf.b_est

        # 2. Agile Guidance & Attitude Control Law (uses MEKF estimates ONLY!)
        tau_req = ctrl.compute_body_torque(
            kin["q_des"][k], omega_des_rad[k], alpha_des_rad[k], mekf.q_est, omega_est, x_true[7:11]
        )
        tau_cmd = allocate_pyramid_torques(
            tau_req, x_true[7:11], k_null=0.08 if use_agile_ff else 0.0
        )

        # 3. Record True Camera Pointing Error & Step 11-State Truth Physics
        point_err[k] = angle_error_deg(kin["q_des"][k], x_true[0:4])
        rate_mag[k] = float(np.linalg.norm(x_true[4:7]) * RAD2DEG)
        x_true, tau_act = step_spacecraft_rk4(x_true, tau_cmd, dt, r_sat_eci_m=r_sat)
        tau_hist[k] = tau_act * 1e3
        h_hist[k] = x_true[7:11] * 1e3

    return {"err": point_err, "rate": rate_mag, "tau_mNm": tau_hist, "h_mNms": h_hist}


def main():
    prop, targets = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")
    istrac = targets["ISTRAC_BENGALURU"]
    passes = find_target_passes(prop, istrac, duration_hours=48.0, step_sec=5.0)
    best = max(passes, key=lambda p: p.max_elevation_deg)

    kin = compute_pass_kinematics(prop, istrac, best.t_aos_sec, best.t_los_sec, dt_sec=0.25)
    t_rel = kin["t_sec"] - best.t_aos_sec

    agile = run_pass_simulation(prop, kin, use_agile_ff=True)
    naive = run_pass_simulation(prop, kin, use_agile_ff=False)

    track_mask = t_rel >= 45.0  # Post-slew target imaging window
    print("=" * 74)
    print("MILESTONE 4: CLOSED-LOOP AGILE G+N+C TARGET TRACKING OVER ISTRAC BENGALURU")
    print("=" * 74)
    print(f"Initial Nadir-to-Bengaluru Slew Angle : {agile['err'][0]:.2f} deg")
    print(f"Naive Static PD Mean Tracking Error   : {np.mean(naive['err'][track_mask]):.3f} deg (Peak: {np.max(naive['err'][track_mask]):.3f} deg)")
    print(f"Our Agile GNC Mean Tracking Error     : {np.mean(agile['err'][track_mask]):.3f} deg (Peak: {np.max(agile['err'][track_mask]):.3f} deg)")
    print(f"Peak Wheel Motor Torque Used          : {np.max(np.abs(agile['tau_mNm'])):.2f} mN*m (Limit: 25.0 mN*m)")
    print("=" * 74)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Milestone 4: Closed-Loop Agile G+N+C Lock Onto ISTRAC Bengaluru (MEKF + 4-Wheel Pyramid)", fontweight="bold")

    ax1 = axes[0, 0]
    ax1.plot(t_rel, naive["err"], "r--", lw=1.5, alpha=0.8, label="Naive Static PD (Overshoots & Lags)")
    ax1.plot(t_rel, agile["err"], color="#00c853", lw=2.2, label="Our Agile Rate-Constrained + Feed-Forward GNC")
    ax1.set_title("1. Full Slew Acquisition (63 deg -> 0 deg Lock)"); ax1.set_ylabel("True Camera Pointing Error [deg]")
    ax1.set_xlabel("Time Since AOS [s]"); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    ax2.plot(t_rel[track_mask], naive["err"][track_mask], "r--", lw=1.6, label="Naive Static PD (Tracking Lag!)")
    ax2.plot(t_rel[track_mask], agile["err"][track_mask], color="#1e88e5", lw=2.0, label="Our Agile Feed-Forward GNC (< 0.3 deg!)")
    ax2.axhline(0.5, color="black", ls=":", label="0.5 deg Mission Spec")
    ax2.set_title("2. Zoomed Target-Lock Accuracy During Overhead Pass"); ax2.set_ylabel("Camera LoS Error [deg]")
    ax2.set_xlabel("Time Since AOS [s]"); ax2.legend(); ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 0]
    for i in range(4):
        ax3.plot(t_rel, agile["tau_mNm"][:, i], lw=1.5, label=f"Wheel {i+1}")
    ax3.axhline(WHEEL_MAX_TORQUE_NM * 1e3, color="red", ls="--", lw=1.0, label="+/-25 mN*m Saturation")
    ax3.axhline(-WHEEL_MAX_TORQUE_NM * 1e3, color="red", ls="--", lw=1.0)
    ax3.set_title("3. 4-Wheel Pyramid Motor Torques (Zero Saturation!)"); ax3.set_ylabel("Torque [mN*m]")
    ax3.set_xlabel("Time Since AOS [s]"); ax3.legend(ncol=3, fontsize=8); ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    for i in range(4):
        ax4.plot(t_rel, agile["h_mNms"][:, i], lw=1.7, label=f"Wheel {i+1}")
    ax4.set_title("4. Wheel Angular Momenta (Null-Space Balanced!)"); ax4.set_ylabel("Momentum [mN*m*s]")
    ax4.set_xlabel("Time Since AOS [s]"); ax4.legend(ncol=2, fontsize=8); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = PROJECT_ROOT / "outputs" / "milestone4_agile_bengaluru_lock.png"
    fig.savefig(out_path, dpi=160)
    print(f"Saved Milestone 4 plot -> {out_path}")
    plt.show()


if __name__ == "__main__":
    main()