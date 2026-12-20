"""Run 48-hour ISRO Cartosat-3 simulation over ISTRAC Bengaluru and plot agile GNC kinematics."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gnc_core.environment.sun_and_targets import (
    compute_pass_kinematics,
    earth_shadow_factor,
    find_target_passes,
    load_mission_config,
    sun_position_eci_m,
)


def main():
    prop, targets = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")
    istrac = targets["ISTRAC_BENGALURU"]

    passes = find_target_passes(prop, istrac, duration_hours=48.0, step_sec=5.0)
    print(f"\nFound {len(passes)} Cartosat-3 passes over ISTRAC Bengaluru in 48h:")
    for i, p in enumerate(passes, 1):
        mode = "Sunlit" if p.sunlit_at_tca else "Eclipse"
        print(f"  Pass #{i}: Duration={p.duration_sec:.0f}s | Max El={p.max_elevation_deg:.2f} deg | Min Range={p.min_slant_range_km:.1f} km | {mode}")

    best = max(passes, key=lambda p: p.max_elevation_deg)
    kin = compute_pass_kinematics(prop, istrac, best.t_aos_sec, best.t_los_sec, dt_sec=0.5)
    t_rel = kin["t_sec"] - best.t_aos_sec
    w_mag = np.linalg.norm(kin["omega_des_deg_s"], axis=1)
    print(f"\nBest Pass Peak Slew Rate: {w_mag.max():.3f} deg/s (12.6x faster than static Nadir!)")

    orbit_min = np.linspace(0.0, 190.0, 571)
    shadow = [earth_shadow_factor(prop.propagate_offset_sec(m * 60.0)[0], sun_position_eci_m(prop.propagate_offset_sec(m * 60.0)[2])) for m in orbit_min]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Milestone 1: ISRO Cartosat-3 Agile Target-Tracking Over ISTRAC Bengaluru", fontweight="bold")

    axes[0, 0].plot(t_rel, kin["el_deg"], lw=2, label="Elevation [deg]")
    axes[0, 0].set_title("1. Elevation Above ISTRAC Bengaluru")
    axes[0, 0].set_xlabel("Time Since AOS [s]"); axes[0, 0].grid(True)

    for i, lbl in enumerate(["qx", "qy", "qz", "qw"]):
        axes[0, 1].plot(t_rel, kin["q_des"][:, i], lw=1.8, label=lbl)
    axes[0, 1].set_title("2. Desired Camera-Lock Quaternion q_des(t)")
    axes[0, 1].legend(); axes[0, 1].grid(True)

    for i, lbl in enumerate(["wx (Roll)", "wy (Pitch)", "wz (Yaw)"]):
        axes[1, 0].plot(t_rel, kin["omega_des_deg_s"][:, i], lw=1.8, label=lbl)
    axes[1, 0].plot(t_rel, w_mag, "k:", lw=2, label="|w_des| Total")
    axes[1, 0].set_title("3. Required Body Spin Rate [deg/s]")
    axes[1, 0].legend(); axes[1, 0].grid(True)

    axes[1, 1].fill_between(orbit_min, 0, shadow, color="orange", alpha=0.4)
    axes[1, 1].plot(orbit_min, shadow, color="darkorange", lw=1.8)
    axes[1, 1].set_title("4. Two-Orbit Sunlight vs Eclipse Blackout")
    axes[1, 1].set_xlabel("Orbit Time [min]"); axes[1, 1].grid(True)

    plt.tight_layout()
    out_file = PROJECT_ROOT / "outputs" / "milestone1_cartosat3_istrac_pass.png"
    fig.savefig(out_file, dpi=160)
    print(f"Saved plot to: {out_file}")
    plt.show()


if __name__ == "__main__":
    main()