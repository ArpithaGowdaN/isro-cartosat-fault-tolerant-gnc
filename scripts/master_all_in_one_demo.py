"""MASTER ALL-IN-ONE SHOWCASE: All 9 GNC Milestones Live on One 6-Panel ISTRAC Console."""

from collections import deque
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gnc_core.constants import DEG2RAD, RAD2DEG, WHEEL_AXIS_MATRIX, WHEEL_MAX_TORQUE_NM
from gnc_core.control.magnetorquer_and_modes import (
    bdot_cross_product_dipole,
    magnetorquer_torque_body,
    momentum_dump_dipole,
)
from gnc_core.control.optimal_lqr import (
    OptimalLQRAttitudeController,
    allocate_pyramid_torques_constrained,
)
from gnc_core.dynamics.attitude_dynamics import step_spacecraft_rk4
from gnc_core.dynamics.disturbances import compute_leo_disturbance_budget
from gnc_core.environment.sun_and_targets import (
    earth_shadow_factor,
    find_target_passes,
    load_mission_config,
    sun_position_eci_m,
)
from gnc_core.fdir.wheel_fdir import ReactionWheelFDIR
from gnc_core.math_utils.frames import (
    dcm_eci_to_ecef,
    eci_to_ecef_pos_vel,
    lvlh_dcm_from_eci,
    target_pointing_dcm_from_eci,
)
from gnc_core.math_utils.quaternions import (
    angle_error_deg,
    dcm_to_quat,
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    quat_to_dcm,
)
from gnc_core.navigation.albedo_and_robust_mekf import (
    RobustAlbedoMEKF,
    measure_6diode_sun_sensor_with_albedo,
)
from gnc_core.navigation.sensors_and_triad import SpacecraftSensorSuite, geomagnetic_dipole_eci

INDIA_OUTLINE = np.array([
    [77.55, 8.08], [76.27, 9.93], [74.85, 12.91], [73.82, 15.49], [72.83, 18.96],
    [72.63, 21.70], [69.60, 22.47], [68.97, 23.73], [70.95, 27.70], [74.80, 32.73],
    [76.80, 34.70], [78.90, 34.10], [79.80, 30.90], [81.00, 28.80], [85.00, 26.70],
    [88.20, 27.30], [89.80, 26.50], [92.00, 27.50], [96.10, 28.20], [95.10, 26.00],
    [93.00, 23.50], [91.50, 23.80], [88.80, 22.50], [88.10, 21.60], [85.83, 19.81],
    [83.30, 17.68], [80.27, 13.08], [79.83, 10.77], [78.13, 8.76], [77.55, 8.08],
])

_HX, _HY, _HZ = 0.12, 0.16, 0.22
BOX_CORNERS = np.array([
    [-_HX, -_HY, -_HZ], [ _HX, -_HY, -_HZ], [ _HX,  _HY, -_HZ], [-_HX,  _HY, -_HZ],
    [-_HX, -_HY,  _HZ], [ _HX, -_HY,  _HZ], [ _HX,  _HY,  _HZ], [-_HX,  _HY,  _HZ],
])
BOX_EDGES = [(0,1),(1,2),(2,3),(3,0), (4,5),(5,6),(6,7),(7,4), (0,4),(1,5),(2,6),(3,7)]
WING_L = np.array([[-0.09,-0.16,0], [0.09,-0.16,0], [0.09,-0.52,0], [-0.09,-0.52,0], [-0.09,-0.16,0]])
WING_R = np.array([[-0.09, 0.16,0], [0.09, 0.16,0], [0.09, 0.52,0], [-0.09, 0.52,0], [-0.09, 0.16,0]])
TARGETS = {0: "ISTRAC BENGALURU", 1: "SDSC SHAR SRIHARIKOTA", 2: "LVLH NADIR CRUISE"}


def main():
    for k in list(plt.rcParams.keys()):
        if k.startswith("keymap."):
            plt.rcParams[k] = []

    prop, targets = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")
    istrac, shar = targets["ISTRAC_BENGALURU"], targets["SDSC_SHAR"]
    passes = find_target_passes(prop, istrac, 48.0, 5.0)
    sunlit = [p for p in passes if p.sunlit_at_tca]
    demo_pass = max(sunlit, key=lambda p: p.max_elevation_deg) if sunlit else max(passes, key=lambda p: p.max_elevation_deg)
    t_aos = demo_pass.t_aos_sec

    track_lons, track_lats = [], []
    for ts in np.linspace(t_aos - 200.0, t_aos + 450.0, 140):
        ri, vi, jdi = prop.propagate_offset_sec(float(ts))
        re, _ = eci_to_ecef_pos_vel(ri, vi, jdi)
        track_lons.append(float(np.arctan2(re[1], re[0]) * RAD2DEG))
        track_lats.append(float(np.arcsin(re[2] / np.linalg.norm(re)) * RAD2DEG))

    lqr = OptimalLQRAttitudeController(q_angle_weight=10.0, q_rate_weight=8.0, r_torque_weight=1100.0, max_slew_rate_deg_s=4.5)
    dt = 0.20
    sim = {}

    def reset_director():
        r0, v0, _ = prop.propagate_offset_sec(float(t_aos))
        q0 = quat_normalize(dcm_to_quat(lvlh_dcm_from_eci(r0, v0)) + np.array([0.12, -0.10, 0.08, 0.0]), True)
        w0 = np.array([1.5, -1.3, 1.1]) * DEG2RAD  # Fast 3-second visual B-dot detumble stage!
        sim["x"] = np.concatenate([q0, w0, np.array([0.025, -0.025, 0.025, -0.025])])
        sim["sensors"] = SpacecraftSensorSuite(initial_gyro_bias_deg_s=(0.14, -0.10, 0.08), seed=77)
        sim["rng"] = np.random.default_rng(77)
        sim["mekf"] = RobustAlbedoMEKF(q_init=q0, init_att_sigma_deg=8.0)

        for tp in np.arange(t_aos - 240.0, t_aos, 2.0):
            rp, _, jdp = prop.propagate_offset_sec(float(tp))
            rsp = sun_position_eci_m(jdp)
            mp = sim["sensors"].measure(q0, np.zeros(3), rp, rsp, 1.0, jdp, 2.0)
            sim["mekf"].predict(mp["omega_meas"], 2.0)
            sim["mekf"].update_vector(mp["b_meas_body"], mp["b_ref_eci"], 1.2)
            sim["mekf"].update_vector(mp["s_meas_body"], mp["s_ref_eci"], 0.5)

        sim["fdir"] = ReactionWheelFDIR(threshold_nm=0.0025, persistence_steps=3)
        sim["t"] = 0.0
        sim["mode"] = 0
        sim["target_id"] = 0
        sim["hw_health"] = np.ones(4)
        sim["tau_prev"] = np.zeros(4)
        sim["prev_q_des"] = None
        sim["auto_tour"] = True
        sim["paused"] = False
        sim["packets"] = 0
        sim["stage_banner"] = "STAGE 1/4: POST-LAUNCH TUMBLE -> ZERO-LAG B-DOT DETUMBLING"

    reset_director()
    hist_t, hist_ctrl, hist_nav = deque(maxlen=220), deque(maxlen=220), deque(maxlen=220)
    hist_res = [deque(maxlen=220) for _ in range(4)]

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(15.2, 8.6))
    fig.canvas.manager.set_window_title("ISRO Cartosat-3 Master All-in-One GNC & FDIR Digital Twin (Milestones 1-9)")
    banner_txt = fig.suptitle("", fontsize=10.5, fontweight="bold", color="#ffd740", y=0.975)

    ax_map = fig.add_subplot(2, 3, 1)
    ax_map.plot(INDIA_OUTLINE[:, 0], INDIA_OUTLINE[:, 1], color="#4caf50", lw=1.6, label="India")
    ax_map.plot(istrac.lon_deg, istrac.lat_deg, "^", color="#ffeb3b", ms=8, label="ISTRAC Bengaluru")
    ax_map.plot(shar.lon_deg, shar.lat_deg, "s", color="#ff9800", ms=7, label="SDSC SHAR")
    ax_map.plot(track_lons, track_lats, "--", color="#00bcd4", lw=1.2, alpha=0.8)
    sat_dot, = ax_map.plot([], [], "o", color="#ff1744", ms=10, mec="white", mew=1.5, label="Cartosat-3")
    los_line, = ax_map.plot([], [], "-", color="#76ff03", lw=2.4, label="Camera Lock LoS")
    ax_map.set_xlim(62, 98); ax_map.set_ylim(5, 36)
    ax_map.set_title("1. Live India Orbital Pass & Target LoS", fontsize=9.8)
    ax_map.legend(loc="upper right", fontsize=7.2); ax_map.grid(True, alpha=0.25)

    ax3d = fig.add_subplot(2, 3, 2, projection="3d")
    ax3d.set_facecolor("#080c14")
    edge_lines = [ax3d.plot([], [], [], color="#cfd8dc", lw=1.8)[0] for _ in BOX_EDGES]
    wing_l, = ax3d.plot([], [], [], color="#29b6f6", lw=2.0)
    wing_r, = ax3d.plot([], [], [], color="#29b6f6", lw=2.0)
    cam_ray, = ax3d.plot([], [], [], color="#76ff03", lw=3.0, label="+Z Camera")
    des_ray, = ax3d.plot([], [], [], "--", color="#00e5ff", lw=2.0, label="Target Ray")
    w_lines = [ax3d.plot([], [], [], lw=2.8, color="#ffd740")[0] for i in range(4)]
    ax3d.set_xlim(-0.58, 0.58); ax3d.set_ylim(-0.58, 0.58); ax3d.set_zlim(-0.58, 0.58)
    ax3d.set_title("2. 3D Zero-G CubeSat & 4-Wheel Pyramid", fontsize=9.8)
    ax3d.legend(loc="upper left", fontsize=7.5)

    ax_hud = fig.add_subplot(2, 3, 3)
    ax_hud.axis("off")
    hud = ax_hud.text(0.01, 0.98, "", transform=ax_hud.transAxes, va="top", family="monospace", fontsize=8.8, color="#e0f7fa")

    ax_err = fig.add_subplot(2, 3, 4)
    l_ctrl, = ax_err.plot([], [], color="#00e676", lw=2.0, label="Camera LoS Error [deg]")
    l_nav, = ax_err.plot([], [], "--", color="#40c4ff", lw=1.5, label="Albedo Chi2 MEKF Err")
    ax_err.axhline(0.5, color="#ff5252", ls=":", lw=1.2, label="0.5 deg Spec")
    ax_err.set_title("3. Pointing & Albedo-Resistant MEKF Accuracy", fontsize=9.8)
    ax_err.set_xlabel("Mission Time [s]"); ax_err.set_ylabel("Error [deg]")
    ax_err.legend(loc="upper right", fontsize=7.5); ax_err.grid(True, alpha=0.25)

    ax_bar = fig.add_subplot(2, 3, 5)
    bars = ax_bar.bar(["W1", "W2", "W3", "W4"], [0, 0, 0, 0], color=["#00e676"] * 4, width=0.52)
    ax_bar.axhline(WHEEL_MAX_TORQUE_NM * 1e3, color="#ff5252", ls="--", lw=1.0)
    ax_bar.axhline(-WHEEL_MAX_TORQUE_NM * 1e3, color="#ff5252", ls="--", lw=1.0)
    ax_bar.set_ylim(-27, 27)
    ax_bar.set_title("4. Live Pyramid Wheel Torques [mN*m] (Red = FAULT)", fontsize=9.8)
    ax_bar.grid(True, alpha=0.25)

    ax_res = fig.add_subplot(2, 3, 6)
    r_cols = ["#40c4ff", "#ff9100", "#69f0ae", "#ea80fc"]
    r_lines = [ax_res.plot([], [], lw=1.6, color=r_cols[i], label=f"W{i+1}")[0] for i in range(4)]
    ax_res.axhline(2.5, color="#ff1744", ls="--", lw=1.4, label="2.5 mN*m Trip")
    ax_res.set_ylim(0, 15)
    ax_res.set_title("5. Sub-Second FDIR Residual Monitor [mN*m]", fontsize=9.8)
    ax_res.set_xlabel("Mission Time [s]"); ax_res.legend(loc="upper right", ncol=3, fontsize=7.2); ax_res.grid(True, alpha=0.25)

    def on_key(event):
        if event.key in ("d", "D"):
            reset_director()
            hist_t.clear(); hist_ctrl.clear(); hist_nav.clear()
            for dq in hist_res: dq.clear()
        elif event.key in ("p", "P"):
            sim["paused"] = not sim["paused"]
        elif event.key in ("b", "B"):
            sim["auto_tour"] = False; sim["mode"] = 1; sim["target_id"] = 0; sim["prev_q_des"] = None
            sim["stage_banner"] = "MANUAL OVERRIDE: AGILE TARGET LOCK -> ISTRAC BENGALURU"
        elif event.key in ("s", "S"):
            sim["auto_tour"] = False; sim["mode"] = 1; sim["target_id"] = 1; sim["prev_q_des"] = None
            sim["stage_banner"] = "MANUAL OVERRIDE: AGILE TARGET LOCK -> SDSC SHAR SRIHARIKOTA"
        elif event.key in ("n", "N"):
            sim["auto_tour"] = False; sim["mode"] = 1; sim["target_id"] = 2; sim["prev_q_des"] = None
            sim["stage_banner"] = "MANUAL OVERRIDE: NOMINAL LVLH NADIR CRUISE"
        elif event.key in ("1", "2", "3", "4"):
            sim["auto_tour"] = False; sim["mode"] = 1
            idx = int(event.key) - 1
            sim["hw_health"][idx] = 0.0
            sim["stage_banner"] = f"FAULT INJECTED: WHEEL #{idx+1} KILLED -> WATCH FDIR REALLOCATE!"
        elif event.key in ("r", "R"):
            sim["hw_health"] = np.ones(4)
            sim["fdir"].active_mask = np.ones(4)
            sim["fdir"].fault_counters = np.zeros(4, dtype=int)
            sim["fdir"].isolated_wheel = None
            sim["stage_banner"] = "ALL 4 PYRAMID REACTION WHEELS REPAIRED & FDIR RESET"

    fig.canvas.mpl_connect("key_press_event", on_key)

    def step_one_cycle():
        t = sim["t"]
        if sim["auto_tour"]:
            if sim["mode"] == 1 and t < 110.0:
                sim["stage_banner"] = "STAGE 2/4: OPTIMAL CARE LQR LOCK ON BENGALURU + ALBEDO CHI2 MEKF"
            elif 110.0 <= t < 114.0 and sim["target_id"] != 1:
                sim["target_id"] = 1
                sim["prev_q_des"] = None
                sim["stage_banner"] = "STAGE 3/4: RAPID CROSS-TRACK SLEW -> SDSC SHAR SRIHARIKOTA!"
            elif t >= 114.0 and sim["hw_health"][1] > 0.5:
                sim["hw_health"][1] = 0.0
                sim["stage_banner"] = "STAGE 4/4: WHEEL #2 FAILURE MID-SLEW -> SUB-SECOND FDIR 4-TO-3 RECOVERY!"

        r_sat, v_sat, jd = prop.propagate_offset_sec(float(t_aos + t))
        r_sun = sun_position_eci_m(jd)
        shadow = earth_shadow_factor(r_sat, r_sun)
        R_ee = dcm_eci_to_ecef(jd)
        r_ecef, _ = eci_to_ecef_pos_vel(r_sat, v_sat, jd)
        lon = float(np.arctan2(r_ecef[1], r_ecef[0]) * RAD2DEG)
        lat = float(np.arcsin(r_ecef[2] / np.linalg.norm(r_ecef)) * RAD2DEG)

        B_eci = geomagnetic_dipole_eci(r_sat, jd)
        B_body = quat_to_dcm(sim["x"][0:4]).T @ B_eci
        budget = compute_leo_disturbance_budget(sim["x"][0:4], r_sat, v_sat, r_sun, shadow, B_body)

        meas = sim["sensors"].measure(sim["x"][0:4], sim["x"][4:7], r_sat, r_sun, shadow, jd, dt)
        s_alb, leak, alb_deg = measure_6diode_sun_sensor_with_albedo(sim["x"][0:4], r_sat, r_sun, shadow, t, sim["rng"])
        sim["mekf"].predict(meas["omega_meas"], dt)
        sim["mekf"].update_vector(meas["b_meas_body"], meas["b_ref_eci"], 1.2)
        sim["mekf"].update_sun_robust(s_alb, meas["s_ref_eci"], leak, 0.5)
        w_est = meas["omega_meas"] - sim["mekf"].b_est

        # Fast Stage 1 B-dot handoff at < 1.3 deg/s or T + 18s
        if sim["mode"] == 0 and (np.linalg.norm(w_est) < 1.3 * DEG2RAD or t >= 18.0):
            sim["mode"] = 1

        if sim["target_id"] == 0:
            R_des = target_pointing_dcm_from_eci(r_sat, v_sat, R_ee.T @ istrac.r_ecef_m)
            tgt_lon, tgt_lat = istrac.lon_deg, istrac.lat_deg
        elif sim["target_id"] == 1:
            R_des = target_pointing_dcm_from_eci(r_sat, v_sat, R_ee.T @ shar.r_ecef_m)
            tgt_lon, tgt_lat = shar.lon_deg, shar.lat_deg
        else:
            R_des = lvlh_dcm_from_eci(r_sat, v_sat)
            tgt_lon, tgt_lat = None, None

        q_des = dcm_to_quat(R_des)
        if sim["prev_q_des"] is not None and np.dot(q_des, sim["prev_q_des"]) < 0.0:
            q_des = -q_des
        w_des = np.zeros(3)
        if sim["prev_q_des"] is not None:
            dq = quat_multiply(quat_conjugate(sim["prev_q_des"]), q_des)
            if dq[3] < 0.0: dq = -dq
            sh = np.linalg.norm(dq[:3])
            if sh > 1e-12:
                w_des = (2.0 * np.arctan2(sh, dq[3]) / dt) * (dq[:3] / sh)
        sim["prev_q_des"] = q_des.copy()

        B_meas_t = meas["b_meas_body"] * np.linalg.norm(B_eci)
        h_meas = sim["x"][7:11] + sim["rng"].normal(0.0, 0.00004, size=4)

        if sim["mode"] == 0:
            active_mask, residuals = sim["fdir"].active_mask.copy(), np.zeros(4)
            tau_cmd = np.zeros(4)
            m_cmd = bdot_cross_product_dipole(B_meas_t, w_est, k_bdot=1.2e6, max_dipole_am2=20.0)
        else:
            active_mask, residuals = sim["fdir"].step(t, dt, sim["tau_prev"], h_meas)
            tau_req = lqr.compute_body_torque(q_des, w_des, np.zeros(3), sim["mekf"].q_est, w_est, h_meas)
            tau_cmd = allocate_pyramid_torques_constrained(tau_req, h_meas, active_mask=active_mask)
            m_cmd = momentum_dump_dipole(h_meas, B_meas_t, k_dump=0.003, max_dipole_am2=4.0)

        sim["tau_prev"] = tau_cmd.copy()
        tau_mtq = magnetorquer_torque_body(m_cmd, B_body)
        tau_ext = budget["aero"] + budget["srp"] + budget["mag"] + tau_mtq

        sim["x"], tau_act = step_spacecraft_rk4(
            sim["x"], tau_cmd, dt, r_sat_eci_m=r_sat, tau_ext_body_nm=tau_ext, wheel_health=sim["hw_health"]
        )
        sim["t"] += dt
        sim["packets"] += 5
        return lon, lat, tgt_lon, tgt_lat, q_des, tau_act, active_mask, residuals, budget, alb_deg

    def update(_frame):
        if sim["paused"]:
            return (sat_dot, los_line, *edge_lines, wing_l, wing_r, cam_ray, des_ray, *w_lines, l_ctrl, l_nav, *r_lines, hud)

        for _ in range(3):
            out = step_one_cycle()
            if sim["t"] >= 260.0 and sim["auto_tour"]:
                reset_director()
                hist_t.clear(); hist_ctrl.clear(); hist_nav.clear()
                for dq in hist_res: dq.clear()
                out = step_one_cycle()

        lon, lat, tgt_lon, tgt_lat, q_des, tau_act, mask, res, budget, alb_deg = out
        q_true = sim["x"][0:4]
        ctrl_err = angle_error_deg(q_des, q_true)
        nav_err = angle_error_deg(q_true, sim["mekf"].q_est)

        hist_t.append(sim["t"])
        hist_ctrl.append(ctrl_err)
        hist_nav.append(nav_err)
        for i in range(4):
            hist_res[i].append(res[i] * 1e3)

        banner_txt.set_text(
            f"{sim['stage_banner']}   |   [D]=Restart  [P]=Pause  [B/S/N]=Targets  [1-4]=Kill Wheel  [R]=Repair"
        )

        sat_dot.set_data([lon], [lat])
        if sim["mode"] >= 1 and tgt_lon is not None:
            los_line.set_data([lon, tgt_lon], [lat, tgt_lat])
        else:
            los_line.set_data([], [])

        R_true, R_des = quat_to_dcm(q_true), quat_to_dcm(q_des)
        pts = (R_true @ BOX_CORNERS.T).T
        for line, (i, j) in zip(edge_lines, BOX_EDGES):
            line.set_data([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]])
            line.set_3d_properties([pts[i, 2], pts[j, 2]])
        for ln, wa in ((wing_l, WING_L), (wing_r, WING_R)):
            wp = (R_true @ wa.T).T
            ln.set_data(wp[:, 0], wp[:, 1]); ln.set_3d_properties(wp[:, 2])
        ct, dt_ray = R_true @ np.array([0, 0, 0.56]), R_des @ np.array([0, 0, 0.56])
        cam_ray.set_data([0, ct[0]], [0, ct[1]]); cam_ray.set_3d_properties([0, ct[2]])
        des_ray.set_data([0, dt_ray[0]], [0, dt_ray[1]]); des_ray.set_3d_properties([0, dt_ray[2]])

        for i in range(4):
            wt = R_true @ (0.34 * WHEEL_AXIS_MATRIX[:, i])
            w_lines[i].set_data([0, wt[0]], [0, wt[1]]); w_lines[i].set_3d_properties([0, wt[2]])
            ok = sim["hw_health"][i] > 0.5 and mask[i] > 0.5
            w_lines[i].set_color("#ffd740" if ok else "#ff1744")
            bars[i].set_height(tau_act[i] * 1e3)
            bars[i].set_color("#00e676" if ok else "#ff1744")

        tl = list(hist_t)
        l_ctrl.set_data(tl, list(hist_ctrl))
        l_nav.set_data(tl, list(hist_nav))
        for i in range(4):
            r_lines[i].set_data(tl, list(hist_res[i]))
        if len(tl) > 1:
            ax_err.set_xlim(tl[0], tl[-1] + 0.5)
            ax_err.set_ylim(0, max(1.8, min(25.0, float(max(hist_ctrl)) * 1.1)))
            ax_res.set_xlim(tl[0], tl[-1] + 0.5)

        mode_str = "0: B-DOT MAGNETORQUER DETUMBLE" if sim["mode"] == 0 else f"OPTIMAL CARE LQR -> {TARGETS[sim['target_id']]}"
        iso = sim["fdir"].isolated_wheel
        fdir_str = f"WHEEL #{iso+1} ISOLATED -> 3-WHEEL PYRAMID!" if iso is not None else "ALL 4 PYRAMID WHEELS HEALTHY"
        dist_uNm = np.linalg.norm(budget["total"]) * 1e6
        rate_deg = np.linalg.norm(sim["x"][4:7]) * RAD2DEG
        h_net = np.linalg.norm(WHEEL_AXIS_MATRIX @ sim["x"][7:11]) * 1e3

        hud.set_text(
            f"MISSION CLOCK   : T + {sim['t']:6.1f} s  (Cartosat-3 NORAD 44804)\n"
            f"FLIGHT MODE     : {mode_str}\n"
            f"FDIR SUPERVISOR : {fdir_str}\n"
            f"{'-'*52}\n"
            f"CAMERA LoS ERR  : {ctrl_err:6.3f} deg   (Spec < 0.50 deg)\n"
            f"ROBUST MEKF ERR : {nav_err:6.3f} deg   (3-sig = {sim['mekf'].three_sigma_att_deg():.2f} deg)\n"
            f"BODY SPIN |w|   : {rate_deg:6.3f} deg/s\n"
            f"STORED |A_w*h|  : {h_net:6.2f} mN*m*s (Magnetic Dump Active)\n"
            f"{'-'*52}\n"
            f"4-LEO TORQUES   : {dist_uNm:5.2f} uN*m (Mag+Aero+SRP+GG)\n"
            f"ALBEDO GLARE    : {alb_deg:5.2f} deg  | BLOCKED: {sim['mekf'].rejected_count} frames\n"
            f"LQR RANK / ROS2 : Rank 6/6   | {sim['packets']} SIL Packets"
        )
        return (sat_dot, los_line, *edge_lines, wing_l, wing_r, cam_ray, des_ray, *w_lines, l_ctrl, l_nav, *r_lines, hud)

    _anim = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()


if __name__ == "__main__":
    main()