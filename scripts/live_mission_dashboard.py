"""Real-Time ISTRAC-Style Live Mission Control Dashboard for ISRO Cartosat-3."""

from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import time
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gnc_core.constants import RAD2DEG, R_EARTH_EQ, SECONDS_PER_DAY
from gnc_core.environment.sun_and_targets import (
    earth_shadow_factor,
    load_mission_config,
    sun_position_eci_m,
)
from gnc_core.math_utils.frames import (
    compute_az_el_range,
    datetime_to_jd,
    dcm_eci_to_ecef,
    eci_to_ecef_pos_vel,
    lvlh_dcm_from_eci,
    target_pointing_dcm_from_eci,
)
from gnc_core.math_utils.quaternions import dcm_to_quat, quat_conjugate, quat_multiply

INDIA_OUTLINE = np.array([
    [77.55, 8.08], [76.27, 9.93], [74.85, 12.91], [73.82, 15.49], [72.83, 18.96],
    [72.63, 21.70], [69.60, 22.47], [68.97, 23.73], [70.95, 27.70], [74.80, 32.73],
    [76.80, 34.70], [78.90, 34.10], [79.80, 30.90], [81.00, 28.80], [85.00, 26.70],
    [88.20, 27.30], [89.80, 26.50], [92.00, 27.50], [96.10, 28.20], [95.10, 26.00],
    [93.00, 23.50], [91.50, 23.80], [88.80, 22.50], [88.10, 21.60], [85.83, 19.81],
    [83.30, 17.68], [80.27, 13.08], [79.83, 10.77], [78.13, 8.76], [77.55, 8.08],
])


def load_spice_if_available():
    bsp = PROJECT_ROOT / "data" / "spice" / "de440s.bsp"
    if bsp.exists():
        try:
            import spiceypy as spice
            spice.furnsh(str(bsp))
            return True
        except Exception:
            pass
    return False


def find_next_pass_jd(prop, target, jd_start):
    """Find next AOS Julian Date from jd_start over the next 24 hours."""
    r_gs = target.r_ecef_m
    for step_s in range(0, 86400, 15):
        jd = jd_start + step_s / SECONDS_PER_DAY
        r_eci, v_eci = prop.propagate_jd(jd)
        r_ecef, _ = eci_to_ecef_pos_vel(r_eci, v_eci, jd)
        _, el, _ = compute_az_el_range(r_ecef, r_gs, target.lat_deg, target.lon_deg)
        if el >= target.min_elevation_deg:
            return jd, step_s
    return None, None


def compute_ground_track(prop, jd_center):
    """Compute 95-min ground-track ribbon with +/-180 deg wraparound breaks."""
    lons, lats = [], []
    prev_lon = None
    for dt_s in np.linspace(-1200.0, 4500.0, 240):
        jd = jd_center + dt_s / SECONDS_PER_DAY
        r_eci, v_eci = prop.propagate_jd(jd)
        r_ecef, _ = eci_to_ecef_pos_vel(r_eci, v_eci, jd)
        lon = float(np.arctan2(r_ecef[1], r_ecef[0]) * RAD2DEG)
        lat = float(np.arcsin(r_ecef[2] / np.linalg.norm(r_ecef)) * RAD2DEG)
        if prev_lon is not None and abs(lon - prev_lon) > 180.0:
            lons.append(np.nan)
            lats.append(np.nan)
        lons.append(lon)
        lats.append(lat)
        prev_lon = lon
    return lons, lats


def main():
    has_spice = load_spice_if_available()
    prop, targets = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")
    istrac = targets["ISTRAC_BENGALURU"]
    shar = targets["SDSC_SHAR"]
    ist_tz = timezone(timedelta(hours=5, minutes=30))

    now_utc = datetime.now(timezone.utc)
    next_pass_jd, _ = find_next_pass_jd(prop, istrac, datetime_to_jd(now_utc))

    state = {
        "mode": "LIVE 1x (REAL-TIME)",
        "warp": 1.0,
        "sim_utc": now_utc,
        "last_wall": time.monotonic(),
        "zoom_india": False,
        "prev_q": None,
        "prev_sim_t": None,
    }

    max_pts = 160
    hist_t = deque(maxlen=max_pts)
    hist_q = deque(maxlen=max_pts)
    hist_w = deque(maxlen=max_pts)
    t0_ref = time.monotonic()

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    fig.canvas.manager.set_window_title("ISRO Cartosat-3 LIVE GNC Mission Control")
    fig.suptitle(
        "LIVE ISRO CARTOSAT-3 GNC TELEMETRY  |  Keys: [1]=LIVE 1x   [2]=60x Warp   [3]=Next Bengaluru Pass (5x)   [Z]=Zoom India",
        fontsize=11, fontweight="bold", color="#00e5ff",
    )

    # Panel 1: Ground-Track Map
    ax_map = axes[0, 0]
    ax_map.plot(INDIA_OUTLINE[:, 0], INDIA_OUTLINE[:, 1], color="#4caf50", lw=1.5, label="India")
    ax_map.plot(istrac.lon_deg, istrac.lat_deg, "^", color="#ffeb3b", ms=8, label="ISTRAC Bengaluru")
    ax_map.plot(shar.lon_deg, shar.lat_deg, "s", color="#ff9800", ms=6, label="SDSC SHAR")
    track_line, = ax_map.plot([], [], "--", color="#00bcd4", lw=1.2, alpha=0.8, label="95m Orbit Track")
    sat_dot, = ax_map.plot([], [], "o", color="#ff1744", ms=10, mec="white", mew=1.5, label="CARTOSAT-3 LIVE")
    los_line, = ax_map.plot([], [], "-", color="#76ff03", lw=2.0)
    ax_map.set_xlim(-180, 180); ax_map.set_ylim(-90, 90)
    ax_map.set_xlabel("Longitude [deg]"); ax_map.set_ylabel("Latitude [deg]")
    ax_map.grid(True, alpha=0.25); ax_map.legend(loc="lower left", fontsize=8)

    # Panel 2: Live Telemetry HUD
    ax_hud = axes[0, 1]
    ax_hud.axis("off")
    hud_text = ax_hud.text(
        0.03, 0.96, "", transform=ax_hud.transAxes, va="top", ha="left",
        family="monospace", fontsize=10.2, color="#e0f7fa",
    )

    # Panel 3: Live Quaternion Strip-Chart
    ax_q = axes[1, 0]
    q_colors = ["#ff5252", "#40c4ff", "#69f0ae", "#ffd740"]
    q_lines = [ax_q.plot([], [], lw=1.8, color=q_colors[i], label=lbl)[0] for i, lbl in enumerate(["qx", "qy", "qz", "qw"])]
    ax_q.set_ylim(-1.05, 1.05); ax_q.set_title("Live Desired Attitude Quaternion q_des(t)")
    ax_q.set_xlabel("Dashboard Elapsed [s]"); ax_q.grid(True, alpha=0.25); ax_q.legend(loc="upper left", ncol=4, fontsize=8)

    # Panel 4: Live Angular Rate Strip-Chart
    ax_w = axes[1, 1]
    w_colors = ["#ff5252", "#40c4ff", "#69f0ae", "#ffffff"]
    w_lines = [ax_w.plot([], [], lw=1.8, color=w_colors[i], label=lbl)[0] for i, lbl in enumerate(["wx", "wy", "wz", "|w| Total"])]
    ax_w.set_title("Live Required Body Angular Rate [deg/s]")
    ax_w.set_xlabel("Dashboard Elapsed [s]"); ax_w.grid(True, alpha=0.25); ax_w.legend(loc="upper left", ncol=4, fontsize=8)

    def on_key(event):
        if event.key == "1":
            state["mode"] = "LIVE 1x (REAL-TIME)"
            state["warp"] = 1.0
            state["sim_utc"] = datetime.now(timezone.utc)
            state["prev_q"] = None
            hist_t.clear(); hist_q.clear(); hist_w.clear()
        elif event.key == "2":
            state["mode"] = "TIME-WARP 60x"
            state["warp"] = 60.0
            state["prev_q"] = None
        elif event.key == "3" and next_pass_jd is not None:
            offset_days = (next_pass_jd - 15.0 / SECONDS_PER_DAY) - datetime_to_jd(datetime.now(timezone.utc))
            state["sim_utc"] = datetime.now(timezone.utc) + timedelta(days=offset_days)
            state["mode"] = "NEXT BENGALURU PASS REHEARSAL (5x)"
            state["warp"] = 5.0
            state["zoom_india"] = True
            state["prev_q"] = None
            hist_t.clear(); hist_q.clear(); hist_w.clear()
        elif event.key in ("z", "Z"):
            state["zoom_india"] = not state["zoom_india"]

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_frame):
        now_wall = time.monotonic()
        dt_wall = max(now_wall - state["last_wall"], 1e-3)
        state["last_wall"] = now_wall

        if state["warp"] == 1.0 and state["mode"].startswith("LIVE"):
            state["sim_utc"] = datetime.now(timezone.utc)
        else:
            state["sim_utc"] += timedelta(seconds=dt_wall * state["warp"])

        jd = datetime_to_jd(state["sim_utc"])
        r_eci, v_eci = prop.propagate_jd(jd)
        R_ee = dcm_eci_to_ecef(jd)
        r_ecef, _ = eci_to_ecef_pos_vel(r_eci, v_eci, jd)

        lon = float(np.arctan2(r_ecef[1], r_ecef[0]) * RAD2DEG)
        lat = float(np.arcsin(r_ecef[2] / np.linalg.norm(r_ecef)) * RAD2DEG)
        alt_km = (np.linalg.norm(r_eci) - R_EARTH_EQ) / 1e3
        spd_kmps = np.linalg.norm(v_eci) / 1e3

        az, el, rng_m = compute_az_el_range(r_ecef, istrac.r_ecef_m, istrac.lat_deg, istrac.lon_deg)
        sun_eci = sun_position_eci_m(jd)
        shadow = earth_shadow_factor(r_eci, sun_eci)

        # Guidance Mode Switch: Agile Target Lock when visible above Bengaluru!
        in_view = el >= istrac.min_elevation_deg
        if in_view:
            R_des = target_pointing_dcm_from_eci(r_eci, v_eci, R_ee.T @ istrac.r_ecef_m)
            gnc_mode = ">>> AGILE TARGET LOCK: ISTRAC BENGALURU <<<"
            los_line.set_data([lon, istrac.lon_deg], [lat, istrac.lat_deg])
        else:
            R_des = lvlh_dcm_from_eci(r_eci, v_eci)
            gnc_mode = "NOMINAL LVLH NADIR CRUISE"
            los_line.set_data([], [])

        q_now = dcm_to_quat(R_des)
        if state["prev_q"] is not None and np.dot(q_now, state["prev_q"]) < 0.0:
            q_now = -q_now

        sim_sec = state["sim_utc"].timestamp()
        w_deg_s = np.zeros(3)
        if state["prev_q"] is not None and state["prev_sim_t"] is not None:
            dt_sim = sim_sec - state["prev_sim_t"]
            if dt_sim > 1e-4:
                dq = quat_multiply(quat_conjugate(state["prev_q"]), q_now)
                if dq[3] < 0.0:
                    dq = -dq
                sh = np.linalg.norm(dq[:3])
                if sh > 1e-12:
                    w_deg_s = ((2.0 * np.arctan2(sh, dq[3]) / dt_sim) * (dq[:3] / sh)) * RAD2DEG

        state["prev_q"] = q_now
        state["prev_sim_t"] = sim_sec

        el_t = now_wall - t0_ref
        hist_t.append(el_t)
        hist_q.append(q_now)
        hist_w.append(np.append(w_deg_s, np.linalg.norm(w_deg_s)))

        lons, lats = compute_ground_track(prop, jd)
        track_line.set_data(lons, lats)
        sat_dot.set_data([lon], [lat])
        if state["zoom_india"]:
            ax_map.set_xlim(55, 105); ax_map.set_ylim(-5, 40)
            ax_map.set_title("Live Ground Track (India Regional Zoom)")
        else:
            ax_map.set_xlim(-180, 180); ax_map.set_ylim(-90, 90)
            ax_map.set_title("Live Global Orbit Ground Track")

        t_list = list(hist_t)
        q_arr = np.array(hist_q)
        w_arr = np.array(hist_w)
        for i in range(4):
            q_lines[i].set_data(t_list, q_arr[:, i])
            w_lines[i].set_data(t_list, w_arr[:, i])
        if len(t_list) > 1:
            ax_q.set_xlim(t_list[0], t_list[-1] + 0.5)
            ax_w.set_xlim(t_list[0], t_list[-1] + 0.5)
            w_peak = max(0.25, float(np.max(np.abs(w_arr))) * 1.2)
            ax_w.set_ylim(-w_peak, w_peak)

        ist_str = state["sim_utc"].astimezone(ist_tz).strftime("%Y-%m-%d  %H:%M:%S.%f")[:-5] + " IST"
        illum_str = f"SUNLIT ({shadow*100:.0f}%)" if shadow > 0.5 else f"UMBRA ECLIPSE - SUN SENSORS BLIND ({shadow*100:.0f}%)"
        spice_str = "NASA JPL DE440s SPICE (ACTIVE)" if has_spice else "Vallado Analytical (Run fetch_live_space_data.py for SPICE)"
        countdown_str = "IN PASS NOW!" if in_view else (
            f"T - {max(0.0, (next_pass_jd - jd)*86400.0)/60.0:.1f} min" if next_pass_jd else "Scanning..."
        )

        hud_text.set_text(
            f"CLOCK MODE  : {state['mode']}\n"
            f"MISSION IST : {ist_str}\n"
            f"EPHEMERIS   : {spice_str}\n"
            f"{'-'*52}\n"
            f"SUB-SAT LAT : {lat:+8.3f} deg     LON : {lon:+8.3f} deg\n"
            f"ALTITUDE    : {alt_km:8.2f} km      VEL : {spd_kmps:8.3f} km/s\n"
            f"SOLAR STATE : {illum_str}\n"
            f"{'-'*52}\n"
            f"STATION     : ISTRAC Peenya, Bengaluru (13.04N, 77.51E)\n"
            f"ELEVATION   : {el:+7.2f} deg      AZ  : {az:7.2f} deg\n"
            f"SLANT RANGE : {rng_m/1e3:7.1f} km       NEXT PASS : {countdown_str}\n"
            f"{'-'*52}\n"
            f"GUIDANCE    : {gnc_mode}\n"
            f"REQ RATE |w|: {np.linalg.norm(w_deg_s):7.4f} deg/s"
        )
        return track_line, sat_dot, los_line, hud_text, *q_lines, *w_lines

    _anim = FuncAnimation(fig, update, interval=500, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()