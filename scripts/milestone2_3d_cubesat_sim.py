"""Ultra-Lightweight 3D 6U CubeSat & 4-Wheel Pyramid Interactive Zero-G Physics Lab."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gnc_core.constants import (
    RAD2DEG,
    SPACECRAFT_INERTIA,
    WHEEL_AXIS_MATRIX,
    WHEEL_MAX_MOMENTUM_NMS,
    WHEEL_MAX_TORQUE_NM,
)
from gnc_core.dynamics.attitude_dynamics import step_spacecraft_rk4
from gnc_core.math_utils.quaternions import quat_to_dcm

# 6U CubeSat bus box edges in Body frame (0.20m x 0.30m x 0.36m)
_HX, _HY, _HZ = 0.12, 0.16, 0.22
BOX_CORNERS = np.array([
    [-_HX, -_HY, -_HZ], [ _HX, -_HY, -_HZ], [ _HX,  _HY, -_HZ], [-_HX,  _HY, -_HZ],
    [-_HX, -_HY,  _HZ], [ _HX, -_HY,  _HZ], [ _HX,  _HY,  _HZ], [-_HX,  _HY,  _HZ],
])
BOX_EDGES = [(0,1),(1,2),(2,3),(3,0), (4,5),(5,6),(6,7),(7,4), (0,4),(1,5),(2,6),(3,7)]

# Deployable solar wings along +/- Y_body
WING_L = np.array([[-0.09, -0.16, 0.0], [0.09, -0.16, 0.0], [0.09, -0.52, 0.0], [-0.09, -0.52, 0.0], [-0.09, -0.16, 0.0]])
WING_R = np.array([[-0.09,  0.16, 0.0], [0.09,  0.16, 0.0], [0.09,  0.52, 0.0], [-0.09,  0.52, 0.0], [-0.09,  0.16, 0.0]])


def main():
    # Clear conflicting Matplotlib default single-key shortcuts
    for k in list(plt.rcParams.keys()):
        if k.startswith("keymap."):
            plt.rcParams[k] = []

    sim = {
        "x": np.array([0.0, 0.0, 0.0, 1.0,  0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0]),
        "tau_cmd": np.zeros(4),
        "health": np.ones(4),
        "t": 0.0,
        "cmd_label": "COASTING (Zero Motor Torque)",
    }

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(13, 7.2))
    fig.canvas.manager.set_window_title("Milestone 2: Lightweight 3D Zero-G CubeSat & Pyramid Wheel Lab")
    fig.suptitle(
        "3D ZERO-G CUBESAT PHYSICS  |  Keys: [1-4]=Spin Wheel 1-4  [A]=All 4 Wheels  [Space]=Stop Motors  [X]=BREAK Wheel #2  [C]=Reset",
        fontsize=10.5, fontweight="bold", color="#00e5ff",
    )

    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.set_facecolor("#080c14")
    edge_lines = [ax3d.plot([], [], [], color="#cfd8dc", lw=2.0)[0] for _ in BOX_EDGES]
    wing_l_line, = ax3d.plot([], [], [], color="#29b6f6", lw=2.2, label="Solar Wings")
    wing_r_line, = ax3d.plot([], [], [], color="#29b6f6", lw=2.2)
    cam_line, = ax3d.plot([], [], [], color="#76ff03", lw=3.0, label="+Z Optical Camera Lens")
    wheel_lines = [
        ax3d.plot([], [], [], lw=3.2, color="#ffd740", label="4 Pyramid Wheels" if i == 0 else None)[0]
        for i in range(4)
    ]

    ax3d.set_xlim(-0.6, 0.6); ax3d.set_ylim(-0.6, 0.6); ax3d.set_zlim(-0.6, 0.6)
    ax3d.set_xlabel("X_ECI"); ax3d.set_ylabel("Y_ECI"); ax3d.set_zlim(-0.6, 0.6)
    ax3d.legend(loc="upper left", fontsize=8.5)

    # Right side: Top = Wheel Momentum Bars, Bottom = Telemetry HUD
    ax_bar = fig.add_subplot(2, 2, 2)
    bars = ax_bar.bar(["W1", "W2", "W3", "W4"], [0, 0, 0, 0], color=["#00e676"] * 4, width=0.5)
    ax_bar.axhline(WHEEL_MAX_MOMENTUM_NMS * 1e3, color="#ff5252", ls="--", lw=1.2, label="Max Speed Limit (+/-150 mNms)")
    ax_bar.axhline(-WHEEL_MAX_MOMENTUM_NMS * 1e3, color="#ff5252", ls="--", lw=1.2)
    ax_bar.set_ylim(-175, 175)
    ax_bar.set_ylabel("Stored Momentum [mN*m*s]")
    ax_bar.set_title("4 Pyramid Reaction Wheels (Green = Healthy, Red = FAULT)")
    ax_bar.legend(loc="upper right", fontsize=8); ax_bar.grid(True, alpha=0.25)

    ax_hud = fig.add_subplot(2, 2, 4)
    ax_hud.axis("off")
    hud = ax_hud.text(0.02, 0.95, "", transform=ax_hud.transAxes, va="top", family="monospace", fontsize=9.8, color="#e0f7fa")

    def on_key(event):
        if event.key in ("1", "2", "3", "4"):
            idx = int(event.key) - 1
            sim["tau_cmd"] = np.zeros(4)
            sim["tau_cmd"][idx] = 0.020
            sim["cmd_label"] = f"FIRING WHEEL #{idx + 1} (+20 mN*m)"
        elif event.key in ("a", "A"):
            sim["tau_cmd"] = np.full(4, 0.015)
            sim["cmd_label"] = "FIRING ALL 4 PYRAMID WHEELS (+15 mN*m each -> Pure Z Spin if Healthy!)"
        elif event.key == " ":
            sim["tau_cmd"] = np.zeros(4)
            sim["cmd_label"] = "COASTING (0 mN*m - Momentum Stored in Wheels)"
        elif event.key in ("x", "X"):
            sim["health"][1] = 0.0 if sim["health"][1] > 0.5 else 1.0
            st = "BROKEN / DEAD!" if sim["health"][1] < 0.5 else "REPAIRED (HEALTHY)"
            sim["cmd_label"] = f"FAULT INJECTION: WHEEL #2 IS NOW {st}"
        elif event.key in ("c", "C"):
            sim["x"] = np.array([0.0, 0.0, 0.0, 1.0,  0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0])
            sim["tau_cmd"] = np.zeros(4)
            sim["health"] = np.ones(4)
            sim["t"] = 0.0
            sim["cmd_label"] = "SYSTEM RESET TO ZERO SPIN"

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_frame):
        # Step 5x10ms RK4 physics per visual frame (smooth real-time 20 FPS)
        tau_act = np.zeros(4)
        for _ in range(5):
            sim["x"], tau_act = step_spacecraft_rk4(sim["x"], sim["tau_cmd"], 0.01, wheel_health=sim["health"])
            sim["t"] += 0.01

        q = sim["x"][0:4]
        w_deg = sim["x"][4:7] * RAD2DEG
        h_mNms = sim["x"][7:11] * 1e3
        R = quat_to_dcm(q)

        # Rotate 3D spacecraft geometry into ECI
        pts = (R @ BOX_CORNERS.T).T
        for line, (i, j) in zip(edge_lines, BOX_EDGES):
            line.set_data([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]])
            line.set_3d_properties([pts[i, 2], pts[j, 2]])

        wl = (R @ WING_L.T).T
        wr = (R @ WING_R.T).T
        wing_l_line.set_data(wl[:, 0], wl[:, 1]); wing_l_line.set_3d_properties(wl[:, 2])
        wing_r_line.set_data(wr[:, 0], wr[:, 1]); wing_r_line.set_3d_properties(wr[:, 2])

        cam_p = (R @ np.array([[0, 0, _HZ], [0, 0, 0.56]]).T).T
        cam_line.set_data(cam_p[:, 0], cam_p[:, 1]); cam_line.set_3d_properties(cam_p[:, 2])

        for i in range(4):
            w_tip = R @ (0.34 * WHEEL_AXIS_MATRIX[:, i])
            wheel_lines[i].set_data([0.0, w_tip[0]], [0.0, w_tip[1]])
            wheel_lines[i].set_3d_properties([0.0, w_tip[2]])
            healthy = sim["health"][i] > 0.5
            wheel_lines[i].set_color("#ffd740" if healthy else "#ff1744")
            bars[i].set_height(h_mNms[i])
            bars[i].set_color("#00e676" if healthy else "#ff1744")

        H_eci = R @ (SPACECRAFT_INERTIA @ sim["x"][4:7] + WHEEL_AXIS_MATRIX @ sim["x"][7:11])
        w2_str = "HEALTHY" if sim["health"][1] > 0.5 else ">>> FAILED (0 TORQUE) <<<"

        hud.set_text(
            f"SIM TIME     : {sim['t']:7.2f} s\n"
            f"ACTIVE CMD   : {sim['cmd_label']}\n"
            f"WHEEL #2 FDIR: {w2_str}\n"
            f"{'-'*50}\n"
            f"QUATERNION q : [{q[0]:+.3f}, {q[1]:+.3f}, {q[2]:+.3f}, {q[3]:+.3f}]\n"
            f"BODY SPIN w  : Roll={w_deg[0]:+6.2f}  Pitch={w_deg[1]:+6.2f}  Yaw={w_deg[2]:+6.2f} deg/s\n"
            f"ACTUAL TORQUE: {np.round(tau_act * 1e3, 1)} mN*m\n"
            f"TOTAL |H_ECI|: {np.linalg.norm(H_eci):.2e} N*m*s (Conservation Check!)"
        )
        return (*edge_lines, wing_l_line, wing_r_line, cam_line, *wheel_lines, hud)

    _anim = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()