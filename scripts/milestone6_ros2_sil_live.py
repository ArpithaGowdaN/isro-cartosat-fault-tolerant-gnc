"""Milestone 6A: Live Interactive 3D Closed-Loop ROS 2 Software-in-the-Loop (SIL) Flight Console."""

from collections import deque
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ros2_ws" / "src" / "cartosat_gnc_nodes"))

from cartosat_gnc_nodes.flight_nodes import (
    EphemerisNode,
    FDIRMonitorNode,
    GuidanceControlNode,
    MEKFNavigationNode,
    TruthPlantNode,
)
from cartosat_gnc_nodes.ros2_compat import Float64MultiArray, LiteTopicBus
from gnc_core.constants import WHEEL_AXIS_MATRIX
from gnc_core.math_utils.quaternions import angle_error_deg, quat_to_dcm

_HX, _HY, _HZ = 0.12, 0.16, 0.22
BOX_CORNERS = np.array([
    [-_HX, -_HY, -_HZ], [ _HX, -_HY, -_HZ], [ _HX,  _HY, -_HZ], [-_HX,  _HY, -_HZ],
    [-_HX, -_HY,  _HZ], [ _HX, -_HY,  _HZ], [ _HX,  _HY,  _HZ], [-_HX,  _HY,  _HZ],
])
BOX_EDGES = [(0,1),(1,2),(2,3),(3,0), (4,5),(5,6),(6,7),(7,4), (0,4),(1,5),(2,6),(3,7)]
WING_L = np.array([[-0.09,-0.16,0], [0.09,-0.16,0], [0.09,-0.52,0], [-0.09,-0.52,0], [-0.09,-0.16,0]])
WING_R = np.array([[-0.09, 0.16,0], [0.09, 0.16,0], [0.09, 0.52,0], [-0.09, 0.52,0], [-0.09, 0.16,0]])
TARGET_NAMES = {0: "ISTRAC BENGALURU", 1: "SDSC SHAR SRIHARIKOTA", 2: "LVLH NADIR CRUISE"}


def main():
    for k in list(plt.rcParams.keys()):
        if k.startswith("keymap."):
            plt.rcParams[k] = []

    bus = LiteTopicBus()
    _n1 = EphemerisNode(0.10, bus)
    _n2 = TruthPlantNode(0.10, bus)
    _n3 = MEKFNavigationNode(0.10, bus)
    _n4 = FDIRMonitorNode(0.10, bus)
    _n5 = GuidanceControlNode(bus)

    telem = {
        "t": 0.0, "shadow": 1.0, "target_id": 0, "hw_health": [1.0, 1.0, 1.0, 1.0],
        "q_des": np.array([0., 0., 0., 1.]), "q_true": np.array([0., 0., 0., 1.]),
        "q_est": np.array([0., 0., 0., 1.]), "tau_act": np.zeros(4),
        "fdir_mask": np.ones(4), "residuals": np.zeros(4), "iso": -1, "sigma3": 5.0,
    }

    bus.subs["/cartosat/ephemeris"].append(lambda m: telem.update(t=m.data[0], shadow=m.data[7], q_des=np.array(m.data[9:13])))
    bus.subs["/cartosat/truth/state"].append(lambda m: telem.update(q_true=np.array(m.data[0:4]), tau_act=np.array(m.data[11:15])))
    bus.subs["/cartosat/nav/estimate"].append(lambda m: telem.update(q_est=np.array(m.data[0:4]), sigma3=m.data[10]))
    bus.subs["/cartosat/fdir/status"].append(lambda m: telem.update(fdir_mask=np.array(m.data[0:4]), residuals=np.array(m.data[4:8]), iso=int(m.data[8])))

    hist_t, hist_err, hist_mekf = deque(maxlen=220), deque(maxlen=220), deque(maxlen=220)

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(13.5, 7.6))
    fig.canvas.manager.set_window_title("Milestone 6A: ROS 2 Distributed Flight Nodes SIL Console")
    fig.suptitle(
        "ROS 2 CLOSED-LOOP SIL CONSOLE  |  Targets: [B]=Bengaluru  [S]=Sriharikota  [N]=Nadir  |  Faults: [1-4]=Kill Wheel 1-4  [R]=Repair All",
        fontsize=10.2, fontweight="bold", color="#00e5ff",
    )

    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.set_facecolor("#080c14")
    edge_lines = [ax3d.plot([], [], [], color="#cfd8dc", lw=2.0)[0] for _ in BOX_EDGES]
    wing_l, = ax3d.plot([], [], [], color="#29b6f6", lw=2.2, label="Solar Wings")
    wing_r, = ax3d.plot([], [], [], color="#29b6f6", lw=2.2)
    cam_ray, = ax3d.plot([], [], [], color="#76ff03", lw=3.2, label="Actual +Z Camera Laser")
    des_ray, = ax3d.plot([], [], [], "--", color="#00e5ff", lw=2.2, label="Desired Target LoS")
    w_lines = [ax3d.plot([], [], [], lw=3.0, color="#ffd740", label="Pyramid Wheels" if i == 0 else None)[0] for i in range(4)]
    ax3d.set_xlim(-0.6, 0.6); ax3d.set_ylim(-0.6, 0.6); ax3d.set_zlim(-0.6, 0.6)
    ax3d.legend(loc="upper left", fontsize=8)

    ax_err = fig.add_subplot(2, 2, 2)
    l_ctrl, = ax_err.plot([], [], color="#00e676", lw=2.0, label="True Camera LoS Error [deg]")
    l_nav, = ax_err.plot([], [], color="#40c4ff", lw=1.5, ls="--", label="MEKF Attitude Knowledge Error [deg]")
    ax_err.axhline(0.5, color="#ff5252", ls=":", lw=1.2, label="0.5 deg Mission Spec")
    ax_err.set_title("Live Closed-Loop Pointing & MEKF Navigation Accuracy")
    ax_err.set_ylabel("Error [deg]"); ax_err.legend(loc="upper right", fontsize=8); ax_err.grid(True, alpha=0.25)

    ax_hud = fig.add_subplot(2, 2, 4)
    ax_hud.axis("off")
    hud = ax_hud.text(0.01, 0.96, "", transform=ax_hud.transAxes, va="top", family="monospace", fontsize=9.3, color="#e0f7fa")

    def send_telecommand(reset_fdir=0.0):
        bus.publish("/cartosat/telecommand", Float64MultiArray([float(telem["target_id"]), *telem["hw_health"], reset_fdir]))

    def on_key(event):
        if event.key in ("b", "B"):
            telem["target_id"] = 0; send_telecommand()
        elif event.key in ("s", "S"):
            telem["target_id"] = 1; send_telecommand()
        elif event.key in ("n", "N"):
            telem["target_id"] = 2; send_telecommand()
        elif event.key in ("1", "2", "3", "4"):
            idx = int(event.key) - 1
            telem["hw_health"][idx] = 0.0
            send_telecommand()
        elif event.key in ("r", "R"):
            telem["hw_health"] = [1.0, 1.0, 1.0, 1.0]
            send_telecommand(reset_fdir=1.0)

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_frame):
        for _ in range(2):
            bus.step_timers()

        R_true = quat_to_dcm(telem["q_true"])
        R_des = quat_to_dcm(telem["q_des"])
        ctrl_err = angle_error_deg(telem["q_des"], telem["q_true"])
        nav_err = angle_error_deg(telem["q_true"], telem["q_est"])

        hist_t.append(telem["t"])
        hist_err.append(ctrl_err)
        hist_mekf.append(nav_err)

        pts = (R_true @ BOX_CORNERS.T).T
        for line, (i, j) in zip(edge_lines, BOX_EDGES):
            line.set_data([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]])
            line.set_3d_properties([pts[i, 2], pts[j, 2]])
        for ln, w_arr in ((wing_l, WING_L), (wing_r, WING_R)):
            wp = (R_true @ w_arr.T).T
            ln.set_data(wp[:, 0], wp[:, 1]); ln.set_3d_properties(wp[:, 2])

        c_tip = R_true @ np.array([0.0, 0.0, 0.58])
        d_tip = R_des @ np.array([0.0, 0.0, 0.58])
        cam_ray.set_data([0, c_tip[0]], [0, c_tip[1]]); cam_ray.set_3d_properties([0, c_tip[2]])
        des_ray.set_data([0, d_tip[0]], [0, d_tip[1]]); des_ray.set_3d_properties([0, d_tip[2]])

        for i in range(4):
            wt = R_true @ (0.34 * WHEEL_AXIS_MATRIX[:, i])
            w_lines[i].set_data([0, wt[0]], [0, wt[1]]); w_lines[i].set_3d_properties([0, wt[2]])
            ok = telem["hw_health"][i] > 0.5 and telem["fdir_mask"][i] > 0.5
            w_lines[i].set_color("#ffd740" if ok else "#ff1744")

        tl = list(hist_t)
        l_ctrl.set_data(tl, list(hist_err))
        l_nav.set_data(tl, list(hist_mekf))
        if len(tl) > 1:
            ax_err.set_xlim(tl[0], tl[-1] + 0.5)
            ax_err.set_ylim(0, max(2.0, float(max(hist_err)) * 1.15))

        iso_str = f"WHEEL #{telem['iso']+1} ISOLATED -> 3-WHEEL PYRAMID RECOVERY!" if telem["iso"] >= 0 else "ALL 4 WHEELS NOMINAL"
        hud.set_text(
            f"ROS 2 SIL TIME : {telem['t']:6.1f} s   |  TARGET : {TARGET_NAMES[telem['target_id']]}\n"
            f"FDIR STATUS    : {iso_str}\n"
            f"CAMERA ERROR   : {ctrl_err:6.3f} deg |  MEKF ERR : {nav_err:5.3f} deg (3sig={telem['sigma3']:.2f})\n"
            f"WHEEL TORQUES  : {np.round(telem['tau_act']*1e3, 1)} mN*m\n"
            f"FDIR RESIDUALS : {np.round(telem['residuals']*1e3, 2)} mN*m\n"
            f"{'-'*56}\n"
            f"ACTIVE ROS 2 TOPIC PACKETS:\n"
            f"  /cartosat/sensors/raw       : {bus.msg_counts['/cartosat/sensors/raw']} msgs\n"
            f"  /cartosat/nav/estimate      : {bus.msg_counts['/cartosat/nav/estimate']} msgs\n"
            f"  /cartosat/fdir/status       : {bus.msg_counts['/cartosat/fdir/status']} msgs\n"
            f"  /cartosat/cmd/wheel_torques : {bus.msg_counts['/cartosat/cmd/wheel_torques']} msgs"
        )
        return (*edge_lines, wing_l, wing_r, cam_ray, des_ray, *w_lines, l_ctrl, l_nav, hud)

    _anim = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()