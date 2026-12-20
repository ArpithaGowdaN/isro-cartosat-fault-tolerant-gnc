"""The 5 Modular ROS 2 Flight Nodes wrapping gnc_core for SIL, Headless Gazebo, and micro-ROS Hardware."""

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cartosat_gnc_nodes.ros2_compat import BaseNode, Float64MultiArray, HAS_RCLPY
from gnc_core.control.guidance_and_control import AgileAttitudeController, allocate_pyramid_torques
from gnc_core.dynamics.attitude_dynamics import step_spacecraft_rk4
from gnc_core.environment.sun_and_targets import (
    earth_shadow_factor,
    find_target_passes,
    load_mission_config,
    sun_position_eci_m,
)
from gnc_core.fdir.wheel_fdir import ReactionWheelFDIR
from gnc_core.math_utils.frames import dcm_eci_to_ecef, lvlh_dcm_from_eci, target_pointing_dcm_from_eci
from gnc_core.math_utils.quaternions import dcm_to_quat, quat_conjugate, quat_multiply
from gnc_core.navigation.mekf import AttitudeMEKF
from gnc_core.navigation.sensors_and_triad import SpacecraftSensorSuite


class EphemerisNode(BaseNode):
    """Node 1: Streams live Cartosat-3 orbit, Sun/eclipse state, and active target attitude reference."""

    def __init__(self, dt_sec=0.10, bus=None):
        super().__init__("ephemeris_node", bus=bus)
        self.dt = dt_sec
        self.prop, self.targets = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")
        best = max(find_target_passes(self.prop, self.targets["ISTRAC_BENGALURU"], 48.0, 5.0), key=lambda p: p.max_elevation_deg)
        self.t_offset = best.t_aos_sec
        self.t_rel = 0.0
        self.target_id = 0  # 0 = ISTRAC Bengaluru, 1 = SDSC SHAR, 2 = LVLH Nadir
        self.prev_q_des = None

        self.pub = self.create_publisher(Float64MultiArray, "/cartosat/ephemeris", 10)
        self.create_subscription(Float64MultiArray, "/cartosat/telecommand", self._on_cmd, 10)
        self.create_timer(self.dt, self.step)

    def _on_cmd(self, msg):
        new_tid = int(msg.data[0])
        if new_tid != self.target_id:
            self.target_id = new_tid
            self.prev_q_des = None

    def step(self):
        r_eci, v_eci, jd = self.prop.propagate_offset_sec(self.t_offset + self.t_rel)
        r_sun = sun_position_eci_m(jd)
        shadow = earth_shadow_factor(r_eci, r_sun)
        R_ee = dcm_eci_to_ecef(jd)

        if self.target_id == 0:
            R_des = target_pointing_dcm_from_eci(r_eci, v_eci, R_ee.T @ self.targets["ISTRAC_BENGALURU"].r_ecef_m)
        elif self.target_id == 1:
            R_des = target_pointing_dcm_from_eci(r_eci, v_eci, R_ee.T @ self.targets["SDSC_SHAR"].r_ecef_m)
        else:
            R_des = lvlh_dcm_from_eci(r_eci, v_eci)

        q_des = dcm_to_quat(R_des)
        if self.prev_q_des is not None and np.dot(q_des, self.prev_q_des) < 0.0:
            q_des = -q_des

        w_des = np.zeros(3)
        if self.prev_q_des is not None:
            dq = quat_multiply(quat_conjugate(self.prev_q_des), q_des)
            if dq[3] < 0.0:
                dq = -dq
            sh = np.linalg.norm(dq[:3])
            if sh > 1e-12:
                w_des = (2.0 * np.arctan2(sh, dq[3]) / self.dt) * (dq[:3] / sh)

        self.prev_q_des = q_des.copy()
        self.t_rel += self.dt
        self.pub.publish(Float64MultiArray([self.t_rel, *r_eci, *r_sun, shadow, jd, *q_des, *w_des]))


class TruthPlantNode(BaseNode):
    """Node 2: Zero-G 11-state truth physics & noisy sensor emulator (replaced by ESP32 in hardware phase!)."""

    def __init__(self, dt_sec=0.10, bus=None):
        super().__init__("truth_plant_node", bus=bus)
        self.dt = dt_sec
        prop, targets = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")
        best = max(find_target_passes(prop, targets["ISTRAC_BENGALURU"], 48.0, 5.0), key=lambda p: p.max_elevation_deg)
        r0, v0, jd0 = prop.propagate_offset_sec(best.t_aos_sec)
        q0 = dcm_to_quat(lvlh_dcm_from_eci(r0, v0))

        self.x_true = np.concatenate([q0, np.zeros(3), np.array([0.02, -0.02, 0.02, -0.02])])
        self.tau_cmd = np.zeros(4)
        self.wheel_health = np.ones(4)
        self.ephem = [0.0, *r0, *sun_position_eci_m(jd0), 1.0, jd0]
        self.sensors = SpacecraftSensorSuite(initial_gyro_bias_deg_s=(0.14, -0.10, 0.08), seed=11)
        self.rng = np.random.default_rng(11)

        self.pub_sens = self.create_publisher(Float64MultiArray, "/cartosat/sensors/raw", 10)
        self.pub_truth = self.create_publisher(Float64MultiArray, "/cartosat/truth/state", 10)
        self.create_subscription(Float64MultiArray, "/cartosat/ephemeris", self._on_ephem, 10)
        self.create_subscription(Float64MultiArray, "/cartosat/cmd/wheel_torques", self._on_tau, 10)
        self.create_subscription(Float64MultiArray, "/cartosat/telecommand", self._on_cmd, 10)
        self.create_timer(self.dt, self.step)

    def _on_ephem(self, msg):
        self.ephem = msg.data[:9]

    def _on_tau(self, msg):
        self.tau_cmd = np.array(msg.data[:4], dtype=float)

    def _on_cmd(self, msg):
        self.wheel_health = np.array(msg.data[1:5], dtype=float)

    def step(self):
        r_sat = np.array(self.ephem[1:4])
        r_sun = np.array(self.ephem[4:7])
        shadow, jd = float(self.ephem[7]), float(self.ephem[8])

        self.x_true, tau_act = step_spacecraft_rk4(
            self.x_true, self.tau_cmd, self.dt, r_sat_eci_m=r_sat, wheel_health=self.wheel_health
        )
        m = self.sensors.measure(self.x_true[0:4], self.x_true[4:7], r_sat, r_sun, shadow, jd, self.dt)
        sun_ok = 1.0 if m["s_meas_body"] is not None else 0.0
        s_body = m["s_meas_body"] if m["s_meas_body"] is not None else np.zeros(3)
        h_meas = self.x_true[7:11] + self.rng.normal(0.0, 0.00004, size=4)

        self.pub_sens.publish(Float64MultiArray([
            *m["omega_meas"], *m["b_meas_body"], *m["b_ref_eci"], sun_ok, *s_body, *m["s_ref_eci"], *h_meas
        ]))
        self.pub_truth.publish(Float64MultiArray([*self.x_true, *tau_act]))


class MEKFNavigationNode(BaseNode):
    """Node 3: 6-State Multiplicative Extended Kalman Filter subscribing only to /cartosat/sensors/raw."""

    def __init__(self, dt_sec=0.10, bus=None):
        super().__init__("mekf_navigation_node", bus=bus)
        self.dt = dt_sec
        prop, targets = load_mission_config(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")
        best = max(find_target_passes(prop, targets["ISTRAC_BENGALURU"], 48.0, 5.0), key=lambda p: p.max_elevation_deg)
        r0, v0, _ = prop.propagate_offset_sec(best.t_aos_sec)
        self.mekf = AttitudeMEKF(q_init=dcm_to_quat(lvlh_dcm_from_eci(r0, v0)), init_att_sigma_deg=8.0)

        self.pub = self.create_publisher(Float64MultiArray, "/cartosat/nav/estimate", 10)
        self.create_subscription(Float64MultiArray, "/cartosat/sensors/raw", self._on_sensors, 10)

    def _on_sensors(self, msg):
        d = np.array(msg.data, dtype=float)
        w_meas, b_body, b_eci = d[0:3], d[3:6], d[6:9]
        sun_ok, s_body, s_eci = d[9], d[10:13], d[13:16]

        self.mekf.predict(w_meas, self.dt)
        self.mekf.update_vector(b_body, b_eci, 1.2)
        if sun_ok > 0.5:
            self.mekf.update_vector(s_body, s_eci, 0.5)

        w_est = w_meas - self.mekf.b_est
        self.pub.publish(Float64MultiArray([*self.mekf.q_est, *w_est, *self.mekf.b_est, self.mekf.three_sigma_att_deg()]))


class FDIRMonitorNode(BaseNode):
    """Node 4: Sub-second reaction-wheel residual monitor publishing /cartosat/fdir/status."""

    def __init__(self, dt_sec=0.10, bus=None):
        super().__init__("fdir_monitor_node", bus=bus)
        self.dt = dt_sec
        self.t_elapsed = 0.0
        self.fdir = ReactionWheelFDIR(threshold_nm=0.002, persistence_steps=3)
        self.tau_in_flight = np.zeros(4)
        self.tau_latest = np.zeros(4)

        self.pub = self.create_publisher(Float64MultiArray, "/cartosat/fdir/status", 10)
        self.create_subscription(Float64MultiArray, "/cartosat/cmd/wheel_torques", self._on_tau, 10)
        self.create_subscription(Float64MultiArray, "/cartosat/sensors/raw", self._on_sensors, 10)
        self.create_subscription(Float64MultiArray, "/cartosat/telecommand", self._on_cmd, 10)

    def _on_tau(self, msg):
        self.tau_latest = np.array(msg.data[:4], dtype=float)

    def _on_cmd(self, msg):
        if len(msg.data) >= 6 and msg.data[5] > 0.5:
            self.fdir.active_mask = np.ones(4)
            self.fdir.fault_counters = np.zeros(4, dtype=int)
            self.fdir.isolated_wheel = None

    def _on_sensors(self, msg):
        self.t_elapsed += self.dt
        h_meas = np.array(msg.data[16:20], dtype=float)
        mask, res = self.fdir.step(self.t_elapsed, self.dt, self.tau_in_flight, h_meas)
        self.tau_in_flight = self.tau_latest.copy()
        iso = float(self.fdir.isolated_wheel) if self.fdir.isolated_wheel is not None else -1.0
        self.pub.publish(Float64MultiArray([*mask, *res, iso]))


class GuidanceControlNode(BaseNode):
    """Node 5: Agile slew controller & 4-to-3 pyramid torque allocator."""

    def __init__(self, bus=None):
        super().__init__("guidance_control_node", bus=bus)
        self.ctrl = AgileAttitudeController(max_slew_rate_deg_s=4.0, use_feedforward=True)
        self.q_des = np.array([0.0, 0.0, 0.0, 1.0])
        self.w_des = np.zeros(3)
        self.h_meas = np.zeros(4)
        self.active_mask = np.ones(4)

        self.pub = self.create_publisher(Float64MultiArray, "/cartosat/cmd/wheel_torques", 10)
        self.create_subscription(Float64MultiArray, "/cartosat/ephemeris", self._on_ephem, 10)
        self.create_subscription(Float64MultiArray, "/cartosat/sensors/raw", self._on_sens, 10)
        self.create_subscription(Float64MultiArray, "/cartosat/fdir/status", self._on_fdir, 10)
        self.create_subscription(Float64MultiArray, "/cartosat/nav/estimate", self._on_nav, 10)

    def _on_ephem(self, msg):
        self.q_des = np.array(msg.data[9:13], dtype=float)
        self.w_des = np.array(msg.data[13:16], dtype=float)

    def _on_sens(self, msg):
        self.h_meas = np.array(msg.data[16:20], dtype=float)

    def _on_fdir(self, msg):
        self.active_mask = np.array(msg.data[0:4], dtype=float)

    def _on_nav(self, msg):
        q_est = np.array(msg.data[0:4], dtype=float)
        w_est = np.array(msg.data[4:7], dtype=float)
        tau_req = self.ctrl.compute_body_torque(self.q_des, self.w_des, np.zeros(3), q_est, w_est, self.h_meas)
        tau_cmd = allocate_pyramid_torques(tau_req, self.h_meas, active_mask=self.active_mask)
        self.pub.publish(Float64MultiArray(tau_cmd))


def _spin_single(cls):
    import rclpy
    rclpy.init()
    rclpy.spin(cls())
    rclpy.shutdown()

def main_ephemeris(): _spin_single(EphemerisNode)
def main_plant(): _spin_single(TruthPlantNode)
def main_mekf(): _spin_single(MEKFNavigationNode)
def main_fdir(): _spin_single(FDIRMonitorNode)
def main_control(): _spin_single(GuidanceControlNode)