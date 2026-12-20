"""Automated GNC Flight-Software Verification Suite (Milestones 1 through 9)."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET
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
from gnc_core.constants import R_EARTH_EQ, SPACECRAFT_INERTIA, WHEEL_AXIS_MATRIX
from gnc_core.control.guidance_and_control import PYRAMID_NULL_VEC, allocate_pyramid_torques
from gnc_core.control.magnetorquer_and_modes import (
    bdot_cross_product_dipole,
    magnetorquer_torque_body,
    momentum_dump_dipole,
)
from gnc_core.control.optimal_lqr import OptimalLQRAttitudeController
from gnc_core.dynamics.attitude_dynamics import step_spacecraft_rk4
from gnc_core.dynamics.disturbances import compute_leo_disturbance_budget
from gnc_core.environment.orbit_propagator import Cartosat3SGP4Propagator, propagate_j2_rk4
from gnc_core.fdir.wheel_fdir import ReactionWheelFDIR
from gnc_core.math_utils.frames import compute_az_el_range, geodetic_to_ecef
from gnc_core.math_utils.quaternions import (
    angle_error_deg,
    dcm_to_quat,
    quat_conjugate,
    quat_multiply,
    quat_normalize,
    quat_to_dcm,
)
from gnc_core.navigation.albedo_and_robust_mekf import RobustAlbedoMEKF
from gnc_core.navigation.mekf import AttitudeMEKF


def test_1_pyramid_4_to_3_fault_tolerant_controllability():
    assert np.linalg.matrix_rank(WHEEL_AXIS_MATRIX) == 3
    np.testing.assert_allclose(WHEEL_AXIS_MATRIX @ PYRAMID_NULL_VEC, np.zeros(3), atol=1e-12)
    for dead_wheel in range(4):
        healthy = [i for i in range(4) if i != dead_wheel]
        assert np.linalg.matrix_rank(WHEEL_AXIS_MATRIX[:, healthy]) == 3


def test_2_quaternion_shepperd_and_composition():
    q1 = quat_normalize([0.2, -0.5, 0.1, 0.8], canonical=True)
    q2 = quat_normalize([-0.3, 0.2, 0.6, 0.7], canonical=True)
    np.testing.assert_allclose(quat_to_dcm(quat_multiply(q1, q2)), quat_to_dcm(q1) @ quat_to_dcm(q2), atol=1e-12)
    np.testing.assert_allclose(quat_multiply(q1, quat_conjugate(q1)), [0.0, 0.0, 0.0, 1.0], atol=1e-12)
    q_180 = np.array([1.0, 0.0, 0.0, 0.0])
    assert angle_error_deg(q_180, dcm_to_quat(quat_to_dcm(q_180))) < 1e-9


def test_3_wgs84_and_cartosat3_j2_orbit():
    r_blr = geodetic_to_ecef(13.0358, 77.5126, 920.0)
    r_zenith = geodetic_to_ecef(13.0358, 77.5126, 510920.0)
    _, el, _ = compute_az_el_range(r_zenith, r_blr, 13.0358, 77.5126)
    assert abs(el - 90.0) < 0.05

    prop = Cartosat3SGP4Propagator.from_json(PROJECT_ROOT / "data" / "isro_cartosat3_tle.json")
    r0, v0, _ = prop.propagate_offset_sec(0.0)
    r_sgp4, _, _ = prop.propagate_offset_sec(600.0)
    r_j2, _ = propagate_j2_rk4(r0, v0, 1.0, 600)
    assert 470.0 < (np.linalg.norm(r0) - R_EARTH_EQ) / 1e3 < 560.0
    assert np.linalg.norm(r_j2[-1] - r_sgp4) / 1e3 < 2.5


def test_4_coupled_angular_momentum_conservation_and_urdf_parity():
    x = np.array([0.0, 0.0, 0.0, 1.0,  0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0])
    tau = np.array([0.015, -0.010, 0.005, -0.008])
    for _ in range(300):
        x, _ = step_spacecraft_rk4(x, tau, 0.01)
    H_eci = quat_to_dcm(x[:4]) @ (SPACECRAFT_INERTIA @ x[4:7] + WHEEL_AXIS_MATRIX @ x[7:11])
    assert np.max(np.abs(H_eci)) < 1e-13

    urdf = PROJECT_ROOT / "ros2_ws" / "src" / "cartosat_adcs_description" / "urdf" / "cartosat_6u_pyramid.urdf"
    axes = np.column_stack([np.fromstring(j.find("axis").attrib["xyz"], sep=" ") for j in ET.parse(urdf).getroot().findall("joint")])
    np.testing.assert_allclose(axes, WHEEL_AXIS_MATRIX, atol=1e-6)


def test_5_mekf_convergence_and_fdir_isolation():
    q_true = quat_normalize([0.2, -0.3, 0.1, 0.9], canonical=True)
    R_b_i = quat_to_dcm(q_true).T
    mekf = AttitudeMEKF(q_init=[0.0, 0.0, 0.0, 1.0])
    s_eci, b_eci = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    for _ in range(160):
        mekf.predict(np.zeros(3), 0.5)
        mekf.update_vector(R_b_i @ s_eci, s_eci, 0.5)
        mekf.update_vector(R_b_i @ b_eci, b_eci, 1.0)
    assert angle_error_deg(q_true, mekf.q_est) < 0.5

    fdir = ReactionWheelFDIR(threshold_nm=0.003, persistence_steps=3)
    h = np.zeros(4)
    tau_cmd = np.array([0.01, 0.012, -0.01, 0.008])
    for step_idx in range(5):
        mask, _ = fdir.step(step_idx * 0.2, 0.2, tau_cmd, h)
        h += np.array([0.01, 0.0, -0.01, 0.008]) * 0.2
    assert fdir.isolated_wheel == 1 and mask[1] == 0.0
    tau_req = np.array([0.004, -0.005, 0.003])
    tau_3w = allocate_pyramid_torques(tau_req, active_mask=mask)
    np.testing.assert_allclose(-WHEEL_AXIS_MATRIX @ tau_3w, tau_req, atol=1e-12)


def test_6_ros2_5node_sil_pubsub_fault_recovery():
    bus = LiteTopicBus()
    _eph = EphemerisNode(0.1, bus)
    plt_node = TruthPlantNode(0.1, bus)
    _nav = MEKFNavigationNode(0.1, bus)
    fdir_node = FDIRMonitorNode(0.1, bus)
    ctl_node = GuidanceControlNode(bus)
    for _ in range(300):
        bus.step_timers()
    bus.publish("/cartosat/telecommand", Float64MultiArray([1.0, 1.0, 0.0, 1.0, 1.0, 0.0]))
    for _ in range(300):
        bus.step_timers()
    assert fdir_node.fdir.isolated_wheel == 1
    assert angle_error_deg(ctl_node.q_des, plt_node.x_true[:4]) < 0.5


def test_7_lyapunov_bdot_and_magnetic_momentum_dump():
    B_b = np.array([2.2e-5, -1.5e-5, 1.8e-5])
    omega = np.array([0.18, -0.14, 0.12])
    m_bdot = bdot_cross_product_dipole(B_b, omega)
    assert float(np.dot(omega, magnetorquer_torque_body(m_bdot, B_b))) < 0.0  # Lyapunov dV/dt < 0

    h_w = np.array([0.06, 0.05, -0.04, 0.05])
    m_dump = momentum_dump_dipole(h_w, B_b)
    h_net = WHEEL_AXIS_MATRIX @ h_w
    assert float(np.dot(h_net, magnetorquer_torque_body(m_dump, B_b))) < 0.0  # Momentum energy decreases


def test_8_leo_disturbances_and_albedo_robust_mekf():
    q = np.array([0.0, 0.0, 0.0, 1.0])
    r_sat = np.array([6890e3, 0.0, 0.0])
    v_sat = np.array([0.0, 7600.0, 0.0])
    r_sun = np.array([1.5e11, 0.0, 0.0])
    B_b = np.array([2e-5, -1e-5, 2.5e-5])
    b_eclipse = compute_leo_disturbance_budget(q, r_sat, v_sat, r_sun, 0.0, B_b)
    np.testing.assert_allclose(b_eclipse["srp"], np.zeros(3), atol=1e-15)

    rob = RobustAlbedoMEKF(q_init=q, init_att_sigma_deg=1.0)
    rejected = rob.update_sun_robust(np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), opposing_leakage=0.12)
    assert rejected is True and rob.rejected_count == 1


def test_9_optimal_care_lqr_controllability_and_hurwitz_poles():
    lqr = OptimalLQRAttitudeController(q_angle_weight=10.0, q_rate_weight=8.0, r_torque_weight=1200.0)
    assert lqr.controllability_rank == 6
    assert np.all(np.real(lqr.closed_loop_poles) < -0.2)