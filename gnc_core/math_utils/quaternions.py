"""Quaternion algebra using ROS 2 / Gazebo standard scalar-last [qx, qy, qz, qw] convention."""

import numpy as np


def quat_normalize(q, canonical=False):
    """Normalize [qx, qy, qz, qw] to unit length. If canonical=True, enforce qw >= 0."""
    q_arr = np.asarray(q, dtype=float).reshape(4)
    norm = np.linalg.norm(q_arr)
    if norm < 1e-15:
        raise ValueError("Cannot normalize zero-norm quaternion.")
    q_unit = q_arr / norm
    if canonical and q_unit[3] < 0.0:
        q_unit = -q_unit
    return q_unit


def quat_conjugate(q):
    """Inverse/conjugate [-qx, -qy, -qz, qw] of a unit quaternion."""
    q_arr = np.asarray(q, dtype=float).reshape(4)
    return np.array([-q_arr[0], -q_arr[1], -q_arr[2], q_arr[3]], dtype=float)


def quat_multiply(q1, q2):
    """Hamilton product q1 (x) q2 such that R(q1 (x) q2) = R(q1) @ R(q2)."""
    x1, y1, z1, w1 = np.asarray(q1, dtype=float).reshape(4)
    x2, y2, z2, w2 = np.asarray(q2, dtype=float).reshape(4)
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=float)


def quat_to_dcm(q):
    """Convert unit quaternion q_A_B to 3x3 Direction Cosine Matrix R_A_B."""
    x, y, z, w = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=float)


def dcm_to_quat(R):
    """Convert 3x3 rotation matrix R_A_B to canonical quaternion (Shepperd's method)."""
    R_mat = np.asarray(R, dtype=float).reshape(3, 3)
    tr = np.trace(R_mat)
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R_mat[2, 1] - R_mat[1, 2]) / s
        y = (R_mat[0, 2] - R_mat[2, 0]) / s
        z = (R_mat[1, 0] - R_mat[0, 1]) / s
    elif (R_mat[0, 0] > R_mat[1, 1]) and (R_mat[0, 0] > R_mat[2, 2]):
        s = 2.0 * np.sqrt(1.0 + R_mat[0, 0] - R_mat[1, 1] - R_mat[2, 2])
        w = (R_mat[2, 1] - R_mat[1, 2]) / s
        x = 0.25 * s
        y = (R_mat[0, 1] + R_mat[1, 0]) / s
        z = (R_mat[0, 2] + R_mat[2, 0]) / s
    elif R_mat[1, 1] > R_mat[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R_mat[1, 1] - R_mat[0, 0] - R_mat[2, 2])
        w = (R_mat[0, 2] - R_mat[2, 0]) / s
        x = (R_mat[0, 1] + R_mat[1, 0]) / s
        y = 0.25 * s
        z = (R_mat[1, 2] + R_mat[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R_mat[2, 2] - R_mat[0, 0] - R_mat[1, 1])
        w = (R_mat[1, 0] - R_mat[0, 1]) / s
        x = (R_mat[0, 2] + R_mat[2, 0]) / s
        y = (R_mat[1, 2] + R_mat[2, 1]) / s
        z = 0.25 * s
    return quat_normalize([x, y, z, w], canonical=True)


def quat_rotate_vector(q, v):
    """Rotate 3D vector v_B into frame A: v_A = R(q_A_B) @ v_B."""
    return quat_to_dcm(q) @ np.asarray(v, dtype=float).reshape(3)


def quat_error(q_desired, q_current):
    """Shortest-arc attitude error q_err = q_desired^{-1} (x) q_current (qw >= 0)."""
    return quat_normalize(
        quat_multiply(quat_conjugate(quat_normalize(q_desired)), quat_normalize(q_current)),
        canonical=True,
    )


def angle_error_deg(q_desired, q_current):
    """Total 3D eigenaxis pointing error [deg] between desired and current attitude."""
    qe = quat_error(q_desired, q_current)
    return float(2.0 * np.arccos(np.clip(qe[3], -1.0, 1.0)) * (180.0 / np.pi))


def quat_kinematics_rhs(q_eci_body, omega_body):
    """Time derivative dq/dt = 0.5 * q (x) [omega_b, 0]."""
    wx, wy, wz = np.asarray(omega_body, dtype=float).reshape(3)
    return 0.5 * quat_multiply(q_eci_body, np.array([wx, wy, wz, 0.0], dtype=float))