"""Rotation utilities: hat map, axis rotations, quaternions, ZXZ Euler angles.

Conventions
-----------
* ``R`` maps body-frame vectors to the space frame: ``x_space = R @ x_body``.
* Quaternions are stored scalar-first, ``q = (w, x, y, z)``.
* Euler angles use the classical ZXZ convention ``R = Rz(phi) @ Rx(theta) @ Rz(psi)``.
"""

from __future__ import annotations

import numpy as np


def hat(v: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix with ``hat(v) @ u == np.cross(v, u)``."""
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def vee(S: np.ndarray) -> np.ndarray:
    """Inverse of :func:`hat` for a skew-symmetric matrix."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def exp_so3(xi: np.ndarray) -> np.ndarray:
    """Rotation ``exp(hat(xi))`` by angle ``|xi|`` about ``xi`` (Rodrigues' formula)."""
    angle = float(np.linalg.norm(xi))
    if angle < 1e-300:
        return np.eye(3)
    K = hat(np.asarray(xi) / angle)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def axis_rotation(axis: int, angle: float) -> np.ndarray:
    """Rotation matrix by ``angle`` about coordinate axis 0, 1 or 2."""
    c, s = np.cos(angle), np.sin(angle)
    if axis == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    if axis == 2:
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    raise ValueError("axis must be 0, 1 or 2")


def rotation_aligning(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking the direction of ``a`` onto the direction of ``b``."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.isclose(c, -1.0):
        # 180 degree turn about any axis orthogonal to a
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-8:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return 2.0 * np.outer(perp, perp) - np.eye(3)
    V = hat(v)
    return np.eye(3) + V + V @ V / (1.0 + c)


# ----------------------------------------------------------------- quaternions

def quat_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product ``p * q``."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    ])


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a quaternion (normalised internally)."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_to_matrix_raw(q: np.ndarray) -> np.ndarray:
    """Rotation-like matrix of an *unnormalised* quaternion.

    Used to expose drift: if ``|q| != 1`` the result is not orthogonal.
    """
    w, x, y, z = q
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ])


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Quaternion (scalar first, w >= 0) of a rotation matrix (Shepperd's method)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q if q[0] >= 0 else -q


# ----------------------------------------------------------- ZXZ Euler angles

def euler_zxz_to_matrix(phi: float, theta: float, psi: float) -> np.ndarray:
    return axis_rotation(2, phi) @ axis_rotation(0, theta) @ axis_rotation(2, psi)


def matrix_to_euler_zxz(R: np.ndarray) -> np.ndarray:
    """ZXZ Euler angles ``(phi, theta, psi)`` with ``theta in [0, pi]``.

    Undefined (gimbal lock) when ``theta`` is 0 or pi.
    """
    theta = np.arccos(np.clip(R[2, 2], -1.0, 1.0))
    phi = np.arctan2(R[0, 2], -R[1, 2])
    psi = np.arctan2(R[2, 0], R[2, 1])
    return np.array([phi, theta, psi])


def orthogonality_error(R: np.ndarray) -> float:
    """Frobenius norm of ``R^T R - I``."""
    return float(np.linalg.norm(R.T @ R - np.eye(3)))
