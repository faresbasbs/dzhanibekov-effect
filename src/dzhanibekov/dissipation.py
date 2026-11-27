"""Rigid body with internal energy dissipation (the Explorer 1 effect).

Internal friction (flexing antennas, sloshing fuel) removes kinetic energy but cannot change
the total angular momentum, which only external torques can do. A simple model with exactly
these properties is the "double bracket" damping term::

    dm/dt = m x omega + gamma * m x (m x omega)          (body frame)
    dR/dt = R hat(omega + gamma * m x omega)              (attitude)

Properties (gamma > 0):

* ``|m|`` is conserved, since both terms are orthogonal to m.
* The spatial angular momentum ``L = R m`` is conserved, because the extra angular velocity
  ``gamma * m x omega`` in the kinematics exactly cancels the extra term in dm/dt.
* ``dE/dt = -gamma |m x omega|^2 <= 0``: energy decreases until ``m`` is parallel to
  ``omega``, i.e. the body spins about a principal axis. With ``|m|`` fixed, the energy
  ``|m|^2 / (2 I)`` is lowest for the **major** axis, so that is where the body ends up, even if
  it started spinning about the minor axis, which is stable without damping.
"""

from __future__ import annotations

import numpy as np

from .integrators import Trajectory, _allocate, _exact_axis_flow, _rk4_step
from .rigid_body import RigidBody
from .rotations import hat, matrix_to_quat, quat_mul, quat_to_matrix_raw


def dissipative_rhs(body: RigidBody, m: np.ndarray, gamma: float) -> np.ndarray:
    w = body.omega(m)
    return np.cross(m, w) + gamma * np.cross(m, np.cross(m, w))


def _rotation(xi: np.ndarray) -> np.ndarray:
    """exp(hat(xi)) via Rodrigues' formula."""
    angle = np.linalg.norm(xi)
    if angle < 1e-300:
        return np.eye(3)
    K = hat(xi / angle)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _damping_flow(body: RigidBody, R, m, gamma: float, h: float):
    """Approximate flow of the damping part for time h, as a rotation (2nd order).

    The damping part is ``dm/dt = xi x m`` with ``xi = -gamma m x omega`` and
    ``dR/dt = -R hat(xi)``. Freezing ``xi`` at an explicit-midpoint estimate turns the step into
    ``m <- Q m, R <- R Q^T`` with ``Q = exp(h hat(xi))``. Because Q is a rotation, ``|m|``
    and ``R m`` are preserved *exactly*, whatever the step size.
    """
    xi0 = -gamma * np.cross(m, body.omega(m))
    m_half = _rotation(0.5 * h * xi0) @ m
    xi = -gamma * np.cross(m_half, body.omega(m_half))
    Q = _rotation(h * xi)
    return R @ Q.T, Q @ m


def dissipative_splitting(body: RigidBody, R0, m0, dt: float, n_steps: int, gamma: float) -> Trajectory:
    """Strang splitting  D(h/2) C(h) D(h/2), with C the conservative Lie splitting step.

    Every sub-step is a rotation, so |m|, R m and the orthogonality of R are preserved to round-off.
    """
    inertia = body.inertia
    conservative = [(0, 0.5), (1, 0.5), (2, 1.0), (1, 0.5), (0, 0.5)]
    R, m = np.array(R0, float), np.array(m0, float)
    Rs, ms = _allocate(n_steps)
    Rs[0], ms[0] = R, m
    for i in range(1, n_steps + 1):
        R, m = _damping_flow(body, R, m, gamma, 0.5 * dt)
        for axis, frac in conservative:
            R, m = _exact_axis_flow(axis, inertia, R, m, frac * dt)
        R, m = _damping_flow(body, R, m, gamma, 0.5 * dt)
        Rs[i], ms[i] = R, m
    return Trajectory(f"Dissipative splitting (gamma={gamma:g})", dt * np.arange(n_steps + 1), Rs, ms)


def dissipative_quaternion_rk4(body: RigidBody, R0, m0, dt: float, n_steps: int, gamma: float) -> Trajectory:
    """Same model with a renormalised quaternion and classical RK4, for comparison."""
    inertia = body.inertia

    def f(y):
        q, m = y[:4], y[4:]
        w = m / inertia
        w_att = w + gamma * np.cross(m, w)
        dq = 0.5 * quat_mul(q, np.concatenate([[0.0], w_att]))
        return np.concatenate([dq, dissipative_rhs(body, m, gamma)])

    y = np.concatenate([matrix_to_quat(R0), m0])
    Rs, ms = _allocate(n_steps)
    Rs[0], ms[0] = quat_to_matrix_raw(y[:4]), y[4:]
    for i in range(1, n_steps + 1):
        y = _rk4_step(f, y, dt)
        y[:4] /= np.linalg.norm(y[:4])
        Rs[i], ms[i] = quat_to_matrix_raw(y[:4]), y[4:]
    return Trajectory(f"Quaternion + RK4 (gamma={gamma:g})", dt * np.arange(n_steps + 1), Rs, ms)


def principal_axis_initial_state(body: RigidBody, axis: int, spin: float = 2.0 * np.pi,
                                 perturbation: float = 1e-3):
    """Spin about principal ``axis`` with a small perturbation, attitude chosen so that L || +z."""
    from .rotations import rotation_aligning

    omega0 = np.full(3, perturbation * spin)
    omega0[axis] = spin
    m0 = body.inertia * omega0
    return rotation_aligning(m0, np.array([0.0, 0.0, 1.0])), m0


__all__ = [
    "dissipative_rhs",
    "dissipative_splitting",
    "dissipative_quaternion_rk4",
    "principal_axis_initial_state",
]
