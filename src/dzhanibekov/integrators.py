"""Explicit integrators for the free rigid body (RATTLE lives in ``rattle.py``).

Every integrator has the signature ``simulate(body, R0, m0, dt, n_steps) -> Trajectory``
and records the attitude ``R`` and body angular momentum ``m`` at every step.

1. ``euler_angles_rk4``     -- ZXZ Euler angles + omega, classical RK4. Not structure
   preserving; singular at gimbal lock.
2. ``quaternion_rk4``       -- unit quaternion + omega, RK4, optionally renormalised
   after every step.
3. ``lie_splitting``        -- symmetric splitting of H = sum m_i^2 / (2 I_i) into three
   exactly solvable rotations (McLachlan 1993; Touma & Wisdom 1994). Stays on SO(3) to
   round-off, conserves |m| and the spatial angular momentum exactly, and is symplectic,
   so the energy error stays bounded for all time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .rigid_body import RigidBody
from .rotations import (
    axis_rotation,
    euler_zxz_to_matrix,
    matrix_to_euler_zxz,
    matrix_to_quat,
    quat_mul,
    quat_to_matrix_raw,
)


@dataclass
class Trajectory:
    method: str
    t: np.ndarray      # (n+1,)
    R: np.ndarray      # (n+1, 3, 3)
    m: np.ndarray      # (n+1, 3)
    failed_at: int | None = None  # step index where the method broke down, if any


def _rk4_step(f: Callable[[np.ndarray], np.ndarray], y: np.ndarray, h: float) -> np.ndarray:
    k1 = f(y)
    k2 = f(y + 0.5 * h * k1)
    k3 = f(y + 0.5 * h * k2)
    k4 = f(y + h * k3)
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _allocate(n_steps: int):
    return np.empty((n_steps + 1, 3, 3)), np.empty((n_steps + 1, 3))


# ------------------------------------------------------------ 1. Euler angles

def euler_angles_rk4(body: RigidBody, R0, m0, dt: float, n_steps: int) -> Trajectory:
    inertia = body.inertia

    def f(y):
        phi, theta, psi = y[:3]
        w = y[3:]
        s_t = np.sin(theta)
        a = w[0] * np.sin(psi) + w[1] * np.cos(psi)
        dphi = a / s_t
        dtheta = w[0] * np.cos(psi) - w[1] * np.sin(psi)
        dpsi = w[2] - a * np.cos(theta) / s_t
        # Euler's equations for omega: I dw/dt = (I w) x w
        dw = np.cross(inertia * w, w) / inertia
        return np.concatenate([[dphi, dtheta, dpsi], dw])

    y = np.concatenate([matrix_to_euler_zxz(R0), m0 / inertia])
    Rs, ms = _allocate(n_steps)
    Rs[0], ms[0] = euler_zxz_to_matrix(*y[:3]), inertia * y[3:]
    failed = None
    for i in range(1, n_steps + 1):
        if failed is None:
            y = _rk4_step(f, y, dt)
            if not np.all(np.isfinite(y)):
                failed = i
        if failed is not None:
            Rs[i], ms[i] = np.nan, np.nan
        else:
            Rs[i], ms[i] = euler_zxz_to_matrix(*y[:3]), inertia * y[3:]
    return Trajectory("Euler angles + RK4", dt * np.arange(n_steps + 1), Rs, ms, failed)


# -------------------------------------------------------------- 2. quaternion

def quaternion_rk4(body: RigidBody, R0, m0, dt: float, n_steps: int, normalize: bool = True) -> Trajectory:
    inertia = body.inertia

    def f(y):
        q, w = y[:4], y[4:]
        dq = 0.5 * quat_mul(q, np.concatenate([[0.0], w]))
        dw = np.cross(inertia * w, w) / inertia
        return np.concatenate([dq, dw])

    y = np.concatenate([matrix_to_quat(R0), m0 / inertia])
    Rs, ms = _allocate(n_steps)
    Rs[0], ms[0] = quat_to_matrix_raw(y[:4]), inertia * y[4:]
    for i in range(1, n_steps + 1):
        y = _rk4_step(f, y, dt)
        if normalize:
            y[:4] /= np.linalg.norm(y[:4])
        # raw matrix: shows non-orthogonality if |q| has drifted
        Rs[i], ms[i] = quat_to_matrix_raw(y[:4]), inertia * y[4:]
    name = "Quaternion + RK4" + (" (normalised)" if normalize else "")
    return Trajectory(name, dt * np.arange(n_steps + 1), Rs, ms)


# ----------------------------------------------------- 3. Lie-group splitting

def _exact_axis_flow(axis: int, inertia: np.ndarray, R: np.ndarray, m: np.ndarray, h: float):
    """Exact flow of H_axis = m_axis^2 / (2 I_axis) for time h.

    omega = (m_axis / I_axis) e_axis is constant along this flow, so the body rotates
    rigidly about its own axis: R <- R exp(h hat(omega)), and m (a body vector) is
    seen to rotate the opposite way: m <- exp(-h hat(omega)) m.
    """
    angle = h * m[axis] / inertia[axis]
    Q = axis_rotation(axis, angle)
    return R @ Q, Q.T @ m


def lie_splitting(body: RigidBody, R0, m0, dt: float, n_steps: int) -> Trajectory:
    """Second-order symmetric (Strang) splitting: 1(h/2) 2(h/2) 3(h) 2(h/2) 1(h/2)."""
    inertia = body.inertia
    sequence = [(0, 0.5), (1, 0.5), (2, 1.0), (1, 0.5), (0, 0.5)]
    R, m = np.array(R0, float), np.array(m0, float)
    Rs, ms = _allocate(n_steps)
    Rs[0], ms[0] = R, m
    for i in range(1, n_steps + 1):
        for axis, frac in sequence:
            R, m = _exact_axis_flow(axis, inertia, R, m, frac * dt)
        Rs[i], ms[i] = R, m
    return Trajectory("Lie splitting on SO(3)", dt * np.arange(n_steps + 1), Rs, ms)


def lie_splitting4(body: RigidBody, R0, m0, dt: float, n_steps: int) -> Trajectory:
    """Fourth-order version: Yoshida's triple-jump composition of the Strang step."""
    inertia = body.inertia
    g1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    g2 = 1.0 - 2.0 * g1
    sequence = [(0, 0.5), (1, 0.5), (2, 1.0), (1, 0.5), (0, 0.5)]
    R, m = np.array(R0, float), np.array(m0, float)
    Rs, ms = _allocate(n_steps)
    Rs[0], ms[0] = R, m
    for i in range(1, n_steps + 1):
        for g in (g1, g2, g1):
            for axis, frac in sequence:
                R, m = _exact_axis_flow(axis, inertia, R, m, g * frac * dt)
        Rs[i], ms[i] = R, m
    return Trajectory("Lie splitting, 4th order", dt * np.arange(n_steps + 1), Rs, ms)


METHODS = {
    "euler": euler_angles_rk4,
    "quat": quaternion_rk4,
    "quat_raw": lambda *a, **k: quaternion_rk4(*a, normalize=False, **k),
    "lie": lie_splitting,
    "lie4": lie_splitting4,
}


def _register_lie_group_methods():
    # imported lazily to avoid a circular import (both modules import from this one)
    from .rattle import rattle
    from .rkmk import rkmk4

    METHODS["rattle"] = rattle   # = Lie group variational integrator, see rattle.py
    METHODS["lgvi"] = rattle
    METHODS["rkmk"] = rkmk4


_register_lie_group_methods()
