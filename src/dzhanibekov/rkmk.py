"""Runge-Kutta-Munthe-Kaas (RKMK) method on SO(3) x R^3.

RKMK methods (Munthe-Kaas 1998; Hairer, Lubich & Wanner, Sec. IV.8) lift a classical Runge-Kutta
method to a Lie group. The attitude is written locally as ``R(t) = R_n exp(hat(u(t)))``, and the
classical method is applied to the ODE for the Lie-algebra coordinate ``u``, which lives in the
vector space so(3) = R^3. Mapping back through ``exp`` keeps ``R`` exactly on SO(3).

For our left-trivialised kinematics ``dR/dt = R hat(omega)``, differentiating
``R_n exp(hat(u))`` gives ``omega = dexp_{-u}(du/dt)``, so

    du/dt = dexp^{-1}_{-u}(omega),
    dexp^{-1}_{-u}(k) = k + 1/2 u x k + c(|u|) u x (u x k),
    c(t) = (1 - (t/2) cot(t/2)) / t^2       (-> 1/12 as t -> 0).

The body momentum ``m`` lives in a vector space and is advanced by the same RK4 stages.

What RKMK preserves: the *group structure* (``R`` stays orthogonal to round-off). What it does
not preserve: the *physical invariants*. The method is not symplectic, so the energy and the
spatial angular momentum drift, just as with plain RK4. This makes RKMK the cleanest way to
separate the two kinds of structure preservation.
"""

from __future__ import annotations

import numpy as np

from .integrators import Trajectory, _allocate
from .rigid_body import RigidBody
from .rotations import exp_so3

# classical RK4 tableau
_A = [[], [0.5], [0.0, 0.5], [0.0, 0.0, 1.0]]
_B = [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0]


def _c(theta: float) -> float:
    if theta < 1e-4:
        return 1.0 / 12.0 + theta**2 / 720.0
    return (1.0 - 0.5 * theta / np.tan(0.5 * theta)) / theta**2


def dexpinv_minus(u: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``dexp^{-1}_{-u}(k)`` on so(3) identified with R^3."""
    uk = np.cross(u, k)
    return k + 0.5 * uk + _c(float(np.linalg.norm(u))) * np.cross(u, uk)


def rkmk4(body: RigidBody, R0, m0, dt: float, n_steps: int) -> Trajectory:
    inertia = body.inertia
    R, m = np.array(R0, float), np.array(m0, float)
    Rs, ms = _allocate(n_steps)
    Rs[0], ms[0] = R, m
    for i in range(1, n_steps + 1):
        ku, km = [], []  # stage derivatives for u and m (already multiplied by dt)
        for s in range(4):
            u = sum((a * k for a, k in zip(_A[s], ku)), np.zeros(3))
            ms_ = m + sum((a * k for a, k in zip(_A[s], km)), np.zeros(3))
            w = ms_ / inertia
            ku.append(dt * dexpinv_minus(u, w))
            km.append(dt * np.cross(ms_, w))
        u = sum(b * k for b, k in zip(_B, ku))
        R = R @ exp_so3(u)
        m = m + sum(b * k for b, k in zip(_B, km))
        Rs[i], ms[i] = R, m
    return Trajectory("RKMK4 on SO(3)", dt * np.arange(n_steps + 1), Rs, ms)
