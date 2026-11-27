"""RATTLE for the free rigid body (discrete Moser-Veselov form).

The rigid body can be written as a *constrained* mechanical system: the attitude ``Q`` is a
general 3x3 matrix subject to the holonomic constraint ``Q^T Q = I``, with kinetic energy
``T = 1/2 tr(Q' D Q'^T)``, where ``D = diag(d1, d2, d3)`` and ``I1 = d2 + d3`` (cyclically),
so ``d_i = (I1 + I2 + I3)/2 - I_i``. Applying RATTLE (the symplectic, second-order
integrator for constrained Hamiltonian systems, Euler-Lagrange equations of the first kind)
and eliminating the Lagrange multipliers gives the discrete Moser-Veselov algorithm
(Hairer, Lubich & Wanner, Geometric Numerical Integration, Sec. VII.5; McLachlan & Zanna 2005)::

    find the rotation Y with   Y D - D Y^T = h hat(m_n)
    Q_{n+1} = Q_n Y
    m_{n+1} = Y^T m_n

* The spatial angular momentum ``Q m`` is conserved exactly (``Q_n Y Y^T m_n = Q_n m_n``).
* ``Q`` stays orthogonal to round-off because ``Y`` is a rotation.
* The method is symplectic and second order, so the energy error is bounded.

The only non-trivial part is the implicit equation for ``Y``. We parametrise
``Y = exp(hat(xi))`` and solve the three scalar equations with Newton's method, starting
from the linearisation ``xi_i = h m_i / I_i``.
"""

from __future__ import annotations

import numpy as np

from .integrators import Trajectory, _allocate
from .rigid_body import RigidBody
from .rotations import exp_so3, vee


class RattleConvergenceError(RuntimeError):
    pass


def _solve_dmv(D: np.ndarray, rhs: np.ndarray, xi0: np.ndarray, tol: float = 1e-14, max_iter: int = 30):
    """Solve ``vee(Y D - D Y^T) = rhs`` for ``Y = exp(hat(xi))`` with Newton's method."""

    def F(xi):
        Y = exp_so3(xi)
        return vee(Y @ D - D @ Y.T) - rhs

    xi = xi0.copy()
    scale = max(np.linalg.norm(rhs), 1e-300)
    for it in range(max_iter):
        r = F(xi)
        if np.linalg.norm(r) <= tol * scale:
            return xi, it
        # Jacobian by central differences (3x3, cheap and accurate to ~1e-10)
        eps = 1e-6 * max(1.0, np.linalg.norm(xi))
        J = np.empty((3, 3))
        for j in range(3):
            e = np.zeros(3)
            e[j] = eps
            J[:, j] = (F(xi + e) - F(xi - e)) / (2 * eps)
        xi = xi - np.linalg.solve(J, r)
    if np.linalg.norm(F(xi)) <= 1e3 * tol * scale:
        return xi, max_iter
    raise RattleConvergenceError("Newton iteration for the RATTLE step did not converge; reduce dt")


def rattle(body: RigidBody, R0, m0, dt: float, n_steps: int) -> Trajectory:
    inertia = body.inertia
    D = np.diag(0.5 * inertia.sum() - inertia)
    R, m = np.array(R0, float), np.array(m0, float)
    Rs, ms = _allocate(n_steps)
    Rs[0], ms[0] = R, m
    xi = dt * m / inertia
    for i in range(1, n_steps + 1):
        xi, _ = _solve_dmv(D, dt * m, xi)  # previous step's xi is an excellent initial guess
        Y = exp_so3(xi)
        R = R @ Y
        m = Y.T @ m
        Rs[i], ms[i] = R, m
    return Trajectory("RATTLE (discrete Moser-Veselov)", dt * np.arange(n_steps + 1), Rs, ms)
