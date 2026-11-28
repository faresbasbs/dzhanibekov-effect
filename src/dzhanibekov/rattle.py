"""Lie group variational integrator (LGVI) = RATTLE = discrete Moser-Veselov, for the free rigid body.

Three derivations lead to the same map.

**1. Variational (LGVI; Lee, Leok & McClamroch 2005).** Discretise the action with the
discrete Lagrangian, for ``F_k = R_k^T R_{k+1}`` (the relative rotation over one step),

    L_d(R_k, R_{k+1}) = (1/h) tr((I - F_k) J_d),     J_d = 1/2 tr(J) I - J  (= D below),

which approximates the integral of ``1/2 tr(R' J_d R'^T)`` over a step. Requiring the discrete
action to be stationary under variations ``R_k -> R_k exp(eps hat(eta_k))`` that stay on SO(3)
gives the discrete Euler-Poincare equations below, with ``m_k`` the discrete body momentum.
Because the scheme comes from a variational principle, it is symplectic and momentum-preserving
(discrete Noether theorem), and every iterate lies on SO(3) by construction.

**2. Constrained mechanics (RATTLE).** The rigid body can be written as a *constrained* mechanical system: the attitude ``Q`` is a
general 3x3 matrix subject to the holonomic constraint ``Q^T Q = I``, with kinetic energy
``T = 1/2 tr(Q' D Q'^T)``, where ``D = diag(d1, d2, d3)`` and ``I1 = d2 + d3`` (cyclically),
so ``d_i = (I1 + I2 + I3)/2 - I_i``. Applying RATTLE (the symplectic, second-order
integrator for constrained Hamiltonian systems, Euler-Lagrange equations of the first kind)
and eliminating the Lagrange multipliers gives the discrete Moser-Veselov algorithm
(Hairer, Lubich & Wanner, Geometric Numerical Integration, Sec. VII.5; McLachlan & Zanna 2005)::

    find the rotation Y with   Y D - D Y^T = h hat(m_n)
    Q_{n+1} = Q_n Y
    m_{n+1} = Y^T m_n

**3. Integrable discretisation (Moser & Veselov 1991).** The same map, found as an exactly
integrable discrete analogue of the rigid body. With ``Y = F_k`` and ``D = J_d`` the update is
identical to the LGVI.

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
    return Trajectory("LGVI (= RATTLE / discrete Moser-Veselov)", dt * np.arange(n_steps + 1), Rs, ms)


lgvi = rattle
