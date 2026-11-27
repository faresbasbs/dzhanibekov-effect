"""Torque-free rigid body: model, invariants and analytic flip period.

State of the body
-----------------
* ``R``  -- attitude, body -> space rotation matrix.
* ``m``  -- body-frame angular momentum, ``m = I @ omega``.

Equations of motion (Euler's equations plus attitude kinematics)::

    dm/dt = m x omega,      omega = I^{-1} m
    dR/dt = R hat(omega)

Invariants: kinetic energy ``E = 1/2 m . I^{-1} m``, the Casimir ``|m|^2``,
and the spatial angular momentum ``L = R m`` (a constant vector).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ellipk

from .rotations import rotation_aligning


@dataclass(frozen=True)
class RigidBody:
    """Principal moments of inertia ``I = (I1, I2, I3)`` (body frame = principal axes)."""

    I: tuple[float, float, float]

    @property
    def inertia(self) -> np.ndarray:
        return np.asarray(self.I, dtype=float)

    def omega(self, m: np.ndarray) -> np.ndarray:
        return m / self.inertia

    def dm_dt(self, m: np.ndarray) -> np.ndarray:
        """Euler's equations in angular-momentum form."""
        return np.cross(m, self.omega(m))

    def energy(self, m: np.ndarray) -> float:
        return 0.5 * float(np.dot(m, m / self.inertia))

    @staticmethod
    def casimir(m: np.ndarray) -> float:
        return float(np.dot(m, m))

    @staticmethod
    def spatial_momentum(R: np.ndarray, m: np.ndarray) -> np.ndarray:
        return R @ m

    # ------------------------------------------------------------ analysis

    def intermediate_axis(self) -> int:
        return int(np.argsort(self.inertia)[1])

    def stability_eigenvalues(self, axis: int, spin: float) -> np.ndarray:
        """Eigenvalues of Euler's equations linearised about steady spin ``omega = spin * e_axis``.

        Lyapunov's first method: a positive real part means the spin is unstable.
        """
        I = self.inertia
        m0 = np.zeros(3)
        m0[axis] = I[axis] * spin
        # Jacobian of f(m) = m x (m / I):  J = hat(m) diag(1/I) - hat(m / I)
        from .rotations import hat

        J = hat(m0) @ np.diag(1.0 / I) - hat(m0 / I)
        return np.linalg.eigvals(J)

    def flip_period(self, m: np.ndarray) -> float:
        """Exact period of the body angular momentum (one full cycle = two flips).

        Uses the Jacobi elliptic solution of Euler's equations (Landau & Lifshitz, Sec. 37).
        Requires distinct moments of inertia and a non-separatrix orbit.
        """
        order = np.argsort(self.inertia)
        I1, I2, I3 = self.inertia[order]
        E = self.energy(m)
        L2 = self.casimir(m)
        if L2 > 2.0 * E * I2:  # orbit encircles the major axis
            rate = np.sqrt((I3 - I2) * (L2 - 2 * E * I1) / (I1 * I2 * I3))
            k2 = (I2 - I1) * (2 * E * I3 - L2) / ((I3 - I2) * (L2 - 2 * E * I1))
        else:  # orbit encircles the minor axis
            rate = np.sqrt((I2 - I1) * (2 * E * I3 - L2) / (I1 * I2 * I3))
            k2 = (I3 - I2) * (L2 - 2 * E * I1) / ((I2 - I1) * (2 * E * I3 - L2))
        if not 0.0 <= k2 < 1.0:
            raise ValueError("orbit is on (or numerically at) the separatrix")
        return float(4.0 * ellipk(k2) / rate)


def dzhanibekov_initial_state(body: RigidBody, spin: float = 2.0 * np.pi, perturbation: float = 1e-3):
    """Spin about the intermediate axis with a small perturbation.

    The attitude is chosen so that the (conserved) spatial angular momentum points along +z,
    which keeps the ZXZ Euler angles away from gimbal lock for a fair comparison.
    Returns ``(R0, m0)``.
    """
    axis = body.intermediate_axis()
    omega0 = np.full(3, perturbation * spin)
    omega0[axis] = spin
    m0 = body.inertia * omega0
    R0 = rotation_aligning(m0, np.array([0.0, 0.0, 1.0]))
    return R0, m0
