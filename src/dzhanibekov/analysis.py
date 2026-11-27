"""Diagnostics computed from a trajectory."""

from __future__ import annotations

import numpy as np

from .integrators import Trajectory
from .rigid_body import RigidBody


def diagnostics(body: RigidBody, traj: Trajectory) -> dict[str, np.ndarray]:
    """Relative energy error, relative drift of spatial angular momentum, orthogonality error."""
    inertia = body.inertia
    E = 0.5 * np.sum(traj.m**2 / inertia, axis=1)
    L = np.einsum("nij,nj->ni", traj.R, traj.m)
    RtR = np.einsum("nki,nkj->nij", traj.R, traj.R)
    ortho = np.linalg.norm(RtR - np.eye(3), axis=(1, 2))
    return {
        "energy_error": np.abs(E - E[0]) / abs(E[0]),
        "momentum_drift": np.linalg.norm(L - L[0], axis=1) / np.linalg.norm(L[0]),
        "orthogonality": ortho,
    }


def reference_solution(body: RigidBody, R0, m0, t_eval: np.ndarray, rtol: float = 1e-13) -> Trajectory:
    """High-accuracy reference: DOP853 on the full 12-dimensional system (R as 9 numbers, m).

    Not structure preserving, but with tolerance 1e-13 its errors are far below the
    errors of the fixed-step methods being compared.
    """
    from scipy.integrate import solve_ivp

    from .rotations import hat

    def f(t, y):
        R = y[:9].reshape(3, 3)
        m = y[9:]
        w = body.omega(m)
        return np.concatenate([(R @ hat(w)).ravel(), np.cross(m, w)])

    y0 = np.concatenate([np.asarray(R0, float).ravel(), np.asarray(m0, float)])
    sol = solve_ivp(f, (t_eval[0], t_eval[-1]), y0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=rtol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return Trajectory("reference (DOP853)", sol.t, sol.y[:9].T.reshape(-1, 3, 3), sol.y[9:].T)


def attitude_error(traj: Trajectory, ref: Trajectory) -> np.ndarray:
    """Frobenius distance ``||R - R_ref||`` at each stored time (trajectories must share the time grid)."""
    return np.linalg.norm(traj.R - ref.R, axis=(1, 2))


def flip_times(traj: Trajectory, axis: int) -> np.ndarray:
    """Times at which the body angular momentum component ``m[axis]`` changes sign.

    For the Dzhanibekov effect these are the flips of the intermediate axis.
    Crossing times are linearly interpolated between steps.
    """
    x = traj.m[:, axis]
    x = x[np.isfinite(x)]
    t = traj.t[: len(x)]
    idx = np.nonzero(np.signbit(x[:-1]) != np.signbit(x[1:]))[0]
    return t[idx] - x[idx] * (t[idx + 1] - t[idx]) / (x[idx + 1] - x[idx])


def measured_period(traj: Trajectory, axis: int) -> float:
    """Mean full period (two flips) estimated from sign changes of ``m[axis]``."""
    ft = flip_times(traj, axis)
    if len(ft) < 3:
        return float("nan")
    return float(2.0 * np.mean(np.diff(ft)))
