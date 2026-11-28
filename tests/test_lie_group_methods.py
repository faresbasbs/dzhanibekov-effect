"""RKMK (preserves the group only) and LGVI (variational: preserves group and invariants)."""

import numpy as np
import pytest

from dzhanibekov import RigidBody, diagnostics, dzhanibekov_initial_state, lgvi, reference_solution, rkmk4
from dzhanibekov.rkmk import dexpinv_minus
from dzhanibekov.rotations import exp_so3, hat, vee

BODIES = [RigidBody((1.0, 2.0, 3.0)), RigidBody((1.0, 1.7, 2.2))]


def test_dexpinv_minus_inverts_the_derivative_of_exp():
    """R(t) = exp(hat(u + t v)): R^T dR/dt at t=0 is hat(dexp_{-u}(v)); dexp^{-1}_{-u} must undo it."""
    rng = np.random.default_rng(3)
    for _ in range(10):
        u, v = rng.normal(size=3), rng.normal(size=3)
        eps = 1e-6
        dR = (exp_so3(u + eps * v) - exp_so3(u - eps * v)) / (2 * eps)
        omega = vee(exp_so3(u).T @ dR)
        assert np.allclose(dexpinv_minus(u, omega), v, atol=1e-8)


@pytest.mark.parametrize("body", BODIES)
def test_rkmk_is_fourth_order(body):
    R0, m0 = dzhanibekov_initial_state(body, perturbation=0.05)
    ref = reference_solution(body, R0, m0, np.array([0.0, 1.0]))
    errs = [np.linalg.norm(rkmk4(body, R0, m0, 1.0 / n, n).R[-1] - ref.R[-1]) for n in (50, 100)]
    assert 13 < errs[0] / errs[1] < 19


def test_rkmk_preserves_group_but_not_invariants():
    body = BODIES[0]
    R0, m0 = dzhanibekov_initial_state(body)
    d = diagnostics(body, rkmk4(body, R0, m0, 0.05, 20000))
    assert d["orthogonality"].max() < 1e-12          # group structure: exact
    assert d["momentum_drift"].max() > 1e-6           # spatial angular momentum: drifts
    assert d["energy_error"][-1] > d["energy_error"][len(d["energy_error"]) // 10]  # energy: grows


@pytest.mark.parametrize("body", BODIES)
def test_lgvi_makes_the_discrete_action_stationary(body):
    """Discrete Hamilton principle for L_d(R_k, R_{k+1}) = tr((I - R_k^T R_{k+1}) J_d) / h."""
    h = 0.1
    Jd = np.diag(0.5 * body.inertia.sum() - body.inertia)
    R0, m0 = dzhanibekov_initial_state(body, perturbation=0.3)
    R = lgvi(body, R0, m0, h, 5).R

    def Ld(A, B):
        return np.trace((np.eye(3) - A.T @ B) @ Jd) / h

    eps = 1e-6
    for k in range(1, 4):
        def action(Rk):
            return Ld(R[k - 1], Rk) + Ld(Rk, R[k + 1])

        grad = [(action(R[k] @ exp_so3(eps * e)) - action(R[k] @ exp_so3(-eps * e))) / (2 * eps) for e in np.eye(3)]
        assert np.abs(grad).max() < 1e-7  # individual terms are O(10)


def test_hat_vee_roundtrip():
    v = np.array([1.0, -2.0, 0.5])
    assert np.allclose(vee(hat(v)), v)
