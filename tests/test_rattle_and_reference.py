import numpy as np
import pytest

from dzhanibekov import (
    METHODS,
    RigidBody,
    attitude_error,
    diagnostics,
    dzhanibekov_initial_state,
    rattle,
    reference_solution,
)
from dzhanibekov.rattle import _solve_dmv
from dzhanibekov.rotations import exp_so3, hat, vee

# (1, 2, 3) is a flat plate (I3 = I1 + I2, so d3 = 0); also test a genuinely 3D body
BODIES = [RigidBody((1.0, 2.0, 3.0)), RigidBody((1.0, 1.7, 2.2))]


def test_exp_and_vee():
    xi = np.array([0.3, -0.2, 0.5])
    R = exp_so3(xi)
    assert np.allclose(R.T @ R, np.eye(3))
    assert np.allclose(vee(hat(xi)), xi)
    assert np.allclose(R @ xi, xi)  # rotation axis is fixed


@pytest.mark.parametrize("body", BODIES)
def test_dmv_equation_is_solved(body):
    D = np.diag(0.5 * body.inertia.sum() - body.inertia)
    rhs = np.array([0.05, 0.2, -0.03])
    xi, _ = _solve_dmv(D, rhs, rhs / body.inertia)
    Y = exp_so3(xi)
    assert np.allclose(vee(Y @ D - D @ Y.T), rhs, atol=1e-14)


@pytest.mark.parametrize("body", BODIES)
def test_rattle_structure(body):
    R0, m0 = dzhanibekov_initial_state(body)
    d = diagnostics(body, rattle(body, R0, m0, 0.05, 4000))
    assert d["orthogonality"].max() < 1e-12
    assert d["momentum_drift"].max() < 1e-12
    assert d["energy_error"].max() < 1e-10


@pytest.mark.parametrize("body", BODIES)
def test_rattle_second_order_in_attitude(body):
    R0, m0 = dzhanibekov_initial_state(body, perturbation=0.05)
    ref = reference_solution(body, R0, m0, np.array([0.0, 1.0]))
    errs = [np.linalg.norm(rattle(body, R0, m0, 1.0 / n, n).R[-1] - ref.R[-1]) for n in (100, 200)]
    assert 3.5 < errs[0] / errs[1] < 4.5


def test_reference_solution_is_accurate():
    body = BODIES[0]
    R0, m0 = dzhanibekov_initial_state(body)
    t = np.linspace(0, 20, 201)
    ref = reference_solution(body, R0, m0, t)
    d = diagnostics(body, ref)
    assert d["energy_error"].max() < 1e-11
    assert d["orthogonality"].max() < 1e-11
    # 4th-order splitting with a tiny step agrees with it. Near the separatrix errors are
    # amplified by the instability (Lyapunov exponent ~3.6), so ~1e-7 is the best either can do.
    fine = METHODS["lie4"](body, R0, m0, 0.0005, 40000)
    assert attitude_error(fine, reference_solution(body, R0, m0, fine.t))[-1] < 1e-6
