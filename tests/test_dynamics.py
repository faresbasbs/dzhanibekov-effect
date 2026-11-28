import numpy as np
import pytest
from scipy.integrate import solve_ivp

from dzhanibekov import (
    RigidBody,
    diagnostics,
    dzhanibekov_initial_state,
    euler_angles_rk4,
    lie_splitting,
    lie_splitting4,
    measured_period,
    quaternion_rk4,
    rattle,
    rkmk4,
)

BODY = RigidBody((1.0, 2.0, 3.0))
INTEGRATORS = [euler_angles_rk4, quaternion_rk4, lie_splitting, lie_splitting4, rattle, rkmk4]


def reference_m(m0, t_end):
    sol = solve_ivp(lambda t, m: BODY.dm_dt(m), (0, t_end), m0, method="DOP853", rtol=1e-12, atol=1e-12)
    return sol.y[:, -1]


def test_intermediate_axis_is_the_only_unstable_one():
    for axis in range(3):
        growth = np.max(BODY.stability_eigenvalues(axis, spin=1.0).real)
        if axis == 1:
            assert growth > 0.1
        else:
            assert abs(growth) < 1e-12


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_matches_reference_solution(integrator):
    R0, m0 = dzhanibekov_initial_state(BODY, perturbation=0.05)
    traj = integrator(BODY, R0, m0, dt=1e-3, n_steps=2000)
    # RATTLE has the largest error constant of the second-order methods (~1.2e-4 here)
    assert np.allclose(traj.m[-1], reference_m(m0, 2.0), atol=5e-4)


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_second_order_or_better(integrator):
    R0, m0 = dzhanibekov_initial_state(BODY, perturbation=0.05)
    m_ref = reference_m(m0, 1.0)
    errs = [np.linalg.norm(integrator(BODY, R0, m0, dt=1.0 / n, n_steps=n).m[-1] - m_ref) for n in (100, 200)]
    assert errs[0] / errs[1] > 3.5  # >= 2nd order => ratio ~ 4 (RK4 => ~16)


def test_lie_splitting_preserves_structure_exactly():
    R0, m0 = dzhanibekov_initial_state(BODY)
    traj = lie_splitting(BODY, R0, m0, dt=0.01, n_steps=20000)
    d = diagnostics(BODY, traj)
    assert d["orthogonality"].max() < 1e-12
    assert d["momentum_drift"].max() < 1e-12
    assert d["energy_error"].max() < 1e-3  # bounded, not exact


def test_flip_period_matches_elliptic_formula():
    R0, m0 = dzhanibekov_initial_state(BODY, perturbation=0.01)
    T_exact = BODY.flip_period(m0)
    traj = lie_splitting(BODY, R0, m0, dt=1e-3, n_steps=int(4 * T_exact / 1e-3))
    T_num = measured_period(traj, axis=BODY.intermediate_axis())
    assert abs(T_num - T_exact) / T_exact < 1e-3
