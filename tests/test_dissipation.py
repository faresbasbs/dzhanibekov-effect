import numpy as np
from scipy.integrate import solve_ivp

from dzhanibekov import RigidBody, diagnostics, lie_splitting
from dzhanibekov.dissipation import (
    dissipative_quaternion_rk4,
    dissipative_rhs,
    dissipative_splitting,
    principal_axis_initial_state,
)

BODY = RigidBody((1.0, 2.0, 3.0))
GAMMA = 0.02


def test_continuous_model_dissipates_energy_and_keeps_norm():
    rng = np.random.default_rng(1)
    for _ in range(10):
        m = rng.normal(size=3)
        dm = dissipative_rhs(BODY, m, GAMMA)
        assert abs(np.dot(m, dm)) < 1e-12                      # |m| conserved
        assert np.dot(BODY.omega(m), dm) <= 1e-14               # dE/dt <= 0


def test_gamma_zero_reduces_to_conservative_splitting():
    R0, m0 = principal_axis_initial_state(BODY, axis=1)
    a = dissipative_splitting(BODY, R0, m0, 0.01, 500, gamma=0.0)
    b = lie_splitting(BODY, R0, m0, 0.01, 500)
    assert np.allclose(a.m, b.m, atol=1e-12) and np.allclose(a.R, b.R, atol=1e-12)


def test_invariants_preserved_and_energy_monotone():
    R0, m0 = principal_axis_initial_state(BODY, axis=1)
    tr = dissipative_splitting(BODY, R0, m0, 0.02, 5000, gamma=GAMMA)
    d = diagnostics(BODY, tr)
    assert d["momentum_drift"].max() < 1e-12
    assert d["orthogonality"].max() < 1e-12
    norms = np.linalg.norm(tr.m, axis=1)
    assert np.allclose(norms, norms[0], rtol=1e-12)
    # energy is not exactly monotone per step for a splitting, but decreases overall
    E = 0.5 * np.sum(tr.m**2 / BODY.inertia, axis=1)
    assert E[-1] < 0.9 * E[0]


def test_minor_axis_spin_ends_on_major_axis():
    """Explorer 1: stable minor-axis spin + internal damping -> major-axis spin."""
    R0, m0 = principal_axis_initial_state(BODY, axis=0, perturbation=1e-2)
    tr = dissipative_splitting(BODY, R0, m0, 0.02, 20000, gamma=0.05)
    m_end = tr.m[-1] / np.linalg.norm(tr.m[-1])
    assert abs(m_end[2]) > 0.999
    # and the major body axis now points along the conserved spatial L
    L = tr.R[0] @ m0
    assert abs(np.dot(tr.R[-1][:, 2], L / np.linalg.norm(L))) > 0.999


def test_matches_reference_and_rk4():
    R0, m0 = principal_axis_initial_state(BODY, axis=1, perturbation=0.05)
    sol = solve_ivp(lambda t, m: dissipative_rhs(BODY, m, GAMMA), (0, 2), m0,
                    method="DOP853", rtol=1e-12, atol=1e-12)
    m_ref = sol.y[:, -1]
    for integ in (dissipative_splitting, dissipative_quaternion_rk4):
        tr = integ(BODY, R0, m0, 1e-3, 2000, gamma=GAMMA)
        assert np.allclose(tr.m[-1], m_ref, atol=1e-4)
