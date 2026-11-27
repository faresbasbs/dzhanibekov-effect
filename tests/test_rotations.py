import numpy as np

from dzhanibekov.rotations import (
    euler_zxz_to_matrix,
    hat,
    matrix_to_euler_zxz,
    matrix_to_quat,
    quat_to_matrix,
    rotation_aligning,
)

rng = np.random.default_rng(0)


def random_rotation():
    q = rng.normal(size=4)
    return quat_to_matrix(q / np.linalg.norm(q))


def test_hat_is_cross_product():
    v, u = rng.normal(size=3), rng.normal(size=3)
    assert np.allclose(hat(v) @ u, np.cross(v, u))


def test_quaternion_round_trip():
    for _ in range(20):
        R = random_rotation()
        assert np.allclose(quat_to_matrix(matrix_to_quat(R)), R)


def test_euler_round_trip():
    for _ in range(20):
        R = random_rotation()
        assert np.allclose(euler_zxz_to_matrix(*matrix_to_euler_zxz(R)), R)


def test_rotation_aligning():
    for _ in range(20):
        a, b = rng.normal(size=3), rng.normal(size=3)
        R = rotation_aligning(a, b)
        assert np.allclose(R.T @ R, np.eye(3))
        assert np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(R @ (a / np.linalg.norm(a)), b / np.linalg.norm(b))
    a = np.array([1.0, 2.0, 3.0])
    assert np.allclose(rotation_aligning(a, -a) @ a, -a)
