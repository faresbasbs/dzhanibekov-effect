"""Simulation of the Dzhanibekov (tennis-racket) effect with structure-preserving integrators."""

from .analysis import attitude_error, diagnostics, flip_times, measured_period, reference_solution
from .integrators import METHODS, Trajectory, euler_angles_rk4, lie_splitting, lie_splitting4, quaternion_rk4
from .rattle import lgvi, rattle
from .rkmk import rkmk4
from .rigid_body import RigidBody, dzhanibekov_initial_state

__all__ = [
    "RigidBody",
    "dzhanibekov_initial_state",
    "Trajectory",
    "euler_angles_rk4",
    "quaternion_rk4",
    "lie_splitting",
    "lie_splitting4",
    "rattle",
    "lgvi",
    "rkmk4",
    "METHODS",
    "diagnostics",
    "reference_solution",
    "attitude_error",
    "flip_times",
    "measured_period",
]
