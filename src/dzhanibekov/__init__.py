"""Simulation of the Dzhanibekov (tennis-racket) effect with structure-preserving integrators."""

from .analysis import diagnostics, flip_times, measured_period
from .integrators import METHODS, Trajectory, euler_angles_rk4, lie_splitting, quaternion_rk4
from .rigid_body import RigidBody, dzhanibekov_initial_state

__all__ = [
    "RigidBody",
    "dzhanibekov_initial_state",
    "Trajectory",
    "euler_angles_rk4",
    "quaternion_rk4",
    "lie_splitting",
    "METHODS",
    "diagnostics",
    "flip_times",
    "measured_period",
]
