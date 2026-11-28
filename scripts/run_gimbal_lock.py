"""Gimbal lock: the same motion, two orientations of the space frame.

The physics does not depend on how we orient the space frame, but ZXZ Euler angles do:
they are singular whenever the body 3-axis is parallel to the space z-axis (theta = 0 or pi),
where d(phi)/dt and d(psi)/dt blow up like 1/sin(theta).

* "safe" frame: L along +z. The body spins about its 2-axis, so the 3-axis stays far from z.
* "gimbal" frame: L along +x. The 3-axis now sweeps through the y-z plane and passes
  (almost) through +z and -z twice per revolution.

Quaternions and the Lie-group methods have no singularity and do not care.
Writes ``figures/gimbal_lock.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dzhanibekov import METHODS, RigidBody, attitude_error, reference_solution  # noqa: E402
from dzhanibekov.rotations import axis_rotation, rotation_aligning  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
LABELS = {
    "euler": "Euler angles + RK4",
    "quat": "Quaternion + RK4 (renormalised)",
    "rkmk": "RKMK4 on SO(3)",
    "lie": "Lie-Poisson splitting",
    "rattle": "LGVI (= RATTLE)",
}


def initial_state(body, L_direction, perturbation=1e-3, spin=2 * np.pi):
    omega0 = np.full(3, perturbation * spin)
    omega0[1] = spin
    m0 = body.inertia * omega0
    R_align = rotation_aligning(m0, L_direction)
    # turn the body 45 degrees about L so that we do not *start* exactly at a singularity
    axis = int(np.argmax(np.abs(L_direction)))
    return axis_rotation(axis, np.pi / 4) @ R_align, m0


def main():
    FIG.mkdir(exist_ok=True)
    body = RigidBody((1.0, 2.0, 3.0))
    dt, t_end = 0.01, 20.0
    n = int(round(t_end / dt))

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    for col, (name, L_dir) in enumerate([("safe frame: L along z", [0, 0, 1.0]),
                                         ("gimbal frame: L along x", [1.0, 0, 0])]):
        R0, m0 = initial_state(body, np.array(L_dir))
        ref = reference_solution(body, R0, m0, dt * np.arange(n + 1))
        theta = np.degrees(np.arccos(np.clip(ref.R[:, 2, 2], -1, 1)))
        axes[0, col].plot(ref.t, np.minimum(theta, 180 - theta), "k", lw=1)
        axes[0, col].set_ylabel(r"distance to gimbal lock (deg)")
        axes[0, col].set_title(name)
        axes[0, col].set_ylim(0, 95)
        print(f"{name}: closest approach to gimbal lock = {np.minimum(theta, 180 - theta).min():.3f} deg")
        for k, label in LABELS.items():
            tr = METHODS[k](body, R0, m0, dt, n)
            err = attitude_error(tr, ref)
            err = np.where(np.isfinite(err), err, np.inf)
            axes[1, col].semilogy(tr.t, np.maximum(err, 1e-16), lw=1, label=label)
            print(f"   {label:34s} final attitude error {err[-1]:.2e}")
        axes[1, col].set_ylabel(r"attitude error $\|R-R_{ref}\|_F$")
        axes[1, col].set_xlabel("time")
        axes[1, col].set_ylim(1e-12, 10)
    axes[1, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Same physics, rotated coordinates: Euler angles break near gimbal lock (dt = {dt})")
    fig.tight_layout()
    fig.savefig(FIG / "gimbal_lock.png", dpi=150)
    print(f"Figure written to {FIG / 'gimbal_lock.png'}")


if __name__ == "__main__":
    main()
