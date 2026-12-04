"""Snapshots of the simulated body during one flip, for print (the GIF cannot go in a PDF).

Writes ``figures/filmstrip.png``: a T-handle spinning about its intermediate axis (orange shaft),
shown at equally spaced times across the first flip, with the conserved angular momentum L dashed.

Usage:  python scripts/filmstrip.py [--frames 8]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dzhanibekov import RigidBody, dzhanibekov_initial_state, flip_times, lie_splitting  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=8)
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)

    body = RigidBody((1.0, 2.0, 3.0))
    R0, m0 = dzhanibekov_initial_state(body, spin=2 * np.pi, perturbation=1e-3)
    dt = 1e-3
    T = body.flip_period(m0)
    traj = lie_splitting(body, R0, m0, dt, int(T / dt))
    t_flip = flip_times(traj, axis=1)[0]
    # frames centred on the first flip, spanning a quarter period either side
    times = np.linspace(t_flip - 0.22 * T, t_flip + 0.22 * T, args.frames)

    shaft = np.array([[0, -1.0, 0], [0, 1.0, 0]])          # intermediate axis (body 2-axis)
    bar = np.array([[-0.6, 1.0, 0], [0.6, 1.0, 0]])         # crossbar along the minor axis
    L = R0 @ m0
    L = 1.3 * L / np.linalg.norm(L)

    fig = plt.figure(figsize=(1.6 * args.frames, 2.1))
    for j, t in enumerate(times):
        R = traj.R[int(round(t / dt))]
        ax = fig.add_subplot(1, args.frames, j + 1, projection="3d")
        ax.plot([0, L[0]], [0, L[1]], [0, L[2]], "k--", lw=0.8)
        for seg, color, w in [(shaft, "tab:orange", 5), (bar, "tab:blue", 5)]:
            p = seg @ R.T
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color, lw=w, solid_capstyle="round")
        tip = R @ np.array([0, 1.0, 0])                      # handle end carrying the crossbar
        ax.scatter(*tip, color="tab:blue", s=12)
        for s in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            s(-1.1, 1.1)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=15, azim=-60)
        ax.set_axis_off()
        up = tip @ (L / np.linalg.norm(L))
        ax.set_title(f"t = {t:.2f}\n" + ("bar up" if up > 0.3 else "bar down" if up < -0.3 else "flipping"),
                     fontsize=12, pad=-6)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.0)
    fig.savefig(FIG / "filmstrip.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"First flip at t = {t_flip:.3f} (period T = {T:.4f}); wrote {FIG / 'filmstrip.png'}")


if __name__ == "__main__":
    main()
