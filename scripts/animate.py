"""3D animation of a tumbling T-handle (Lie splitting). Writes ``figures/tumbling.gif``.

Usage:  python scripts/animate.py [--t-end 12] [--fps 25]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dzhanibekov import RigidBody, dzhanibekov_initial_state, lie_splitting  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-end", type=float, default=12.0)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)

    body = RigidBody((1.0, 2.0, 3.0))
    R0, m0 = dzhanibekov_initial_state(body, spin=2 * np.pi, perturbation=1e-3)
    dt = 1e-3
    traj = lie_splitting(body, R0, m0, dt, int(args.t_end / dt))
    stride = max(1, int(round(1.0 / (args.fps * dt)))) * 2  # slow motion x0.5
    frames = range(0, len(traj.t), stride)

    # T-handle in body coordinates: shaft along axis 2 (intermediate), bar along axis 1
    shaft = np.array([[0, -1.0, 0], [0, 1.0, 0]])
    bar = np.array([[-0.6, 1.0, 0], [0.6, 1.0, 0]])

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    lines = [ax.plot([], [], [], lw=w, color=c)[0] for w, c in [(6, "tab:orange"), (6, "tab:blue")]]
    L = R0 @ m0
    L = 1.4 * L / np.linalg.norm(L)
    ax.plot([0, L[0]], [0, L[1]], [0, L[2]], "k--", lw=1)
    ax.text(*L, "L", fontsize=10)
    for s in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        s(-1.3, 1.3)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    title = ax.set_title("")

    def update(i):
        R = traj.R[i]
        for line, seg in zip(lines, (shaft, bar)):
            p = seg @ R.T
            line.set_data(p[:, 0], p[:, 1])
            line.set_3d_properties(p[:, 2])
        title.set_text(f"t = {traj.t[i]:5.2f}")
        return lines

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(FIG / "tumbling.gif", writer=PillowWriter(fps=args.fps))
    print(f"Wrote {FIG / 'tumbling.gif'}")


if __name__ == "__main__":
    main()
