"""Internal dissipation: flips die out and the body settles onto its major axis.

Writes ``figures/dissipation.png`` and ``figures/dissipation_invariants.png``.

Usage:  python scripts/run_dissipation.py [--gamma 1e-3] [--dt 0.02] [--t-end 150]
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

from dzhanibekov import RigidBody, diagnostics  # noqa: E402
from dzhanibekov.dissipation import (  # noqa: E402
    dissipative_quaternion_rk4,
    dissipative_splitting,
    principal_axis_initial_state,
)

FIG = Path(__file__).resolve().parents[1] / "figures"
COLORS = ["tab:blue", "tab:orange", "tab:green"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--t-end", type=float, default=150.0,
                    help="duration of the intermediate-axis run; the slower minor-axis run is 10x longer")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)

    body = RigidBody((1.0, 2.0, 3.0))
    # (axis, duration): damping scales like |m|^2 * gamma, and the minor-axis spin is slow to leave
    scenarios = {
        "start near intermediate axis (flipping)": (1, args.t_end),
        "start near minor axis (Explorer 1)": (0, 10 * args.t_end),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharex="col")
    for col, (title, (axis, t_end)) in enumerate(scenarios.items()):
        R0, m0 = principal_axis_initial_state(body, axis, perturbation=1e-3)
        tr = dissipative_splitting(body, R0, m0, args.dt, int(round(t_end / args.dt)), args.gamma)
        mn = tr.m / np.linalg.norm(m0)
        for i in range(3):
            axes[0, col].plot(tr.t, mn[:, i], color=COLORS[i], lw=0.8, label=f"$m_{i + 1}/|m|$")
        axes[0, col].set_title(title)
        E = 0.5 * np.sum(tr.m**2 / body.inertia, axis=1)
        L2 = np.dot(m0, m0)
        axes[1, col].plot(tr.t, E, "k", lw=1)
        for k, I in enumerate(body.I):
            axes[1, col].axhline(L2 / (2 * I), color=COLORS[k], ls="--", lw=0.8,
                                 label=f"spin about axis {k + 1}: $|m|^2/2I_{k + 1}$")
        axes[1, col].set_xlabel("time")
        end = tr.m[-1] / np.linalg.norm(tr.m[-1])
        print(f"{title}: final m/|m| = {np.round(end, 6)}, energy {E[0]:.4f} -> {E[-1]:.4f}")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    axes[1, 0].set_ylabel("kinetic energy")
    axes[1, 0].legend(fontsize=8)
    fig.suptitle(f"Internal dissipation, $\\gamma$ = {args.gamma}: every spin ends on the major axis")
    fig.tight_layout()
    fig.savefig(FIG / "dissipation.png", dpi=150)

    # invariants: splitting vs RK4 at a coarse step
    R0, m0 = principal_axis_initial_state(body, 1, perturbation=1e-3)
    dt = 0.1
    nn = int(round(4 * args.t_end / dt))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for integ, label in [(dissipative_quaternion_rk4, "Quaternion + RK4"),
                         (dissipative_splitting, "Dissipative splitting")]:
        tr = integ(body, R0, m0, dt, nn, args.gamma)
        d = diagnostics(body, tr)
        norm_err = np.abs(np.linalg.norm(tr.m, axis=1) / np.linalg.norm(m0) - 1)
        axes[0].semilogy(tr.t, np.maximum(d["momentum_drift"], 1e-17), label=label)
        axes[1].semilogy(tr.t, np.maximum(norm_err, 1e-17), label=label)
        print(f"{label:24s} dt={dt}: max |dL|/|L| = {d['momentum_drift'].max():.2e}, "
              f"max ||m|-|m0||/|m0| = {norm_err.max():.2e}")
    axes[0].set_title(r"spatial angular momentum drift $|L-L_0|/|L_0|$")
    axes[1].set_title(r"Casimir drift $||m|-|m_0||/|m_0|$")
    for ax in axes:
        ax.set_xlabel("time")
        ax.legend()
    fig.suptitle(f"With damping, dt = {dt}: the splitting still conserves what physics conserves")
    fig.tight_layout()
    fig.savefig(FIG / "dissipation_invariants.png", dpi=150)
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
