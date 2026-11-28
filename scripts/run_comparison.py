"""Compare the integrators on a long Dzhanibekov run and write figures to ``figures/``.

Usage:  python scripts/run_comparison.py [--dt 0.05] [--t-end 5000]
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

from dzhanibekov import METHODS, RigidBody, diagnostics, dzhanibekov_initial_state, measured_period  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
LABELS = {
    "quat_raw": "Quaternion + RK4 (no renormalisation)",
    "euler": "Euler angles + RK4",
    "quat": "Quaternion + RK4 (renormalised)",
    "rkmk": "RKMK4 on SO(3)",
    "lie": "Lie-Poisson splitting (2nd order)",
    "lie4": "Lie-Poisson splitting (4th order)",
    "rattle": "LGVI (= RATTLE / DMV)",
}

# What each method preserves (Prof. Michels: separate the group structure from the physical invariants)
CLASSES = {
    "neither": ["quat_raw"],
    "group only": ["euler", "quat", "rkmk"],
    "group + invariants": ["lie", "lie4", "rattle"],
}
CLASS_OF = {k: c for c, ks in CLASSES.items() for k in ks}
STYLE = {
    "quat_raw": ("tab:red", "-", "X"),
    "euler": ("tab:blue", "-", "o"),
    "quat": ("tab:cyan", "--", "s"),
    "rkmk": ("navy", ":", "P"),
    "lie": ("tab:green", "-", "D"),
    "lie4": ("darkgreen", "--", "^"),
    "rattle": ("olive", ":", "v"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--t-end", type=float, default=5000.0)
    ap.add_argument("--perturbation", type=float, default=1e-3)
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)

    body = RigidBody((1.0, 2.0, 3.0))
    R0, m0 = dzhanibekov_initial_state(body, spin=2 * np.pi, perturbation=args.perturbation)
    axis = body.intermediate_axis()
    n = int(round(args.t_end / args.dt))

    eig = body.stability_eigenvalues(axis, 2 * np.pi)
    T_exact = body.flip_period(m0)
    print(f"Inertia {body.I}, spin 2*pi about axis {axis + 1}, perturbation {args.perturbation}")
    print(f"Linearised eigenvalues about intermediate axis: {np.round(eig, 4)}")
    print(f"Exact period (elliptic): {T_exact:.6f}   dt={args.dt}, steps={n}\n")

    trajs = {k: METHODS[k](body, R0, m0, args.dt, n) for k in LABELS}

    print(f"{'method':42s} {'max |dE|/E':>11s} {'max |dL|/|L|':>13s} {'max ||RtR-I||':>14s} {'period err':>11s}")
    diags = {}
    for k, tr in trajs.items():
        d = diagnostics(body, tr)
        diags[k] = d
        T = measured_period(tr, axis)
        print(f"{LABELS[k]:42s} {np.nanmax(d['energy_error']):11.2e} {np.nanmax(d['momentum_drift']):13.2e} "
              f"{np.nanmax(d['orthogonality']):14.2e} {abs(T - T_exact) / T_exact:11.2e}")

    t = trajs["lie"].t

    # 1. the flips themselves
    fig, ax = plt.subplots(figsize=(9, 3.5))
    m = trajs["lie"].m
    for i, c in enumerate(["tab:blue", "tab:orange", "tab:green"]):
        ax.plot(t, m[:, i] / np.linalg.norm(m0), color=c, lw=1, label=f"$m_{i + 1}/|m|$")
    ax.set_xlim(0, min(args.t_end, 4 * T_exact))
    ax.set_xlabel("time")
    ax.set_title(f"Dzhanibekov flips (Lie splitting), exact period T = {T_exact:.3f}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "flips.png", dpi=150)

    # 2. conservation diagnostics
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for key, title in zip(["energy_error", "momentum_drift", "orthogonality"],
                          ["relative energy error", r"spatial angular momentum drift $|L-L_0|/|L_0|$",
                           r"orthogonality error $\|R^TR-I\|_F$"]):
        ax = axes[["energy_error", "momentum_drift", "orthogonality"].index(key)]
        for k, d in diags.items():
            env = np.fmax.accumulate(np.nan_to_num(d[key], nan=np.inf))  # running max = error envelope
            color, ls, _ = STYLE[k]
            ax.semilogy(t, np.maximum(env, 1e-17), lw=1.5, color=color, ls=ls,
                        label=f"{LABELS[k]}  [{CLASS_OF[k]}]")
        ax.set_title(title + " (running max)")
        ax.set_ylim(1e-17, None)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[-1].set_xlabel("time")
    fig.tight_layout()
    fig.savefig(FIG / "conservation.png", dpi=150)

    # 3. period error vs step size
    dts = np.array([0.04, 0.02, 0.01, 0.005])
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in ["euler", "quat", "rkmk", "lie", "lie4", "rattle"]:
        errs = []
        for h in dts:
            tr = METHODS[k](body, R0, m0, h, int(round(6 * T_exact / h)))
            errs.append(abs(measured_period(tr, axis) - T_exact) / T_exact)
        color, ls, mk = STYLE[k]
        ax.loglog(dts, errs, marker=mk, color=color, ls=ls, label=LABELS[k])
    ax.set_xlabel("time step")
    ax.set_ylabel("relative period error")
    ax.set_title("Flip period accuracy")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "period_convergence.png", dpi=150)

    # 4. structure map: group structure (x) against physical invariants (y)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    early = len(t) // 10  # index of t_end / 10
    for k, d in diags.items():
        color, _, mk = STYLE[k]
        x = max(np.nanmax(d["orthogonality"]), 1e-17)
        label = f"{LABELS[k]}  [{CLASS_OF[k]}]"
        # left: angular momentum, an exact invariant
        axes[0].loglog([x], [max(np.nanmax(d["momentum_drift"]), 1e-17)], marker=mk, ms=10, color=color,
                       ls="none", label=label)
        # right: energy error at t_end/10 (hollow) and t_end (filled): a long segment = still growing
        e_early = max(np.nanmax(d["energy_error"][: early + 1]), 1e-17)
        e_late = max(np.nanmax(d["energy_error"]), 1e-17)
        axes[1].loglog([x, x], [e_early, e_late], color=color, lw=2)
        axes[1].loglog([x], [e_early], marker=mk, ms=10, mfc="white", color=color, ls="none")
        axes[1].loglog([x], [e_late], marker=mk, ms=10, color=color, ls="none", label=label)
    for ax in axes:
        ax.axvline(1e-10, color="grey", lw=0.8, ls="--")
        ax.set_xlim(1e-17, 1)
        ax.set_ylim(1e-15, 1)
        ax.set_xlabel(r"Lie group structure: max $\|R^TR-I\|_F$")
    axes[0].axhline(1e-10, color="grey", lw=0.8, ls="--")
    axes[0].set_ylabel(r"max spatial angular momentum drift $|L-L_0|/|L_0|$")
    axes[0].text(3e-17, 3e-1, "group kept,\nmomentum lost", fontsize=8, va="top", color="grey")
    axes[0].text(3e-17, 3e-15, "group and\nmomentum kept", fontsize=8, va="bottom", color="grey")
    axes[0].text(3e-1, 3e-1, "neither", fontsize=8, va="top", ha="right", color="grey")
    axes[1].set_ylabel(r"max relative energy error $|E-E_0|/E_0$")
    axes[1].text(3e-17, 3e-15, "hollow: max up to $t_{end}/10$\nfilled: max up to $t_{end}$\n"
                 "long segment = error still growing", fontsize=8, va="bottom", color="grey")
    axes[1].legend(fontsize=7, loc="center right")
    axes[0].set_title("Group structure vs. angular momentum")
    axes[1].set_title("Group structure vs. energy (growth from $t_{end}/10$ to $t_{end}$)")
    fig.suptitle(f"What each method preserves over t = {args.t_end:g} (dt = {args.dt})")
    fig.tight_layout()
    fig.savefig(FIG / "structure_map.png", dpi=150)
    print(f"\nFigures written to {FIG}")


if __name__ == "__main__":
    main()
