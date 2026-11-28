"""Work-precision diagram: accuracy against computing cost.

For each method and a range of step sizes, integrate for a fixed time and record
* the attitude error at the end, against a tight-tolerance DOP853 reference, and
* the CPU time of the run.

Two time spans are used: a short one (one flip period), where order of accuracy dominates,
and a long one (about 60 periods), where the energy error matters more. All methods are
implemented in plain Python/NumPy, so CPU times are comparable between them, but not with
compiled code.

Writes ``figures/work_precision.png``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dzhanibekov import METHODS, RigidBody, diagnostics, dzhanibekov_initial_state, reference_solution  # noqa: E402
from dzhanibekov.rattle import RattleConvergenceError  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "figures"
LABELS = {
    "euler": "Euler angles + RK4",
    "quat": "Quaternion + RK4 (renormalised)",
    "rkmk": "RKMK4 on SO(3)",
    "lie": "Lie-Poisson splitting (2nd order)",
    "lie4": "Lie-Poisson splitting (4th order)",
    "rattle": "LGVI (= RATTLE, 2nd order)",
}
MARKERS = dict(zip(LABELS, "osPD^v"))


def run(body, R0, m0, method, dt, t_end):
    """Returns (trajectory, cpu seconds), or (None, nan) if the method cannot take this step size."""
    n = int(round(t_end / dt))
    t0 = time.perf_counter()
    try:
        tr = METHODS[method](body, R0, m0, dt, n)
    except RattleConvergenceError:
        return None, np.nan
    return tr, time.perf_counter() - t0


def main():
    FIG.mkdir(exist_ok=True)
    body = RigidBody((1.0, 2.0, 3.0))
    # a larger perturbation keeps the orbit away from the separatrix, so the reference
    # solution is accurate to ~1e-11 and the comparison is not dominated by chaos-like
    # error amplification
    R0, m0 = dzhanibekov_initial_state(body, perturbation=0.05)
    T = body.flip_period(m0)
    dts = 0.2 / 2.0 ** np.arange(0, 7)  # 0.2 ... 0.003

    spans = [("short run: 1 period", T), ("long run: 60 periods", 60 * T)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for col, (title, t_end) in enumerate(spans):
        ax = axes[col]
        print(f"\n{title} (T = {T:.4f})")
        for k, label in LABELS.items():
            errs, cpu = [], []
            for dt in dts:
                if col == 1 and dt < 0.0125:   # keep the long run affordable
                    continue
                tr, c = run(body, R0, m0, k, dt, t_end)
                if tr is None:
                    errs.append(np.nan)
                    cpu.append(np.nan)
                    continue
                ref = reference_solution(body, R0, m0, np.array([0.0, tr.t[-1]]))
                e = np.linalg.norm(tr.R[-1] - ref.R[-1])
                errs.append(e if np.isfinite(e) else np.nan)
                cpu.append(c)
            ax.loglog(cpu, errs, marker=MARKERS[k], label=label)
            print(f"  {label:34s} " + "  ".join("  fail " if np.isnan(e) else f"{e:.1e}" for e in errs))
        ax.set_xlabel("CPU time (s)")
        ax.set_ylabel(r"final attitude error $\|R-R_{ref}\|_F$")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)

    # energy error vs CPU time on the long run
    ax = axes[2]
    for k, label in LABELS.items():
        errs, cpu = [], []
        for dt in dts[:4]:
            tr, c = run(body, R0, m0, k, dt, 60 * T)
            errs.append(np.nan if tr is None else np.nanmax(diagnostics(body, tr)["energy_error"]))
            cpu.append(c)
        ax.loglog(cpu, np.maximum(errs, 1e-16), marker=MARKERS[k], label=label)
    ax.set_xlabel("CPU time (s)")
    ax.set_ylabel(r"max relative energy error")
    ax.set_title("long run: energy")
    ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Work-precision: lower-left is better")
    fig.tight_layout()
    fig.savefig(FIG / "work_precision.png", dpi=150)
    print(f"\nFigure written to {FIG / 'work_precision.png'}")


if __name__ == "__main__":
    main()
