# The Dzhanibekov effect and structure-preserving rigid-body integration

Final project for **KAUST AMCS 255 – Advanced Computational Physics**.

A rigid body spinning about its **intermediate** principal axis is unstable: it periodically flips
by 180° (the "tennis-racket" or Dzhanibekov effect). This project

1. derives the instability with Lyapunov's first method (linearised Euler equations),
2. simulates the flipping with several integrators, and
3. compares how well they preserve the structure of the problem over long times:
   energy, the spatial angular momentum vector, and the orthogonality of the attitude matrix,
   as well as the accuracy of the flip period against the exact elliptic-function result.

![tumbling T-handle](figures/tumbling.gif)

![one flip, snapshot by snapshot](figures/filmstrip.png)

## Model

Attitude `R ∈ SO(3)` (body → space) and body angular momentum `m = I ω`:

```
dm/dt = m × ω,      ω = I⁻¹ m          (Euler's equations)
dR/dt = R ω̂                             (attitude kinematics)
```

Invariants: energy `E = ½ m·I⁻¹m`, the Casimir `|m|²`, and the spatial angular momentum `L = R m`.

Linearising about a steady spin `ω = Ω e₂` with `I₁ < I₂ < I₃` gives eigenvalues
`±Ω √((I₂−I₁)(I₃−I₂)/(I₁I₃))`, one positive, so the intermediate axis is unstable
(for `I = (1,2,3)`, `Ω = 2π`: `λ = ±3.63`).
The exact period of the flipping is `T = 4K(k)/ν` (Jacobi elliptic solution, Landau & Lifshitz §37),
implemented in `RigidBody.flip_period`.

![flips](figures/flips.png)

## Integrators

| key        | method                                   | stays on SO(3)       | conserves `L` | energy error  |
|------------|------------------------------------------|----------------------|---------------|---------------|
| `euler`    | ZXZ Euler angles + RK4                   | yes (by construction), but singular at gimbal lock | no | drifts |
| `quat_raw` | quaternion + RK4                         | no, `|q|` drifts     | no            | drifts        |
| `quat`     | quaternion + RK4, renormalised each step | yes (projection)     | no            | drifts        |
| `lie`      | symmetric splitting `H = Σ mᵢ²/2Iᵢ`, each piece solved exactly as a rotation about a body axis (2nd order) | yes, to round-off | **exactly** | bounded |
| `lie4`     | Yoshida 4th-order composition of `lie`   | yes, to round-off    | **exactly**   | bounded       |
| `rkmk`     | Runge–Kutta–Munthe-Kaas (RK4 lifted to SO(3) via `exp` and `dexp⁻¹`) | yes, to round-off | no | drifts |
| `lgvi` / `rattle` | Lie group variational integrator = RATTLE for `RᵀR = I` = discrete Moser–Veselov (2nd order, implicit) | yes, to round-off | **exactly** | round-off (observed) |

The splitting methods are symplectic Lie-group integrators (McLachlan 1993; Touma & Wisdom 1994).
The LGVI (Lee, Leok & McClamroch 2005) comes from the discrete Lagrangian
`L_d = tr((I − R_kᵀR_{k+1}) J_d)/h`. The same map is RATTLE for the rigid body as a constrained
system, and it is also the discrete Moser–Veselov algorithm. Each step solves `F J_d − J_d Fᵀ = h m̂ₙ`
for a rotation `F` by Newton's method (`src/dzhanibekov/rattle.py`). A test checks the discrete
Hamilton principle directly: along computed trajectories the discrete action is stationary.

### Two kinds of structure

Preserving the **Lie group structure** (`R` stays a rotation) is a different property from preserving
the **physical invariants** (energy, angular momentum):

| what is preserved          | methods |
|----------------------------|---------|
| neither                    | quaternion + RK4 without renormalisation |
| group structure only       | Euler angles + RK4 (local coordinates), quaternion + RK4 with projection, **RKMK** (intrinsic Lie group method) |
| group structure + invariants | Lie–Poisson splitting (2nd/4th order), **LGVI** |

![structure map](figures/structure_map.png)

All three "group only" methods have *identical* energy errors. For the free rigid body the energy
depends only on `m`, which they all advance with the same RK4 step, so keeping `R` on SO(3) cannot
improve the energy at all. Their errors grow throughout the run, while those of the symplectic methods stay bounded.

## Results (I = (1,2,3), Ω = 2π, perturbation 10⁻³, dt = 0.05, t = 5000 ≈ 570 periods)

| method                          | max ΔE/E | max ΔL/L | max ‖RᵀR−I‖ | period error |
|---------------------------------|---------:|---------:|------------:|-------------:|
| Euler angles + RK4              | 7.3e-03  | 3.6e-03  | 7e-16       | 2.9e-04      |
| Quaternion + RK4 (raw)          | 7.3e-03  | 3.2e-02  | 9.7e-02     | 2.9e-04      |
| Quaternion + RK4 (renormalised) | 7.3e-03  | 3.6e-03  | 2e-15       | 2.9e-04      |
| RKMK4                           | 7.3e-03  | 3.6e-03  | 7e-14       | 2.9e-04      |
| Lie splitting (2nd order)       | 6.7e-04  | 9e-14    | 1e-13       | 4.8e-03      |
| Lie splitting (4th order)       | 7.6e-05  | 2e-13    | 3e-13       | 4.2e-04      |
| LGVI (= RATTLE)                 | 3e-12    | 4e-14    | 7e-14       | 2.8e-02      |

Take-aways so far:

* On **short** runs RK4 (4th order) is more accurate than the 2nd-order splitting.
  Its energy and momentum errors, however, **grow** with time, while the splitting's stay bounded,
  so over long runs the structure-preserving methods win, even at lower order.
* The splitting conserves the angular momentum vector to machine precision, which RK4 cannot do.
* Without renormalisation the quaternion drifts off the unit sphere and the attitude stops being a rotation.
* The flip period is a *phase* quantity: symplectic methods do not get it exactly right, and here
  the 4th-order splitting and RK4 are comparable.
* The LGVI (= RATTLE) conserves energy, `L` and orthogonality to round-off, yet has by far the largest period
  (phase) error. Conserving every invariant does not make a method accurate: it keeps the solution on
  the right orbit but lets it move along that orbit at the wrong speed.

![conservation](figures/conservation.png)
![period convergence](figures/period_convergence.png)

## Gimbal lock

The physics cannot depend on how the space frame is oriented, but ZXZ Euler angles do. Their
equations contain `1/sin θ` and blow up when the body 3-axis is parallel to the space z-axis.
`scripts/run_gimbal_lock.py` runs the *same* motion twice: once with `L` along z (the body never comes
closer than 30° to the singularity) and once with `L` along x (it passes within 0.5° several times
per revolution). Quaternions, RKMK and the symplectic Lie-group methods give identical errors in both frames. Euler
angles + RK4 take an error jump at every close pass and end up with an O(1) attitude error.

![gimbal lock](figures/gimbal_lock.png)

## Work-precision

`scripts/run_work_precision.py` plots the final attitude error against CPU time (all methods are
plain Python/NumPy, so the times are comparable to each other).

* **Short runs (1 period):** order of accuracy decides. The RK4 variants, RKMK4 and the 4th-order
  splitting all lie on the same line, and the 2nd-order splitting is the cheapest only at low accuracy.
* **Long runs (60 periods):** the 4th-order splitting is the most efficient, because it combines high
  order with bounded energy error.
* **The LGVI** is the most expensive (a Newton solve every step) and the least accurate in phase, but has
  the best energy conservation. Its implicit equation also has no solution for large steps
  (`h|ω| ≳ 1.3` rad per step here).

![work precision](figures/work_precision.png)

## Extension: internal dissipation (the Explorer 1 effect)

Internal friction (flexible antennas, fuel sloshing) removes kinetic energy but cannot change the total
angular momentum. A model with exactly these properties is "double bracket" damping:

```
dm/dt = m × ω + γ m × (m × ω)
dR/dt = R (ω + γ m × ω)^
```

* `|m|` and the spatial angular momentum `L = R m` are conserved exactly.
* `dE/dt = −γ |m × ω|² ≤ 0`, so energy decreases until `m ∥ ω`. At fixed `|m|` the lowest energy,
  `|m|²/2I₃`, belongs to the **major** axis, so every spin ends up about the major axis.
* Starting near the intermediate axis, the flips die out: once the energy drops below the
  separatrix level `|m|²/2I₂`, the body can no longer flip and only wobbles about the major axis.
* Starting near the **minor** axis, which is stable without damping, the body eventually tumbles and
  goes over to the major axis. This is what happened to the Explorer 1 satellite in 1958.

Numerically (`src/dzhanibekov/dissipation.py`) the damping part is solved as a rotation with an
explicit-midpoint frozen axis and combined with the conservative splitting by Strang splitting
(2nd order). Because every sub-step is a rotation, `|m|`, `L` and `RᵀR = I` stay exact to round-off
at any step size. RK4 on the same model drifts by about 10⁻³ at `dt = 0.1`.

![dissipation](figures/dissipation.png)
![dissipation invariants](figures/dissipation_invariants.png)

## Usage

```bash
pip install -e ".[dev]"
python -m pytest                     # tests
python scripts/run_comparison.py     # figures/flips.png, conservation.png, period_convergence.png
python scripts/animate.py            # figures/tumbling.gif
python scripts/filmstrip.py          # figures/filmstrip.png (snapshots of one flip, for print)
python scripts/run_dissipation.py    # figures/dissipation.png, dissipation_invariants.png
python scripts/run_gimbal_lock.py    # figures/gimbal_lock.png
python scripts/run_work_precision.py # figures/work_precision.png
```

## References

* L. D. Landau, E. M. Lifshitz, *Mechanics*, 3rd ed., §35–37.
* E. Hairer, C. Lubich, G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer 2006, Ch. VII.5.
* R. I. McLachlan, "Explicit Lie-Poisson integration and the Euler equations", *Phys. Rev. Lett.* 71 (1993).
* J. Touma, J. Wisdom, "Lie-Poisson integrators for rigid body dynamics in the solar system", *Astron. J.* 107 (1994).
* H. Yoshida, "Construction of higher order symplectic integrators", *Phys. Lett. A* 150 (1990).
* J. Moser, A. P. Veselov, "Discrete versions of some classical integrable systems and factorization of matrix polynomials", *Commun. Math. Phys.* 139 (1991).
* R. I. McLachlan, A. Zanna, "The discrete Moser–Veselov algorithm for the free rigid body, revisited", *Found. Comput. Math.* 5 (2005).
* H. Munthe-Kaas, "Runge–Kutta methods on Lie groups", *BIT* 38 (1998).
* T. Lee, M. Leok, N. H. McClamroch, "A Lie group variational integrator for the attitude dynamics of a rigid body with applications to the 3D pendulum", *Proc. IEEE Conf. Control Applications* (2005).
* A. Iserles, H. Munthe-Kaas, S. P. Nørsett, A. Zanna, "Lie-group methods", *Acta Numerica* 9 (2000).
