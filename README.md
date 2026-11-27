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

The splitting methods are symplectic Lie-group integrators (McLachlan 1993; Touma & Wisdom 1994).

## Results (I = (1,2,3), Ω = 2π, perturbation 10⁻³, dt = 0.05, t = 5000 ≈ 570 periods)

| method                          | max ΔE/E | max ΔL/L | max ‖RᵀR−I‖ | period error |
|---------------------------------|---------:|---------:|------------:|-------------:|
| Euler angles + RK4              | 7.3e-03  | 3.6e-03  | 7e-16       | 2.9e-04      |
| Quaternion + RK4 (raw)          | 7.3e-03  | 3.2e-02  | 9.7e-02     | 2.9e-04      |
| Quaternion + RK4 (renormalised) | 7.3e-03  | 3.6e-03  | 2e-15       | 2.9e-04      |
| Lie splitting (2nd order)       | 6.7e-04  | 9e-14    | 1e-13       | 4.8e-03      |
| Lie splitting (4th order)       | 7.6e-05  | 2e-13    | 3e-13       | 4.2e-04      |

Take-aways so far:

* On **short** runs RK4 (4th order) is more accurate than the 2nd-order splitting.
  Its energy and momentum errors, however, **grow** with time, while the splitting's stay bounded,
  so over long runs the structure-preserving methods win, even at lower order.
* The splitting conserves the angular momentum vector to machine precision, which RK4 cannot do.
* Without renormalisation the quaternion drifts off the unit sphere and the attitude stops being a rotation.
* The flip period is a *phase* quantity: symplectic methods do not get it exactly right, and here
  the 4th-order splitting and RK4 are comparable.

![conservation](figures/conservation.png)
![period convergence](figures/period_convergence.png)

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
python scripts/run_dissipation.py    # figures/dissipation.png, dissipation_invariants.png
```

## Possible extensions

* Compare against RATTLE with the rotation matrix as a constrained variable.
* Work-precision diagrams (error vs. CPU time).

## References

* L. D. Landau, E. M. Lifshitz, *Mechanics*, 3rd ed., §35–37.
* E. Hairer, C. Lubich, G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer 2006, Ch. VII.5.
* R. I. McLachlan, "Explicit Lie-Poisson integration and the Euler equations", *Phys. Rev. Lett.* 71 (1993).
* J. Touma, J. Wisdom, "Lie-Poisson integrators for rigid body dynamics in the solar system", *Astron. J.* 107 (1994).
* H. Yoshida, "Construction of higher order symplectic integrators", *Phys. Lett. A* 150 (1990).
