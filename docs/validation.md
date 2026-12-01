# Validation

## Exact and semi-analytic solutions

| problem | solver | result |
|---|---|---|
| ideal Bjorken flow | 1+1D and 2+1D | order 2.00 with SSPRK2 and 2.99 with SSPRK3 |
| viscous Bjorken flow with all second-order terms | 1+1D and 2+1D | extrapolated error ≤ 3e-4 against the ordinary differential equations |
| viscous Gubser flow, $`N_r`$ = 800 | 1+1D | $`L_2(T)`$ = 2.8e-5, $`L_2(\bar\pi)`$ = 1.9e-3, order 2.1 in $`T`$ and 1.0 in $`\bar\pi`$ |
| ideal Gubser flow, 100² to 400² cells | 2+1D | order 1.90 and 1.96 in $`T`$, 2.01 and 2.07 in $`u`$ |
| sound wave | 2+1D | speed within 0.05 % |
| charm diffusion mode | all three | amplitude within 0.3 %, current within 1 % |
| charm dispersion | 2+1D | $`\tau_n`$ as in closed form, and the transition from waves to diffusion where predicted |
| charm second moment on Bjorken flow | 2+1D | first order in $`\Delta\tau`$, extrapolated error 2e-3 of the peak |
| M2 drag and diffusion of a boosted Jüttner distribution | M2 | 1e-9 |

<p align="center"><img src="../examples1d/figures/ex03_analytic_benchmarks.png" alt="1+1D solvers against exact solutions" width="92%"></p>

<p align="center"><img src="../examples2d/figures/ex09_gubser.png" alt="Gubser flow in 2+1D" width="92%"></p>

The second-order terms of the medium, the charm sources, the vorticity couplings and the projectors are also compared with
brute-force tensor algebra at single states, at 1e-14, and wrong signs are shown to fail.

## Comparison with Fluidum.jl

[Fluidum.jl](https://github.com/fafafrens/Fluidum.jl) solves the same equations with a different discretisation, upwind
differences of a quasi-linear system and an adaptive integrator.

| quantity | difference |
|---|---|
| all rows of the viscous system in 2+1D, at single states | 1e-11 |
| charm second moment in 2+1D, at single states | 2e-16 |
| Bjorken flow, after extrapolating the operator split | 2e-6 |
| $`T`$ in an expanding medium with shear and bulk, 100, 200 and 400 cells | 0.31 %, 0.14 % and 0.06 % |

Both codes carry $`\delta_{\pi\pi} = 4/3\,\tau_\pi`$. The charm fields of the two codes converge to each other at first order. The
numbers are relative $`L_2`$ differences on the same medium, with all first- and second-moment terms.

| cells | $`n`$ | $`\nu^r`$ | $`\pi_Q^r`$ | $`\pi_Q^\perp`$ | $`\Pi_Q`$ |
|---|---|---|---|---|---|
| 150 | 0.31 % | 5.0 % | 0.78 % | 0.45 % | 4.5 % |
| 300 | 0.15 % | 2.6 % | 0.76 % | 0.23 % | 2.6 % |
| 600 | 0.07 % | 1.3 % | 0.14 % | 0.12 % | 1.4 % |

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.test()'            # 4 min, also in CI
julia -t auto --project=. test/run1d_gates.jl           # 1+1D and charm, 10 min
julia -t auto --project=. test/run2d_gates.jl           # 2+1D, 30 min
FIVO2D_TIER=fast julia -t auto --project=. test/run2d_gates.jl      # 1 min, also in CI
```

Each file of `test/` says in its header what is compared with what. A missing file counts as a failure, and a check whose input is
not part of the package counts as skipped.

## Cost

Time per cell and step on one thread of a Ryzen 9 9900X. `bench/bench1d.jl` and `bench/bench2d.jl` measure it.

| solver | time |
|---|---|
| 1+1D, ideal | 6 µs |
| 1+1D, shear, bulk and diffusion | 8 µs |
| charm | 4 µs |
| charm with `consistent_fm` | 8 µs |
| charm with `consistent_fm` and `consistent_m2` | 10 µs |

The 2+1D solver needs 0.6 µs per cell and step on 16 threads with shear, bulk and diffusion. The charm closures cost 50 % and
130 % on top.
