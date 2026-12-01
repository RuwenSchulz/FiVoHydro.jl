# FiVoHydro.jl

Finite-volume hydrodynamics of the quark-gluon plasma with heavy quarks, in 1+1 and 2+1 dimensions.

[![CI](https://github.com/RuwenSchulz/FiVoHydro.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/RuwenSchulz/FiVoHydro.jl/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22790954.svg)](https://doi.org/10.5281/zenodo.22790954)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)

<p align="center">
  <img src="docs/figures/event.gif" alt="Temperature, flow and charm density of one event" width="100%">
</p>

One lumpy event in 2+1D with shear and bulk viscosity and charm diffusion. The black line is the freeze-out temperature, and the
blue lines show the flow velocity.

## What it solves

Boost-invariant relativistic viscous hydrodynamics of Israel–Stewart type, with a conserved charm charge that diffuses.

| solver | evolves | geometry |
|---|---|---|
| `main.jl` | medium and charge, $`(T, u^r, \Pi, \pi)`$ and $`(n, \nu^r)`$ | 1+1D, radial |
| `main2IS2.jl` | charm on a given medium, $`(\alpha, \nu^r, \pi_Q, \Pi_Q)`$ | 1+1D, radial |
| `main2D.jl` | medium, charge and the charm second moment | 2+1D, transverse plane |

The bulk solvers are conservative. Dissipative fields relax once per step.

<p align="center">
  <img src="docs/figures/scheme.svg" alt="One time step of the bulk solvers" width="92%">
</p>

Every term of the equations can be switched off by name, and each model prints the equations it integrates.

## Install

```sh
git clone https://github.com/RuwenSchulz/FiVoHydro.jl.git
cd FiVoHydro.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Julia 1.11 or newer. On 1.12 `instantiate` warns about the manifest version, which is harmless.

## Quick start

A viscous medium with diffusing charm, in a REPL started with `julia -t auto --project=.`

```julia
include("main.jl"); using .hydro; const H = hydro

g = H.make_grid_1d(300; rmax = 15.0)
m = H.build_model_1d(; enable_shear = true, eta_over_s = 0.1,
                       enable_diff = true, kappa_coeff = 0.1163,      # D_sT
                       consistent_fm = true)
H.show_equations(m)

# initial T(r) in GeV and μ/T
U = H.allocate_state(g, m)
H.initialize_from_radial!(U, g, m, 0.4, r -> 0.05 + 0.42exp(-r^2/20), r -> -4.0)

res = H.run_sim_1d!(U, g, m; τ0 = 0.4, τfinal = 5.0)
f = H.fields_1d(g, U, m; τ = res.τ, work = res.work)      # f.r, f.T, f.ur, f.n, f.nur, …
```

[Using the solvers](docs/usage.md) shows the same for charm on a given medium and for 2+1D.

## Examples

| example | content |
|---|---|
| [1+1D](examples1d/README.md) | a first run, switching terms off, exact solutions |
| [2+1D](examples2d/README.md) | elliptic flow, resolution, lumpy events, viscosity, charm terms, vorticity, Gubser flow |

```sh
julia -t auto --project=. examples2d/02_elliptic_flow.jl
```

Drawing the figures needs `Plots` and `LaTeXStrings`.

## Checks

The solvers are compared with exact and semi-analytic solutions. Markers and coloured lines are FiVoHydro, black lines the reference.

<p align="center">
  <img src="examples1d/figures/ex03_analytic_benchmarks.png" alt="1+1D solvers against exact solutions" width="92%">
</p>

[The validation page](docs/validation.md) has the numbers, the comparison with Fluidum.jl and the tests.

## Documentation

| page | content |
|---|---|
| [Using the solvers](docs/usage.md) | the three solvers, keywords, terms, saving |
| [Equations in 1+1D](docs/equations1d.md) and [2+1D](docs/equations2d.md) | all equations, coefficients and switches |
| [Validation](docs/validation.md) | measured errors, tests and cost |
| [Regulators](docs/regulators.md) | what can be switched on at the cold edge |
| [Notes](docs/NOTES.md) | known limits |
| [Changelog](CHANGELOG.md) | changes, including those that move results |

## Citation

Please cite the version you used. The DOI [10.5281/zenodo.22790954](https://doi.org/10.5281/zenodo.22790954) resolves to the newest
one, and version 0.1.0 is [10.5281/zenodo.22791452](https://doi.org/10.5281/zenodo.22791452). GitHub's "Cite this repository"
button uses [CITATION.cff](CITATION.cff).

© 2026 Ruwen Schulz, [Apache License 2.0](LICENSE).
