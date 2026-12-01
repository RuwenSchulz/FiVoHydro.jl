# Examples in 1+1D

```sh
julia -t auto --project=. examples1d/01_first_run.jl
FIVO_NOPLOT=1 julia -t auto --project=. examples1d/01_first_run.jl     # numbers only
```

Each example prints its numbers and draws a figure, which needs `Plots` and `LaTeXStrings`. They take about a minute or
less. The setup they share is in [example_common.jl](example_common.jl), and the 2+1D examples are in
[examples2d](../examples2d/README.md).

## [01 First run](01_first_run.jl)

A round medium of the size of a central Pb+Pb collision with shear and bulk viscosity and diffusing charm. The script
builds a model, prints its equations, runs it and reads the fields back. The dissipative fields are drawn inside the
freeze-out radius.

<p align="center"><img src="figures/ex01_first_run.png" alt="Temperature, flow, shear stress and charm current" width="92%"></p>

## [02 Switching terms off](02_terms.jl)

The charm current in the bulk solver and the second moment in the charm solver, without the terms built from one physical
ingredient. The temperature gradient and the acceleration nearly cancel in the current, so leaving out one of them changes
much more than leaving out both.

<p align="center"><img src="figures/ex02_terms.png" alt="Charm current and second moment without single terms" width="92%"></p>

## [03 Known solutions](03_analytic_benchmarks.jl)

Ideal and viscous Bjorken flow, viscous Gubser flow, and a diffusion mode of the charm density on a Bjorken background. The
two time integrators converge with their orders 2 and 3. The bulk solver and the charm solver follow the diffusion mode within
two per cent, with and without the terms that come from the expansion of the medium.

<p align="center"><img src="figures/ex03_analytic_benchmarks.png" alt="1+1D solvers against known solutions" width="92%"></p>
