# Examples in 2+1D

```sh
julia -t auto --project=. examples2d/01_first_run.jl
FIVO_NOPLOT=1 julia -t auto --project=. examples2d/01_first_run.jl     # numbers only
```

Each example prints its numbers and draws a figure, which needs `Plots` and `LaTeXStrings`. They take between twenty seconds
and two minutes. The initial states and helper functions are in [example_common.jl](example_common.jl), and the 1+1D
examples are in [examples1d](../examples1d/README.md). Black lines in the maps mark the freeze-out temperature.

## [01 First run](01_first_run.jl)

A transversely uniform state cools by the longitudinal expansion alone and follows the 0+1D equations. The error is first
order in the time step, because the dissipative fields relax once per step.

<p align="center"><img src="figures/ex01_bjorken.png" alt="Temperature, shear stress and bulk pressure against the 0+1D equations" width="92%"></p>

## [02 Elliptic flow](02_elliptic_flow.jl)

A medium that is longer in $`y`$ than in $`x`$ expands faster along $`x`$, and its shape turns into a momentum anisotropy
$`\varepsilon_p`$. Shear viscosity reduces it. A round initial state gives zero.

<p align="center"><img src="figures/ex02_elliptic_flow.png" alt="Initial temperature and momentum anisotropy" width="92%"></p>

## [03 Choosing a resolution](03_choosing_a_resolution.jl)

The same medium on four grids. The difference between neighbouring grids falls with the first order for the temperature and
about the second order for the anisotropy. At $`\Delta x = 0.25`$ fm both change by about a tenth of a per cent or less.

<p align="center"><img src="figures/ex03_convergence.png" alt="Convergence with the grid" width="92%"></p>

## [04 A fluctuating event](04_fluctuating_event.jl)

One event with random hot spots and the average over 24 such events. The single event has a triangular flow, and in the
average more than half of it is gone.

<p align="center"><img src="figures/ex04_fluctuating_event.png" alt="Temperature of one event and of an average" width="92%"></p>

## [05 The dissipative sectors](05_dissipative_sectors.jl)

The elliptic medium with shear, bulk and charm diffusion switched on one at a time. Shear viscosity reduces the anisotropy
and bulk viscosity raises it a little. Charm diffusion does not change it. Early in the run the largest shear stress and bulk
pressure above freeze-out are as large as the pressure.

<p align="center"><img src="figures/ex05_sectors.png" alt="Momentum anisotropy with single sectors" width="92%"></p>

## [06 The charm terms](06_charm_terms.jl)

One run with all terms of the charm current and its second moment, and one run without each of them. The temperature gradient
and the acceleration nearly cancel in the current. The drives by the flow gradient, the cooling and the fugacity rate nearly
cancel in the trace $`\Pi_Q`$.

<p align="center"><img src="figures/ex06_charm_terms.png" alt="Change of the charm fields without single terms" width="92%"></p>

## [07 An event from a file](07_event_from_file.jl)

A lumpy event is written to a file and read back, once as it is and once with a Gaussian blur of 0.4 fm. The blur
lowers the hot spots and the eccentricities, and the momentum anisotropy stays similar. A file of your own can be given as an
argument.

<p align="center"><img src="figures/ex07_event_from_file.png" alt="Raw and smoothed event, charm density and momentum anisotropy" width="92%"></p>

## [08 Vorticity](08_vorticity.jl)

The second moment of the charm couples to the vorticity of the flow, and the coupling is off by default. In a lumpy event
the vorticity is a few per cent of the shear. Switching the coupling on changes $`\pi_Q`$ by about a per cent and leaves the
medium and the charm current as they are.

<p align="center"><img src="figures/ex08_vorticity.png" alt="Vorticity over shear and the change of the second moment" width="92%"></p>

## [09 Gubser flow](09_gubser.jl)

The exact solution of ideal conformal hydrodynamics with longitudinal and radial expansion. The error falls with the second
order of the grid spacing.

<p align="center"><img src="figures/ex09_gubser.png" alt="Gubser flow against the exact solution" width="92%"></p>
