# Equations in 2+1D

`main2D.jl` evolves the medium, a diffusing charge and the charm second moment in the transverse plane.
`show_equations(model)` prints the equations of a model with every term marked on or off.

## Conventions

Milne coordinates $`(\tau, x, y, \eta_s)`$ with $`g_{\mu\nu} = \mathrm{diag}(-1, 1, 1, \tau^2)`$, boost invariant. Units are fm
and GeV.

| symbol | meaning |
|---|---|
| $`u^\mu = (u^\tau, u^x, u^y, 0)`$ | flow, $`u^\tau = \sqrt{1 + (u^x)^2 + (u^y)^2}`$ |
| $`D`$ | $`u^\tau\partial_\tau + u^x\partial_x + u^y\partial_y`$ |
| $`\theta`$ | $`\partial_\tau u^\tau + \partial_x u^x + \partial_y u^y + u^\tau/\tau`$ |
| $`a^i`$, $`a^\tau`$ | $`Du^i`$, $`\;(u^xa^x + u^ya^y)/u^\tau`$ |
| $`X^{\langle\mu\rangle}`$ | $`\Delta^\mu{}_\nu X^\nu`$ with $`\Delta^{\mu\nu} = g^{\mu\nu} + u^\mu u^\nu`$ |

## Medium

```math
\begin{aligned}
\partial_\tau(\tau J^\tau) + \partial_k(\tau J^k) &= 0 \\
\partial_\tau T^{\tau i} + \partial_k T^{ki} &= -\tfrac1\tau T^{\tau i} \\
\partial_\tau T^{\tau\tau} + \partial_k T^{\tau k} &= -\tfrac1\tau\,(T^{\tau\tau} + P + \Pi + \pi^\eta{}_\eta)
\end{aligned}
```

```math
T^{\mu\nu} = (e + P + \Pi)\,u^\mu u^\nu + (P + \Pi)\,g^{\mu\nu} + \pi^{\mu\nu}, \qquad J^\mu = n\,u^\mu + \nu^\mu
```

## Shear and bulk

```math
\begin{aligned}
\tau_\pi\big[D\pi^{ij} - u^ic^j - u^jc^i\big] + \pi^{ij} &= -2\eta\,\sigma^{ij} - \delta_{\pi\pi}\,\theta\,\pi^{ij} - \tau_{\pi\pi}\,\pi^{\lambda\langle i}\sigma^{j\rangle}{}_\lambda - \lambda_{\pi\Pi}\,\Pi\,\sigma^{ij} - 2\tau_\pi\,\pi^{\lambda\langle i}\omega_\lambda{}^{j\rangle} \\
\tau_\Pi D\Pi + \Pi &= -\zeta\,\theta - \delta_{\Pi\Pi}\,\theta\,\Pi - \lambda_{\Pi\pi}\,\pi\!:\!\sigma
\end{aligned}
```

with $`c^j = -\pi^{j\tau}a^\tau + \pi^{jx}a^x + \pi^{jy}a^y`$, which keeps $`\pi`$ orthogonal to the flow, and

```math
\begin{aligned}
\sigma^{xx} &= \partial_x u^x + u^xa^x - \tfrac\theta3\,(1 + (u^x)^2) \\
\sigma^{xy} &= \tfrac12(\partial_x u^y + \partial_y u^x) + \tfrac12(u^xa^y + u^ya^x) - \tfrac\theta3\,u^xu^y \\
\sigma^\eta{}_\eta &= u^\tau/\tau - \theta/3
\end{aligned}
```

The components $`xx`$, $`xy`$ and $`yy`$ are evolved and $`\pi^\eta{}_\eta`$ follows from the trace. The coefficients and their
keywords are those of [1+1D](equations1d.md#shear-and-bulk). The vorticity coupling is off by default and is switched on
with `terms = (shear_vorticity = true,)`. $`\Pi`$ is kept above $`-0.99\,P`$.

## Charge current

```math
\tau_n\big[D\nu^i - u^i(\nu\cdot a)\big] + \nu^i = w\,\big[-\kappa\,\nabla^{\langle i\rangle}\alpha - s^i\big], \qquad \tau_n \to w\,\tau_n
```

```math
s^i = \frac{D_s}{T}\Big(n + T\frac{\partial n}{\partial T}\Big)\nabla^{\langle i\rangle}T + \tau_n n\,a^i + \tau_n\,\nu^m\nabla_m u^i + \nu^i\Big(\tau_n\theta + \frac{D_s}{T}h'DT\Big)
```

with $`\nabla^{\langle i\rangle}X = \partial_i X + u^iDX`$. The sources $`s^i`$ belong to `consistent_fm = true`, and their switches
are those of [1+1D](equations1d.md#charge-current). The ramp $`w(n)`$ goes from 0 to 1 between `vacuum_n_lo` and
`vacuum_n_hi` and damps the drive in the dilute edge. Both bounds at 0 switch it off.

| coefficient | value |
|---|---|
| $`D_s`$ | $`(D_sT)\,\hbar c/T`$, with `kappa_coeff` = $`D_sT`$ |
| $`\kappa`$, $`\tau_n`$ | $`D_s n`$, $`\;D_s h/T`$ |
| $`h`$ | $`mK_3/K_2`$ at $`m/T`$ |
| $`\partial n/\partial T`$ at fixed $`\alpha`$ | $`(n/T)(3 + (m/T)K_1/K_2)`$ |

## Charm second moment

With `consistent_m2 = true` the traceless part $`\pi_Q^{ij}`$ and the trace $`\Pi_Q`$ are evolved. They do not act back on the
medium or the current.

```math
\begin{aligned}
&\tau_M\big[D\pi_Q^{ij} - u^ic^j - u^jc^i\big] + \pi_Q^{ij} + 2\eta_Q\,\sigma_{(\nu)}^{ij} + \tau_M\big(\tfrac53\theta + D\ln C\big)\pi_Q^{ij} + 2\tau_M\,\pi_Q^{\lambda\langle i}\sigma^{j\rangle}{}_\lambda + 2\tau_M\,\pi_Q^{\lambda\langle i}\omega_\lambda{}^{j\rangle} \\
&\qquad + 2\tau_M\,\Pi_Q\,\sigma^{ij} + 2\bar\eta\,\sigma^{ij} + 2\lambda_a\,a^{\langle i}\nu^{j\rangle} + \tfrac{D_s}{T}\,\nu^{\langle i}\nabla^{j\rangle}(Th) = 0 \\[4pt]
&\tau_M D\Pi_Q + \Pi_Q + \zeta_Q\,\theta_{(\nu)} + \tau_M\big(\tfrac53\theta + D\ln C\big)\Pi_Q + \tfrac23\tau_M\,\pi_Q\!:\!\sigma + \bar\eta\big(D\alpha + \tfrac AB D\ln T + \tfrac53\theta\big) \\
&\qquad + \tfrac{D_sA}{3T}\,a\cdot\nu + \tfrac{5D_s}{6T}\,\nu\cdot\nabla(Th) = 0
\end{aligned}
```

| term in the traceless part and the trace | switch |
|---|---|
| $`2\eta_Q\sigma_{(\nu)}`$ and $`\zeta_Q\theta_{(\nu)}`$ | `m2_nu_gradient` |
| $`2\bar\eta\,\sigma`$ and $`\tfrac53\bar\eta\,\theta`$ | `m2_bg_gradu` |
| $`\bar\eta\,(A/B)\,D\ln T`$ | `m2_bg_DlnT` |
| $`\bar\eta\,D\alpha`$ | `m2_bg_Dalpha` |
| $`\tau_M(\tfrac53\theta + D\ln C)`$ times the field | `m2_expansion` |
| $`2\tau_M\pi_Q\sigma`$ and $`\tfrac23\tau_M\pi_Q\!:\!\sigma`$ | `m2_pi_sigma` |
| $`2\tau_M\Pi_Q\sigma`$ | `m2_PiQ_sigma` |
| $`2\tau_M\pi_Q\omega`$ | `m2_vorticity`, off by default |
| $`-\tau_M(u^ic^j + u^jc^i)`$ | `m2_projector` |
| $`2\lambda_a a\nu`$ and $`(D_sA/3T)\,a\cdot\nu`$ | `m2_accel_nu` |
| $`(D_s/T)\,\nu\nabla(Th)`$ and $`(5D_s/6T)\,\nu\cdot\nabla(Th)`$ | `m2_nu_gradTh` |

The coefficients are those of [1+1D](equations1d.md#second-moment). $`\sigma_{(\nu)}`$ and $`\theta_{(\nu)}`$ are built from the
gradients of the current.

## Time integration

| | |
|---|---|
| transport | SSPRK2 or SSPRK3, HLLE fluxes, linear reconstruction with the MC limiter |
| step | $`\min(\mathrm{CFL}\,\Delta x/a, \mathrm{CFL}_\tau\,\tau)`$, with 0.2 and 0.05 by default |
| relaxation | once per step, implicit, after a recovery of the primitives |
| failed cells | first-order fluxes in the cell, then half the step |

Ideal flow converges at second order. A dissipative sector makes the run first order in $`\Delta\tau`$. Derivatives
$`\partial_\tau`$ in the relaxation are differences against the previous step and are left out in the first step.

## Not included

Thermal fluctuations, the $`\varphi_7\pi\pi`$ term, and the action of the second moment on the current.
