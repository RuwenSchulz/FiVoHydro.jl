# Equations in 1+1D

The bulk solver (`main.jl`) evolves the medium and a diffusing charge. The charm solver (`main2IS2.jl`) evolves the charm
current and its second moment on a given medium. `show_equations(model)` and `show_equations_IS2(; …)` print the same
equations for a configuration, with every term marked on or off.

## Conventions

Radial Milne coordinates $`(\tau, r, \phi, \eta_s)`$ with $`g_{\mu\nu} = \mathrm{diag}(-1, 1, r^2, \tau^2)`$, boost invariant
and axisymmetric. Units are fm and GeV.

| symbol | meaning |
|---|---|
| $`u^\mu = (u^\tau, u^r, 0, 0)`$ | flow, $`u^\tau = \sqrt{1 + (u^r)^2}`$, $`v = u^r/u^\tau`$, $`y = \mathrm{artanh}\,v`$ |
| $`D`$, $`D_l`$ | $`u^\tau\partial_\tau + u^r\partial_r`$ and $`u^r\partial_\tau + u^\tau\partial_r`$ |
| $`l`$, $`\hat\phi`$, $`\hat\eta`$ | $`(u^r, u^\tau, 0, 0)`$, $`(0, 0, 1/r, 0)`$, $`(0, 0, 0, 1/\tau)`$ |
| $`\theta`$ | $`\partial_\tau u^\tau + \partial_r u^r + u^\tau/\tau + u^r/r`$ |
| $`\sigma_l, \sigma_\phi, \sigma_\eta`$ | $`\partial_r u^r + v\,\partial_\tau u^r - \theta/3`$, $`\;u^r/r - \theta/3`$, $`\;u^\tau/\tau - \theta/3`$ |

Every symmetric tensor is diagonal in $`(l, \hat\phi, \hat\eta)`$. The shear has two independent entries $`\pi_\phi`$ and
$`\pi_\eta = \tau^2\pi^{\eta\eta}`$, and $`\pi_l = -\pi_\phi - \pi_\eta`$. Couplings to the vorticity vanish.

## Medium

```math
\begin{aligned}
\partial_\tau(\tau J^\tau) + \tfrac1r\partial_r(r\,\tau J^r) &= 0 \\
\partial_\tau T^{\tau r} + \tfrac1r\partial_r(r\,T^{rr}) &= -\tfrac1\tau T^{\tau r} + \tfrac1r\,(P + \Pi + \pi_\phi) \\
\partial_\tau T^{\tau\tau} + \tfrac1r\partial_r(r\,T^{\tau r}) &= -\tfrac1\tau\,(T^{\tau\tau} + P + \Pi + \pi_\eta)
\end{aligned}
```

```math
T^{\mu\nu} = (e + P + \Pi)\,u^\mu u^\nu + (P + \Pi)\,g^{\mu\nu} + \pi^{\mu\nu}, \qquad J^\mu = n\,u^\mu + \nu^\mu
```

## Shear and bulk

```math
\tau_\pi D\pi_i + \pi_i = -2\eta\,\sigma_i - \delta_{\pi\pi}\,\theta\,\pi_i - \tau_{\pi\pi}\big(\pi_i\sigma_i - \tfrac13\pi\!:\!\sigma\big) - \lambda_{\pi\Pi}\,\Pi\,\sigma_i
```

```math
\tau_\Pi D\Pi + \Pi = -\zeta\,\theta - \delta_{\Pi\Pi}\,\theta\,\Pi - \lambda_{\Pi\pi}\,\pi\!:\!\sigma
```

| coefficient | value | keyword |
|---|---|---|
| $`\eta`$ | $`(\eta/s)\,s\,\hbar c`$ | `eta_over_s` |
| $`\tau_\pi`$ | $`\eta/(C_s T s)`$ | `tauShear_coeff` = $`C_s`$ |
| $`\delta_{\pi\pi}`$ | factor $`\times\,\tau_\pi`$, 4/3 by default | `deltaShear_factor` |
| $`\tau_{\pi\pi}`$, $`\lambda_{\pi\Pi}`$ | factor $`\times\,\tau_\pi`$, 0 by default | `taupi_pi_factor`, `lambda_pi_Pi_factor` |
| $`\zeta`$ | $`(\zeta/s)(T)\,s\,\hbar c`$, a Lorentzian at 0.175 GeV with width 0.024 GeV | `zeta_over_s` |
| $`\tau_\Pi`$ | $`\zeta/[C_\zeta T s\,(1/3 - c_s^2)^2] + 0.1`$ fm | `tauPi_coeff` = $`C_\zeta`$ |
| $`\delta_{\Pi\Pi}`$, $`\lambda_{\Pi\pi}`$ | factor $`\times\,\tau_\Pi`$, 0 by default | `deltaPi_factor`, `lambda_Pi_pi_factor` |

The driver `run_sim_ideal_diff_visc` has the defaults $`\delta_{\pi\pi} = 0`$ and $`C_s = 1`$ instead of 4/3 and 0.2.

## Charge current

```math
\tau_n\big(D\nu^r - v\,\nu^r Dy\big) + \nu^r = -\kappa\,\nabla^{\langle r\rangle}\alpha - s^r - \delta_{nn}\,\theta\,\nu^r - \lambda_{nn}\,\sigma_l\,\nu^r
```

```math
s^r = \frac{D_s}{T}\Big(n + T\frac{\partial n}{\partial T}\Big)\nabla^{\langle r\rangle}T + \tau_n n\,a^r + \tau_n(\nu\cdot\nabla u)^r + \nu^r\Big(\tau_n\theta + \frac{D_s}{T}h'DT\Big)
```

Here $`\nabla^{\langle r\rangle}X = (u^\tau)^2\partial_r X + u^r u^\tau\partial_\tau X`$, $`\;a^r = Du^r`$,
$`\;(\nu\cdot\nabla u)^r = \nu^r(\partial_r u^r + v\,\partial_\tau u^r)`$, $`\;\kappa = D_s n`$, $`\;h = mK_3/K_2`$ and
$`\tau_n = D_s h/T`$ with the Bessel functions at $`m/T`$. The sources $`s^r`$ belong to `consistent_fm = true`. They follow
from the divergence of the charm stress tensor $`n h\,u^\mu u^\nu + \dots`$. On an ideal fluid the first two cancel.

| term of $`s^r`$ | switch |
|---|---|
| $`\nabla^{\langle r\rangle}T`$ | `fm_gradT` |
| $`\tau_n n\,a^r`$ | `fm_inertial` |
| $`\tau_n(\nu\cdot\nabla u)^r`$ | `fm_nu_gradu` |
| $`\tau_n\theta\,\nu^r`$ | `fm_expansion` |
| $`(D_s/T)\,h'DT\,\nu^r`$ | `fm_dlnh` |
| the drive $`-\kappa\nabla^{\langle r\rangle}\alpha`$ | `nu_gradalpha` |

With `charge_mode = :density_frame` there is no $`\nu`$. The charge density fixes $`\mu`$ and $`J^r = -\kappa\,(u^\tau)^2\partial_r\alpha`$
is a parabolic flux.

## Charm on a given medium

The state is $`(\alpha, \nu^r, \pi_Q^r, \pi_Q^\perp, \Pi_Q)`$ on given $`T(\tau, r)`$ and $`u^r(\tau, r)`$. The equations for
$`(\alpha, \nu^r)`$ are the two above in the form $`A_\tau\partial_\tau U + A_r\partial_r U + S = 0`$. The charge itself is
transported conservatively, $`\partial_\tau(\tau r J^\tau) + \partial_r(\tau r J^r) = 0`$, and $`\alpha`$ follows from it.

| coefficient | value |
|---|---|
| $`\tau_n`$ | $`D_s\,(m/T)\,K_3/K_2`$ |
| $`\kappa`$ | $`D_s n`$ |
| $`\partial n/\partial\alpha`$, $`\;\partial n/\partial T`$ | $`n`$, $`\;(n/T)(3 + (m/T)\,K_1/K_2)`$ |
| $`\tau_M`$ | $`\tau_n\,K_4K_2/(2K_3^2)`$ |
| $`\eta_Q`$, $`\zeta_Q`$ | $`T\tau_n/2`$, $`\;\tfrac53\eta_Q`$ |

### Second moment

`consistent_m2 = true` integrates, for $`i = l, \phi`$,

```math
\begin{aligned}
&\tau_M Dp_i + p_i + 2\eta_Q\sigma_{(\nu)i} + \tau_M\big[(\tfrac53\theta + D\ln C)\,p_i + 2(p_i\sigma_i - \tfrac13\pi\!:\!\sigma) + 2\Pi_Q\sigma_i\big] + 2\bar\eta\,\sigma_i \\
&\qquad + \big[2\lambda_a a_l\nu_l + \tfrac{D_s}{T}\nu_l D_l(Th)\big](\delta_{il} - \tfrac13) = 0 \\
&\tau_M D\Pi_Q + \Pi_Q + \zeta_Q\theta_{(\nu)} + \tau_M(\tfrac53\theta + D\ln C)\,\Pi_Q + \tfrac23\tau_M\,\pi\!:\!\sigma \\
&\qquad + \bar\eta\big[D\alpha + \tfrac AB D\ln T + \tfrac53\theta\big] + \tfrac{D_sA}{3T}\,a\cdot\nu + \tfrac{5D_s}{6T}\,\nu_l D_l(Th) = 0
\end{aligned}
```

with $`\bar\eta = \tau_n nT/2`$, $`\;\lambda_a = D_s(m^2 + 6Th)/2T`$, $`\;A = m^2 + 5Th`$, $`\;A/B = 5 + (m/T)K_2/K_3`$ and
$`d\ln C/d\ln T = (m/T)\,[(K_3 + K_5)/2K_4 - (K_2 + K_4)/2K_3]`$. The switches are listed in
[Equations in 2+1D](equations2d.md#charm-second-moment). With `consistent_m2 = false` the older second-moment equations are
integrated, which cannot be switched term by term. Their $`\sigma_{(\nu)}`$ drive has the opposite sign, so the two
systems give different $`\pi_Q`$.

The second moment does not act back on the current. `use_cM = true` adds that coupling, $`c_M = D_s/T`$, and needs both
`consistent_fm = true` and `consistent_m2 = true`. With one of them alone the system is ill-posed.

## Time integration

| | bulk solver | charm solver |
|---|---|---|
| transport | SSPRK2 or SSPRK3 with MOOD | RK4 for the current and second moment, forward Euler and first-order upwind for the charge |
| relaxation | operator split, implicit, once per step | explicit, inside the RK4 stages |
| step | $`\min(\mathrm{CFL}\,\Delta r/a, \mathrm{CFL}_\tau\,\tau)`$ and the diffusive limit | $`\min(\mathrm{CFL}\,\Delta r/a, \mathrm{CFL}_\tau\,\tau, \tau_n/u^\tau)`$ |
| order | 2 or 3 for smooth ideal flow, 1 in $`\Delta\tau`$ with relaxation | 1 |

The derivatives $`\partial_\tau u^r`$, $`\partial_\tau\alpha`$ and $`\partial_\tau T`$ in the relaxation are differences against the previous
step. They are left out in the first step. A run that continues with `work = res.work` keeps them.

## Not included

Thermal fluctuations, the $`\varphi_7\pi\pi`$ term, and everything that needs a transverse plane.
