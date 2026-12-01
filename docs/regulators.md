# Regulators

Regulators are off unless stated. They act on cells where the fluid description fails, at the cold edge and in strong
gradients. Results that depend on one should not be used.

## Bulk solvers

| keyword | default | effect |
|---|---|---|
| `pi_clip_factor`, `Pi_clip_factor` | −1, off | $`\vert\pi\vert, \vert\Pi\vert \le f\,(e + P)`$ in 1+1D and $`\le f\,P`$ in 2+1D. Lumpy events in 2+1D need `pi_clip_factor = 1` |
| `nur_clip_factor` (1+1D), `nu_clip_factor` (2+1D) | −1, off | $`\vert\nu\vert \le f\,n\,u^\tau`$ |
| `dtau_u_smooth_len` | 0, off | smooths $`\partial_\tau u^r`$ over this length in fm (1+1D) |
| `alpha_filter_eps`, `nur_filter_eps`, `visc_filter_eps` and `*_smooth_len` | 0 | second-difference filters (1+1D) |
| `do_soft_project_nur`, `do_axis_project_nur` | false | limits on $`\nu^r`$ (1+1D) |
| `T_vac_cut` | 0.05 GeV | colder cells are vacuum (2+1D) |
| `vacuum_n_lo`, `vacuum_n_hi` | 1e-6, 2e-3 fm⁻³ | **on.** Ramp of the charge drive in the dilute edge (2+1D) |
| `r_domain` | ∞ | evolve only inside this radius (2+1D) |

On fine 1+1D grids $`\partial_\tau u^r`$ can ring when bulk viscosity is on, and refinement makes it worse. The onset depends on
the medium. It lies near $`\Delta r`$ = 0.05 fm in example 01 and between 0.026 and 0.013 fm in an O+O medium.
`dtau_u_smooth_len = 0.1` removes it. It changes $`T`$ by less than 0.1 % and $`\nu^r`$ by about 3 % of its peak in example 01. The
solver warns when the ringing dominates.

`HLLE_JUMP_ON_STRESS[]`, in both modules, is true. Then the jump term of the HLLE flux also acts on $`\nu`$, $`\Pi`$ and $`\pi`$, which
have no flux of their own. This is a diffusion with the coefficient $`c_s\Delta x/2`$. It vanishes with the grid except in the
first radial cell. Set it to false to remove it.

## Charm solver

These are environment variables that are read when `main2IS2.jl` is loaded.

| variable | default | effect |
|---|---|---|
| `FIVO_VACUUM_N_LO`, `FIVO_VACUUM_N_HI` | 1e-6, 2e-3 | **on.** Ramp of all rates with the charm density in fm⁻³ |
| `FIVO_VACUUM_N_REL_LO`, `FIVO_VACUUM_N_REL_HI` | 1e-4, 0 | the same relative to the largest density. Use 0.003 for small systems |
| `FIVO_VACUUM_T_LO`, `FIVO_VACUUM_T_HI` | 0, 0 | the same with the temperature |
| `FIVO_IS2_ALPHA_MIN`, `_MAX`, `_SOFT` | −20, 200, 1 | **on.** Smooth floor of $`\alpha`$ |
| `FIVO_IS2_NU_BOUND`, `_FRAME`, `_SMOOTH`, `_KNEE` | 0, `lab`, 0, 0.8 | $`\vert\nu^r\vert \le f\,n`$, in the `lab` or the `lrf` frame |
| `FIVO_IS2_CONE_PROJECT`, `FIVO_IS2_JTAU_FLOOR` | 0, 0 | keep the charm current timelike |
| `FIVO_IS2_CAUSAL_COEFF` | 1 | **on.** $`\tau_n \ge \kappa/\chi`$ |
| `FIVO_IS2_CONSISTENT`, `FIVO_IS2_CONSISTENT_M2` | 0, 0 | defaults of `consistent_fm` and `consistent_m2` |
| `σ_KO` (keyword) | 0.2 | **on.** Fourth-order dissipation |

## Command line

`julia main.jl` and the other drivers read their settings from environment variables, for example `NR`, `RMAX`, `TAU0`,
`TAUFINAL`, `ETA_OVER_S`, `DS_T`, `INIT_CSV` and `HYDRO_OUTDIR`. `julia --project=. tools/list_env_flags.jl` lists all of them
with their defaults. Unset ones fall back to `last_ic_diagnostics.env`.
