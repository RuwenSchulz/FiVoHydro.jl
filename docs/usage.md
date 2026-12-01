# Using the solvers

## Which solver

| problem | solver |
|---|---|
| a round medium, with or without viscosity and a diffusing charge | 1+1D, `main.jl` |
| the charm current and its second moment on a given medium | charm, `main2IS2.jl` |
| any shape in the transverse plane, single events, vorticity | 2+1D, `main2D.jl` |

The other drivers are further closures of the charm current. `main2.jl` is Israel–Stewart without the second moment,
`main2BDNK.jl` and `mainBDNK*.jl` are first-order theories, `main2M1.jl` and `main2M2.jl` are maximum-entropy moment systems
and `mainDensityFrame.jl` is the density frame.

## 1+1D

```julia
include("main.jl"); using .hydro; const H = hydro

g = H.make_grid_1d(300; rmax = 15.0)
m = H.build_model_1d(; enable_shear = true, eta_over_s = 0.1,
                       enable_diff = true, kappa_coeff = 0.1163,      # D_sT
                       consistent_fm = true)
U = H.allocate_state(g, m)
H.initialize_from_radial!(U, g, m, 0.4, r -> 0.05 + 0.42exp(-r^2/20), r -> -4.0)      # T(r) and μ/T

res = H.run_sim_1d!(U, g, m; τ0 = 0.4, τfinal = 5.0)
f = H.fields_1d(g, U, m; τ = res.τ, work = res.work)      # r, T, n, e, P, ur, nur, Pi, piPhi, piEta, …
```

## Charm on a given medium

```julia
include("main2IS2.jl"); using .hydro_current_IS2; const HI = hydro_current_IS2

bg  = HI.analytic_background(; T  = (τ, r) -> 0.06 + 0.34*(0.6/τ)^(1/3)*exp(-r^2/40),
                               ur = (τ, r) -> 0.5*tanh(r/5)*τ/(1 + τ))
res = HI.run_static_IS2_test(; background = bg, DsT = 0.1163, τ0 = 0.6, τfinal = 3.0, Nr = 300, rmax = 12.0,
                               T_floor = 0.05, consistent_fm = true, consistent_m2 = true)
res["n"], res["nur"], res["piQr"], res["PiQ"]             # Nr × Nt
```

The medium can also be a JLD2 file (`background_file`) with `r_grid`, `t_grid`, `T_spline` and `ur_spline` or `v_spline`.
Give it a warm tail or a `T_floor`. At a few MeV the charm equations have no meaning.

## 2+1D

```julia
include("main2D.jl"); using .hydro2d; const H2 = hydro2d

g = H2.make_grid2d(96, 96; xmax = 12.0, ymax = 12.0)
m = H2.build_model_2d(; enable_shear = true, eta_over_s = 0.1, enable_bulk = true, zeta_over_s = 0.1,
                        enable_diff = true, kappa_coeff = 0.1163, consistent_fm = true)
U = H2.allocate_state(g, m)
for ix in 1:g.Nxtot, iy in 1:g.Nytot
    x, y = g.xC[ix], g.yC[iy]
    H2.set_cell!(U, H2.lin(g, ix, iy), 0.05 + 0.4exp(-(x^2/1.3 + y^2/0.8)/12.5), -4.0, 0.0, 0.0, 0.4, m)
end
H2.finalize_ic!(U, g, m; τ0 = 0.4)

res = H2.run_sim_2d!(U, g, m; τ0 = 0.4, τfinal = 4.0)
f = H2.fields_2d(g, U, res.work, m)                       # matrices T, n, ux, uy, nux, pixx, …
```

`initialize_uniform!`, `initialize_from_radial!` and `initialize_from_grid_csv!` call `finalize_ic!` themselves. After
`set_cell!` it has to be called.

`res.ok` says that all steps were completed. Read `res.maxu`, `res.dQ` and, in 2+1D, `res.minPtot` as well, and use the
dissipative fields only above the freeze-out temperature. To continue a run pass `work = res.work`.

## Model keywords

`build_model_1d` and `build_model_2d` share names and defaults.

| keyword | default | meaning |
|---|---|---|
| `eos` | `LatticeHRGEOS()` | also `ConformalHQEOS`, `RunningConformalHQEOS`, `TabulatedHQEOS` |
| `enable_shear`, `eta_over_s`, `tauShear_coeff` | false, 0.1, 0.2 | shear viscosity and $`C_s`$ |
| `enable_bulk`, `zeta_over_s`, `tauPi_coeff` | false, 0.1, 15 | bulk viscosity and $`C_\zeta`$ |
| `enable_diff`, `kappa_coeff` | false, 0 | charge diffusion with $`D_sT`$ = `kappa_coeff` |
| `consistent_fm` | false | the full first moment of the charm, [equations](equations1d.md#charge-current) |
| `consistent_m2` | false | the charm second moment, 2+1D and charm solver |
| `terms` | `:default` | single terms on or off, below |
| `deltaShear_factor`, `taupi_pi_factor`, `lambda_pi_Pi_factor`, `deltaPi_factor`, `lambda_Pi_pi_factor` | 4/3, 0, 0, 0, 0 | second-order coefficients of the medium |
| `charge_mode` | `:mis` | 1+1D, `:density_frame` has no $`\nu`$ |
| `with_charge` | true | 2+1D, false leaves out the current |

## Terms

```julia
terms = :homogeneous                          # only the gradients of the charm itself
terms = without(:vorticity, :acceleration)    # by physical ingredient
terms = (fm_inertial = false,)                # by name
terms = (preset = :full, without = (:acceleration,), fm_dlnh = false)
```

`show_terms()` lists all terms, and `show_equations(model)` prints the equations with each term marked `[x]`, `[ ]` or `≡0`.

| preset | terms |
|---|---|
| `:default` | all except the two vorticity couplings |
| `:full` | all |
| `:homogeneous` | without gradients and rates of the medium. The same result as `consistent_fm = false` |
| `:none` | none, each field relaxes to zero |

The ingredients are `:acceleration`, `:vorticity`, `:temperature_gradient`, `:shear`, `:expansion`, `:velocity_gradient`,
`:cooling`, `:fugacity_rate`, `:fugacity_gradient`, `:current_gradient` and `:medium_gradients`. A misspelt name, or a name that
belongs to a sector that is off, is an error.

## Saving

`save_fields("run.jld2", f; model = m)` stores the fields, the equations, all settings and the git revision in plain types, so
the file can be read without this package. `load_fields` reads it back. All three solvers use it.
