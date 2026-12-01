# Notes

## Known limits

**Relaxation is first order in time.** In the bulk solvers it is split from the transport. Halve `CFLτ` to see its error.
Early second moments in 2+1D need small steps. At `CFLτ = 0.05` $`\Pi_Q`$ is off by 40 % of its peak before 1 fm, and the error
falls with the step.

**The charm solver is first order.** The charge step is forward Euler with upwind fluxes. At $`\Delta r = 0.0125`$ fm on an O+O
medium the extrapolated error is below 1.2 % in $`n`$ and mostly below 1 % in $`\nu/n`$.

**HLLE diffusion of $`\nu`$, $`\Pi`$ and $`\pi`$.** The flux jump acts on fields without a flux, see [Regulators](regulators.md#bulk-solvers).
In 1+1D the first-cell $`\nu^r`$ is about a factor two too large and does not converge unless the switch is off.

**Viscous causality.** Israel–Stewart theory needs $`C_s`$ = `tauShear_coeff` ≤ 1/2. The builders warn above it.
`run_sim_ideal_diff_visc` still has the default 1.

**The cold edge.** Beyond freeze-out $`|\pi|/P`$ exceeds 1 and the equations lose their meaning. Structure there is not a
numerical artefact that a finer grid removes.

**Charm and the medium.** With `LatticeHRGEOS` the charm carries density but no pressure and energy. It does not act on the
medium.

**Units of `ConformalHQEOS`.** Its charm part is in GeV units unless `hq_times_fmGeV3 = true`.

**Cold start of the recovery.** Reading fields without `work` can fail for `ConformalHQEOS` with dilute charm. The snapshots of
`run_sim_ideal_diff_visc` and `fields_1d(...; work)` use the solver's own state.

**Charge in 2+1D.** With the vacuum ramp switched off, negative charge at the cold rim is set to zero and the total charge
grows, by 2e-6 in a typical run. With the ramp it is conserved to 1e-13.

**`diffusion_drive = :n`** (1+1D) leaves out the $`\partial_\tau`$ part of the drive and gives a smaller current than `:alpha`.

**Maximum-entropy drivers.** `main2M1.jl` and `main2M2.jl` start their output one step after $`\tau_0`$.
