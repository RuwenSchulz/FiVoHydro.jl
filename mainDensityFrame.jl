#!/usr/bin/env julia
# mainDensityFrame.jl: charge diffusion in the density frame with main.jl
#
# In the density frame the chemical potential follows from the charge density, n u^τ = J^τ. There is
# no diffusion field and no relaxation time. The state is [Dtau, Sr, E, Pi, piR, piEta], and rhs! adds
# the parabolic flux
#     J^r_D = -κ (u^τ)² ∂_r α ,   κ = DsT n / T ,
# to the advective HLLE charge flux. The step is limited by Δτ ≤ diff_dt_coeff Δr²/D_eff with
# D_eff = κ (u^τ)²/(∂n/∂α).
#
# The script sets CHARGE_MODE=density_frame, turns charge diffusion on by default and calls
# hydro.main(). All environment variables of main.jl apply, for example
#
#   DS_T=0.2 INIT_CSV=path/to/ic.csv \
#       julia --project mainDensityFrame.jl

include(joinpath(@__DIR__, "main.jl"))

ENV["CHARGE_MODE"] = "density_frame"

# on unless switched off by the user
get!(ENV, "ENABLE_DIFF", "1")

get!(ENV, "DIFFUSION_DRIVE", "alpha")

hydro.main()
