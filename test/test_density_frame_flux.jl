#!/usr/bin/env julia
# test_density_frame_flux.jl: the density-frame charge flux of the 1+1D solver (`add_density_frame_charge_flux!` in
# src/dissipation.jl, charge_mode = :density_frame),
#
#     J^r_D = −κ (u^τ)² ∂_r α ,    κ = diff_kappa = DsT·n/T/fmGeV ,
#
# which is added (times τ) to the face flux Fh[iDtau, i]. The first test calls this function on a constructed state:
#   (a) the face flux equals −τ κ_f (u^τ_f)² ∂_r α with face-averaged coefficients;
#   (b) without flow (u^τ = 1) it is −τ κ ∂_r α;
#   (c) it points down the gradient of n;
#   (d) κ (u^τ)² equals its closed form.
# The other tests check the EOS at very low T, the diffusivity that limits the timestep, and charge conservation
# in a full run.
#
#   julia --project=. test/test_density_frame_flux.jl

using Test, Printf
using SpecialFunctions
using CSV, Tables

include(joinpath(@__DIR__, "..", "main.jl"))
using .hydro

const FMGEV = 0.19733
const DST   = 0.2
const TBG   = 0.30          # constant background temperature [GeV]

# Minimal density-frame model.
function make_df_model()
    eos = hydro.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
    layout = hydro.StateLayout([:Dtau,:Sr,:E,:Pi,:piR,:piEta]; odd_syms=[:Sr])
    return hydro.IdealDiffViscModel(eos, layout, hydro.IdealPrimRec(),
        # charge diffusion
        true, :alpha, DST, 0.0, 0.0,
        0.02, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        false,
        false, 0, false, false,
        # viscosity (disabled)
        false, false, hydro.QGPViscosity(0.0, 1.0), hydro.ZeroBulkViscosity(),
        0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0,
        0.0, 0.0,
        false, false,
        false, false,
        # charge-sector closure
        :density_frame)
end

@testset "Density-frame charge flux (J^r_D = -κ(u^τ)²∂_rα)" begin
    model = make_df_model()
    L = hydro.layout(model)
    grid = hydro.make_grid(200; rmax=15.0, nghost=3)
    τ = 1.0

    Ntot = length(grid.rC)
    Nvars = 6
    U = zeros(Float64, Nvars, Ntot)
    work = hydro.make_work(U)

    # Gaussian μ(r) at constant T without flow (y = 0, u^τ = 1), so that ∂_r α ≠ 0.
    σ = 4.0
    for i in 1:Ntot
        r = grid.rC[i]
        work.yT[i] = log(TBG)                 # T = exp(yT)
        work.y[i]  = 0.0                       # u^τ = 1
        μ = 1.5 + 0.3*exp(-r^2/(2σ^2))        # chemical potential [GeV]
        work.mu[i]    = μ
        work.alpha[i] = μ / TBG               # α = μ/T
        # density that increases with α
        work.n[i] = 1e-2 * exp((μ - 1.5)/TBG)
        work.ok[i] = true
    end
    fill!(work.Fh, 0.0)

    hydro.add_density_frame_charge_flux!(work, grid, τ, model)

    ng = grid.nghost
    i0 = ng + 1
    iL = Ntot - ng
    invdr = 1.0/grid.dr

    maxrel = 0.0
    downgradient_ok = true
    for i in i0:iL
        dαdr = (work.alpha[i+1] - work.alpha[i]) * invdr
        Tf   = 0.5*(exp(work.yT[i]) + exp(work.yT[i+1]))
        μf   = 0.5*(work.mu[i] + work.mu[i+1])
        nf   = 0.5*(work.n[i]  + work.n[i+1])
        uτf  = 0.5*(cosh(work.y[i]) + cosh(work.y[i+1]))
        κf   = hydro.diff_kappa(Tf, μf, nf, model)
        expected = τ * (-κf * uτf^2 * dαdr)
        got = work.Fh[L.iDtau, i]
        denom = max(abs(expected), 1e-30)
        maxrel = max(maxrel, abs(got - expected)/denom)
        # (c) the flux opposes the gradient of α, and so of n
        if abs(dαdr) > 1e-8
            downgradient_ok &= (sign(got) == -sign(dαdr))
        end
    end

    # (a) flux formula
    @test maxrel < 1e-12
    # (b), (c) down-gradient without flow
    @test downgradient_ok

    # (d) κ (u^τ)² with diff_kappa = kappa_coeff*n/T/fmGeV = DsT*n/T*ħc, since fmGeV = 1/ħc
    let T=TBG, μ=1.6, n=2e-2, uτ=cosh(0.7)
        κ = hydro.diff_kappa(T, μ, n, model)
        kmax = κ * uτ^2
        @test kmax > 0.0
        @test isapprox(kmax, DST*n/T*FMGEV * uτ^2; rtol=2e-4)   # FMGEV = ħc here
    end
end

# --- EOS at low T, timestep limit, full run ---

@testset "eos_Pne is total down to T_MIN (no AmosException)" begin
    # besselkx throws for x = m/T ≳ 1e10. The fallback for failed cells evaluates the EOS at T_MIN = 1e-20, where
    # x = 1.5e20, so eos_Pne has to work there.
    eos = hydro.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
    for T in (hydro.T_MIN, 1e-18, 1e-12, 1e-10, 1e-8, 1e-4, 0.05, 0.15, 0.3, 0.6)
        P, n, e = hydro.eos_Pne(T, 0.0, eos)
        @test isfinite(P) && isfinite(n) && isfinite(e)
        @test P >= 0.0 && n >= 0.0 && e >= 0.0
    end
    # the asymptotic branch of safe_besselkx agrees with besselkx where that is valid
    for ν in (1, 2), x in (1e2, 1e3, 1e4, 1e6, 1e9)
        @test isapprox(hydro.safe_besselkx(ν, x),
                       SpecialFunctions.besselkx(ν, x); rtol=1e-12)
    end
end

@testset "DF parabolic dt cap uses D_eff = κ(uτ)²/(∂n/∂α)" begin
    # The flux −κ(u^τ)²∂_rα is integrated explicitly while n is evolved, so the diffusivity that limits the step is
    # D_eff = κ(u^τ)²/(∂n/∂α). For a Boltzmann gas ∂n/∂α = n, and a limit from κ(u^τ)² alone would be unstable.
    model = make_df_model()
    T, α = 0.25, 2.0
    dndα = hydro.diff_dn_dalpha(T, α, model)
    _, n, _ = hydro.eos_Pne(T, α*T, model.eos)
    # n ∝ e^α at fixed T, so ∂n/∂α = n
    @test isapprox(dndα, n; rtol=1e-3)
    @test dndα > 0.0

    # the limit is tighter by 1/n than the one from κ(u^τ)²
    uτ = cosh(0.4)
    κ = hydro.diff_kappa(T, α*T, n, model)
    Deff = κ*uτ^2/dndα
    @test Deff > κ*uτ^2          # n < 1 here
    @test isapprox(Deff, κ*uτ^2/n; rtol=1e-3)
end

@testset "DF end-to-end charge conservation (catches the dt-cap instability)" begin
    # a run past τ ≈ 1.8, where a step limit from κ(u^τ)² alone becomes unstable and creates charge
    mktempdir() do out
        hydro.run_sim_ideal_diff_visc(; outdir=out, Nr=200, rmax=15.0, nghost=3,
            τ0=0.4, τfinal=2.2, charge_mode=:density_frame, enable_diff=true,
            DsT=0.24, diffusion_drive=:alpha, enable_shear=false, enable_bulk=false,
            dump_dt=0.3, init_csv=nothing, time_integrator=:ssprk2, log_every=10^9,
            postprocess=false)   # postprocessing writes outside `outdir`

        Q = Float64[]
        for f in sort(readdir(out))
            (startswith(f, "snapshot_tau_") && endswith(f, ".csv") &&
             !endswith(f, "_meta.csv")) || continue
            tbl = CSV.File(joinpath(out, f))
            c(nm) = Float64.(getproperty(tbl, Symbol(nm)))
            r, J, tv = c("r"), c("Jtau"), c("tau")
            push!(Q, 2π*(r[2]-r[1])*sum(r .* J)*tv[1])
        end
        @test length(Q) >= 5
        drift = maximum(abs.(Q .- Q[1])) / abs(Q[1])
        @test drift < 1e-6        # ~5e-10 in this run
    end
end
