#!/usr/bin/env julia
# test_bjorken_m2_2d.jl: the evolved charm second moment in 2+1D against its Bjorken equations
#
# On a Bjorken medium at rest the consistent second moment has two numbers, π^η_η and Π_Q, driven by the expansion and
# the cooling. The medium follows e' = −(e + P)/τ with the lattice equation of state and nτ is constant. The reference
# integrates these ordinary differential equations with its own coefficients. The solver is first order in Δτ, so two
# steps are extrapolated before the comparison.
#
#   julia --project=. test/test_bjorken_m2_2d.jl
using Test, Printf, SpecialFunctions, Logging
include(joinpath(@__DIR__, "..", "main2D.jl")); using .hydro2d; const H = hydro2d

const EOS = H.LatticeHRGEOS(canon_factor = 1.0)
const T0, TAU0, ALPHA0, DST, MQ = 0.45, 0.4, -3.0, 0.116, 1.5
const HBC = 1/H.fmGeV
Kx(ν, z) = besselkx(ν, z)
density(T, α) = (z = MQ/T; 6*T*MQ^2/(2π^2)*exp(α - z)*Kx(2, z)/HBC^3)
Pe(T) = (x = H.eos_Pne(T, 0.0, EOS); (x[1], x[3]))
dedT(T) = (h = 1e-5*T; (Pe(T + h)[2] - Pe(T - h)[2])/2h)

function rates((T, p, Π), τ)
    z = MQ/T; K2, K3, K4 = Kx(2, z), Kx(3, z), Kx(4, z); K5 = K3 + 8K4/z
    P, e = Pe(T)
    dT = -(e + P)/τ/dedT(T)
    n = density(T0, ALPHA0)*TAU0/τ
    Ds = DST/T*HBC; τn = Ds*z*K3/K2; τM = τn*K4*K2/(2K3^2)
    dlnC = z*((K3 + K5)/2K4 - (K2 + K4)/2K3)
    ηbar = τn*n*T/2; AB = 5 + z*K2/K3
    Dα = -1/τ - (3 + z*Kx(1, z)/K2)*dT/T
    θ, σ = 1/τ, 2/(3τ)
    geo = τM*(5θ/3 + dlnC*dT/T); πσ = 1.5p*σ
    (dT, -(p + geo*p + 2τM*(p*σ - πσ/3) + 2τM*Π*σ + 2ηbar*σ)/τM,
     -(Π + geo*Π + 2τM*πσ/3 + ηbar*(Dα + AB*dT/T + 5θ/3))/τM)
end

function reference(ts; nsub = 100)
    y = (T0, 0.0, 0.0); out = [y]
    ax(a, b, s) = map((x, y) -> x + s*y, a, b)
    for k in 2:length(ts)
        h = (ts[k] - ts[k-1])/nsub; t = ts[k-1]
        for _ in 1:nsub
            k1 = rates(y, t); k2 = rates(ax(y, k1, h/2), t + h/2); k3 = rates(ax(y, k2, h/2), t + h/2); k4 = rates(ax(y, k3, h), t + h)
            y = map((y, a, b, c, d) -> y + h/6*(a + 2b + 2c + d), y, k1, k2, k3, k4); t += h
        end
        push!(out, y)
    end
    out
end

function solve(ts, CFLτ)
    m = H.build_model_2d(; eos = EOS, enable_diff = true, kappa_coeff = DST, consistent_fm = true, consistent_m2 = true,
                           vacuum_n_lo = 0.0, vacuum_n_hi = 0.0)
    g = H.make_grid2d(10, 10; xmax = 4.0, ymax = 4.0)
    U = H.allocate_state(g, m)
    for i in 1:g.Ntot; H.set_cell!(U, i, T0, ALPHA0, 0.0, 0.0, TAU0, m); end
    wk = H.make_work(g, m); out = [(T0, 0.0, 0.0)]; τ = TAU0
    for k in 2:length(ts)
        τ = H.run_sim_2d!(U, g, m; τ0 = τ, τfinal = ts[k], CFLτ, bc = :periodic, work = wk, reset_history = (k == 2)).τ
        f = H.fields_2d(g, U, wk, m)
        push!(out, (f.T[4, 4], f.pQeta[4, 4], f.PiQ[4, 4]))
    end
    out
end

@testset "Bjorken charm second moment (2+1D)" begin
    ts = collect(range(TAU0, 4.0; length = 19))
    ref = reference(ts)
    a, b = solve(ts, 0.01), solve(ts, 0.005)
    peak(j) = maximum(abs(r[j]) for r in ref)
    for (j, name, tol) in ((2, "pi^eta_eta", 2e-2), (3, "Pi_Q", 2e-2))
        e1 = maximum(abs(a[k][j] - ref[k][j]) for k in eachindex(ts))/peak(j)
        e2 = maximum(abs(b[k][j] - ref[k][j]) for k in eachindex(ts))/peak(j)
        ex = maximum(abs(2b[k][j] - a[k][j] - ref[k][j]) for k in eachindex(ts))/peak(j)
        @printf("  %-11s error / peak: %.3e (CFLtau 0.01)  %.3e (0.005)  extrapolated %.3e\n", name, e1, e2, ex)
        @test 1.5 < e1/e2 < 2.5
        @test ex < tol
    end
end
