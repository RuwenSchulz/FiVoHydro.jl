# test/test_gubser_viscous2d.jl: viscous Gubser flow in the 2+1D solver against an ODE solution.
#
# Gubser flow is fixed by the conformal symmetry, so u^μ is that of the ideal case and only T and π change. After
# a Weyl rescaling of Milne space by 1/τ², in de Sitter coordinates, the fluid is at rest with
#     θ̂ = 2 tanh ρ,   σ̂^η_η = −(2/3) tanh ρ,   σ̂^θ_θ = σ̂^φ_φ = +(1/3) tanh ρ.
# With π̄ = π^η_η/(e+P), which is Weyl invariant, energy conservation and the IS shear equation with
# δ_ππ = (4/3) τ_π give
#
#     dT̂/dρ = −(2/3) T̂ tanh ρ + (1/3) T̂ π̄ tanh ρ
#     dπ̄/dρ = −(4/3) π̄² tanh ρ − π̄/τ̂_π + (4/15) tanh ρ ,     τ̂_π = 5 (η/s)/T̂ .
#
# The δ_ππ term cancels the (8/3) π̄ tanh ρ from the chain rule. Two checks of the ODE solution come first:
#
#  1. for η/s → 0 it is T̂ = T̂₀ cosh^{−2/3}(ρ), the `gubser_temperature` of the code;
#  2. at small τ_π the shear is close to Navier-Stokes, π̄_NS = (4/3)(η/s) tanh ρ/T̂.
#
# The comparison uses small η/s, where the result depends little on τ_π.

using Printf
using Test

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main.jl"))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro
using .hydro2d
const H = hydro2d

const QG    = 1.0
const TAU0  = 1.0
const TH0   = 0.6            # T̂ at ρ = 0, equal to T(τ0, r = 0) for τ0 = 1
const ALPHA = -20.0
const BOX   = 10.0
const RCMP  = 3.0
const EOS   = H.ConformalHQEOS()
# τ_π = 5 (η/s)/T needs T in fm⁻¹
const INVFMGEV = 1/0.1973269804

ρ_of(τ, r) = asinh(-(1 - QG^2*τ^2 + QG^2*r^2)/(2QG*τ))
urana(τ, r) = hydro.gubser_ur(τ, r, QG)

"""RK4 for (T̂, π̄), forward in ρ. Backward integration is unstable, since the relaxation term amplifies round-off
like exp(|Δρ|/τ̂_π). Forward, π̄ relaxes within a few τ̂_π, so the initial value (Navier-Stokes, or 0 with
`seed_ns = false`) does not matter (tested below)."""
function solve_ode(ηs; ρmin = -6.0, ρmax = 2.0, n = 400_000, seed_ns = true)
    h = (ρmax - ρmin)/n
    ρs = collect(range(ρmin, ρmax; length = n+1))
    Th = zeros(n+1); pb = zeros(n+1)
    f(ρ, T, p) = begin
        th = tanh(ρ)
        τπ = ηs > 0 ? 5*ηs/(max(T, 1e-12)*INVFMGEV) : 0.0
        dT = -(2/3)*T*th + (1/3)*T*p*th
        dp = ηs > 0 ? -(4/3)*p*p*th - p/τπ + (4/15)*th : 0.0
        (dT, dp)
    end
    # initial temperature from the ideal solution
    Th[1] = TH0*cosh(ρmin)^(-2/3)
    pb[1] = (ηs > 0 && seed_ns) ? (4/3)*ηs*tanh(ρmin)/(Th[1]*INVFMGEV) : 0.0
    for i in 1:n
        T = Th[i]; p = pb[i]; ρ = ρs[i]
        k1 = f(ρ, T, p); k2 = f(ρ+h/2, T+h/2*k1[1], p+h/2*k1[2])
        k3 = f(ρ+h/2, T+h/2*k2[1], p+h/2*k2[2]); k4 = f(ρ+h, T+h*k3[1], p+h*k3[2])
        Th[i+1] = T + h/6*(k1[1]+2k2[1]+2k3[1]+k4[1])
        pb[i+1] = p + h/6*(k1[2]+2k2[2]+2k3[2]+k4[2])
    end
    return ρs, Th, pb
end

"""Linear lookup on the uniform ρ grid."""
function mk_interp(ρs, v)
    lo = ρs[1]; h = ρs[2]-ρs[1]; n = length(ρs)
    return function (ρ)
        t = (ρ - lo)/h
        j = clamp(floor(Int, t) + 1, 1, n-1)
        w = t - (j-1)
        (1-w)*v[j] + w*v[j+1]
    end
end

"""Initialise the 2-D state from the ODE solution at proper time τ."""
function seed!(U, g, m, τ, That, pibar)
    L = m.layout
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        x = g.xC[ix]; y = g.yC[iy]; r = hypot(x, y)
        ρ = ρ_of(τ, r)
        T = That(ρ)/τ
        ur = urana(τ, r); γ = sqrt(1 + ur^2)
        ux = r > 0 ? ur*x/r : 0.0; uy = r > 0 ? ur*y/r : 0.0
        P, _, e = H.eos_Pne(T, ALPHA*T, m.eos)
        Πη = pibar(ρ)*(e + P)
        # π^{μν} = Π_η [ −(1/2)(e_r e_r + e_φ e_φ) + e_η e_η ], with
        # e_r = (u_r, γ x/r, γ y/r, 0), e_φ = (0, −y/r, x/r, 0)
        if r > 1e-12
            c = x/r; sφ = y/r
            pixx = Πη*(-(1/2)*(γ^2*c^2 + sφ^2))
            piyy = Πη*(-(1/2)*(γ^2*sφ^2 + c^2))
            pixy = Πη*(-(1/2)*c*sφ*(γ^2 - 1))
        else
            pixx = -Πη/2; piyy = -Πη/2; pixy = 0.0
        end
        H.set_cell!(U, H.lin(g, ix, iy), T, ALPHA, ux, uy, τ, m;
                    pixx = pixx, pixy = pixy, piyy = piyy)
    end
    H.finalize_ic!(U, g, m; τ0 = τ)
end

"""Run the solver and return the errors of T and π̄ against the ODE at τf."""
function run_visc(N, ηs, τf, That, pibar)
    g = H.make_grid2d(N, N; xmax = BOX, ymax = BOX)
    m = H.build_model_2d(; eos = EOS, enable_shear = true, eta_over_s = ηs,
                           tauShear_coeff = 0.2, deltaShear_factor = 4/3,
                           enable_bulk = false, enable_diff = false)
    L = m.layout
    U = H.allocate_state(g, m); wk = H.make_work(g, m)
    seed!(U, g, m, TAU0, That, pibar)
    t0 = time()
    res = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = 0.15, CFLτ = 0.05, work = wk)
    @assert res.ok
    H.update_primitives_2d!(U, g, res.τ, m, wk)
    τ = res.τ; ng = g.nghost
    sT = 0.0; sTa = 0.0; sp = 0.0; spa = 0.0; asym = 0.0; nc = 0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        x = g.xC[ix]; y = g.yC[iy]; r = hypot(x, y); r <= RCMP || continue
        i = H.lin(g, ix, iy); nc += 1
        ρ = ρ_of(τ, r)
        Ta = That(ρ)/τ; Tn = exp(wk.yT[i])
        sT += (Tn - Ta)^2; sTa += Ta^2
        Pn = wk.P[i]; en = wk.e[i]
        pbn = H.phys_from_stored(U[L.iPieta, i])/(en + Pn)
        pba = pibar(ρ)
        sp += (pbn - pba)^2; spa += pba^2
        j = H.lin(g, ng+1+(iy-ng-1), ng+1+(ix-ng-1))
        a = exp(wk.yT[i]); b = exp(wk.yT[j])
        asym = max(asym, abs(a-b)/max(a,b))
    end
    L2T = sqrt(sT/sTa); L2p = spa > 0 ? sqrt(sp/spa) : NaN
    @printf("    N=%3d eta/s=%.3f tau=%.1f | L2(T)=%.3e  L2(pibar)=%.3e | x<->y=%.2e | %5.1fs\n",
            N, ηs, τ, L2T, L2p, asym, time()-t0)
    return (; L2T, L2p, asym, nc)
end

@testset "G1v — viscous Gubser" begin
    # check 1: η/s → 0 gives the ideal formula of the code
    ρs0, Th0, pb0 = solve_ode(0.0)
    Ti0 = mk_interp(ρs0, Th0)
    Tscale = hydro.gubser_Tscale_from_center_T(TAU0, QG, Ti0(0.0))
    worst = 0.0
    for τ in (1.0, 1.5, 2.0), r in 0.0:0.25:RCMP
        a = Ti0(ρ_of(τ, r))/τ
        b = hydro.gubser_temperature(τ, r, QG, Tscale)
        worst = max(worst, abs(a-b)/b)
    end
    @printf("  ODE at eta/s=0 vs the code's analytic ideal Gubser: max rel diff %.3e\n", worst)
    @test worst < 1e-8
    @test maximum(abs.(pb0)) == 0.0

    # check 2: the shear is close to Navier-Stokes
    for ηs in (0.005, 0.02)
        ρs, Th, pb = solve_ode(ηs)
        Ti = mk_interp(ρs, Th); Pi = mk_interp(ρs, pb)
        w = 0.0
        for ρ in -3.0:0.1:1.0
            abs(ρ) > 0.2 || continue
            ns = (4/3)*ηs*tanh(ρ)/(Ti(ρ)*INVFMGEV)
            w = max(w, abs(Pi(ρ) - ns)/abs(ns))
        end
        @printf("  eta/s=%.3f: max deviation of pibar from Navier-Stokes = %.3e  (max|pibar| = %.4f)\n",
                ηs, w, maximum(abs.(pb)))
        @test w < 0.5
        @test all(isfinite, pb) && all(>(0), Th)

        # the initial value of π̄ does not matter once the transient has decayed
        _, _, pb2 = solve_ode(ηs; seed_ns = false)
        Pi2 = mk_interp(ρs, pb2)
        d = maximum(abs(Pi(ρ) - Pi2(ρ)) for ρ in -3.0:0.05:1.0)
        @printf("    attractor: |pibar(seed=NS) - pibar(seed=0)| over the comparison range = %.3e\n", d)
        @test d < 5e-2
    end

    # the solver
    for ηs in (0.005, 0.02)
        println("  --- viscous Gubser, eta/s = $ηs, tau = 1 -> 2 ---")
        ρs, Th, pb = solve_ode(ηs)
        Ti = mk_interp(ρs, Th); Pi = mk_interp(ρs, pb)
        rs = [run_visc(N, ηs, 2.0, Ti, Pi) for N in (100, 200, 400)]
        for r in rs
            @test r.nc > 100
            @test r.asym < 1e-11
        end
        oT = log2(rs[2].L2T/rs[3].L2T)
        op = log2(rs[2].L2p/rs[3].L2p)
        @printf("    convergence order  T: %.2f   pibar: %.2f\n", oT, op)
        @test rs[end].L2T < 5e-3
        @test rs[end].L2p < 8e-2
        @test oT > 1.0
        @test op > 0.7
    end
end
