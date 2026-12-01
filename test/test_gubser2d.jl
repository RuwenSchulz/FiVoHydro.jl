# test/test_gubser2d.jl: ideal Gubser flow in the 2+1D solver against the analytic solution.
#
# Gubser flow is an exact solution of ideal conformal hydrodynamics with radial flow. The test measures the error
# and its convergence order, and checks that the (x,y) grid does not create azimuthal structure. Two checks come
# first:
#
#   1. the EOS is conformal in the range used. `ConformalHQEOS` has a massive heavy-quark part, which the fugacity
#      α = −20 suppresses;
#   2. the analytic T and u^r satisfy the entropy equation
#          (1/τ) ∂_τ(τ s u^τ) + (1/r) ∂_r(r s u^r) = 0,   s ~ T³.
#
# Run: julia -t auto --project=. test/test_gubser2d.jl

using Printf
using Test

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main.jl"))      # the Gubser formulas
include(joinpath(_ROOT, "main2D.jl"))
using .hydro
using .hydro2d
const H = hydro2d

# --- Gubser parameters ---
const QG    = 1.0        # 1/fm
const TAU0  = 1.0        # fm/c
const TC0   = 0.6        # GeV at (tau0, r=0)
const ALPHA = -20.0      # fugacity, μ = α T
const BOX   = 10.0       # fm, half width of the box
const RCMP  = 3.0        # fm, comparison radius

const EOS    = H.ConformalHQEOS()
const TSCALE = hydro.gubser_Tscale_from_center_T(TAU0, QG, TC0)

Tana(τ, r)  = hydro.gubser_temperature(τ, r, QG, TSCALE)
urana(τ, r) = hydro.gubser_ur(τ, r, QG)

# --- check 1 ---
"""Maximum of |e/(3P) − 1| in the range of the test, and its temperature."""
function conformality_residual()
    worst = 0.0; Tw = 0.0
    for τ in (TAU0, 2.0, 3.0), r in 0.0:0.25:RCMP
        T = Tana(τ, r)
        P, _, e = H.eos_Pne(T, ALPHA*T, EOS)
        d = abs(e/(3P) - 1)
        d > worst && (worst = d; Tw = T)
    end
    return worst, Tw
end

# --- check 2 ---
"""Finite-difference residual of ∂_μ(s u^μ) = 0 for the analytic solution, relative to the size of its terms."""
function analytic_entropy_residual()
    h = 1e-4
    worst = 0.0
    for τ in (1.2, 2.0, 3.0), r in 0.5:0.25:RCMP
        s(τ_, r_) = Tana(τ_, r_)^3
        uτ(τ_, r_) = sqrt(1 + urana(τ_, r_)^2)
        f1(τ_) = τ_ * s(τ_, r) * uτ(τ_, r)
        f2(r_) = r_ * s(τ, r_) * urana(τ, r_)
        d1 = (f1(τ+h) - f1(τ-h))/(2h) / τ
        d2 = (f2(r+h) - f2(r-h))/(2h) / r
        scale = max(abs(d1), abs(d2))
        scale > 0 && (worst = max(worst, abs(d1 + d2)/scale))
    end
    return worst
end

# --- the solver run ---
"""Evolve ideal Gubser flow on an (x,y) grid and return the errors at τf."""
function run_gubser(N, τf)
    g = H.make_grid2d(N, N; xmax = BOX, ymax = BOX)
    m = H.build_model_2d(; eos = EOS, enable_shear = false, enable_bulk = false,
                           enable_diff = false)
    L = m.layout
    U = H.allocate_state(g, m); wk = H.make_work(g, m)
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        x = g.xC[ix]; y = g.yC[iy]; r = hypot(x, y)
        ur = urana(TAU0, r)
        ux = r > 0 ? ur*x/r : 0.0
        uy = r > 0 ? ur*y/r : 0.0
        H.set_cell!(U, H.lin(g, ix, iy), Tana(TAU0, r), ALPHA, ux, uy, TAU0, m)
    end

    ng = g.nghost
    # τ ∫ s u^τ dx dy inside r ≤ RCMP, up to a constant
    Sof(work) = begin
        acc = 0.0
        for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
            i = H.lin(g, ix, iy)
            hypot(g.xC[ix], g.yC[iy]) <= RCMP || continue
            T = exp(work.yT[i]); uτ = sqrt(1 + work.ux[i]^2 + work.uy[i]^2)
            acc += T^3 * uτ
        end
        acc * g.dx * g.dy
    end
    H.rhs_2d!(wk.k, U, g, TAU0, m, wk)
    S0 = TAU0 * Sof(wk)

    t0 = time()
    res = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = 0.15, CFLτ = 0.05, work = wk)
    @assert res.ok
    H.update_primitives_2d!(U, g, res.τ, m, wk)
    τ = res.τ

    # errors against the analytic solution, r ≤ RCMP
    sT = 0.0; sTa = 0.0; sU = 0.0; sUa = 0.0
    eTinf = 0.0; eUinf = 0.0; ncmp = 0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        x = g.xC[ix]; y = g.yC[iy]; r = hypot(x, y)
        r <= RCMP || continue
        i = H.lin(g, ix, iy); ncmp += 1
        Tn = exp(wk.yT[i]); Ta = Tana(τ, r)
        ur = urana(τ, r)
        uxa = r > 0 ? ur*x/r : 0.0; uya = r > 0 ? ur*y/r : 0.0
        sT += (Tn - Ta)^2; sTa += Ta^2
        sU += (wk.ux[i] - uxa)^2 + (wk.uy[i] - uya)^2
        sUa += uxa^2 + uya^2
        eTinf = max(eTinf, abs(Tn - Ta)/Ta)
        eUinf = max(eUinf, hypot(wk.ux[i]-uxa, wk.uy[i]-uya)/max(hypot(uxa,uya), 1e-3))
    end
    L2T = sqrt(sT/sTa); L2U = sqrt(sU/max(sUa, 1e-30))

    # the solution is radially symmetric, so T must be symmetric under x <-> y
    asym = 0.0
    for k in 0:(g.Nx-1), l in 0:(g.Ny-1)
        i = H.lin(g, ng+1+k, ng+1+l); j = H.lin(g, ng+1+l, ng+1+k)
        hypot(g.xC[ng+1+k], g.yC[ng+1+l]) <= RCMP || continue
        a = exp(wk.yT[i]); b = exp(wk.yT[j])
        asym = max(asym, abs(a-b)/max(a, b))
    end
    # Grid imprinting: spread of T/T_analytic(r) on rings. T itself varies across a ring.
    rings = Dict{Int,Vector{Float64}}()
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        r = hypot(g.xC[ix], g.yC[iy]); r <= RCMP || continue
        r > 0.5 || continue                       # without the origin
        k = round(Int, r/0.25)
        push!(get!(rings, k, Float64[]),
              exp(wk.yT[H.lin(g, ix, iy)])/Tana(τ, r))
    end
    ringspread = 0.0
    for (_, v) in rings
        length(v) >= 8 || continue
        ringspread = max(ringspread, maximum(v) - minimum(v))
    end

    # The entropy inside the fixed disc decreases because the flow carries it out (−11.6 %), so it is compared with
    # the analytic entropy in the same disc.
    Sana = 0.0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        r = hypot(g.xC[ix], g.yC[iy]); r <= RCMP || continue
        Sana += Tana(τ, r)^3 * sqrt(1 + urana(τ, r)^2)
    end
    Sana *= τ * g.dx * g.dy
    S1 = τ * Sof(wk)
    dS = (S1 - S0)/S0                     # outflow, printed only
    eS = (S1 - Sana)/Sana                 # the error
    @printf("  N=%3d dx=%.4f tau=%.1f | L2(T)=%.3e Linf(T)=%.3e | L2(u)=%.3e Linf(u)=%.3e | x<->y=%.2e ring=%.3e | S err=%+.3e (outflow %+.3f) | %5.1fs\n",
            N, g.dx, τ, L2T, eTinf, L2U, eUinf, asym, ringspread, eS, dS, time()-t0)
    return (; L2T, L2U, eTinf, eUinf, asym, ringspread, dS, eS, ncmp)
end

@testset "G1 — Gubser flow (analytic 2-D acceptance test)" begin
    # check 1
    cres, Tw = conformality_residual()
    @printf("  EOS conformality over the Gubser range: max|e/(3P)-1| = %.3e (at T=%.3f GeV)\n", cres, Tw)
    @test cres < 1e-6

    # check 2
    ares = analytic_entropy_residual()
    @printf("  analytic solution, FD residual of d_mu(s u^mu)=0: %.3e (relative)\n", ares)
    @test ares < 1e-6

    # the solver
    println("  --- ideal Gubser, tau = 1 -> 2 fm/c ---")
    rs = [run_gubser(N, 2.0) for N in (100, 200, 400)]

    for r in rs
        @test r.ncmp > 100
        @test isfinite(r.L2T) && isfinite(r.L2U)
    end

    # accuracy at the finest resolution
    @test rs[end].L2T < 5e-3
    @test rs[end].L2U < 5e-2

    # MUSCL with SSPRK2 is second order on smooth data, and the limiter reduces this at extrema
    oT = [log2(rs[k].L2T/rs[k+1].L2T) for k in 1:2]
    oU = [log2(rs[k].L2U/rs[k+1].L2U) for k in 1:2]
    @printf("  convergence order  T: %.2f, %.2f   u: %.2f, %.2f\n", oT[1], oT[2], oU[1], oU[2])
    @test oT[2] > 1.3
    @test oU[2] > 1.3

    # x <-> y symmetry to round-off
    for r in rs
        @test r.asym < 1e-12
    end
    # grid imprinting must converge to zero
    @printf("  ring spread of T/T_analytic: %.3e -> %.3e -> %.3e (must converge)\n",
            rs[1].ringspread, rs[2].ringspread, rs[3].ringspread)
    @test rs[3].ringspread < rs[1].ringspread
    @test rs[3].ringspread < 5e-3

    # the error of the entropy must converge to zero
    @printf("  entropy: physical outflow %+.3f (resolution-independent) | error vs analytic %+.3e -> %+.3e -> %+.3e\n",
            rs[3].dS, rs[1].eS, rs[2].eS, rs[3].eS)
    @test abs(rs[3].eS) < abs(rs[1].eS)
    @test abs(rs[3].eS) < 1e-3
end
