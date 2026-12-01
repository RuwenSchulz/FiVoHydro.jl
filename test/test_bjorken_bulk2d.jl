# test/test_bjorken_bulk2d.jl: the bulk pressure on Bjorken flow in the 2+1D solver, for finite Π/P.
#
# With u^i = 0 and θ = 1/τ the bulk sector reduces to
#
#     de/dτ = −(e + P + Π)/τ
#     dΠ/dτ = (−Π − ζ/τ)/τ_Π
#
# (no δ_ΠΠ term). The reference integrates these equations with RK4. It uses the solver's `bulk_coeffs_2d` for ζ
# and τ_Π, so the test covers the relaxation update and its coupling to the energy equation, and not the
# coefficients (test_sound2d.jl tests ζ). T is obtained from e by bisection, which is possible because charm
# does not contribute to P and e in this EOS (tested below).

using Printf
using Test

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro2d
const H = hydro2d

# ζ peaks at T = 0.175 GeV. Cooling from 0.30 GeV over τ = 0.4 to 6 passes through the peak, so |Π|/P is ~10%.
const T0    = 0.30
const ALPHA = -4.2
const TAU0  = 0.4

"""T from e by bisection, for dP/dμ = 0."""
function T_of_e(e_target, eos)
    lo, hi = 1e-4, 5.0
    for _ in 1:200
        mid = 0.5*(lo+hi)
        (_, _, em) = H.eos_Pne(mid, 0.0, eos)
        (em < e_target) ? (lo = mid) : (hi = mid)
    end
    return 0.5*(lo+hi)
end

"""RK4 integration of the Bjorken equations with bulk pressure. Returns e(τf), Π(τf), T(τf)."""
function bjorken_bulk_exact(model, τf; n = 400_000)
    eos = model.eos
    P0, n0, e0 = H.eos_Pne(T0, ALPHA*T0, eos)
    h = (τf - TAU0)/n
    e = e0; Π = 0.0; τ = TAU0
    rhs(τ, e, Π) = begin
        T = T_of_e(e, eos)
        P, nn, ee = H.eos_Pne(T, ALPHA*T, eos)
        ζ, τΠ = H.bulk_coeffs_2d(T, ALPHA*T, nn, ee, P, model)
        (-(e + P + Π)/τ, (-Π - ζ/τ)/max(τΠ, 1e-12))
    end
    for _ in 1:n
        k1 = rhs(τ, e, Π)
        k2 = rhs(τ+h/2, e+h/2*k1[1], Π+h/2*k1[2])
        k3 = rhs(τ+h/2, e+h/2*k2[1], Π+h/2*k2[2])
        k4 = rhs(τ+h,   e+h*k3[1],   Π+h*k3[2])
        e += h/6*(k1[1]+2k2[1]+2k3[1]+k4[1])
        Π += h/6*(k1[2]+2k2[2]+2k3[2]+k4[2])
        τ += h
    end
    return e, Π, T_of_e(e, eos)
end

function run_solver(ζs, τf; N = 24, CFL = 0.15)
    g = H.make_grid2d(N, N; xmax = 4.0, ymax = 4.0)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_shear = false,
                           enable_bulk = true, zeta_over_s = ζs, tauPi_coeff = 15.0,
                           enable_diff = false)
    L = m.layout
    U = H.allocate_state(g, m); wk = H.make_work(g, m)
    H.initialize_uniform!(U, g, m, TAU0; T0 = T0, alpha0 = ALPHA)
    r = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = CFL, CFLτ = 0.05, work = wk)
    @assert r.ok
    H.update_primitives_2d!(U, g, r.τ, m, wk)
    ng = g.nghost; i0 = H.lin(g, ng + N÷2, ng + N÷2)
    # nothing may vary in x, y
    Tspread = 0.0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = H.lin(g, ix, iy)
        Tspread = max(Tspread, abs(exp(wk.yT[i]) - exp(wk.yT[i0]))/exp(wk.yT[i0]))
    end
    return (T = exp(wk.yT[i0]), e = wk.e[i0], P = wk.P[i0],
            Π = H.phys_from_stored(U[L.iPi, i0]), τ = r.τ, Tspread, m)
end

@testset "G0b — nonlinear bulk on Bjorken flow" begin
    eos = H.LatticeHRGEOS()

    # T(e) is a function of one variable only if charm does not contribute to P and e
    P1, n1, e1 = H.eos_Pne(0.30,  0.0, eos)
    P2, n2, e2 = H.eos_Pne(0.30, -2.0, eos)
    @printf("  dP/dmu = 0 check: P(mu=0) = %.10e vs P(mu=-2) = %.10e  (n = %.3e, %.3e)\n",
            P1, P2, n1, n2)
    @test abs(P1 - P2)/P1 < 1e-12
    @test abs(e1 - e2)/e1 < 1e-12

    for ζs in (0.05, 0.15, 0.30)
        τf = 6.0
        r = run_solver(ζs, τf)
        ee, Πe, Te = bjorken_bulk_exact(r.m, τf)
        dT = abs(r.T - Te)/Te
        dΠ = abs(r.Π - Πe)/max(abs(Πe), 1e-30)
        @printf("  zeta/s=%.2f | T %.8f vs %.8f (%.2e) | Pi %+.8f vs %+.8f (%.2e) | |Pi|/P = %.4f | x,y spread %.1e\n",
                ζs, r.T, Te, dT, r.Π, Πe, dΠ, abs(r.Π)/r.P, r.Tspread)
        @test r.Tspread < 1e-12          # the state must stay transversely uniform
        @test dT < 1e-3
        # below 1% at this timestep; the CFL scan below shows that the rest is a timestep error
        @test dΠ < 1e-2
        @test abs(r.Π)/r.P > 0.05        # |Π|/P must be sizeable
    end

    # the remaining difference must fall with the timestep
    println("  --- convergence in CFL at zeta/s = 0.15 ---")
    ee, Πe, Te = bjorken_bulk_exact(run_solver(0.15, 6.0; CFL = 0.15).m, 6.0)
    prev = 0.0; prevP = 0.0; lastP = 0.0
    for CFL in (0.20, 0.10, 0.05, 0.025)
        r = run_solver(0.15, 6.0; CFL = CFL)
        dT = abs(r.T - Te)/Te
        dP = abs(r.Π - Πe)/abs(Πe)
        @printf("    CFL=%.3f  |dT|/T = %.3e%s   |dPi|/Pi = %.3e%s\n", CFL, dT,
                prev  > 0 ? @sprintf(" (x%.2f)", prev/dT)  : "     ", dP,
                prevP > 0 ? @sprintf(" (x%.2f)", prevP/dP) : "")
        prev = dT; prevP = dP; lastP = dP
    end
    @test prev  < 1e-4
    @test lastP < 1e-3
end
