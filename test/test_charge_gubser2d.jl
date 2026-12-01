# test/test_charge_gubser2d.jl: charge transport on Gubser flow in the 2+1D solver.
#
# With κ = 0 the charge obeys ∂_μ(n u^μ) = 0. For ideal conformal flow the entropy s = a T³ obeys the same
# equation, so n/T³ is conserved along the flow. It is seeded uniform and must stay uniform in space and constant
# in time, on a background with u^r up to ~0.9c. Here n(T,μ)/n(T,0) = e^α, so the initial fugacity is
#
#       α = log( n_target / n(T, μ=0) ).
#
# T_vac_cut is lowered to 0.01. Cells colder than the cut are set to vacuum and lose their charge, and at the
# default 0.05 the cold tail of the Gubser profile (r > 7.9 fm at τ = 2) would lose 6e-3 of it. This loss does not
# depend on the resolution. The remaining loss of 1e-4 is outflow through the boundary.
#
# The test has no diffusion. With κ > 0 the fugacity gradient, which does not vanish here, would drive a current.
# Diffusion is tested in test_charge2d.jl and test_charge_dispersion2d.jl.

using Printf
using Test

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main.jl"))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro
using .hydro2d
const H = hydro2d

const QG   = 1.0
const TAU0 = 1.0
const TC0  = 0.6
# large box: the flow reaches v ~ 0.9, and charge that leaves the box is physical and not an error
const BOX  = 14.0
const RCMP = 3.0
const EOS  = H.ConformalHQEOS()
const TSCALE = hydro.gubser_Tscale_from_center_T(TAU0, QG, TC0)
# The charge of ConformalHQEOS adds P_hq = n T to the pressure. n = 0.01 at the centre keeps this at 8e-5 of P, so
# that the flow is ideal Gubser flow. At n = 1 it is 0.8 % and the test converges to first order only.
const CN   = 0.01/TC0^3

Tana(τ, r)  = hydro.gubser_temperature(τ, r, QG, TSCALE)
urana(τ, r) = hydro.gubser_ur(τ, r, QG)
"""Fugacity α that gives the density `ntarget` at temperature `T`."""
function alpha_for(T, ntarget)
    _, n0, _ = H.eos_Pne(T, 0.0, EOS)
    return log(ntarget/n0)
end

function run_charge(N, τf)
    g = H.make_grid2d(N, N; xmax = BOX, ymax = BOX)
    # κ = 0 (advection only), with a low vacuum cut (see the header)
    m = H.build_model_2d(; eos = EOS, enable_shear = false, enable_bulk = false,
                           enable_diff = false, T_vac_cut = 0.01)
    L = m.layout
    U = H.allocate_state(g, m); wk = H.make_work(g, m)
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        x = g.xC[ix]; y = g.yC[iy]; r = hypot(x, y)
        T = Tana(TAU0, r); ur = urana(TAU0, r)
        α = alpha_for(T, CN*T^3)
        H.set_cell!(U, H.lin(g, ix, iy), T, α, r>0 ? ur*x/r : 0.0, r>0 ? ur*y/r : 0.0,
                    TAU0, m)
    end
    H.finalize_ic!(U, g, m; τ0 = TAU0)
    ng = g.nghost
    Q0 = 0.0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        Q0 += U[L.iDtau, H.lin(g, ix, iy)]
    end
    res = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = 0.15, CFLτ = 0.05, work = wk)
    @assert res.ok
    H.update_primitives_2d!(U, g, res.τ, m, wk)
    τ = res.τ

    # the invariant, and the density against the analytic profile
    worst = 0.0; sN = 0.0; sNa = 0.0; nc = 0; asym = 0.0; Q1 = 0.0
    # the same for r ≤ 2, without the dilute edge, where α is large and the floors act
    worst_c = 0.0; sNc = 0.0; sNac = 0.0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = H.lin(g, ix, iy)
        Q1 += U[L.iDtau, i]
        r = hypot(g.xC[ix], g.yC[iy]); r <= RCMP || continue
        nc += 1
        T = exp(wk.yT[i]); nn = wk.n[i]
        worst = max(worst, abs(nn/(CN*T^3) - 1))
        na = CN*Tana(τ, r)^3
        sN += (nn - na)^2; sNa += na^2
        if r <= 2.0
            worst_c = max(worst_c, abs(nn/(CN*T^3) - 1))
            sNc += (nn - na)^2; sNac += na^2
        end
        j = H.lin(g, ng+1+(iy-ng-1), ng+1+(ix-ng-1))
        asym = max(asym, abs(nn - wk.n[j])/max(nn, wk.n[j]))
    end
    L2n = sqrt(sN/sNa); dQ = abs(Q1 - Q0)/abs(Q0)
    L2c = sqrt(sNc/sNac)
    umax = maximum(hypot(wk.ux[H.lin(g,ix,iy)], wk.uy[H.lin(g,ix,iy)])
                   for ix in (ng+1):(ng+g.Nx) for iy in (ng+1):(ng+g.Ny))
    @printf("    N=%3d dx=%.4f | r<=3: inv %.3e L2 %.3e | r<=2: inv %.3e L2 %.3e | x<->y %.1e | dQ %.2e | max|u| %.2f\n",
            N, g.dx, worst, L2n, worst_c, L2c, asym, dQ, umax)
    return (; worst, L2n, worst_c, L2c, asym, dQ, nc)
end

@testset "G3g — charge transport on Gubser flow" begin
    # the seeding formula
    for T in (0.6, 0.35, 0.2)
        nt = CN*T^3
        α = alpha_for(T, nt)
        _, ngot, _ = H.eos_Pne(T, α*T, EOS)
        @test abs(ngot/nt - 1) < 1e-12
    end
    println("  seeding identity alpha = log(n_target/n(T,0)) exact to 1e-12")

    println("  --- ideal Gubser, charge advected, tau = 1 -> 2 ---")
    rs = [run_charge(N, 2.0) for N in (100, 200, 400)]
    for r in rs
        @test r.nc > 100
        @test r.asym < 1e-11          # the flow is symmetric, so the charge is too
    end
    # n/T³ stays constant
    @test rs[end].worst_c < 1e-3
    oi = log2(rs[2].worst_c/rs[3].worst_c)
    oc = log2(rs[2].L2c/rs[3].L2c)
    @printf("  core (r<=2): invariant %.3e -> %.3e -> %.3e (order %.2f) ; L2(n) %.3e -> %.3e -> %.3e (order %.2f)\n",
            rs[1].worst_c, rs[2].worst_c, rs[3].worst_c, oi,
            rs[1].L2c, rs[2].L2c, rs[3].L2c, oc)
    @test rs[end].L2c < 2e-3
    # second order
    @test oc > 1.5
    @test oi > 1.5
    # charge that leaves through the outflow boundary is physical, so this is only a bound
    @printf("  charge lost: %.2e %.2e %.2e (with T_vac_cut = 0.01; at the production 0.05 it is 6.2e-3)\n",
            rs[1].dQ, rs[2].dQ, rs[3].dQ)
    for r in rs; @test r.dQ < 3e-4; end
end
