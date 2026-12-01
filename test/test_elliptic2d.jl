# test/test_elliptic2d.jl: a deformed initial state in the 2+1D solver.
#
# There is no reference solution for this problem. The test checks that
#
#   1. the momentum anisotropy vanishes for ε₂ = 0,
#   2. the anisotropy converges with the resolution,
#   3. the reflection symmetries in x and y are kept,
#   4. charge is conserved and the state stays admissible.
#
# The initial state is the radial profile data/initial_profiles_physical.csv on an area-preserving elliptical radius.
#
# Run: julia -t auto --project=. test/test_elliptic2d.jl

using Printf
using Test

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main.jl"))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro
using .hydro2d
const H = hydro2d

const IC_CSV = joinpath(_ROOT, "data", "initial_profiles_physical.csv")
const TAU0   = 0.4
const TAUF   = 6.0
const RMAX   = 20.0
const THOT   = 0.05
const T_FO   = 0.1565      # freeze-out temperature [GeV]

function run_elliptic(N; eps2 = 0.25, τf = TAUF)
    itpT, itpF, _, _ = hydro.load_initial_interpolants(IC_CSV;
        fugacity_kind = :alpha, taper_width = 1.0, interp_kind = :linear)

    g = H.make_grid2d(N, N; xmax = RMAX, ymax = RMAX)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(),
                           enable_shear = true, enable_bulk = true, enable_diff = true,
                           eta_over_s = 0.10, tauShear_coeff = 0.2, deltaShear_factor = 4/3,
                           zeta_over_s = 0.10, tauPi_coeff = 15.0,
                           kappa_coeff = 0.1163, tauN_coeff = 1.0)
    L = m.layout
    U = H.allocate_state(g, m)

    a = sqrt(1 - eps2); b = sqrt(1 + eps2)          # area-preserving
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        r = hypot(g.xC[ix]/a, g.yC[iy]/b)
        H.set_cell!(U, H.lin(g, ix, iy), Float64(itpT(r)), Float64(itpF(r)), 0.0, 0.0, TAU0, m)
    end
    H.finalize_ic!(U, g, m; τ0 = TAU0)

    ng = g.nghost
    Q0 = 0.0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        Q0 += U[L.iDtau, H.lin(g, ix, iy)]
    end

    res = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = 0.15, CFLτ = 0.05)
    @assert res.ok

    Q1 = 0.0; sx = 0.0; sy = 0.0; maxu = 0.0; minPtot = Inf
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = H.lin(g, ix, iy)
        Q1 += U[L.iDtau, i]
        exp(res.work.yT[i]) < THOT && continue
        w = U[L.iE, i]                                # energy weight
        sx += w*res.work.ux[i]^2
        sy += w*res.work.uy[i]^2
        maxu = max(maxu, hypot(res.work.ux[i], res.work.uy[i]))
        minPtot = min(minPtot, res.work.P[i] + H.phys_from_stored(U[L.iPi,i]))
    end

    # Reflection symmetry over the box and for T > T_fo. In the cold corners of the box (r > 18 fm) it holds
    # to ~1e-3 only, and above freeze-out to round-off. Only the latter is tested, both are printed.
    refx = 0.0; refy = 0.0; refx_fo = 0.0; refy_fo = 0.0
    for k in 0:(g.Nx-1), l in 0:(g.Ny-1)
        i  = H.lin(g, ng+1+k,        ng+1+l)
        jx = H.lin(g, ng+g.Nx-k,     ng+1+l)
        jy = H.lin(g, ng+1+k,        ng+g.Ny-l)
        e = U[L.iE, i]
        e < 1e-12 && continue
        dx = abs(e - U[L.iE,jx])/max(abs(e), 1e-30)
        dy = abs(e - U[L.iE,jy])/max(abs(e), 1e-30)
        refx = max(refx, dx); refy = max(refy, dy)
        if exp(res.work.yT[i]) > T_FO
            refx_fo = max(refx_fo, dx); refy_fo = max(refy_fo, dy)
        end
    end

    aniso = (sx + sy) > 0 ? (sx - sy)/(sx + sy) : 0.0
    dQ = abs(Q1 - Q0)/abs(Q0)
    @printf("  N=%3d eps2=%.2f | pf=%6d max|u|=%.3f | anisotropy=%+.5f | dQ=%.2e | refl global %.2e/%.2e  above T_fo %.2e/%.2e\n",
            N, eps2, res.nprimfail, maxu, aniso, dQ, refx, refy, refx_fo, refy_fo)
    return (aniso = aniso, dQ = dQ, refx = refx, refy = refy,
            refx_fo = refx_fo, refy_fo = refy_fo,
            maxu = maxu, minPtot = minPtot, res = res)
end

@testset "G6 — non-axisymmetric IC" begin

    @testset "the deformation produces the anisotropy, not the scheme" begin
        c = run_elliptic(200; eps2 = 0.0)
        @printf("  eps2 = 0 control: anisotropy = %+.3e (must be identically zero)\n", c.aniso)
        @test abs(c.aniso) < 1e-10
        @test c.refx_fo < 1e-11
        @test c.refy_fo < 1e-11
    end

    @testset "anisotropy converges with resolution" begin
        # without a reference solution, convergence shows that the result does not come from the grid
        a = run_elliptic(150)
        b = run_elliptic(300)
        d1 = abs(b.aniso - a.aniso)/abs(a.aniso)
        @printf("  anisotropy %.5f -> %.5f  (change %.2f%%)\n", a.aniso, b.aniso, 100*d1)
        @test a.aniso > 0.15            # the deformation gives a sizeable positive signal
        @test d1 < 0.02

        for r in (a, b)
            @test r.res.nprimfail < 5_000
            @test r.maxu < 3.0
            @test r.minPtot > 0.0
            @test r.dQ < 1e-3
            # reflection symmetry for T > T_fo (see run_elliptic)
            @test r.refx_fo < 1e-11
            @test r.refy_fo < 1e-11
        end
    end
end
