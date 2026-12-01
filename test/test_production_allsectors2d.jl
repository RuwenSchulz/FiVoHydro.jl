# test/test_production_allsectors2d.jl: the 2+1D solver with shear, bulk and diffusion on the initial profile
# data/initial_profiles_physical.csv, run to late times at two resolutions.
#
# There is no reference solution. The test checks symmetry, flow, shear and total pressure, charge conservation and
# the number of recovery failures. These are sensitive to the fluid-vacuum edge, where the charge row
# n u^τ + ν^τ = J^τ is nearly degenerate (vacuum ramp in transport2d.jl, bound on ν in floors2d.jl), and to the
# staged fallback of the recovery in primrec2d.jl.
#
# Run: julia -t auto --project=. test/test_production_allsectors2d.jl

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
const RMAX   = 20.0
const THOT   = 0.05      # only cells with fluid
const T_FO   = 0.1565    # freeze-out temperature [GeV]

function run_production(N, τf)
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
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        r = hypot(g.xC[ix], g.yC[iy])
        H.set_cell!(U, H.lin(g, ix, iy), Float64(itpT(r)), Float64(itpF(r)), 0.0, 0.0, TAU0, m)
    end
    H.finalize_ic!(U, g, m; τ0 = TAU0)

    ng = g.nghost
    Q0 = 0.0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        Q0 += U[L.iDtau, H.lin(g, ix, iy)]
    end

    t0 = time()
    res = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = 0.15, CFLτ = 0.05)
    el = time() - t0
    @assert res.ok

    Q1 = 0.0; maxu = 0.0; maxpi_rel = 0.0; maxpi_rel_fo = 0.0
    minPtot = Inf; asym = 0.0; nhot = 0
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = H.lin(g, ix, iy)
        Q1 += U[L.iDtau, i]
        exp(res.work.yT[i]) < THOT && continue
        nhot += 1
        P  = res.work.P[i]
        Pi = H.phys_from_stored(U[L.iPi, i])
        minPtot = min(minPtot, P + Pi)
        maxu = max(maxu, hypot(res.work.ux[i], res.work.uy[i]))
        # relative to the pressure, because both fall with τ
        if P > 0
            pmag = max(abs(H.phys_from_stored(U[L.iPixx,i])),
                       abs(H.phys_from_stored(U[L.iPixy,i])),
                       abs(H.phys_from_stored(U[L.iPiyy,i])))
            maxpi_rel = max(maxpi_rel, pmag/P)
            # tested above freeze-out only; in the dilute tail |π|/P ~ 1 is expected
            exp(res.work.yT[i]) > T_FO && (maxpi_rel_fo = max(maxpi_rel_fo, pmag/P))
        end
    end
    for k in 0:(g.Nx-1), l in 0:(g.Ny-1)
        i = H.lin(g, ng+1+k, ng+1+l); j = H.lin(g, ng+1+l, ng+1+k)
        (exp(res.work.yT[i]) < THOT && exp(res.work.yT[j]) < THOT) && continue
        a = U[L.iE, i]; b = U[L.iE, j]
        asym = max(asym, abs(a-b)/max(abs(a), abs(b), 1e-30))
    end

    dQ = abs(Q1 - Q0)/abs(Q0)
    @printf("  N=%3d tau=%.1f steps=%4d primfail=%6d wall=%5.1fs | hot=%6d max|u|=%.3f max|pi|/P=%.3f (above T_fo %.3f) min(P+Pi)=%+.2e dQ=%.2e x<->y=%.2e\n",
            N, res.τ, res.nsteps, res.nprimfail, el, nhot, maxu, maxpi_rel,
            maxpi_rel_fo, minPtot, dQ, asym)
    return (res = res, nhot = nhot, maxu = maxu, maxpi_rel = maxpi_rel,
            maxpi_rel_fo = maxpi_rel_fo, minPtot = minPtot, dQ = dQ, asym = asym)
end

@testset "G5 — production IC, all four sectors, to late time" begin
    for (N, τf) in ((150, 8.0), (300, 4.0))
        r = run_production(N, τf)

        @test r.nhot > 10_000

        # x <-> y symmetry
        @test r.asym < 1e-9

        # flow
        @test r.maxu < 3.0

        # shear relative to the pressure, above freeze-out
        @test r.maxpi_rel_fo < 1.0

        # total pressure
        @test r.minPtot > 0.0

        # charge, up to the outflow through the boundary
        @test r.dQ < 1e-3

        # recovery failures are rare; some cells of the dilute tail have no solution
        @test r.res.nprimfail < 5_000
    end
end
