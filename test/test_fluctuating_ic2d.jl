# test/test_fluctuating_ic2d.jl: a single fluctuating event as initial state of the 2+1D solver.
#
# There is no reference solution. The test checks that the run stays admissible and conserves charge, that v_2 and
# v_3 converge with the resolution, and that v_3 appears for the single event (ε_3 ≠ 0) and not for the event
# average (ε_3 ≈ 0).
#
# The hot spots of an event are too steep for the shear sector, and without a regulator |π|/P runs away, primitive
# recovery fails and charge is lost, also at finer grids. `pi_clip_factor` (dissipation2d.jl, off by default) caps
# each component of π at f|P|. v_3 does not depend on f between 1 and 10. On the smooth event average the
# regulator must not change the result, which is tested at the end.
#
# The initial states are generated files. Without them the test is skipped.

using Printf
using Test

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro2d
const H = hydro2d

const DATA  = normpath(joinpath(_ROOT, "..", "Projects", "ALICE_IC_Creation", "PbPb", "data"))
const EVENT = joinpath(DATA, "ic2d_20-30_ev02.csv")
const ENSEM = joinpath(DATA, "ic2d_20-30.csv")
const TAU0  = 0.4
const T_FO  = 0.1565

"""Run one initial state. Returns ε_n, v_n and the quantities that show whether the run stayed admissible."""
function run_fluct(ic, N, clip; τf = 8.0)
    g = H.make_grid2d(N, N; xmax = 16.0, ymax = 16.0)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(),
        enable_shear = true, eta_over_s = 0.10, tauShear_coeff = 0.2, deltaShear_factor = 4/3,
        enable_bulk  = true, zeta_over_s = 0.10, tauPi_coeff = 15.0,
        enable_diff  = true, kappa_coeff = 0.1163, tauN_coeff = 1.0,
        pi_clip_factor = clip)
    L = m.layout; U = H.allocate_state(g, m); wk = H.make_work(g, m)
    icr = H.initialize_from_grid_csv!(U, g, m, TAU0, ic)
    ng = g.nghost
    idx = [H.lin(g, ix, iy) for ix in (ng+1):(ng+g.Nx) for iy in (ng+1):(ng+g.Ny)]
    xs  = [g.xC[ix] for ix in (ng+1):(ng+g.Nx) for iy in (ng+1):(ng+g.Ny)]
    ys  = [g.yC[iy] for ix in (ng+1):(ng+g.Nx) for iy in (ng+1):(ng+g.Ny)]

    # ε_n of the initial energy density, weighted with r^n
    function eps_n(n)
        sc = 0.0; ss = 0.0; sw = 0.0
        for (k, i) in enumerate(idx)
            r = hypot(xs[k], ys[k]); r < 1e-9 && continue
            w = U[L.iE, i]*r^n; φ = atan(ys[k], xs[k])
            sc += w*cos(n*φ); ss += w*sin(n*φ); sw += w
        end
        return sw > 0 ? hypot(sc, ss)/sw : 0.0
    end
    e2 = eps_n(2); e3 = eps_n(3)
    Q0 = sum(U[L.iDtau, i] for i in idx)

    t0 = time()
    res = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = 0.15, CFLτ = 0.05, work = wk)
    el = time() - t0
    H.update_primitives_2d!(U, g, res.τ, m, wk)

    # v_n from the transverse momentum density above freeze-out
    maxu = 0.0; minP = Inf; mpi = 0.0
    sc2 = 0.0; ss2 = 0.0; sc3 = 0.0; ss3 = 0.0; sw = 0.0
    for i in idx
        exp(wk.yT[i]) > T_FO || continue
        maxu = max(maxu, hypot(wk.ux[i], wk.uy[i]))
        minP = min(minP, wk.P[i] + H.phys_from_stored(U[L.iPi, i]))
        if wk.P[i] > 0
            mpi = max(mpi, max(abs(H.phys_from_stored(U[L.iPixx,i])),
                               abs(H.phys_from_stored(U[L.iPixy,i])),
                               abs(H.phys_from_stored(U[L.iPiyy,i])))/wk.P[i])
        end
        sx = U[L.iSx,i]; sy = U[L.iSy,i]; w = hypot(sx, sy); w > 0 || continue
        φ = atan(sy, sx)
        sc2 += w*cos(2φ); ss2 += w*sin(2φ); sc3 += w*cos(3φ); ss3 += w*sin(3φ); sw += w
    end
    v2 = sw > 0 ? hypot(sc2, ss2)/sw : 0.0
    v3 = sw > 0 ? hypot(sc3, ss3)/sw : 0.0
    dQ = abs(sum(U[L.iDtau, i] for i in idx) - Q0)/abs(Q0)

    @printf("  %-9s N=%3d clip=%-3s %5.1fs | eps2=%.4f eps3=%.4f -> v2=%.4f v3=%.4f | max|u|=%6.2f dQ=%8.1e min(P+Pi)=%+9.2e max|pi|/P=%9.3g pf=%6d\n",
            basename(ic)[6:end-4], N, clip > 0 ? "on" : "off", el,
            e2, e3, v2, v3, maxu, dQ, minP, mpi, res.nprimfail)
    return (; e2, e3, v2, v3, maxu, dQ, minP, mpi, nbad = icr.nbad,
              pf = res.nprimfail, el)
end

@testset "G9 — a single-event (fluctuating) IC" begin
    if !isfile(EVENT) || !isfile(ENSEM)
        println("SKIP: G9, the initial state is not in this checkout")
        @info "skipping G9: $(EVENT) absent. Regenerate with BuildIC2D.jl events 20-30 6."
        @test_skip false
    else
        ev200 = run_fluct(EVENT, 200, 1.0)
        ev300 = run_fluct(EVENT, 300, 1.0)
        en_on  = run_fluct(ENSEM, 200, 1.0)
        en_off = run_fluct(ENSEM, 200, -1.0)

        # ---- the initial state is the event that the bounds below belong to ----
        meta = replace(EVENT, ".csv" => "_meta.txt")
        if isfile(meta)
            sel = ""
            for ln in eachline(meta)
                startswith(ln, "selected_events") && (sel = strip(split(ln, "=", limit=2)[2]))
            end
            @printf("  provenance: selected_events = %s (expected [2992])\n", sel)
            @test sel == "[2992]"
        else
            @info "no meta file beside $(EVENT); provenance not checked"
        end

        # ---- the single event has ε_3 ≠ 0 ----
        @test ev200.nbad == 0
        @test ev200.e3 > 0.05

        # ---- admissibility ----
        for (r, N) in ((ev200, 200), (ev300, 300))
            @test r.maxu < 3.0
            @test r.minP > 0.0
            @test r.mpi < 2.0
            # per cell, because the failures come from a fixed cold region that covers more cells on a finer grid
            @test r.pf/N^2 < 0.35
        end

        # ---- charge conservation ----
        # Charge is lost where the fluid is colder than T_vac_cut. A lower cut reduces dQ (2.4e-4 at 0.05, 6e-10
        # at 0.02) and increases the number of recovery failures.
        for r in (ev200, ev300)
            @test r.dQ < 1e-3
        end

        # ---- v_2 and v_3 converge with the resolution ----
        @printf("  v3 convergence: N=200 %.5f, N=300 %.5f (%.2f%%)\n",
                ev200.v3, ev300.v3, 100*abs(ev300.v3 - ev200.v3)/ev200.v3)
        @test abs(ev300.v3 - ev200.v3)/ev200.v3 < 0.02
        @test abs(ev300.v2 - ev200.v2)/ev200.v2 < 0.02

        # ---- v_3 comes from the fluctuations: ~0 for the event average, sizeable for the single event ----
        @printf("  v3: single event %.5f vs ensemble %.5f (ratio %.1fx)\n",
                ev200.v3, en_on.v3, ev200.v3/max(en_on.v3, 1e-12))
        @test en_on.e3 < 0.02
        @test en_on.v3 < 0.03
        @test ev200.v3 > 0.10
        @test ev200.v3 > 5*en_on.v3

        # ---- the regulator does not change the smooth event average ----
        # It acts mostly below the freeze-out temperature, on the steep cold rim. The bounds are relative to the
        # signal of each quantity.
        @printf("  regulator inertness on the smooth ensemble IC: dv2=%.2e dv3=%.2e dmax|u|=%.2e\n",
                abs(en_on.v2 - en_off.v2), abs(en_on.v3 - en_off.v3),
                abs(en_on.maxu - en_off.maxu))
        @printf("  regulator relative to signal: dv2/v2=%.4f dv3/v3(event)=%.4f dmpi/mpi=%.4f\n",
                abs(en_on.v2 - en_off.v2)/en_on.v2,
                abs(en_on.v3 - en_off.v3)/ev200.v3,
                abs(en_on.mpi - en_off.mpi)/en_on.mpi)
        # v_2 relative to the v_2 of the event average
        @test abs(en_on.v2 - en_off.v2)/en_on.v2 < 0.01
        # the v_3 of the event average is ~0, so the scale is the v_3 of the single event
        @test abs(en_on.v3 - en_off.v3)/ev200.v3 < 0.02
        @test abs(en_on.maxu - en_off.maxu)/en_on.maxu < 0.01
        @test abs(en_on.mpi - en_off.mpi)/en_on.mpi < 0.05
    end
end
