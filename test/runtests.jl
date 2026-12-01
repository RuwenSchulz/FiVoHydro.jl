using Test

# main.jl defines the 1+1D solver module `hydro`.
include(joinpath(@__DIR__, "..", "main.jl"))
using .hydro

"""Every snapshot_tau_*.csv in `outdir` parses and its T, e, ur columns are finite (T > 0)."""
function _snapshots_finite(outdir)
    files = filter(f -> startswith(f, "snapshot_tau_") && endswith(f, ".csv") && !endswith(f, "_meta.csv"), readdir(outdir))
    isempty(files) && return false
    for f in files
        lines = readlines(joinpath(outdir, f)); length(lines) >= 2 || return false
        hdr = split(strip(lines[1]), ','); iT = findfirst(==("T"), hdr); ie = findfirst(==("e"), hdr)
        (iT === nothing || ie === nothing) && return false
        for ln in lines[2:end]
            v = split(ln, ','); T = parse(Float64, v[iT]); e = parse(Float64, v[ie])
            (isfinite(T) && T > 0 && isfinite(e) && e >= 0) || return false
        end
    end
    return true
end

@testset "FiVoHydro smoke" begin
    @testset "EOS finite" begin
        eos = hydro.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
        for (T, μ) in ((0.2, 0.0), (0.35, 0.1), (0.6, 0.2))
            P, n, e = hydro.eos_Pne(T, μ, eos)
            @test isfinite(P)
            @test isfinite(n)
            @test isfinite(e)
            @test P >= 0
            @test e >= 0
        end
    end

    @testset "Primitive recovery basic" begin
        eos = hydro.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
        layout = hydro.StateLayout([:Dtau,:Sr,:E,:nur,:Pi,:piR,:piEta]; odd_syms=[:Sr,:nur])
        model  = hydro.IdealDiffViscModel(
            eos, layout, hydro.IdealPrimRec(),
            # diffusion
            false, :alpha, 0.1, 1.0, 0.0, 0.02, 0.3, 0.3, -1.0,
            0.0, 0.0, 0.0, 0.0,
            true, false, 16, false, true,
            # viscosity
            false, false, hydro.ZeroViscosity(), hydro.ZeroBulkViscosity(),
            0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
            -1.0, -1.0,
            false, false,
            # relax advect
            true, true
        )

        grid = hydro.make_grid(64; rmax=5.0, nghost=3)
        U = zeros(length(layout.names), grid.Nr + 2*grid.nghost)
        hydro.initialize!(U, grid, 0.4, model; init_csv=nothing)
        work = hydro.make_work(U)

        # Prime cache and ensure it doesn't throw.
        hydro.prime_work_from_U!(work, U, grid, 0.4, model)

        # Spot-check one representative cell.
        i = grid.nghost + 10
        D  = U[layout.iDtau, i] / 0.4
        Sr = U[layout.iSr, i]
        E  = U[layout.iE, i]
        wpr = model.primrec.work[1]
        T, μ, ur, n, e, P, ok = hydro.cons_to_prim_ideal_phi_diff_visc!(
            wpr, D, Sr, E, 0.0, 0.0, 0.0, 0.0,
            grid.rC[i], 0.4, eos;
            yT0=work.x0_yT[i], φ0=work.x0_phi[i], y0=work.x0_y[i],
            maxit=50
        )
        @test ok
        @test isfinite(T) && T >= hydro.T_MIN
        @test isfinite(P) && P >= 0
        @test isfinite(e) && e >= 0
        @test isfinite(ur)
        @test isfinite(μ)
    end

    @testset "Primitive recovery hard states" begin
        eos = hydro.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
        layout = hydro.StateLayout([:Dtau,:Sr,:E,:nur,:Pi,:piR,:piEta]; odd_syms=[:Sr,:nur])
        model  = hydro.IdealDiffViscModel(
            eos, layout, hydro.IdealPrimRec(),
            # diffusion
            false, :alpha, 0.1, 1.0, 0.0, 0.02, 0.3, 0.3, -1.0,
            0.0, 0.0, 0.0, 0.0,
            true, false, 16, false, true,
            # viscosity
            false, false, hydro.ZeroViscosity(), hydro.ZeroBulkViscosity(),
            0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0,
            -1.0, -1.0,
            false, false,
            # relax advect
            true, true
        )

        wpr = model.primrec.work[1]
        τ = 0.4
        r = 1.0

        # 1) round trip prim -> cons -> prim for states within PHI_CAP and Y_CAP, with v near 1 and large μ
        states = [
            (T=0.18, φ=0.0,   y=atanh(0.0)),
            (T=0.25, φ=5.0,   y=atanh(0.95)),
            (T=0.45, φ=-5.0,  y=atanh(-0.98)),
            (T=0.90, φ=15.0,  y=atanh(0.999)),
        ]

        Utmp = zeros(length(layout.names), 1)
        for st in states
            yT = log(st.T)
            okU, prim0 = hydro.prim_to_cons_col_ideal_phi_diff_visc!(
                Utmp, 1,
                yT, st.φ, st.y,
                0.0, 0.0, 0.0, 0.0,
                r, τ,
                eos, layout,
            )
            @test okU
            @test prim0.ok

            D = Utmp[layout.iDtau,1] / τ
            Sr = Utmp[layout.iSr,1]
            E = Utmp[layout.iE,1]

            T, μ, ur, n, e, P, ok = hydro.cons_to_prim_ideal_phi_diff_visc!(
                wpr, D, Sr, E, 0.0, 0.0, 0.0, 0.0,
                r, τ, eos;
                yT0=yT, φ0=st.φ, y0=st.y,
                maxit=120,
            )
            @test ok
            @test isfinite(T) && T >= hydro.T_MIN
            @test isfinite(μ)
            @test isfinite(ur)
            @test isfinite(P) && P >= 0
            @test isfinite(e) && e >= 0

            # the recovered primitives give the same conserved variables back
            Uchk = zeros(length(layout.names), 1)
            yT1 = log(T)
            φ1 = (μ - hydro.hq_mass(eos)) / max(T, hydro.T_MIN)
            y1 = asinh(ur)
            okChk, _ = hydro.prim_to_cons_col_ideal_phi_diff_visc!(
                Uchk, 1,
                yT1, φ1, y1,
                0.0, 0.0, 0.0, 0.0,
                r, τ,
                eos, layout,
            )
            @test okChk
            @test isapprox(Uchk[layout.iDtau,1], Utmp[layout.iDtau,1]; rtol=1e-8, atol=1e-12)
            @test isapprox(Uchk[layout.iSr,1],   Utmp[layout.iSr,1];   rtol=1e-8, atol=1e-12)
            @test isapprox(Uchk[layout.iE,1],    Utmp[layout.iE,1];    rtol=1e-8, atol=1e-12)
        end

        # 2) an inconsistent state with large |Sr| at tiny E has to fail and record a reason
        D = 0.1
        Sr = 10.0
        E  = 1e-6
        T, μ, ur, n, e, P, ok = hydro.cons_to_prim_ideal_phi_diff_visc!(
            wpr, D, Sr, E, 0.0, 0.0, 0.0, 0.0,
            r, τ, eos;
            maxit=60,
        )
        @test !ok
        @test wpr.last_reason != hydro.PRR_UNSET
        @test isfinite(wpr.last_iters)
    end

    @testset "Primitive recovery from a cold start, with dissipative fields" begin
        eos = hydro.LatticeHRGEOS()
        layout = hydro.StateLayout([:Dtau,:Sr,:E,:nur,:Pi,:piR,:piEta]; odd_syms=[:Sr,:nur])
        w = hydro.PrimRecWork(); U = zeros(length(layout.names), 1); τ, r = 1.3, 2.0; nbad = 0
        for i in 1:400
            u(k) = (i * k) % 1
            T, α, y = 0.14 + 0.36u(0.6180339887), -6.0 + 5.0u(0.7548776662), 1.6*(u(0.5698402910) - 0.5)
            P, n, e = hydro.eos_Pne(T, α*T, eos)
            ν, Π, πr, πη = 0.3n*(u(0.31) - 0.5), 0.2P*(u(0.47) - 0.5), 0.2P*(u(0.83) - 0.5), 0.2P*(u(0.21) - 0.5)
            ok, _ = hydro.prim_to_cons_col_ideal_phi_diff_visc!(U, 1, log(T), α - 1.5/T, y, ν, Π, πr, πη, r, τ, eos, layout)
            res = hydro.cons_to_prim_ideal_phi_diff_visc!(w, U[layout.iDtau,1]/τ, U[layout.iSr,1], U[layout.iE,1], ν, Π, πr, πη, r, τ, eos)
            (ok && res[7] && abs(res[1]/T - 1) < 1e-9 && abs(res[3] - sinh(y)) < 1e-9 && abs(res[2]/T - α) < 1e-8) || (nbad += 1)
        end
        @test nbad == 0
    end

    @testset "Charge-free lattice equation of state" begin
        g = hydro.make_grid_1d(60; rmax = 10.0); m = hydro.build_model_1d(; eos = hydro.LatticeHRGEOS(g_hq = 0.0))
        U = hydro.allocate_state(g, m)
        hydro.initialize_from_radial!(U, g, m, 0.4, r -> 0.1 + 0.3exp(-r^2/18), r -> 0.0)
        res = hydro.run_sim_1d!(U, g, m; τ0 = 0.4, τfinal = 0.8)
        f = hydro.fields_1d(g, U, m; τ = res.τ, work = res.work)
        @test res.ok && all(f.ok) && res.primfail == 0
        @test 0.2 < f.T[1] < 0.4
    end

    @testset "Bulk pressure without relaxation advection" begin
        # uniform Bjorken flow has no gradients, so the advection of Π cannot matter
        Πend(adv) = begin
            g = hydro.make_grid_1d(40; rmax = 8.0)
            m = hydro.build_model_1d(; enable_bulk = true, zeta_over_s = 0.1, relax_advect_Pi = adv)
            U = hydro.allocate_state(g, m); hydro.initialize_uniform!(U, g, m, 0.4; T0 = 0.35, alpha0 = -20.0)
            hydro.run_sim_1d!(U, g, m; τ0 = 0.4, τfinal = 1.0)
            U[m.layout.iPi, 20]
        end
        @test isapprox(Πend(true), Πend(false); rtol = 1e-10)
    end

    @testset "Grid-scale measure of ∂_τ u^r" begin
        g = hydro.make_grid_1d(60; rmax = 12.0)
        U = zeros(5, length(g.rC)); work = hydro.make_work(U)
        work.yT .= log.(0.05 .+ 0.30 .* exp.(-abs2.(g.rC) ./ 18))        # hot inside, cold outside
        smooth = sin.(g.rC ./ 4)
        zigzag = [(-1.0)^i for i in eachindex(g.rC)]
        cold   = work.yT .< log(0.15)
        @test hydro.gridscale_ratio(smooth, work, g) < 0.01
        @test hydro.gridscale_ratio(zigzag, work, g) ≈ 4
        @test hydro.gridscale_ratio(smooth .+ 5 .* zigzag .* (cold .& circshift(cold, 1)), work, g) < 0.01    # the cold edge does not count
    end

    @testset "Primitive recovery, charge-free non-conformal EOS near rest" begin
        # One cell must not stay failed for the rest of a run (cons_to_prim_ideal_phi0_nocharge! in src/primrec.jl).
        eos = hydro.RunningConformalHQEOS(g_eff = 47.5, δ = 0.5, T0 = 0.15, m_hq = 0.0, g_hq = 0.0)
        w = hydro.PrimRecWork()
        function cons(T, ur)
            P, _, e = hydro.eos_Pne(T, 0.0, eos); ut = sqrt(1 + ur^2)
            return ((e + P)*ut*ur, (e + P)*ut^2 - P)
        end
        recover(Sr, E; kw...) = hydro.cons_to_prim_ideal_phi_diff_visc!(w, 0.0, Sr, E, 0.0, 0.0, 0.0, 0.0,
                                                                        1.0, 1.0, eos; kw...)
        exact(r, T, ur) = r[7] && abs(r[1]/T - 1) < 1e-10 && abs(r[3] - ur) < 1e-10
        # a warm start for which the solve stops at the exact root with a round-off residual
        T = 0.38361213616913753; ur = 4.3270160730523765e-7
        @test exact(recover(cons(T, ur)...; yT0 = -0.9435672047992876, φ0 = 0.0, y0 = 0.1296242939551828), T, ur)
        # the cache that a failed cell leaves behind (T = T_MIN) must not prevent the next recovery
        @test all(exact(recover(cons(T, s*10.0^k)...; yT0 = log(hydro.T_MIN), φ0 = 0.0, y0 = 0.0), T, s*10.0^k)
                  for T in (0.2, 0.3, 0.4), k in -9:-4, s in (-1, 1))
        # poor warm starts: T off by up to ×2, y off by up to ±0.2
        nbad = 0
        for i in 1:2000
            T = 0.18 + 0.22*((i*0.6180339887) % 1); ur = (isodd(i) ? -1 : 1)*10.0^(-9 + 6*((i*0.7548776662) % 1))
            r = recover(cons(T, ur)...; yT0 = log(T) + log(2)*(2*((i*0.5698402910) % 1) - 1), φ0 = 0.0,
                        y0 = 0.2*(2*((i*0.4142135624) % 1) - 1))
            exact(r, T, ur) || (nbad += 1)
        end
        @test nbad == 0
    end

    @testset "Short run does not throw" begin
        mktempdir() do outdir
            hydro.run_sim_ideal_diff_visc(
                outdir=outdir,
                Nr=64,
                rmax=5.0,
                τ0=0.4,
                τfinal=0.401,
                dump_dt=10.0,
                log_every=10_000,
                log_corrections_every=10_000,
                init_csv=nothing,
                enable_diff=false,
                enable_shear=false,
                enable_bulk=false,
                time_integrator=:ssprk2,
                postprocess=false,
            )
            @test _snapshots_finite(outdir)
        end
    end

    @testset "Short dissipative run does not throw" begin
        mktempdir() do outdir
            hydro.run_sim_ideal_diff_visc(
                outdir=outdir,
                Nr=64,
                rmax=5.0,
                τ0=0.4,
                # a couple of steps
                τfinal=0.405,
                dump_dt=10.0,
                log_every=10_000,
                log_corrections_every=10_000,
                init_csv=nothing,
                enable_diff=true,
                enable_shear=true,
                enable_bulk=true,
                eta_over_s=0.1,
                zeta_over_s=0.083,
                time_integrator=:ssprk2,
                postprocess=false,
            )
            @test _snapshots_finite(outdir)
        end
    end

    @testset "relaxation_laws.jl reference vs the solver's backward-Euler update" begin
        # src/relaxation_laws.jl integrates the scalar MIS law with the exact exponential,
        #   τn uτ dν/dτ + (1 + δθ) ν = ν_NS .
        # relax_dissipative! (src/dissipation.jl) uses backward Euler for the same law,
        #   ν_new = (A ν_old + ν_NS) / (A + 1 + δθ),  A = τn uτ / Δ,
        # here without advection, λNN and Dy terms. The test compares the two.
        law = hydro.DefaultRelaxationLaw()
        νold, νNS, τn, δ, θ, uτ = 0.3, -0.05, 1.2, 0.4, 0.8, 1.3
        g = 1 + δ*θ
        νexact(Δ) = hydro.relaxation_update_nur_phys(law; νold_phys=νold, νNS_phys=νNS, adv_src=0.0,
                                                     Δ=Δ, τn=τn, δ=δ, θ=θ, uτ=uτ)
        νBE(Δ)    = ((τn*uτ/Δ)*νold + νNS) / ((τn*uτ/Δ) + g)
        # same fixed point
        @test isapprox(νexact(1e9), νNS/g; rtol=1e-9)
        @test isapprox(νBE(1e9),    νNS/g; rtol=1e-6)     # backward Euler, error ∝ A = τn uτ/Δ
        # |BE − exact| = O(Δ²) per step, so the error falls by about 4 when Δ halves
        e(Δ) = abs(νBE(Δ) - νexact(Δ))
        @test 3.5 < e(0.02)/e(0.01) < 4.5
        @test e(0.01) < 1e-4
        # the bulk hook is the exact exponential of τΠ uτ dΠ + Π = Π_NS
        Πn = hydro.relaxation_update_Pi_phys(law; Πold_phys=0.2, ΠNS_phys=-0.1, adv_src=0.0, Δ=0.5, τΠ=1.0, θ=0.0, uτ=1.0)
        @test isapprox(Πn, -0.1 + 0.3*exp(-0.5); rtol=1e-12)
        # the shear hook relaxes both mixed components with one rate
        πφ, πη = hydro.relaxation_update_pi_phi_eta_phys(law; πφ_old_phys=0.1, πη_old_phys=-0.2,
                    πφNS_phys=0.0, πηNS_phys=0.0, adv_πφ=0.0, adv_πη=0.0, Δ=0.3, τπ=0.6, δπ=0.0, θ=0.0, uτ=1.0)
        @test isapprox(πφ, 0.1*exp(-0.5); rtol=1e-12) && isapprox(πη, -0.2*exp(-0.5); rtol=1e-12)
    end

    # Optional longer run:
    #   FIVOHYDRO_LONG_TESTS=1 julia --project=. -e 'using Pkg; Pkg.test()'
    let long = lowercase(get(ENV, "FIVOHYDRO_LONG_TESTS", "0")) in ("1", "true", "yes", "y")
        if long
            @testset "Longer dissipative run does not throw" begin
                mktempdir() do outdir
                    hydro.run_sim_ideal_diff_visc(
                        outdir=outdir,
                        Nr=64,
                        rmax=5.0,
                        τ0=0.4,
                        τfinal=0.6,
                        dump_dt=10.0,
                        log_every=10_000,
                        log_corrections_every=10_000,
                        init_csv=nothing,
                        enable_diff=true,
                        enable_shear=true,
                        enable_bulk=true,
                        eta_over_s=0.1,
                        zeta_over_s=0.083,
                        time_integrator=:ssprk2,
                        postprocess=false,
                    )
                    @test _snapshots_finite(outdir)
                end
            end
        end
    end
end

# Thermodynamic consistency of the EOS, in this process with the `hydro` module loaded above.
include(joinpath(@__DIR__, "test_eos_consistency.jl"))

# The other tests run as subprocesses, because each builds its own solver module (main.jl or main2IS2.jl)
# and the modules would clash with the `hydro` module loaded here.
let JLBIN = joinpath(Sys.BINDIR, Base.julia_exename()),
    PROJ  = normpath(joinpath(@__DIR__, "..")),     # package directory
    long  = lowercase(get(ENV, "FIVOHYDRO_LONG_TESTS", "0")) in ("1", "true", "yes", "y")

    regression = ["test_is2_drive.jl", "test_density_frame_flux.jl", "test_bdnk_causal.jl",
                  "test_bdnk_frame_coeffs.jl",   # σ_T/σ_a of the general BDNK frame, at u^r ≠ 0 and ∂_rT ≠ 0
                  "test_charm_solvers.jl",
                  "test_is2_causality.jl", "test_m1_gates.jl",   # M1; G5 is skipped without its background file
                  # the fast tier of test/run1d_gates.jl:
                  "test_terms1d.jl",            # term switches of the 1-D solvers (~5 s)
                  "test_gubser_viscous1d.jl",   # viscous Gubser flow against its ODE (~10 s)
                  "test_fields_io.jl"]         # save_fields/load_fields, all three solvers (~12 s)
    long && append!(regression, ["test_is2_stability.jl",   # a longer IS2 solve
                                 "test_bjorken1d.jl",       # ideal Bjorken and the full DNMR set (~3 min)
                                 "test_diffusion_mode.jl"]) # diffusion mode, three solvers (~1.5 min)

    @testset "charm-solver regression (subprocess): $script" for script in regression
        path = joinpath(@__DIR__, script)
        @test isfile(path)
        ok = success(run(ignorestatus(`$JLBIN --project=$PROJ $path`)))
        @test ok
    end
end
