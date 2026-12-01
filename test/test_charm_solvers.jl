#!/usr/bin/env julia
# test_charm_solvers.jl: the charm solvers against independent answers
#
#   M2    drag and diffusion sources of a boosted Jüttner distribution, and the lab component of ν^r
#   main2 the coupled (α, ν^r) pair on fine grids
#   IS2   the direct 2×2 elimination and the signal speed against LAPACK, a short relaxation time, a background that
#         stores v, and one thread against several
#
#   julia -t 2 --project=. test/test_charm_solvers.jl
using Test, LinearAlgebra, Logging, JLD2, Interpolations
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "main2M1.jl"));  const M1 = hydro_current_M1
include(joinpath(ROOT, "main2M2.jl"));  const M2 = hydro_current_M2
include(joinpath(ROOT, "main2.jl"));    const HC = hydro_current
include(joinpath(ROOT, "main2IS2.jl")); const HI = hydro_current_IS2
quiet(f) = with_logger(f, NullLogger())

# a background as functions of (r, τ), the order the splines use
struct Fn{F}; f::F; end
(s::Fn)(r, τ) = s.f(τ, r)

@testset "M2 sources of a boosted Jüttner distribution" begin
    # In the rest frame of the bath: dE = η_D M n (T B − A) and dp = −η_D M n w, with the M1 moments A and B.
    M = 1.5
    M2._build_h_table!(M); M1._build_h_table!(M); M1.build_source_tables!(M)
    for (Tp, w, T, v) in ((0.2, 0.3, 0.25, 0.0), (0.25, 0.1, 0.25, 0.0), (0.2, 0.3, 0.25, 0.4))
        ηD = M2.eta_drag(T, M, 0.1163)
        V = (w + v) / (1 + w*v); Γ = 1/sqrt(1 - V^2); γ = 1/sqrt(1 - v^2)
        b, c = Γ/Tp, Γ*V/Tp
        SE, SM, _ = M2.sources_m2(b, c, 0.0, Γ / M2.closure_moments(b, c, 0.0, M).m1, v, T, ηD, M)
        A, B = M1.source_moments(Tp, w, M); n = 1/sqrt(1 - w^2)
        Sm = -ηD*M*n*w; Se = ηD*M*n*(T*B - A)
        @test isapprox(SE, γ*(Se + v*Sm); rtol = 1e-9)
        @test isapprox(SM, γ*(Sm + v*Se); rtol = 1e-9)
    end
end

@testset "M2 returns the lab component of the current" begin
    N = 40
    bg = M2.M2Background([0.0, 30.0], [0.1, 40.0], (r, t) -> 0.30, (r, t) -> 0.04r, (r, t) -> -r^2/32, nothing, nothing)
    g = M2.M2Grid1D(N, 15.0); eos = M2.LatticeHRGEOS(canon_factor = 1.0)
    α = [-r^2/32 for r in g.r]
    ν = [M2.eos_Pne(0.30, α[i]*0.30, eos)[2] * 0.2 * sqrt(1 + (0.04g.r[i])^2) for i in 1:N]
    out = quiet(() -> M2.solve_M2(g, α, ν, 1.0, 1.0 + 1e-9, bg; log_every = 0, save_dt = 1e-9, eos))
    @test all(isapprox(out["nur"][i, 1], ν[i]; rtol = 1e-6) for i in (5, 20, 35))
end

@testset "M2 recovery from the multipliers of a cold cell" begin
    # states of a dilute edge, started from the multipliers of a cell on the cold beam and of an empty cell
    for (D, E, S, ν, b0, c0) in ((7.733608634848489e-7, 1.8278112196392118e-6, 9.576192943522844e-7, 1.8384243695372062e-7, 155251.64124665194, 118756.35608159726),
                                 (7.878550258008016e-7, 1.9719298847578113e-6, 1.0106559501113948e-6, 1.9266940870072287e-7, 99999.99999999999, 0.0))
        b, c, e, m, _, _ = M2.recover_m2(D, E, S, ν, 1.5; b0, c0)
        @test m !== nothing && all(isfinite, m) && m.m1 > 0
        @test isapprox(m.mE/m.m1, E/D; rtol = 1e-6) && isapprox(m.mp/m.m1, S/D; rtol = 1e-6)
    end
    # a usable start gives the state it came from
    m0 = M2.closure_moments(6.0, 1.0, -0.5, 1.5)
    b, c, e, _, ok, _ = M2.recover_m2(m0.m1, m0.mE, m0.mp, m0.mn, 1.5; b0 = 99999.0, c0 = 0.0)
    @test ok && isapprox(b, 6.0; rtol = 1e-6) && isapprox(c, 1.0; rtol = 1e-6) && isapprox(e, -0.5; rtol = 1e-5)
end

@testset "main2, coupled fugacity on fine grids" begin
    # A J₀ mode on a static Bjorken background. |ν| at the end must not depend on the grid.
    eos = HC.LatticeHRGEOS(canon_factor = 1.0); T0, τ0 = 0.35, 1.0
    bg = HC.BackgroundFields(collect(0.0:0.05:20.0), collect(0.5:0.01:6.0), Fn((τ, r) -> T0*(τ0/τ)^(1/3)), Fn((τ, r) -> 0.0),
                             nothing, Fn((τ, r) -> -2.0), nothing, nothing)
    k = 2.404825557695773/1.5
    function numax(N)
        g = HC.CurrentGrid1D(HC.make_grid(N; rmax = 10.0, nghost = 1))
        n0 = HC._charm_n_density(T0, -2.0, eos)
        q0 = [r*n0*(1 + 1e-3*HC.SpecialFunctions.besselj0(k*r)) for r in g.r]
        _, q, ν = quiet(() -> HC.solve_current_only(g, q0, zeros(N), τ0, 4.0, bg; CFL = 0.3, CFLτ = 0.05, save_dt = 0.5,
                              log_every = 10^9, DsT = 0.1163, T_floor = 1e-6, eos, couple_alpha = true))
        @test minimum(q[end] ./ g.r) > 0
        maximum(abs, ν[end])
    end
    a, b = numax(100), numax(400)
    @test isapprox(a, b; rtol = 0.05)
end

@testset "IS2 reduced system against LAPACK" begin
    seed = Ref(UInt64(1))
    u() = (seed[] = seed[]*0x5851f42d4c957f2d + 0x14057b7ef767814f; (seed[] >> 11)/2.0^53)      # uniform in [0, 1)
    At, Ax, B, B0 = zeros(5,5), zeros(5,5), zeros(5,5), zeros(5,5); src, st = zeros(5), zeros(5)
    worst = 0.0; worst_c = 0.0; n = 0
    for _ in 1:2000
        fill!(At, 0.0); fill!(Ax, 0.0); fill!(src, 0.0)
        for row in 3:5; At[row,row] = 1.0; end
        At[1,1] = 1 + u(); At[2,1] = 0.9*u(); At[1,2] = (4u() - 2); At[2,2] = 2 + u()
        Ax[1,1] = (4u() - 2); Ax[2,1] = 0.3 + u(); Ax[1,2] = 1.0; Ax[2,2] = (4u() - 2)
        src[1] = (4u() - 2); src[2] = (4u() - 2)
        HI._solve_block!(B, st, At, Ax, src) || continue
        n += 1
        X = lu(At) \ Ax; y = lu(At) \ src
        worst = max(worst, maximum(abs, B .- X), maximum(abs, st .- y))
        c = HI._max_signal_speed(B)
        worst_c = max(worst_c, abs(c - maximum(abs, eigvals(B))))
    end
    @test n > 1500
    @test worst < 1e-13
    @test worst_c < 1e-12
    # a row exchange is needed here, and the direct elimination has to refuse
    At[1,1] = 0.1; At[2,1] = 5.0
    @test !HI._solve_block!(B, st, At, Ax, src)
end

Tof(τ, r) = 0.05 + 0.35*(0.6/τ)^(1/3)*exp(-r^2/30)
uof(τ, r) = 0.3*tanh(r/4)*τ/(1 + τ)
is2(; kw...) = quiet(() -> HI.run_static_IS2_test(; background = HI.analytic_background(T = Tof, ur = uof), τ0 = 0.6, τfinal = 0.9,
                                                    Nr = 100, rmax = 10.0, dump_dt = 0.1, T_floor = 0.05, kw...))

@testset "IS2 relaxation time shorter than the step" begin
    r = is2(DsT = 1e-3)
    @test all(isfinite, r["nur"])
    @test maximum(abs.(r["nur"]) ./ max.(r["n"], 1e-12)) < 0.1
end

@testset "IS2 relaxation time at large m/T" begin
    # τ_n = D_s z K₃/K₂ at every z, through the switch at z = 50
    m = 1.5
    for z in (5.0, 20.0, 49.9, 50.1, 80.0, 300.0)
        T = m/z; K1, K2 = HI._bessel_kx_safe(z)
        @test isapprox(HI._tauN(T, z, 0.1163, K1, K2), 0.1163*z*(K1 + 4/z*K2)/K2/T/HI.fmGeV; rtol = 1e-7)
    end
end

@testset "Backgrounds that store v" begin
    mktempdir() do dir
        rg, tg = collect(0.0:0.25:12.0), collect(0.5:0.05:1.5)
        grid(f) = linear_interpolation((rg, tg), [f(t, r) for r in rg, t in tg]; extrapolation_bc = Flat())
        v(τ, r) = uof(τ, r)/sqrt(1 + uof(τ, r)^2)
        pu, pv = joinpath(dir, "u.jld2"), joinpath(dir, "v.jld2")
        jldsave(pu; r_grid = rg, t_grid = tg, T_spline = grid(Tof), ur_spline = grid(uof), alpha_spline = grid((τ, r) -> -3.0))
        jldsave(pv; r_grid = rg, t_grid = tg, T_spline = grid(Tof), v_spline = grid(v), alpha_spline = grid((τ, r) -> -3.0))
        for (mod, load) in ((M1, M1.load_M1_background), (M2, M2.load_M2_background), (HI, HI.load_IS2_background))
            bg = quiet(() -> load(pv))
            @test isapprox(mod.bg_ur(bg, 1.0, 6.0), uof(1.0, 6.0); rtol = 1e-3)
            @test bg.α_spl !== nothing
        end
        run(p) = quiet(() -> HI.run_static_IS2_test(; background_file = p, DsT = 0.1163, τ0 = 0.6, τfinal = 0.8, Nr = 80,
                                                      rmax = 10.0, T_floor = 0.05))
        @test isapprox(run(pu)["n"], run(pv)["n"]; rtol = 1e-3)
    end
end

@testset "IS2 does not depend on the number of threads" begin
    # the chunks of IS2Work are what the threads work on
    g = HI.IS2Grid1D(200, 10.0)
    bg = HI.analytic_background(T = Tof, ur = uof); eos = HI.LatticeHRGEOS(canon_factor = 1.0)
    function rates(nchunks)
        w = HI.IS2Work(g; nchunks)
        α = [-3.0 - r^2/20 for r in g.r]; ν = [1e-3*r*exp(-r^2/8) for r in g.r]
        c = HI._compute_dUdt!(w.dU, α, ν, zeros(200), zeros(200), zeros(200), 0.8, g, bg, w; DsT = 0.1163, T_floor = 0.05,
                T_cM_min = 0.12, eos, use_cM = false, σ_KO = 0.2, diagnostics = HI.IS2Diagnostics(),
                fail_on_linear_failure = true, fail_on_eigen_failure = true, max_solver_warnings = 0)
        (c, deepcopy(w.dU))
    end
    @test isequal(rates(1), rates(3))
end
