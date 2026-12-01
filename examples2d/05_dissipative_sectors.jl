#!/usr/bin/env julia
# 05: the dissipative sectors
#
# The elliptic medium of example 02 with shear, bulk and charm diffusion switched on one at a time. The
# script shows what each sector does to the momentum anisotropy and how large its field becomes compared
# with the pressure. It also runs with the caps on the dissipative fields, which hardly act here.
#
#   julia -t auto --project=. examples2d/05_dissipative_sectors.jl
include(joinpath(@__DIR__, "example_common.jl"))

const N, L, τ0, τf, δ = 100, 16.0, 0.4, 10.0, 0.25
T, α = radial_profile()

function run_case(; shear = false, bulk = false, diff = false, kw...)
    g = H.make_grid2d(N, N; xmax = L, ymax = L)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_shear = shear, eta_over_s = 0.10,
                           enable_bulk = bulk, zeta_over_s = 0.10, enable_diff = diff, kappa_coeff = 0.1163, kw...)
    U = H.allocate_state(g, m)
    a, b = sqrt(1 - δ), sqrt(1 + δ)
    fill_state!(U, g, m, τ0, (x, y) -> T(hypot(x/a, y/b)), (x, y) -> α(hypot(x/a, y/b)))
    τs, εp, maxπ, maxΠ, f = Float64[], Float64[], Float64[], Float64[], nothing
    res = H.run_sim_2d!(U, g, m; τ0, τfinal = τf, CFL = 0.15, dump_dt = 0.25, on_dump = (τ, U, work) -> begin
        f = H.fields_2d(g, U, work, m)
        hot = f.T .> T_FO
        push!(τs, τ); push!(εp, real(momentum_anisotropy(f)))
        push!(maxπ, shear ? maximum(abs.(f.pieta[hot]) ./ f.P[hot]) : 0.0)
        push!(maxΠ, bulk ? maximum(abs.(f.Pi[hot]) ./ f.P[hot]) : 0.0)
    end)
    (; τs, εp, maxπ, maxΠ, T0 = f.T[N÷2, N÷2], res)
end

cases = [("ideal",                      run_case()),
         ("charm diffusion",            run_case(; diff = true)),
         ("shear",                      run_case(; shear = true)),
         ("bulk",                       run_case(; bulk = true)),
         ("shear and bulk",             run_case(; shear = true, bulk = true)),
         ("shear, bulk and diffusion",  run_case(; shear = true, bulk = true, diff = true))]
@printf("at τ = %.0f fm                    ε_p   T(0) [GeV]\n", τf)
for (label, c) in cases
    @printf("  %-26s %8.4f   %8.4f\n", label, c.εp[end], c.T0)
end

limited = run_case(; shear = true, bulk = true, diff = true, pi_clip_factor = 1.0, Pi_clip_factor = 1.0)
@printf("\nwith the dissipative fields capped at P, ε_p changes by %.1e\n", abs(limited.εp[end] - cases[end][2].εp[end]))

if PLOTS
    τlab = tex(raw"\tau\ \ [\mathrm{fm}]")
    pa = plot(; xlabel = τlab, ylabel = tex(raw"\varepsilon_p"), title = "momentum anisotropy", legend = :bottomright)
    for (k, c) in ((1, BLACK), (3, BLUE), (4, GOLD), (5, PURPLE))
        plot!(pa, cases[k][2].τs, cases[k][2].εp; c, label = cases[k][1])
    end
    s = cases[5][2]
    pb = plot(s.τs, s.maxπ; c = BLUE, label = tex(raw"|\pi^{\eta}_{\ \eta}| / P"), xlabel = τlab, ylabel = "largest value",
              title = "dissipative fields above freeze-out")
    plot!(pb, s.τs, s.maxΠ; c = GOLD, label = tex(raw"|\Pi| / P"))
    save_example("ex05_sectors.png", pa, pb)
end
