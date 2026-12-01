#!/usr/bin/env julia
# 03: choosing a resolution
#
# The elliptic medium of example 02 on four grids, each 1.5 times finer than the one before, with the time
# step refined along. The difference between neighbouring grids shows how fast a quantity converges and
# how large its error is.
#
#   julia -t auto --project=. examples2d/03_choosing_a_resolution.jl
include(joinpath(@__DIR__, "example_common.jl"))
using Interpolations

const NS, L, τ0, τf, δ = (56, 84, 126, 189), 16.0, 0.4, 6.0, 0.25
T, α = radial_profile()

function run_case(N)
    g = H.make_grid2d(N, N; xmax = L, ymax = L)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_shear = true, eta_over_s = 0.10,
                           enable_bulk = true, zeta_over_s = 0.10, enable_diff = true, kappa_coeff = 0.1163)
    U = H.allocate_state(g, m)
    a, b = sqrt(1 - δ), sqrt(1 + δ)
    fill_state!(U, g, m, τ0, (x, y) -> T(hypot(x/a, y/b)), (x, y) -> α(hypot(x/a, y/b)))
    εp = Float64[]
    t = @elapsed res = H.run_sim_2d!(U, g, m; τ0, τfinal = τf, CFL = 0.15, CFLτ = 0.05*NS[1]/N, dump_dt = 10.0,
        on_dump = (τ, U, work) -> push!(εp, real(momentum_anisotropy(H.fields_2d(g, U, work, m)))))
    f = H.fields_2d(g, U, res.work, m)
    x = range(f.x[1], f.x[end]; length = N)
    (; N, dx = 2L/N, t, εp, T = cubic_spline_interpolation((x, x), f.T))
end

runs = run_case.(NS)
println("     N   Δx [fm]   T(0) [GeV]   ε_p at τ = 6 fm   run time")
for r in runs
    @printf("  %4d   %6.3f   %10.6f   %12.6f   %9.0f s\n", r.N, r.dx, r.T(0, 0), r.εp[end], r.t)
end

# relative differences between neighbouring grids, at fixed points in the medium
pts = [(x, y) for x in -8:0.25:8, y in -8:0.25:8 if runs[end].T(x, y) > T_FO]
l2(a, b) = sqrt(sum((a.T(p...) - b.T(p...))^2 for p in pts)/sum(b.T(p...)^2 for p in pts))
pairs = collect(zip(runs[1:end-1], runs[2:end]))
dx  = [a.dx for (a, _) in pairs]
dT0 = [abs(a.T(0, 0)/b.T(0, 0) - 1) for (a, b) in pairs]
dT  = [l2(a, b) for (a, b) in pairs]
dε  = [abs(a.εp[end]/b.εp[end] - 1) for (a, b) in pairs]
println("\nrelative difference to the next finer grid")
println("  Δx [fm]   T at the centre   T above T_fo        ε_p")
for k in eachindex(dx)
    @printf("  %6.3f    %12.2e   %12.2e   %12.2e\n", dx[k], dT0[k], dT[k], dε[k])
end

if PLOTS
    xlab = tex(raw"\Delta x\ \ [\mathrm{fm}]")
    pa = plot(; xscale = :log10, yscale = :log10, title = "difference to the next finer grid", legend = :bottomright,
              xlabel = xlab, ylabel = "relative difference", ylims = (2e-5, 2e-2),
              xticks = (dx, [@sprintf("%.2f", d) for d in dx]), yticks = (10.0 .^ (-4:-2), [tex("10^{$k}") for k in -4:-2]))
    plot!(pa, dx, dT0[end] .* (dx ./ dx[end]); c = BLACK, label = "slope 1")
    plot!(pa, dx, dε[end] .* (dx ./ dx[end]) .^ 2; c = BLACK, ls = :dot, label = "slope 2")
    for (v, c, m, label) in ((dT0, BLUE, :circle, "temperature at the centre"), 
                             (dT, GOLD, :diamond, "temperature above freeze-out"),
                             (dε, PURPLE, :utriangle, "momentum anisotropy"))
        scatter!(pa, dx, v; c, m, ms = 6, label)
    end
    pb = scatter([r.dx for r in runs], [r.εp[end] for r in runs]; c = PURPLE, m = :utriangle, ms = 6, label = "", xlims = (0, 0.6),
                 ylims = (0.102, 0.106), xlabel = xlab, ylabel = tex(raw"\varepsilon_p"),
                 title = tex(raw"\mathrm{anisotropy\ at}\ \tau = 6\ \mathrm{fm}"))
    save_example("ex03_convergence.png", pa, pb)
end
