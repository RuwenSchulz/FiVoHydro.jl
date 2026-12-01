#!/usr/bin/env julia
# 09: Gubser flow
#
# The exact solution of ideal conformal hydrodynamics with longitudinal and radial expansion. The script
# starts from it at τ = 1 fm, runs to τ = 3 fm and compares inside r = 3 fm. Further out the edge of the box
# plays a role, because the exact solution fills the plane.
#
#   julia -t auto --project=. examples2d/09_gubser.jl
include(joinpath(@__DIR__, "example_common.jl"))

const q, τ0, τf, L, RMAX = 1.0, 1.0, 3.0, 10.0, 3.0
const Tscale = hydro.gubser_Tscale_from_center_T(τ0, q, 0.6)
Texact(τ, r) = hydro.gubser_temperature(τ, r, q, Tscale)
uexact(τ, r) = hydro.gubser_ur(τ, r, q)

function run_gubser(N)
    g = H.make_grid2d(N, N; xmax = L, ymax = L)
    m = H.build_model_2d(; eos = H.ConformalHQEOS())
    U = H.allocate_state(g, m)
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        x, y = g.xC[ix], g.yC[iy]; r = hypot(x, y); u = uexact(τ0, r)
        H.set_cell!(U, H.lin(g, ix, iy), Texact(τ0, r), -20.0, u*x/r, u*y/r, τ0, m)     # α = −20, no charm
    end
    H.finalize_ic!(U, g, m; τ0)
    frames = []
    H.run_sim_2d!(U, g, m; τ0, τfinal = τf, CFL = 0.15, dump_dt = 1.0,
                  on_dump = (τ, U, work) -> push!(frames, (τ, H.fields_2d(g, U, work, m))))
    frames
end

const NS = (50, 100, 200, 400)
runs = Dict(N => run_gubser(N) for N in NS)
"Relative L2 error of T and |u| inside RMAX at the end of the run."
function errors(frames)
    τ, f = frames[end]
    r = hypot.(f.x, f.y'); s = r .<= RMAX
    l2(a, b) = sqrt(sum(abs2, (a .- b)[s])/sum(abs2, b[s]))
    l2(f.T, Texact.(τ, r)), l2(hypot.(f.ux, f.uy), uexact.(τ, r))
end
e = [errors(runs[N]) for N in NS]
dx = [2L/N for N in NS]
println("relative L2 error at τ = 3 fm inside 3 fm, and the order between neighbouring grids")
println("     N   Δx [fm]         T  order        |u|  order")
for k in eachindex(NS)
    ord(j) = k == 1 ? "     " : @sprintf("%5.2f", log2(e[k-1][j]/e[k][j]))
    @printf("  %4d   %6.3f   %9.2e  %s  %9.2e  %s\n", NS[k], dx[k], e[k][1], ord(1), e[k][2], ord(2))
end

if PLOTS
    xlab = tex(raw"x\ \ [\mathrm{fm}]")
    pa = plot(; xlabel = xlab, ylabel = tex(raw"T\ \ [\mathrm{GeV}]"), title = "temperature",
              xlims = (-6, 6), ylims = (0, 0.75), legend = :topright)
    pb = plot(; xlabel = xlab, ylabel = tex(raw"u^x"), title = "flow velocity", xlims = (-6, 6), legend = :bottomright)
    frames = runs[200]
    xx = range(-6, 6; length = 400)
    for ((τ, f), c, sh) in zip(frames, (PURPLE, GOLD, BLUE), (:utriangle, :diamond, :circle))
        j = length(f.y) ÷ 2 + 1; few = 1:4:length(f.x)
        label = tex(@sprintf("\\tau = %.0f\\ \\mathrm{fm}", τ))
        plot!(pa, xx, Texact.(τ, abs.(xx)); c = BLACK, label = τ == τ0 ? "exact" : "")
        plot!(pb, xx, sign.(xx) .* uexact.(τ, abs.(xx)); c = BLACK, label = τ == τ0 ? "exact" : "")
        scatter!(pa, f.x[few], f.T[few, j]; c, m = sh, label)
        scatter!(pb, f.x[few], f.ux[few, j]; c, m = sh, label)
    end
    pc = plot(; xlabel = xlab, ylabel = tex(raw"T / T_{\mathrm{exact}} - 1\ \ [\%]"),
              title = tex(raw"\mathrm{error\ at}\ \tau = 3\ \mathrm{fm}"),
              xlims = (-RMAX, RMAX), ylims = (-1.7, 0.1), legend = :bottomright)
    for (N, c) in ((100, GOLD), (200, PURPLE), (400, BLUE))
        τ, f = runs[N][end]; j = length(f.y) ÷ 2 + 1; s = abs.(f.x) .<= RMAX
        plot!(pc, f.x[s], 100 .* (f.T[s, j] ./ Texact.(τ, hypot.(f.x[s], f.y[j])) .- 1); c,
              label = tex(@sprintf("\\Delta x = %.2f\\ \\mathrm{fm}", 2L/N)))
    end
    pd = plot(dx, e[end][2] .* (dx ./ dx[end]) .^ 2; c = BLACK, label = "slope 2", xscale = :log10, yscale = :log10,
              title = "convergence", xlabel = tex(raw"\Delta x\ \ [\mathrm{fm}]"), ylabel = "relative error", legend = :bottomright,
              xticks = (dx, [@sprintf("%.2f", d) for d in dx]),
              yticks = (10.0 .^ (-5:-1), [tex("10^{$k}") for k in -5:-1]), ylims = (1e-5, 1e-1))
    scatter!(pd, dx, first.(e); c = BLUE, ms = 6, label = tex(raw"T"))
    scatter!(pd, dx, last.(e); c = GOLD, m = :diamond, ms = 7, label = tex(raw"|u|"))
    save_example("ex09_gubser.png", pa, pb, pc, pd; ncol = 2)
end
