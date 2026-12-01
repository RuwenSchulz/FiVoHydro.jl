#!/usr/bin/env julia
# make_animation.jl: the animation at the top of the README
#
# One lumpy event in 2+1D with shear, bulk pressure and charm diffusion. Left: the temperature with the flow velocity and
# the freeze-out line. Right: the charm density times τ.
#
#   julia -t auto --project=. docs/figures/make_animation.jl
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(ROOT, "main.jl")); include(joinpath(ROOT, "main2D.jl"))
using .hydro, .hydro2d, Random, Printf
const H = hydro2d
include(joinpath(ROOT, "docs", "plot_style.jl"))

const N, LBOX, LPLOT, TAU0, TAUF, TFO = 200, 14.0, 12.0, 0.4, 8.0, 0.156

# the production radial profile times hot spots
itpT, itpα, _, _ = hydro.load_initial_interpolants(joinpath(ROOT, "data", "initial_profiles_physical.csv");
                                                   fugacity_kind = :alpha, taper_width = 2.0, interp_kind = :linear, interp_dr = nothing)
rng = MersenneTwister(11)
spots = [(6.0*sqrt(rand(rng)), 2π*rand(rng), 0.5 + rand(rng)) for _ in 1:22]
lumps(x, y) = sum(a*exp(-((x - r*cos(φ))^2 + (y - r*sin(φ))^2)/(2*0.8^2)) for (r, φ, a) in spots)
mean_lumps = sum(lumps(5sqrt((k - 0.5)/400)*cos(2.4k), 5sqrt((k - 0.5)/400)*sin(2.4k)) for k in 1:400)/400
modulation(x, y) = 0.80 + 0.22*min(lumps(x, y)/mean_lumps, 2.6)

g = H.make_grid2d(N, N; xmax = LBOX, ymax = LBOX)
m = H.build_model_2d(; enable_shear = true, eta_over_s = 0.1, enable_bulk = true, zeta_over_s = 0.1,
                       enable_diff = true, kappa_coeff = 0.1163, consistent_fm = true, pi_clip_factor = 1.0)
U = H.allocate_state(g, m)
for ix in 1:g.Nxtot, iy in 1:g.Nytot
    x, y = g.xC[ix], g.yC[iy]; r = hypot(x, y)
    H.set_cell!(U, H.lin(g, ix, iy), max(Float64(itpT(r))*modulation(x, y), H.T_MIN), Float64(itpα(r)), 0.0, 0.0, TAU0, m)
end
H.finalize_ic!(U, g, m; τ0 = TAU0)

frames = NamedTuple[]
grab(τ, U, work) = (f = H.fields_2d(g, U, work, m); push!(frames, (; τ, T = 1e3 .* f.T, nτ = f.n .* τ, f.ux, f.uy, f.x, f.y)))
res = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = TAUF, on_dump = grab, dump_dt = (TAUF - TAU0)/60)
println("ok ", res.ok, "  max|u| ", res.maxu, "  charge drift ", res.dQ, "  frames ", length(frames))

const NMAX = maximum(frames[1].nτ)
function draw(f)
    map(z, c, lims, title) = heatmap(f.x, f.y, permutedims(z); c, clims = lims, xlims = (-LPLOT, LPLOT), ylims = (-LPLOT, LPLOT),
        aspect_ratio = 1, grid = false, title, xlabel = tex(raw"x\ \ [\mathrm{fm}]"), ylabel = tex(raw"y\ \ [\mathrm{fm}]"),
        label = "", colorbar_titlefontsize = 13)
    pa = map(f.T, HEAT, (50, 550), @sprintf("temperature,  τ = %.1f fm", f.τ))
    plot!(pa; colorbar_title = tex(raw"T\ \ [\mathrm{MeV}]"))
    k = round(Int, N/18)
    xs, ys, us, vs = Float64[], Float64[], Float64[], Float64[]
    for i in k÷2:k:N, j in k÷2:k:N
        f.T[i, j] > 1e3*TFO || continue
        s = 1.1/sqrt(1 + f.ux[i, j]^2 + f.uy[i, j]^2)
        push!(xs, f.x[i]); push!(ys, f.y[j]); push!(us, 2s*f.ux[i, j]); push!(vs, 2s*f.uy[i, j])
    end
    for (x, y, u, v) in zip(xs, ys, us, vs)
        plot!(pa, [x, x + u], [y, y + v]; c = BLUE, lw = 1.3, label = "")
    end
    isempty(xs) || scatter!(pa, xs, ys; c = BLUE, ms = 2.0, label = "")
    pb = map(f.nτ, CHARM, (0, 0.35NMAX), "charm density")
    plot!(pb; colorbar_title = tex(raw"n\,\tau\ \ [\mathrm{fm}^{-2}]"))
    for p in (pa, pb)
        plot!(p, level_line(f.x, f.y, f.T, 1e3*TFO)...; c = BLACK, lw = 1.6, label = "")
    end
    plot(pa, pb; layout = (1, 2), size = (1060, 420), dpi = 90, left_margin = 6mm, right_margin = 6mm, bottom_margin = 4mm, top_margin = 1mm)
end

if abspath(PROGRAM_FILE) == @__FILE__
    dir = mktempdir()
    order = vcat(fill(1, 5), 1:length(frames), fill(length(frames), 10))
    for (k, j) in enumerate(order)
        savefig(draw(frames[j]), joinpath(dir, @sprintf("%03d.png", k)))
    end
    out = joinpath(@__DIR__, "event.gif")
    run(`ffmpeg -y -loglevel error -framerate 12 -i $dir/%03d.png -vf "split[a][b];[a]palettegen=max_colors=200:reserve_transparent=0[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" -loop 0 $out`)
    println("wrote ", out, "  ", round(filesize(out)/1e6; digits = 2), " MB")
end
