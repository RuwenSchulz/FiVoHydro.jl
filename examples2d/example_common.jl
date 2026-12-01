# example_common.jl: loads the 2+1D solver and the plot style, included by each example
#
#   radial_profile()     T(r) and α(r) of the initial state in data/initial_profiles_physical.csv
#   lumpy_profile(seed)  the same profile times random hot spots, as T(x, y) and α(x, y)
#   fill_state!          write T(x, y) and α(x, y) into a state vector
#   eccentricity         ε_n of an energy density
#   momentum_anisotropy  ε_p of the stress tensor
#   flow_harmonic        harmonics of the flow direction
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "main.jl"))        # the 1+1D solver, for its file reader and the Gubser solution
include(joinpath(ROOT, "main2D.jl"))
const H = hydro2d
using Printf, Random

const T_FO = 0.1565        # freeze-out temperature [GeV]

"The radial profiles T(r) [GeV] and α(r) = μ/T of data/initial_profiles_physical.csv, an initial state at τ = 0.4 fm."
function radial_profile()
    T, α, _, _ = hydro.load_initial_interpolants(joinpath(ROOT, "data", "initial_profiles_physical.csv");
                                                 fugacity_kind = :alpha, taper_width = 1.0, interp_kind = :linear)
    (r -> Float64(T(r))), (r -> Float64(α(r)))
end

"""
    lumpy_profile(seed; nspots = 25, width = 0.9) -> T(x, y), α(x, y)

The radial profile with T multiplied by a factor between 0.55 and 1.27, from `nspots` Gaussian hot spots at random
positions inside a Woods–Saxon disc of radius 5.5 fm.
"""
function lumpy_profile(seed; nspots = 25, width = 0.9, R = 5.5)
    T, α = radial_profile()
    rng = MersenneTwister(seed)
    spots = NTuple{3,Float64}[]
    while length(spots) < nspots
        x, y = 1.3R*(2rand(rng) - 1), 1.3R*(2rand(rng) - 1)
        rand(rng) < 1/(1 + exp((hypot(x, y) - R)/0.5)) && push!(spots, (x, y, 0.7 + 0.6rand(rng)))
    end
    ρ(x, y) = sum(a*exp(-((x - a1)^2 + (y - a2)^2)/(2width^2)) for (a1, a2, a) in spots)
    ρmax = maximum(ρ(x, y) for x in -10:0.25:10, y in -10:0.25:10)
    ((x, y) -> T(hypot(x, y))*(0.55 + 0.45*min(ρ(x, y)/(0.35ρmax), 1.6))), ((x, y) -> α(hypot(x, y)))
end

"Write T(x, y) and α(x, y) into `U`, at rest. A state written cell by cell needs `finalize_ic!` before it is run."
function fill_state!(U, g, m, τ0, T, α)
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        x, y = g.xC[ix], g.yC[iy]
        H.set_cell!(U, H.lin(g, ix, iy), T(x, y), α(x, y), 0.0, 0.0, τ0, m)
    end
    H.finalize_ic!(U, g, m; τ0)
end

"ε_n of the energy density of the fields `f`, about its centre."
function eccentricity(f, n)
    w = sum(f.e); cx = sum(f.e .* f.x)/w; cy = sum(f.e .* f.y')/w
    r, φ = hypot.(f.x .- cx, f.y' .- cy), atan.(f.y' .- cy, f.x .- cx)
    abs(sum(f.e .* r .^ n .* cis.(n .* φ)))/sum(f.e .* r .^ n)
end

"""
    momentum_anisotropy(f)

Σ (T^xx − T^yy + 2i T^xy) / Σ (T^xx + T^yy) over the fields `f`, with the viscous parts of T^{ij}. The real part is the
anisotropy along x. The modulus does not depend on the orientation of the event.
"""
function momentum_anisotropy(f)
    get0(s) = hasproperty(f, s) ? getproperty(f, s) : zero(f.e)
    Ptot = f.P .+ get0(:Pi)
    xx = (f.e .+ Ptot) .* f.ux .^ 2  .+ Ptot .+ get0(:pixx)
    yy = (f.e .+ Ptot) .* f.uy .^ 2  .+ Ptot .+ get0(:piyy)
    xy = (f.e .+ Ptot) .* f.ux .* f.uy .+ get0(:pixy)
    sum(xx .- yy .+ 2im .* xy)/sum(xx .+ yy)
end

"|Σ e u⊥ exp(i n φ_u)| / Σ e u⊥ over the fields `f`, with φ_u the direction of the flow."
function flow_harmonic(f, n)
    w = f.e .* hypot.(f.ux, f.uy)
    abs(sum(w .* cis.(n .* atan.(f.uy, f.ux))))/sum(w)
end

# Plots and LaTeXStrings are needed for the figures only. Without them, or with FIVO_NOPLOT=1, the
# examples print their numbers.
const PLOTS = get(ENV, "FIVO_NOPLOT", "0") != "1" && all(p -> Base.find_package(p) !== nothing, ("Plots", "LaTeXStrings"))
PLOTS && include(joinpath(ROOT, "docs", "plot_style.jl"))

"Colour map of `z[ix, iy]` in the transverse plane."
function field_map(x, y, z, c; clims, label, L = 10, kw...)
    heatmap(x, y, permutedims(z); c, clims, xlims = (-L, L), ylims = (-L, L), aspect_ratio = 1, grid = false,
            xlabel = tex(raw"x\ \ [\mathrm{fm}]"), ylabel = tex(raw"y\ \ [\mathrm{fm}]"), label = "",
            colorbar_title = label, colorbar_titlefontsize = 13, kw...)
end
"Add the line T = T_fo of the fields `f` to the map `p`."
freezeout_line!(p, f) = plot!(p, level_line(f.x, f.y, f.T, T_FO)...; c = BLACK, lw = 1.6, label = "")

"Write the panels of an example to examples2d/figures/`name`."
function save_example(name, panels...; kw...)
    save_panels(joinpath(@__DIR__, "figures", name), panels...; kw...)
    println("\nfigure: examples2d/figures/$name")
end
