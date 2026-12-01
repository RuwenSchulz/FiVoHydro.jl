#!/usr/bin/env julia
# 07: an event from a file
#
# `initialize_from_grid_csv!` reads an initial state with the columns x, y, T0, alpha0 on a uniform grid. The
# script writes such a file, the radial profile times narrow hot spots, and runs it once as it is and
# once with a Gaussian blur (`smooth_fm`). A file of your own can be given as an argument.
#
#   julia -t auto --project=. examples2d/07_event_from_file.jl
#   julia -t auto --project=. examples2d/07_event_from_file.jl event.csv
include(joinpath(@__DIR__, "example_common.jl"))

const N, L, τ0, τf = 140, 14.0, 0.4, 8.0

"Write a lumpy event to a file."
function write_event(path)
    T, α = lumpy_profile(17; nspots = 40, width = 0.5)
    open(path, "w") do io
        println(io, "x,y,T0,alpha0")
        for x in -L:0.2:L, y in -L:0.2:L
            @printf(io, "%.2f,%.2f,%.8f,%.8f\n", x, y, T(x, y), α(x, y))
        end
    end
    path
end
const EVENT = isempty(ARGS) ? write_event(joinpath(mktempdir(), "event.csv")) : ARGS[1]

function run_event(smooth_fm)
    g = H.make_grid2d(N, N; xmax = L, ymax = L)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_shear = true, eta_over_s = 0.10, pi_clip_factor = 1.0,
                           enable_bulk = true, zeta_over_s = 0.10, enable_diff = true, kappa_coeff = 0.1163)
    U = H.allocate_state(g, m)
    H.initialize_from_grid_csv!(U, g, m, τ0, EVENT; smooth_fm)
    frames = []
    res = H.run_sim_2d!(U, g, m; τ0, τfinal = τf, CFL = 0.15, dump_dt = 0.2,
                        on_dump = (τ, U, work) -> push!(frames, (τ, H.fields_2d(g, U, work, m))))
    (; frames, res, τs = first.(frames), εp = [abs(momentum_anisotropy(f)) for (_, f) in frames])
end

raw, smooth = run_event(0.0), run_event(0.4)
first_fields(r) = r.frames[1][2]
umax(r) = (f = r.frames[end][2]; maximum(hypot.(f.ux, f.uy)[f.T .> T_FO]; init = 0.0))
println("                                    raw   smoothed")
for (label, q) in (("largest T at the start [GeV]", r -> maximum(first_fields(r).T)),
                   ("ε₂", r -> eccentricity(first_fields(r), 2)), ("ε₃", r -> eccentricity(first_fields(r), 3)),
                   ("ε_p at τ = 8 fm", r -> r.εp[end]), ("largest |u| above T_fo", umax))
    @printf("  %-30s %8.4f %8.4f\n", label, q(raw), q(smooth))
end
@printf("  %-30s %8d %8d\n", "cells that were not recovered", raw.res.nprimfail, smooth.res.nprimfail)

if PLOTS
    Tlab = tex(raw"T\ \ [\mathrm{MeV}]")
    f0, s0 = first_fields(raw), first_fields(smooth)
    τ4, s4 = smooth.frames[argmin(abs.(smooth.τs .- 4))]
    pa = freezeout_line!(field_map(f0.x, f0.y, 1e3 .* f0.T, HEAT; clims = (100, 700), label = Tlab,
                                   title = "temperature, raw"), f0)
    pb = freezeout_line!(field_map(s0.x, s0.y, 1e3 .* s0.T, HEAT; clims = (100, 700), label = Tlab,
                                   title = "temperature, smoothed"), s0)
    pc = freezeout_line!(field_map(s4.x, s4.y, 1e3 .* s4.n .* τ4, CHARM; clims = (0, 1e3*maximum(s4.n)*τ4),
                                   label = tex(raw"n\,\tau\ \ [10^{-3}\ \mathrm{fm}^{-2}]"),
                                   title = tex(raw"\mathrm{charm\ density},\ \tau = 4\ \mathrm{fm}")), s4)
    pd = plot(; xlabel = tex(raw"\tau\ \ [\mathrm{fm}]"), ylabel = tex(raw"\varepsilon_p"), title = "momentum anisotropy",
              legend = :bottomright)
    plot!(pd, raw.τs, raw.εp; c = GOLD, label = "raw")
    plot!(pd, smooth.τs, smooth.εp; c = BLUE, label = "smoothed")
    save_example("ex07_event_from_file.png", pa, pb, pc, pd; ncol = 2)
end
