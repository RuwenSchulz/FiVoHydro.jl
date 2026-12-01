#!/usr/bin/env julia
# 04: a fluctuating event
#
# One event with random hot spots, and the average over 24 such events. The single event has a triangularity
# ε₃, which the expansion turns into a triangular flow v₃. Both are smaller in the average, because the
# hot spots sit somewhere else in each event. The events have no impact parameter, so the same holds
# for ε₂ and v₂ here.
#
#   julia -t auto --project=. examples2d/04_fluctuating_event.jl
include(joinpath(@__DIR__, "example_common.jl"))

const N, L, τ0, τf = 128, 14.0, 0.4, 6.0

"Run T(x, y), α(x, y). Returns the first and the last fields."
function run_event(T, α; N = N)
    g = H.make_grid2d(N, N; xmax = L, ymax = L)
    # pi_clip_factor = 1 caps the shear stress at the pressure, which hot spots need
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_shear = true, eta_over_s = 0.10, pi_clip_factor = 1.0,
                           enable_bulk = true, zeta_over_s = 0.10, enable_diff = true, kappa_coeff = 0.1163)
    U = H.allocate_state(g, m)
    fill_state!(U, g, m, τ0, T, α)
    frames = []
    H.run_sim_2d!(U, g, m; τ0, τfinal = τf, CFL = 0.15, dump_dt = τf,
                  on_dump = (τ, U, work) -> push!(frames, H.fields_2d(g, U, work, m)))
    frames[1], frames[end]
end

T1, α1 = lumpy_profile(2992)
events = [lumpy_profile(seed)[1] for seed in 1:24]
mean_T(x, y) = sum(T(x, y) for T in events)/length(events)

single, average = run_event(T1, α1), run_event(mean_T, α1)
@printf("at τ = %.0f fm          ε₂       ε₃       v₂       v₃\n", τf)
for (label, (f0, f1)) in (("single event", single), ("average", average))
    @printf("  %-14s  %8.4f %8.4f %8.4f %8.4f\n", label, eccentricity(f0, 2), eccentricity(f0, 3),
            flow_harmonic(f1, 2), flow_harmonic(f1, 3))
end

println("\nsingle event on three grids\n  Δx [fm]       v₂       v₃")
for n in (96, 128, 192)
    f1 = n == N ? single[2] : run_event(T1, α1; N = n)[2]
    @printf("  %6.3f   %8.4f %8.4f\n", 2L/n, flow_harmonic(f1, 2), flow_harmonic(f1, 3))
end

if PLOTS
    panels = []
    for (name, fs) in ((raw"one\ event", single), (raw"average\ of\ 24\ events", average)),
        (f, τ, hi) in zip(fs, (τ0, τf), (700, 250))
        p = field_map(f.x, f.y, 1e3 .* f.T, HEAT; clims = (100, hi), label = tex(raw"T\ \ [\mathrm{MeV}]"), L = 11,
                      title = tex("\\mathrm{$name},\\ \\tau = $τ\\ \\mathrm{fm}"))
        push!(panels, freezeout_line!(p, f))
    end
    save_example("ex04_fluctuating_event.png", panels...; ncol = 2)
end
