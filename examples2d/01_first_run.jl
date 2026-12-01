#!/usr/bin/env julia
# 01: a first run in 2+1D
#
# A transversely uniform state stays uniform and cools by the longitudinal expansion alone. The script
# builds a grid, a model and a state, runs them, and compares with the 0+1D equations integrated here.
# The relaxation of the dissipative fields is first order in the time step.
#
#   julia -t auto --project=. examples2d/01_first_run.jl
include(joinpath(@__DIR__, "example_common.jl"))

const T0, α0, τ0, τf = 0.45, -3.0, 0.4, 8.0

# every dissipative sector is off unless it is asked for
g = H.make_grid2d(48, 48; xmax = 12.0, ymax = 12.0)
m = H.build_model_2d(; eos = H.LatticeHRGEOS(),
                       enable_shear = true, eta_over_s = 0.10, tauShear_coeff = 0.2,
                       enable_bulk  = true, zeta_over_s = 0.10, tauPi_coeff  = 15.0,
                       enable_diff  = true, kappa_coeff = 0.1163, tauN_coeff = 1.0)

"Run to τf with the step Δτ ≤ CFLτ·τ. Returns the result, the final fields and the history at the centre."
function run_case(CFLτ)
    U = H.allocate_state(g, m)
    H.initialize_uniform!(U, g, m, τ0; T0, alpha0 = α0)
    i = g.Nx ÷ 2
    hist = NTuple{4,Float64}[]
    res = H.run_sim_2d!(U, g, m; τ0, τfinal = τf, CFL = 0.2, CFLτ, dump_dt = 0.4, on_dump = (τ, U, work) -> begin
        f = H.fields_2d(g, U, work, m)
        push!(hist, (τ, f.T[i, i], f.pieta[i, i], f.Pi[i, i]))
    end)
    res, H.fields_2d(g, U, res.work, m), hist
end

# The 0+1D equations at fixed α:
#   de/dτ = −(e + P + Π + π^η_η)/τ
#   τ_π dπ^η_η/dτ = −π^η_η − (4/3)η/τ − δ_ππ π^η_η/τ
#   τ_Π dΠ/dτ = −Π − ζ/τ
function reference(τs)
    e(T) = H.eos_Pne(T, α0*T, m.eos)[3]
    function rhs(τ, y)
        T, π, Π = y
        P, n, ε = H.eos_Pne(T, α0*T, m.eos)
        η, τπ, δππ = H.shear_coeffs_2d(T, α0*T, n, ε, P, m)
        ζ, τΠ = H.bulk_coeffs_2d(T, α0*T, n, ε, P, m)
        h = 1e-6T
        de = (e(T + h) - e(T - h))/(2h)
        (-(ε + P + Π + π)/(τ*de), (-π - δππ*π/τ - 4η/(3τ))/τπ, (-Π - ζ/τ)/τΠ)
    end
    y = (T0, 0.0, 0.0); out = [y]
    for k in 2:length(τs)                            # RK4 between the output times
        h = (τs[k] - τs[k-1])/400
        for j in 0:399
            τ = τs[k-1] + j*h
            k1 = rhs(τ, y); k2 = rhs(τ + h/2, y .+ (h/2) .* k1)
            k3 = rhs(τ + h/2, y .+ (h/2) .* k2); k4 = rhs(τ + h, y .+ h .* k3)
            y = y .+ (h/6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        end
        push!(out, y)
    end
    out
end

res, f, hist = run_case(0.05)
τs = collect(range(τ0, τf; length = 191))
ref = reference(τs)
@printf("at τ = %.1f fm          solver     reference\n", τf)
for (name, k) in (("T      [GeV]    ", 1), ("π^η_η  [GeV/fm³]", 2), ("Π      [GeV/fm³]", 3))
    @printf("  %s  %10.6f  %10.6f\n", name, hist[end][k+1], ref[end][k])
end
@printf("\nrelative spread of T over the plane %.1e, largest flow velocity %.1e, change of the charge %.1e\n",
        (maximum(f.T) - minimum(f.T))/maximum(f.T), maximum(hypot.(f.ux, f.uy)), res.dQ)

steps = [0.04, 0.02, 0.01, 0.005]
err = [abs(run_case(c)[3][end][2]/ref[end][1] - 1) for c in steps]
println("\n  Δτ/τ    error in T")
foreach((c, e) -> @printf("  %.3f    %.2e\n", c, e), steps, err)

if PLOTS
    τlab = tex(raw"\tau\ \ [\mathrm{fm}]")
    panels = map(((1, "temperature", raw"T\ \ [\mathrm{GeV}]"),
                  (2, "shear stress", raw"\pi^{\eta}_{\ \eta}\ \ [\mathrm{GeV}\,\mathrm{fm}^{-3}]"),
                  (3, "bulk pressure", raw"\Pi\ \ [\mathrm{GeV}\,\mathrm{fm}^{-3}]"))) do (k, title, ylab)
        p = plot(τs, getindex.(ref, k); c = BLACK, label = "0+1D equations", title, xlabel = τlab, ylabel = tex(ylab),
                 legend = k == 1 ? :topright : :bottomright)
        scatter!(p, first.(hist), getindex.(hist, k + 1); c = BLUE, label = "solver")
    end
    pd = plot(steps, err[end] .* steps ./ steps[end]; c = BLACK, label = "slope 1", xscale = :log10, yscale = :log10,
              title = "error in the temperature", xlabel = tex(raw"\Delta\tau / \tau"),
              ylabel = tex(raw"|T / T_{\mathrm{ref}} - 1|"),
              xticks = (steps, string.(steps)), yticks = ([1e-4, 1e-3], [tex("10^{$k}") for k in -4:-3]),
              ylims = (3e-5, 1e-3), legend = :bottomright)
    scatter!(pd, steps, err; c = BLUE, ms = 6, label = "solver")
    save_example("ex01_bjorken.png", panels..., pd; ncol = 2)
end
