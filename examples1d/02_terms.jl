#!/usr/bin/env julia
# 02: switching terms off
#
# All solvers take a `terms` keyword. It removes terms by name, by physical ingredient or with a preset.
#
#     terms = (fm_dlnh = false,)                    one named term
#     terms = without(:acceleration)                everything built from the acceleration
#     terms = :homogeneous                          everything built from gradients or rates of the medium
#
# The script first removes terms of the charm current in the bulk solver. It then uses the temperature
# and flow of that run as the background of the charm solver and does the same for the second moment.
#
#   julia -t auto --project=. examples1d/02_terms.jl
include(joinpath(@__DIR__, "example_common.jl"))
include(joinpath(ROOT, "main2IS2.jl"))
const HI = hydro_current_IS2
using Interpolations, Logging
disable_logging(Logging.Info)

const τ0, τf, DsT = 0.4, 5.0, 0.1163
T0(r) = 0.05 + 0.40*exp(-r^2/(2*3.0^2))
α0(r) = -4.0 + 1.0*exp(-r^2/(2*2.5^2))

# ---- the charm current in the bulk solver ----

"Run the medium and the charm current. Returns the final fields and the history of T and u^r."
function bulk_run(; terms = :default, consistent_fm = true)
    g = H.make_grid_1d(200; rmax = 12.0)
    m = H.build_model_1d(; enable_shear = true, eta_over_s = 0.1, enable_diff = true, kappa_coeff = DsT,
                           consistent_fm, terms)
    U = H.allocate_state(g, m)
    H.initialize_from_radial!(U, g, m, τ0, T0, α0)
    τs, T, ur = Float64[], Vector{Float64}[], Vector{Float64}[]
    res = H.run_sim_1d!(U, g, m; τ0, τfinal = τf, dump_dt = 0.05, on_dump = (τ, U, work) -> begin
        f = H.fields_1d(g, U, m; τ, work)
        push!(τs, τ); push!(T, f.T); push!(ur, f.ur)
    end)
    (; f = H.fields_1d(g, U, m; τ = res.τ, work = res.work), τs, T = reduce(hcat, T), ur = reduce(hcat, ur))
end

all_terms = bulk_run()
first_moment = [
    ("no acceleration",               bulk_run(; terms = H.without(:acceleration))),
    ("no temperature gradient",       bulk_run(; terms = H.without(:temperature_gradient))),
    ("neither",                       bulk_run(; terms = H.without(:acceleration, :temperature_gradient))),
    ("no expansion",                  bulk_run(; terms = H.without(:expansion))),
    ("homogeneous",                   bulk_run(; terms = :homogeneous))]

# :homogeneous leaves the fugacity gradient alone, which is also what consistent_fm = false evolves
@assert first_moment[end][2].f.nur == bulk_run(; consistent_fm = false).f.nur

r, hot = all_terms.f.r, all_terms.f.T .> T_FO
change(a, b) = maximum(abs, a .- b)/maximum(abs, b)
@printf("charm current at τ = %.0f fm, largest change over T > T_fo relative to the largest current\n", τf)
for (label, c) in first_moment
    @printf("  %-26s %7.2f\n", label, change(c.f.nur[hot], all_terms.f.nur[hot]))
end

# ---- the second moment in the charm solver ----

# analytic_background takes any functions of (τ, r)
Tbg = extrapolate(interpolate((r, all_terms.τs), all_terms.T, Gridded(Linear())), Flat())
ubg = extrapolate(interpolate((r, all_terms.τs), all_terms.ur, Gridded(Linear())), Flat())
bg  = HI.analytic_background(; T = (τ, r) -> Tbg(r, τ), ur = (τ, r) -> ubg(r, τ), r_grid = r, t_grid = all_terms.τs)

charm_run(; terms = :default) =
    HI.run_static_IS2_test(; background = bg, DsT, τ0 = τ0 + 0.05, τfinal = τf - 0.2, Nr = 120, rmax = 10.0,
                             dump_dt = 0.5, init_mode = :n_profile, n_profile = r -> 0.02*exp(-r^2/(2*2.8^2)),
                             consistent_fm = true, consistent_m2 = true, terms, log_every = 10^9)
charm = charm_run()
second_moment = [
    ("no acceleration",  charm_run(; terms = HI.without(:acceleration))),
    ("no shear",         charm_run(; terms = HI.without(:shear))),
    ("no cooling",       charm_run(; terms = HI.without(:cooling))),
    ("homogeneous",      charm_run(; terms = :homogeneous))]

# a radial flow has no vorticity, so its terms change nothing in 1+1D
@assert charm_run(; terms = (with = (:vorticity,),))["PiQ"] == charm["PiQ"]

rI, τI = charm["r_grid"], charm["t_grid"][end]
hotI = [Tbg(x, τI) > T_FO for x in rI]
last_of(c, key) = c[key][hotI, end]
@printf("\ncharm second moment at τ = %.1f fm, largest change over T > T_fo relative to the largest value\n", τI)
println("                                  ν^r    π_Q^r      Π_Q")
for (label, c) in second_moment
    @printf("  %-26s %8.2f %8.2f %8.2f\n", label, (change(last_of(c, k), last_of(charm, k)) for k in ("nur", "piQr", "PiQ"))...)
end

if PLOTS
    xlab = tex(raw"r\ \ [\mathrm{fm}]")
    style = [(BLUE, :solid), (GOLD, :solid), (PURPLE, :dash), (SKY, :solid), (GREY, :dash)]
    pa = plot(; xlabel = xlab, ylabel = tex(raw"\nu^r / n"), title = "charm current",
              xlims = (0, 4), ylims = (-0.34, 0.16), legend = :bottomleft)
    plot!(pa, r[hot], (all_terms.f.nur ./ all_terms.f.n)[hot]; c = BLACK, label = "all terms")
    for ((label, c), (col, ls)) in zip(first_moment, style)
        plot!(pa, r[hot], (c.f.nur ./ c.f.n)[hot]; c = col, ls, label)
    end
    pb = plot(; xlabel = xlab, ylabel = tex(raw"\Pi_Q\ \ [10^{-3}\ \mathrm{GeV}\,\mathrm{fm}^{-3}]"),
              title = "trace of the second moment", xlims = (0, 4), ylims = (-0.45, 0.45), legend = :topright)
    plot!(pb, rI[hotI], 1e3 .* last_of(charm, "PiQ"); c = BLACK, label = "all terms")
    for ((label, c), (col, ls)) in zip(second_moment, style[[1, 2, 4, 5]])
        plot!(pb, rI[hotI], 1e3 .* last_of(c, "PiQ"); c = col, ls, label)
    end
    save_example("ex02_terms.png", pa, pb)
end
