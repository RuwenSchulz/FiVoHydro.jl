#!/usr/bin/env julia
# 01: a first run in 1+1D
#
# A radially symmetric medium of the size of a central Pb+Pb collision expands from τ = 0.4 to 6 fm. Shear and
# bulk viscosity and charm diffusion are on. The script builds a model, prints its equations, runs it
# and reads the fields back.
#
#   julia -t auto --project=. examples1d/01_first_run.jl
include(joinpath(@__DIR__, "example_common.jl"))

const τ0, τf = 0.4, 6.0

# every dissipative sector is off unless it is asked for
m = H.build_model_1d(; eos = H.LatticeHRGEOS(),
                       enable_shear = true, eta_over_s = 0.10,
                       enable_bulk  = true, zeta_over_s = 0.10,
                       enable_diff  = true, kappa_coeff = 0.1163,     # D_s·T
                       consistent_fm = true,                          # all first-moment terms
                       dtau_u_smooth_len = 0.1)                       # against ringing, see docs/regulators.md
H.show_equations(m)

g = H.make_grid_1d(300; rmax = 15.0)
U = H.allocate_state(g, m)
T0(r) = 0.05 + 0.42*exp(-r^2/(2*3.2^2))        # temperature [GeV]
α0(r) = -4.0 + 1.2*exp(-r^2/(2*2.5^2))         # charm fugacity μ/T
H.initialize_from_radial!(U, g, m, τ0, T0, α0)

# on_dump is called at τ0 and then every dump_dt
frames = []
res = H.run_sim_1d!(U, g, m; τ0, τfinal = τf, dump_dt = 0.1,
                    on_dump = (τ, U, work) -> push!(frames, (τ, H.fields_1d(g, U, m; τ, work))))
at(τ) = frames[argmin([abs(f[1] - τ) for f in frames])][2]

@printf("\nfinished: %s, %d steps, change of the total charge %.1e\n", res.ok, res.nsteps, res.dQ)
println("\n   τ [fm]   T(0) [GeV]   r(T_fo) [fm]   max |π^η_η|/P   max |ν^r|/n   in T > T_fo")
for τ in (1.0, 2.0, 4.0)
    f = at(τ); hot = f.T .> T_FO
    @printf("   %5.1f    %8.3f    %9.2f    %12.3f    %12.3f\n", τ, f.T[1], maximum(f.r[hot]),
            maximum(abs.(f.piEta[hot]) ./ f.P[hot]), maximum(abs.(f.nur[hot]) ./ f.n[hot]))
end

if PLOTS
    xlab = tex(raw"r\ \ [\mathrm{fm}]")
    panel(title, ylab; kw...) = plot(; title, ylabel = ylab, xlabel = xlab, xlims = (0, 6), legend = false, kw...)
    pT = panel("temperature", tex(raw"T\ \ [\mathrm{GeV}]"); legend = :topright)
    pu = panel("radial flow", tex(raw"u^r"))
    pπ = panel("shear stress", tex(raw"\pi^{\eta}_{\ \eta} / (e + P)"))
    pν = panel("charm current", tex(raw"\nu^r / n"))
    for (τ, c) in ((0.4, BLACK), (1.0, BLUE), (2.0, GOLD), (4.0, PURPLE))
        f = at(τ); hot = f.T .> T_FO           # the dissipative fields are drawn inside freeze-out
        plot!(pT, f.r, f.T; c, label = tex("\\tau = $τ\\ \\mathrm{fm}"))
        plot!(pu, f.r[hot], f.ur[hot]; c)
        plot!(pπ, f.r[hot], (f.piEta ./ (f.e .+ f.P))[hot]; c)
        plot!(pν, f.r[hot], (f.nur ./ f.n)[hot]; c)
    end
    hline!(pT, [T_FO]; c = GREY, lw = 1.2, ls = :dash, label = "freeze-out")
    save_example("ex01_first_run.png", pT, pu, pπ, pν; ncol = 2)
end
