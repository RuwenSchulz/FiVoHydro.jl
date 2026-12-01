#!/usr/bin/env julia
# 02: elliptic flow
#
# A medium that is longer in y than in x expands faster along x, where the pressure gradient is
# steeper. The spatial eccentricity turns into a momentum anisotropy, and viscosity reduces it. A round
# initial state gives zero.
#
#   julia -t auto --project=. examples2d/02_elliptic_flow.jl
include(joinpath(@__DIR__, "example_common.jl"))

const N, L, τ0, τf = 110, 16.0, 0.4, 10.0
T, α = radial_profile()

"Run the radial profile deformed at constant area. Returns τ, the anisotropy along x and the first fields."
function run_case(δ; shear, bulk)
    g = H.make_grid2d(N, N; xmax = L, ymax = L)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_shear = shear, eta_over_s = 0.10,
                           enable_bulk = bulk, zeta_over_s = 0.10, enable_diff = true, kappa_coeff = 0.1163)
    U = H.allocate_state(g, m)
    a, b = sqrt(1 - δ), sqrt(1 + δ)
    fill_state!(U, g, m, τ0, (x, y) -> T(hypot(x/a, y/b)), (x, y) -> α(hypot(x/a, y/b)))
    τs, εp, first_fields = Float64[], Float64[], nothing
    res = H.run_sim_2d!(U, g, m; τ0, τfinal = τf, CFL = 0.15, dump_dt = 0.25, on_dump = (τ, U, work) -> begin
        f = H.fields_2d(g, U, work, m)
        first_fields === nothing && (first_fields = f)
        push!(τs, τ); push!(εp, real(momentum_anisotropy(f)))
    end)
    (; τs, εp, first_fields, res)
end

@printf("round initial state, ε_p = %.1e at τ = %.0f fm\n\n", run_case(0.0; shear = true, bulk = true).εp[end], τf)

cases = [("ideal",            run_case(0.25; shear = false, bulk = false)),
         ("shear",            run_case(0.25; shear = true,  bulk = false)),
         ("shear and bulk",   run_case(0.25; shear = true,  bulk = true))]
f0 = cases[1][2].first_fields
@printf("eccentricity of the initial state %.3f\n", eccentricity(f0, 2))
for (label, c) in cases
    @printf("  %-16s ε_p = %.4f at τ = %.0f fm\n", label, c.εp[end], τf)
end

if PLOTS
    pa = field_map(f0.x, f0.y, 1e3 .* f0.T, HEAT; clims = (100, 600), label = tex(raw"T\ \ [\mathrm{MeV}]"),
                   title = "initial temperature")
    freezeout_line!(pa, f0)
    pb = plot(; xlabel = tex(raw"\tau\ \ [\mathrm{fm}]"), ylabel = tex(raw"\varepsilon_p"), title = "momentum anisotropy",
              legend = :bottomright)
    for ((label, c), col) in zip(cases, (BLACK, BLUE, PURPLE))
        plot!(pb, c.τs, c.εp; c = col, label)
    end
    save_example("ex02_elliptic_flow.png", pa, pb)
end
