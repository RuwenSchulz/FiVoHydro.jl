#!/usr/bin/env julia
# 06: the charm sector term by term
#
# A run with all terms of the charm current and of its second moment, and one run for each term without it.
# The change in the fields shows how much a term contributes. The contributions do not add up, because
# a removed term also changes the fields the other terms are built from.
#
#   julia -t auto --project=. examples2d/06_charm_terms.jl
include(joinpath(@__DIR__, "example_common.jl"))

const N, L, τ0, τf = 64, 10.0, 0.4, 2.0

# an elliptic medium with a charm distribution of its own, off centre, so that ∇α and ∇T differ in direction
T(x, y) = 0.06 + 0.42*exp(-(x^2/1.4 + y^2/0.7)/(6*2.8^2))
α(x, y) = -4.0 + 1.2*exp(-((x - 1.5)^2 + (y + 0.5)^2)/(2*1.6^2))

function run_case(terms)
    g = H.make_grid2d(N, N; xmax = L, ymax = L)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_shear = true, eta_over_s = 0.10,
                           enable_bulk = true, zeta_over_s = 0.10, enable_diff = true, kappa_coeff = 0.1163,
                           consistent_fm = true, consistent_m2 = true, terms)
    U = H.allocate_state(g, m)
    fill_state!(U, g, m, τ0, T, α)
    res = H.run_sim_2d!(U, g, m; τ0, τfinal = τf)
    m, H.fields_2d(g, U, res.work, m)
end

m, ref = run_case(:default)
H.show_equations(m)

hot = ref.T .> T_FO
fields(f) = (; ν = [f.nux[hot]; f.nuy[hot]], π = [f.pQxx[hot]; f.pQxy[hot]; f.pQyy[hot]], Π = f.PiQ[hot])
change(a, b) = sqrt(sum(abs2, a .- b)/sum(abs2, b))
without_term(name) = fields(run_case(NamedTuple{(name,)}((false,)))[2])

# H.TERMS_2D lists (name, sector, formula) of every term
label = Dict(:nu_gradalpha => "fugacity gradient", :fm_gradT => "temperature gradient", :fm_inertial => "acceleration",
             :fm_nu_gradu => "flow gradient", :fm_expansion => "expansion", :fm_dlnh => "enthalpy rate",
             :m2_nu_gradient => "current gradient", :m2_bg_gradu => "flow gradient", :m2_bg_DlnT => "cooling",
             :m2_bg_Dalpha => "fugacity rate", :m2_expansion => "expansion", :m2_pi_sigma => "shear coupling",
             :m2_PiQ_sigma => "trace coupling", :m2_projector => "projector", :m2_accel_nu => "acceleration",
             :m2_nu_gradTh => "enthalpy gradient")
first_moment  = [t[1] for t in H.TERMS_2D if t[2] in (:enable_diff, :consistent_fm)]
second_moment = [t[1] for t in H.TERMS_2D if t[2] === :consistent_m2 && t[1] !== :m2_vorticity]       # example 08

r = fields(ref)
println("\nchange of the charm current without a term, over T > T_fo")
eν = [change(without_term(k).ν, r.ν) for k in first_moment]
foreach((k, e) -> @printf("  %-16s %8.1f %%\n", k, 100e), first_moment, eν)
println("\nchange of the second moment without a term\n                        π_Q          Π_Q")
em = [(f = without_term(k); (change(f.π, r.π), change(f.Π, r.Π))) for k in second_moment]
foreach((k, e) -> @printf("  %-16s %8.1f %%   %8.1f %%\n", k, 100e[1], 100e[2]), second_moment, em)

if PLOTS
    function panel(names, title)
        n = length(names)
        plot(; title, xscale = :log10, yflip = true, ylims = (0.4, n + 0.6), xlims = (0.1, 1e4),
             xticks = (10.0 .^ (-1:4), [tex("10^{$k}") for k in -1:4]), yticks = (1:n, [get(label, k, string(k)) for k in names]),
             xlabel = tex(raw"\mathrm{change\ without\ the\ term}\ \ [\%]"), legend = :bottomright)
    end
    pa = panel(first_moment, "charm current")
    scatter!(pa, 100 .* eν, 1:length(eν); c = BLUE, ms = 7, label = tex(raw"\nu"))
    pb = panel(second_moment, "charm second moment")
    scatter!(pb, 100 .* first.(em), 1:length(em); c = BLUE, ms = 7, label = tex(raw"\pi_Q"))
    scatter!(pb, 100 .* last.(em), 1:length(em); c = :white, markerstrokecolor = BLUE, markerstrokewidth = 2, ms = 6,
             label = tex(raw"\Pi_Q"))
    save_example("ex06_charm_terms.png", pa, pb)
end
