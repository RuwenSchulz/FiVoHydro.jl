#!/usr/bin/env julia
# 03: the 1+1D solvers against known solutions
#
#   ideal Bjorken flow      the error in T against the time step, for both integrators
#   viscous Bjorken flow    the shear and bulk pressure against the 0+1D equations
#   viscous Gubser flow     T and the shear stress against the semi-analytic solution
#   charm diffusion mode    δn = A J₀(kr), ν^r = B J₁(kr) against the equations for A(τ) and B(τ),
#                           from the bulk solver and from the charm solver
#
# The reference solutions are in test/analytic_referees.jl.
#
#   julia -t auto --project=. examples1d/03_analytic_benchmarks.jl
include(joinpath(@__DIR__, "example_common.jl"))
include(joinpath(ROOT, "main2IS2.jl"))
include(joinpath(ROOT, "test", "analytic_referees.jl"))
const HI = hydro_current_IS2
using SpecialFunctions: besselj0, besselj1
using Logging
disable_logging(Logging.Info)

"Run a transversely uniform state. CFLτ is the time step in units of τ."
function uniform_run(m; T0, α0, τ0, τf, CFLτ, integrator = :ssprk2, kw...)
    g = H.make_grid_1d(40; rmax = 10.0)
    U = H.allocate_state(g, m)
    H.initialize_uniform!(U, g, m, τ0; T0, alpha0 = α0)
    res = H.run_sim_1d!(U, g, m; τ0, τfinal = τf, CFL = 10.0, CFLτ, integrator, kw...)
    H.fields_1d(g, U, m; τ = res.τ, work = res.work)
end

# ---- ideal Bjorken flow ----
conformal = H.ConformalHQEOS(m_hq = 0.0, g_hq = 0.0)
ideal = H.build_model_1d(; eos = conformal)
Texact = 0.4*(1/5)^(1/3)
steps = [0.08, 0.04, 0.02, 0.01, 0.005]
eB = Dict(i => [abs(uniform_run(ideal; T0 = 0.4, α0 = 0.0, τ0 = 1.0, τf = 5.0, CFLτ = c, integrator = i).T[20]/Texact - 1)
                for c in steps] for i in (:ssprk2, :ssprk3))
println("ideal Bjorken flow, error in T at τ = 5 fm")
@printf("  %8s %12s %12s\n", "Δτ/τ", "ssprk2", "ssprk3")
for (k, c) in enumerate(steps)
    @printf("  %8.3f %12.2e %12.2e\n", c, eB[:ssprk2][k], eB[:ssprk3][k])
end

# ---- viscous Bjorken flow ----
lat = H.LatticeHRGEOS()
visc = H.build_model_1d(; eos = lat, enable_shear = true, eta_over_s = 0.2, enable_bulk = true, zeta_over_s = 0.1,
                          lambda_pi_Pi_factor = 6/5, lambda_Pi_pi_factor = 1.2)
αB = -20.0                                           # almost no charge
pne(T) = H.eos_Pne(T, αB*T, lat)                     # P, n, e
eP(T)  = (p = pne(T); (p[3], p[1]))
th(T)  = (p = pne(T); H.local_thermo(T, αB*T, p[2], p[3], p[1], lat))
function T_of_e(e)
    lo, hi = 0.01, 2.0
    for _ in 1:100
        mid = (lo + hi)/2
        eP(mid)[1] < e ? (lo = mid) : (hi = mid)
    end
    (lo + hi)/2
end
_, _, φref, Πref = bjorken_dnmr(; eos_eP = eP, Tof_e = T_of_e, e0 = eP(0.45)[1], τ0 = 0.6, τ1 = 3.0, n = 20_000,
    η  = T -> H.viscosity(T, th(T), visc.shear),     τπ = T -> H.τ_shear(T, th(T), visc.shear),
    ζ  = T -> H.bulk_viscosity(T, th(T), visc.bulk), τΠ = T -> H.τ_bulk(T, th(T), visc.bulk),
    δππ = 4/3, λπΠ = 6/5, λΠπ = 1.2)
τB, φB, ΠB = Float64[], Float64[], Float64[]
uniform_run(visc; T0 = 0.45, α0 = αB, τ0 = 0.6, τf = 3.0, CFLτ = 0.005, dump_dt = 0.2,
    on_dump = (τ, U, work) -> (push!(τB, τ); push!(φB, -H.phys_from_stored(U[visc.layout.iPiEta, 20]));
                               push!(ΠB, H.phys_from_stored(U[visc.layout.iPi, 20]))))
@printf("\nviscous Bjorken flow at τ = 3 fm, shear pressure %.4f (reference %.4f) and bulk pressure %.4f (%.4f) GeV/fm³\n",
        φB[end], φref(3.0), ΠB[end], Πref(3.0))

# ---- viscous Gubser flow ----
const ηs = 0.02
_, That, πbar = gubser_viscous(ηs; TH0 = 0.6)
function gubser_run(Nr)
    g = H.make_grid_1d(Nr; rmax = 10.0)
    m = H.build_model_1d(; eos = conformal, enable_shear = true, eta_over_s = ηs)
    U = H.allocate_state(g, m)
    for i in (g.nghost + 1):(size(U, 2) - g.nghost)
        ρ = gubser_rho(1.0, g.rC[i]); T = That(ρ)
        P, _, e = H.eos_Pne(T, 0.0, conformal)
        πη = πbar(ρ)*(e + P)
        H.set_cell!(U, i, T, 0.0, gubser_ur(1.0, g.rC[i]), 1.0, m, g; piR = -πη/2, piEta = πη)
    end
    H.finalize_ic!(U, g, m; τ0 = 1.0)
    res = H.run_sim_1d!(U, g, m; τ0 = 1.0, τfinal = 2.0, CFL = 0.15)
    f = H.fields_1d(g, U, m; τ = res.τ, work = res.work)
    in4 = f.r .<= 4
    (; r = f.r[in4], T = f.T[in4], πb = (f.piEta ./ (f.e .+ f.P))[in4])
end
l2(a, b) = sqrt(sum(abs2, a .- b)/sum(abs2, b))
gubser = Dict(N => gubser_run(N) for N in (100, 200, 400))
println("\nviscous Gubser flow at τ = 2 fm, relative L2 error inside 4 fm")
@printf("  %6s %12s %12s\n", "Nr", "T", "π^η_η/(e+P)")
for N in (100, 200, 400)
    s = gubser[N]; ρ = gubser_rho.(2.0, s.r)
    @printf("  %6d %12.2e %12.2e\n", N, l2(s.T, That.(ρ) ./ 2), l2(s.πb, πbar.(ρ)))
end

# ---- the charm diffusion mode ----
const DsT, ε, k = 0.1163, 1e-3, 2.404825557695773/1.5
const t0, t1 = 1.0, 2.5
eos1, eosI = H.LatticeHRGEOS(canon_factor = 1.0), HI.LatticeHRGEOS(canon_factor = 1.0)
const Tm, αm = 0.35, -2.0
_, Tbar, _ = bjorken_background((T, μ) -> H.eos_Pne(T, μ, eos1), Tm, αm, t0, t1 + 0.1)
n0 = H.eos_Pne(Tm, αm*Tm, eos1)[2]
J0(r) = besselj0(k*r); J1(r) = besselj1(k*r)
const bg = HI.analytic_background(; T = (τ, r) -> Tbar(τ), ur = (τ, r) -> 0.0,
                                    r_grid = collect(0.0:0.05:20.0), t_grid = collect(0.5:0.01:3.0))

function bulk_mode(τ, amp, consistent_fm)
    g = H.make_grid_1d(300; rmax = 15.0)
    m = H.build_model_1d(; eos = eos1, enable_diff = true, kappa_coeff = DsT, consistent_fm)
    U = H.allocate_state(g, m)
    H.initialize_from_radial!(U, g, m, t0, r -> Tm, r -> αm + log1p(amp*J0(r)))
    res = H.run_sim_1d!(U, g, m; τ0 = t0, τfinal = τ, CFLτ = 0.01)
    f = H.fields_1d(g, U, m; τ = res.τ, work = res.work)
    f.r, f.n, f.nur
end
function charm_mode(τ, amp, consistent_fm)
    s = HI.run_static_IS2_test(; background = bg, DsT, τ0 = t0, τfinal = τ, Nr = 300, rmax = 15.0, init_mode = :n_profile,
                                 n_profile = r -> n0*(1 + amp*J0(r)), dump_dt = τ - t0, eos = eosI, consistent_fm, log_every = 10^9)
    s["r_grid"], s["n"][:, end], s["nur"][:, end]
end
"The amplitudes A and B at τ, from a run with and a run without the mode."
function amplitudes(run, τ, consistent_fm)
    r, n, ν = run(τ, ε, consistent_fm)
    _, n_, ν_ = run(τ, 0.0, consistent_fm)
    s = r .<= 4
    (project_mode(r[s], (n .- n_)[s], J0), project_mode(r[s], (ν .- ν_)[s], J1)) ./ (ε*n0)
end
τm = Dict(bulk_mode => [1.25, 1.5, 2.0, 2.5], charm_mode => [1.375, 1.75, 2.25, 2.5])
mode = Dict((run, fm) => [amplitudes(run, τ, fm) for τ in τm[run]] for run in (bulk_mode, charm_mode), fm in (false, true))
ref  = Dict(fm => diffusion_mode(; k, DsT, m = H.hq_mass(eos1), Tbar, τ0 = t0, τ1 = t1, A0 = ε*n0, expansion = fm, dlnh = fm)[2:3]
            for fm in (false, true))
println("\ncharm diffusion mode at τ = 2.5 fm, in units of the initial δn")
@printf("  %-34s %10s %10s\n", "", "A", "B")
for (fm, label) in ((false, "fugacity gradient only"), (true, "all first-moment terms"))
    @printf("  %-24s reference %10.4f %10.4f\n", label, ref[fm][1](t1)/(ε*n0), ref[fm][2](t1)/(ε*n0))
    @printf("  %-24s bulk      %10.4f %10.4f\n", "", mode[bulk_mode, fm][end]...)
    @printf("  %-24s charm     %10.4f %10.4f\n", "", mode[charm_mode, fm][end]...)
end

if PLOTS
    τlab = tex(raw"\tau\ \ [\mathrm{fm}]")
    decades(r) = (10.0 .^ r, [tex("10^{$k}") for k in r])
    pa = plot(; xscale = :log10, yscale = :log10, title = "ideal Bjorken flow", legend = :bottomright,
              xlabel = tex(raw"\Delta\tau / \tau"), ylabel = tex(raw"|T / T_{\mathrm{exact}} - 1|"),
              xticks = (steps, string.(steps)), yticks = decades(-9:-3), ylims = (3e-10, 3e-3))
    for (i, p, ls, c, sh) in ((:ssprk2, 2, :solid, BLUE, :circle), (:ssprk3, 3, :dot, GOLD, :diamond))
        plot!(pa, steps, eB[i][end] .* (steps ./ steps[end]) .^ p; c = BLACK, ls, label = "slope $p")
        scatter!(pa, steps, eB[i]; c, m = sh, ms = 6, label = string(i))
    end

    tt = range(0.6, 3.0; length = 200)
    pb = plot(tt, φref.(tt); c = BLACK, label = "reference", title = "viscous Bjorken flow", xlabel = τlab,
              ylabel = tex(raw"\mathrm{pressure}\ \ [\mathrm{GeV}\,\mathrm{fm}^{-3}]"))
    plot!(pb, tt, Πref.(tt); c = BLACK, label = "")
    scatter!(pb, τB, φB; c = BLUE, label = tex(raw"-\pi^{\eta}_{\ \eta}"))
    scatter!(pb, τB, ΠB; c = GOLD, m = :diamond, label = tex(raw"\Pi"))

    rr = range(0, 4; length = 200)
    pc = plot(rr, 100 .* πbar.(gubser_rho.(2.0, rr)); c = BLACK, label = "reference", title = "viscous Gubser flow",
              xlabel = tex(raw"r\ \ [\mathrm{fm}]"), ylabel = tex(raw"100\ \pi^{\eta}_{\ \eta} / (e + P)"), legend = :bottomleft)
    for (N, every, c, sh) in ((100, 2, GOLD, :diamond), (400, 8, BLUE, :circle))
        scatter!(pc, gubser[N].r[1:every:end], 100 .* gubser[N].πb[1:every:end]; c, m = sh, label = tex("N_r = $N"))
    end

    tt = range(t0, t1; length = 200)
    pd = plot(; title = "charm diffusion mode", xlabel = τlab, ylabel = tex(raw"\nu^r / \delta n_0"), legend = :bottomright)
    for (fm, ls, label) in ((false, :solid, "fugacity gradient only"), (true, :dot, "all first-moment terms"))
        plot!(pd, tt, ref[fm][2].(tt) ./ (ε*n0); c = BLACK, ls, label)
        for (run, c, m, solver) in ((bulk_mode, BLUE, :circle, "bulk solver"), (charm_mode, GOLD, :diamond, "charm solver"))
            scatter!(pd, τm[run], last.(mode[run, fm]); c, m, ms = 6, label = fm ? solver : "")
        end
    end
    save_example("ex03_analytic_benchmarks.png", pa, pb, pc, pd; ncol = 2)
end
