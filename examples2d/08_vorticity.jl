#!/usr/bin/env julia
# 08: vorticity and the charm second moment
#
# The equation for π_Q contains the coupling 2τ_M π_Q^{λ⟨i} ω_λ^{j⟩} to the vorticity of the flow. It is off by
# default (`terms = (m2_vorticity = true,)` switches it on) and vanishes for a radial flow. The script runs
# a lumpy event without and with it, and compares the vorticity with the shear of the flow. The second moment
# does not act back, so the medium and the charm current stay the same.
#
#   julia -t auto --project=. examples2d/08_vorticity.jl
include(joinpath(@__DIR__, "example_common.jl"))
using Statistics

const N, L, τ0, τf = 192, 14.0, 0.4, 8.0
T, α = lumpy_profile(2992)

function run_event(vorticity)
    g = H.make_grid2d(N, N; xmax = L, ymax = L)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_shear = true, eta_over_s = 0.10, pi_clip_factor = 1.0,
                           enable_bulk = true, zeta_over_s = 0.10, enable_diff = true, kappa_coeff = 0.1163,
                           consistent_fm = true, consistent_m2 = true, terms = (m2_vorticity = vorticity,))
    U = H.allocate_state(g, m)
    fill_state!(U, g, m, τ0, T, α)
    frames = []
    H.run_sim_2d!(U, g, m; τ0, τfinal = τf, CFL = 0.15, dump_dt = 0.2,
                  on_dump = (τ, U, work) -> push!(frames, (τ, H.fields_2d(g, U, work, m))))
    frames
end

"|ω| and |σ| of the flow in frame k, with ∂_τu from the frames before and after it."
function vorticity_and_shear(frames, k)
    (τa, fa), (τ, f), (τb, fb) = frames[k-1], frames[k], frames[k+1]
    dx = f.x[2] - f.x[1]
    g = (-1.0, 1.0, 1.0)                                          # metric of (τ, x, y)
    ω, σ = zero(f.T), zero(f.T)
    for i in 2:N-1, j in 2:N-1
        u = (sqrt(1 + f.ux[i, j]^2 + f.uy[i, j]^2), f.ux[i, j], f.uy[i, j])
        ∂(q) = ((getproperty(fb, q)[i, j] - getproperty(fa, q)[i, j])/(τb - τa),
                (getproperty(f, q)[i+1, j] - getproperty(f, q)[i-1, j])/2dx,
                (getproperty(f, q)[i, j+1] - getproperty(f, q)[i, j-1])/2dx)
        ∂x, ∂y = ∂(:ux), ∂(:uy)
        du = ((u[2] .* ∂x .+ u[3] .* ∂y) ./ u[1], ∂x, ∂y)         # du[ν][α] = ∂_α u^ν
        a  = ntuple(ν -> sum(u .* du[ν]), 3)
        θ  = du[1][1] + du[2][2] + du[3][3] + u[1]/τ
        A(α, ν) = g[α]*du[ν][α] + u[α]*a[ν]                       # ∇⊥^α u^ν
        ω2, σ2 = 0.0, (u[1]/τ - θ/3)^2                            # the η component of σ
        for α in 1:3, ν in 1:3
            Δ = (α == ν ? g[α] : 0.0) + u[α]*u[ν]
            ω2 += g[α]*g[ν]*((A(α, ν) - A(ν, α))/2)^2
            σ2 += g[α]*g[ν]*((A(α, ν) + A(ν, α))/2 - Δ*θ/3)^2
        end
        ω[i, j], σ[i, j] = sqrt(max(ω2, 0.0)), sqrt(max(σ2, 0.0))
    end
    ω, σ
end

off, on = run_event(false), run_event(true)
change(a, b, hot) = sqrt(sum(abs2, (a .- b)[hot])/sum(abs2, b[hot]))
rows = map(2:length(off)-1) do k
    (τ, f), (_, fv) = off[k], on[k]
    hot = f.T .> T_FO
    ω, σ = vorticity_and_shear(off, k)
    ratio = ω ./ max.(σ, 1e-30)
    πQ(q) = [q.pQxx[hot]; q.pQxy[hot]; q.pQyy[hot]]
    (; τ, f, fv, hot, ratio, med = median(ratio[hot]), p90 = quantile(ratio[hot], 0.9),
       dπ = sqrt(sum(abs2, πQ(fv) .- πQ(f))/sum(abs2, πQ(f))), dΠ = change(fv.PiQ, f.PiQ, hot),
       dν = change(fv.nux, f.nux, hot), dT = change(fv.T, f.T, hot))
end

println("over T > T_fo          |ω|/|σ|                  change by the coupling")
println("  τ [fm]     median   90th percentile        π_Q       Π_Q       ν^x         T")
for τ in (2, 4, 6, 7.6)
    r = rows[argmin([abs(r.τ - τ) for r in rows])]
    @printf("  %5.1f     %7.3f   %7.3f          %9.1e %9.1e %9.1e %9.1e\n", r.τ, r.med, r.p90, r.dπ, r.dΠ, r.dν, r.dT)
end

if PLOTS
    τs = [r.τ for r in rows]
    τlab = tex(raw"\tau\ \ [\mathrm{fm}]")
    pa = plot(; xlabel = τlab, ylabel = tex(raw"|\omega| / |\sigma|\ \ [\%]"), title = "vorticity over shear", legend = :topleft)
    plot!(pa, τs, [100r.p90 for r in rows]; c = GOLD, label = "90th percentile")
    plot!(pa, τs, [100r.med for r in rows]; c = BLUE, label = "median")
    pb = plot(; xlabel = τlab, ylabel = "relative change", title = "change by the coupling", yscale = :log10,
              legend = :bottomright, ylims = (1e-7, 1e-1), yticks = (10.0 .^ (-7:-1), [tex("10^{$k}") for k in -7:-1]))
    plot!(pb, τs, [r.dπ for r in rows]; c = BLUE, label = tex(raw"\pi_Q"))
    plot!(pb, τs, [r.dΠ for r in rows]; c = GOLD, label = tex(raw"\Pi_Q"))

    r = rows[argmin([abs(r.τ - 5) for r in rows])]                # the maps show the cells above freeze-out
    pc = field_map(r.f.x, r.f.y, 100 .* r.ratio .* r.hot, HEAT; clims = (0, 20), L = 11,
                   label = tex(raw"|\omega| / |\sigma|\ \ [\%]"),
                   title = tex(raw"\mathrm{vorticity\ over\ shear},\ \tau = 5\ \mathrm{fm}"))
    dπ = hypot.(r.fv.pQxx .- r.f.pQxx, r.fv.pQxy .- r.f.pQxy, r.fv.pQyy .- r.f.pQyy) .* r.hot
    dπ ./= maximum(hypot.(r.f.pQxx, r.f.pQxy, r.f.pQyy)[r.hot])
    pd = field_map(r.f.x, r.f.y, 100 .* dπ, CHARM; clims = (0, 100*quantile(dπ[r.hot], 0.995)), L = 11,
                   label = tex(raw"|\Delta\pi_Q| / |\pi_Q|_{\mathrm{max}}\ \ [\%]"),
                   title = tex(raw"\mathrm{change\ of}\ \pi_Q,\ \tau = 5\ \mathrm{fm}"))
    save_example("ex08_vorticity.png", pa, pb, freezeout_line!(pc, r.f), freezeout_line!(pd, r.f); ncol = 2)
end
