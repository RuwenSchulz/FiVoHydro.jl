#!/usr/bin/env julia
# Causal BDNK diffusion of the charm current on a given background T(τ, r), u^r(τ, r).
#
#     J^μ = n u^μ + ν^μ,   ν^μ = −κ Δ^{μν}∂_να + ε_ν u^μ (u^ν ∂_να),   ε_ν ≥ κ.
# In boost-invariant radial Milne coordinates (mostly-plus metric), with β = ∂_τα and α_r = ∂_rα,
#     ν^τ = A β + B α_r,   ν^r = B β + C α_r,
#     A = ε_ν(u^τ)² − κ(u^r)²,   B = u^τ u^r (ε_ν − κ),   C = ε_ν(u^r)² − κ(u^τ)².
# The fields are q = τ r J^τ and α. β follows algebraically:
#     β = (q/(τ r) − n u^τ − B α_r)/A,   ∂_τα = β,   ∂_τq = −∂_r[τ r (n u^r + B β + C α_r)].
# The system is hyperbolic with the rest-frame speed √(κ/ε_ν) ≤ c, so the time step scales with dr. The steps are
# SSPRK3, which is stable on the imaginary axis. SSPRK2 is not.
#
# `fp_matched = true` (default false) uses the current matched to the Fokker–Planck equation, which adds
#     −σ_T Δ^{μν}∂_ν ln T + σ_a u̇^μ,   σ_T = κ z K₃(z)/K₂(z),   σ_a = −σ_T,   z = m/T.
# These terms do not contain β. They enter as offsets (S^τ, S^r) of ν^τ and ν^r and leave the characteristics as they
# are. σ_T/κ is 6 to 13 for charm between T = 0.45 and 0.15 GeV. The terms vanish on `static_bg` and `bjorken_bg`, where
# ∂_rT = 0 and u^r = 0.

include(joinpath(@__DIR__, "main.jl"))

module bdnk_causal

import ..hydro
import ..hydro: eos_Pne, LatticeHRGEOS, ConformalHQEOS, fmGeV, hq_mass, TINY, T_MIN
using Printf

# --- Background ---
struct CausalBG
    T::Function     # (τ,r) -> T  [GeV]
    ur::Function    # (τ,r) -> u^r
    α0::Function    # (r)   -> α(τ0,r)  initial fugacity
    # derivatives for the terms of `fp_matched`, finite differences by default
    dtT::Function   # (τ,r) -> ∂_τ T
    drT::Function   # (τ,r) -> ∂_r T
    dtur::Function  # (τ,r) -> ∂_τ u^r
    drur::Function  # (τ,r) -> ∂_r u^r
end

# steps of the finite differences, in fm
const _BG_HT = 1e-5
const _BG_HR = 1e-5

"""Background from T(τ, r) in GeV, u^r(τ, r) and the initial fugacity α0(r), with finite-difference derivatives."""
function CausalBG(T::Function, ur::Function, α0::Function)
    dtT(τ,r)  = (T(τ+_BG_HT,r)  - T(max(τ-_BG_HT, 1e-12),r)) / (τ+_BG_HT - max(τ-_BG_HT,1e-12))
    drT(τ,r)  = (T(τ,r+_BG_HR)  - T(τ,max(r-_BG_HR,0.0)))    / (r+_BG_HR - max(r-_BG_HR,0.0))
    dtur(τ,r) = (ur(τ+_BG_HT,r) - ur(max(τ-_BG_HT,1e-12),r)) / (τ+_BG_HT - max(τ-_BG_HT,1e-12))
    drur(τ,r) = (ur(τ,r+_BG_HR) - ur(τ,max(r-_BG_HR,0.0)))   / (r+_BG_HR - max(r-_BG_HR,0.0))
    return CausalBG(T, ur, α0, dtT, drT, dtur, drur)
end

"""Static uniform background, u^r = 0 and constant T."""
static_bg(; T0::Float64=0.3, α0::Float64=0.0) =
    CausalBG((τ,r)->T0, (τ,r)->0.0, r->α0,
             (τ,r)->0.0, (τ,r)->0.0, (τ,r)->0.0, (τ,r)->0.0)

"""Bjorken background, T ∝ τ^{−1/3} and u^r = 0."""
bjorken_bg(; T0::Float64=0.3, τ0::Float64=1.0, α0::Float64=0.0) =
    CausalBG((τ,r)->T0*(τ0/τ)^(1/3), (τ,r)->0.0, r->α0,
             (τ,r)->-(T0/3)*τ0^(1/3)*τ^(-4/3), (τ,r)->0.0, (τ,r)->0.0, (τ,r)->0.0)

"""Background with a radial temperature gradient, T = [T_edge + (T0 − T_edge) exp(−(r/R)²)] (τ0/τ)^{1/3}, and the flow
u^r = a_flow·r. `cool = false` drops the dependence on τ."""
function medium_bg(; T0::Float64=0.45, T_edge::Float64=0.12, R::Float64=6.0,
                       τ0::Float64=1.0, α0::Float64=0.0, a_flow::Float64=0.0,
                       cool::Bool=true)
    sc(τ) = cool ? (τ0/τ)^(1/3) : 1.0
    dsc(τ) = cool ? -(1/3)*τ0^(1/3)*τ^(-4/3) : 0.0
    Tf(τ,r)  = (T_edge + (T0-T_edge)*exp(-(r/R)^2)) * sc(τ)
    dtTf(τ,r)= (T_edge + (T0-T_edge)*exp(-(r/R)^2)) * dsc(τ)
    drTf(τ,r)= (T0-T_edge)*(-2r/R^2)*exp(-(r/R)^2) * sc(τ)
    urf(τ,r) = a_flow*r
    return CausalBG(Tf, urf, r->α0, dtTf, drTf, (τ,r)->0.0, (τ,r)->a_flow)
end
const fireball_bg = medium_bg        # the former name

# --- Transport and thermodynamics ---
@inline n_of(α, T, eos) = eos_Pne(T, α*T, eos)[2]

"""χ_α = ∂n/∂α at fixed T, by a central difference."""
@inline function chi_alpha(α, T, eos; h=1e-4)
    (n_of(α+h, T, eos) - n_of(α-h, T, eos)) / (2h)
end

@inline kappa_of(T, n, DsT) = DsT * max(n, 0.0) / max(T, T_MIN) / fmGeV

"""σ_T = κ z K₃(z)/K₂(z), the coefficient of ∇ ln T."""
@inline function sigma_T_of(T, κ, eos)
    z = hq_mass(eos)/max(T, T_MIN)
    z <= 0.0 && return 0.0
    return κ * z * _K3overK2(z)
end

"""σ_a = −σ_T = −n τ_n, the coefficient of the acceleration (see `diff_sigmaa_bg` in main2.jl)."""
@inline sigma_a_of(T, κ, eos) = -sigma_T_of(T, κ, eos)

"""ε_ν ≥ κ: equal to κ for `:kappa` (signal speed c), and max(χ_α τ_n, κ) for `:is_match`."""
@inline function eps_nu_of(T, α, n, κ, DsT, eos, mode::Symbol)
    if mode === :is_match
        z = hq_mass(eos)/max(T, T_MIN)
        τn = (DsT/ max(T,T_MIN)) * z * _K3overK2(z) / fmGeV   # fm
        χ  = chi_alpha(α, T, eos)
        return max(χ*τn, κ)
    else
        return κ          # :kappa
    end
end

@inline function _K3overK2(z)
    z <= 0 && return 1.0
    k2 = hydro.SpecialFunctions.besselkx(2, z)
    k3 = hydro.SpecialFunctions.besselkx(3, z)
    return k2 > 0 ? k3/k2 : 1.0
end

# --- Grid ---
struct CausalGrid
    r::Vector{Float64}    # cell centers
    rF::Vector{Float64}   # faces, Nr + 1
    dr::Float64
end
function make_causal_grid(Nr::Int; rmax::Float64)
    dr = rmax/Nr
    r  = [(i-0.5)*dr for i in 1:Nr]
    rF = [(i-1)*dr   for i in 1:(Nr+1)]
    return CausalGrid(r, rF, dr)
end

# --- Coefficients A, B, C of a cell and the offsets S^τ, S^r ---
@inline function cell_coeffs(α, T, ur, DsT, eos, mode; eps_factor::Float64=1.0,
                             dtT=0.0, drT=0.0, dtur=0.0, drur=0.0, fp_matched::Bool=false)
    uτ = sqrt(1+ur^2)
    n  = n_of(α, T, eos)
    κ  = kappa_of(T, n, DsT)
    εν = max(eps_factor * eps_nu_of(T, α, n, κ, DsT, eos, mode), κ)   # ε_ν ≥ κ for causality
    A  = εν*uτ^2 - κ*ur^2
    B  = uτ*ur*(εν - κ)
    C  = εν*ur^2 - κ*uτ^2
    # With Δ^{ττ} = (u^r)², Δ^{τr} = u^τu^r, Δ^{rr} = (u^τ)² and u̇^μ = u^ν∂_νu^μ:
    #     S^τ = −σ_T((u^r)²∂_τ ln T + u^τu^r ∂_r ln T) + σ_a u̇^τ
    #     S^r = −σ_T(u^τu^r ∂_τ ln T + (u^τ)²∂_r ln T) + σ_a u̇^r
    Sτ = 0.0; Sr = 0.0
    if fp_matched
        σT = sigma_T_of(T, κ, eos)
        σa = sigma_a_of(T, κ, eos)
        Tl = max(T, T_MIN)
        dt_lnT = dtT/Tl
        dr_lnT = drT/Tl
        # u̇^r = u^τ∂_τu^r + u^r∂_ru^r, and u·u̇ = 0 gives u̇^τ = (u^r/u^τ) u̇^r
        udot_r = uτ*dtur + ur*drur
        udot_t = (ur/uτ) * udot_r
        Sτ = -σT*( ur^2*dt_lnT + uτ*ur*dr_lnT ) + σa*udot_t
        Sr = -σT*( uτ*ur*dt_lnT + uτ^2*dr_lnT ) + σa*udot_r
    end
    return (n=n, uτ=uτ, κ=κ, εν=εν, A=A, B=B, C=C, Sτ=Sτ, Sr=Sr)
end

# √−g is τr in Milne coordinates and 1 in the Cartesian test geometry.
@inline meas(geom::Symbol, τ, r) = geom === :cartesian ? 1.0 : τ*r

# --- Right-hand side ---
# Rates of q = m J^τ and α, with m = √−g.
function rhs!(dq, dα, q, α, τ, grid::CausalGrid, bg::CausalBG; DsT, eos, mode, geom::Symbol=:milne,
              eps_factor::Float64=1.0, fp_matched::Bool=false)
    Nr = length(grid.r); dr = grid.dr
    β  = Vector{Float64}(undef, Nr)
    Jr = Vector{Float64}(undef, Nr)
    # ∂_rα, central
    αr = Vector{Float64}(undef, Nr)
    @inbounds for i in 1:Nr
        αm = i==1  ? α[1]  : α[i-1]    # α is even at the axis
        αp = i==Nr ? α[Nr] : α[i+1]    # zero gradient outside
        αr[i] = (αp - αm) / (2dr)
    end
    @inbounds for i in 1:Nr
        T  = max(bg.T(τ, grid.r[i]), T_MIN)
        ur = bg.ur(τ, grid.r[i])
        c  = cell_coeffs(α[i], T, ur, DsT, eos, mode; eps_factor=eps_factor,
                         dtT=fp_matched ? bg.dtT(τ, grid.r[i]) : 0.0,
                         drT=fp_matched ? bg.drT(τ, grid.r[i]) : 0.0,
                         dtur=fp_matched ? bg.dtur(τ, grid.r[i]) : 0.0,
                         drur=fp_matched ? bg.drur(τ, grid.r[i]) : 0.0,
                         fp_matched=fp_matched)
        # β from q/m = n u^τ + A β + B α_r + S^τ
        Jτ = q[i] / meas(geom, τ, grid.r[i])
        β[i]  = (Jτ - c.n*c.uτ - c.B*αr[i] - c.Sτ) / c.A
        Jr[i] = c.n*ur + c.B*β[i] + c.C*αr[i] + c.Sr
    end
    # fluxes m J^r at the faces
    F = Vector{Float64}(undef, Nr+1)
    F[1] = 0.0
    @inbounds for f in 2:Nr
        Jr_f = 0.5*(Jr[f-1] + Jr[f])
        F[f] = meas(geom, τ, grid.rF[f]) * Jr_f
    end
    # outflow
    F[Nr+1] = meas(geom, τ, grid.rF[Nr+1]) * Jr[Nr]
    @inbounds for i in 1:Nr
        dq[i] = -(F[i+1] - F[i]) / dr
        dα[i] = β[i]
    end
    return nothing
end

# --- Time step ---
function compute_dt(α, τ, grid::CausalGrid, bg::CausalBG; DsT, eos, mode, CFL, CFLτ, eps_factor::Float64=1.0)
    Nr = length(grid.r); amax = 1e-8
    @inbounds for i in 1:Nr
        T  = max(bg.T(τ, grid.r[i]), T_MIN); ur = bg.ur(τ, grid.r[i])
        c  = cell_coeffs(α[i], T, ur, DsT, eos, mode; eps_factor=eps_factor)
        vsig = sqrt(max(c.κ/c.εν, 0.0))
        v    = ur/sqrt(1+ur^2)
        # boosted to the lab frame
        λ = (abs(v) + vsig) / (1 + abs(v)*vsig + TINY)
        amax = max(amax, λ)
    end
    return min(CFL*grid.dr/amax, CFLτ*τ)
end

# --- Driver ---
# Returns the snapshot times, α and q at these times, and the grid.
function run_bdnk_causal(; Nr::Int=400, rmax::Float64=20.0, τ0::Float64=1.0, τfinal::Float64=5.0,
                          DsT::Float64=0.24, eos=ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0),
                          mode::Symbol=:kappa, bg::CausalBG=static_bg(),
                          α_init::Union{Nothing,Function}=nothing, geom::Symbol=:milne,
                          eps_factor::Float64=1.0, fp_matched::Bool=false,
                          CFL::Float64=0.3, CFLτ::Float64=0.05, save_dt::Float64=0.25,
                          verbose::Bool=false)
    grid = make_causal_grid(Nr; rmax=rmax)
    αinit = α_init === nothing ? bg.α0 : α_init
    α = [αinit(r) for r in grid.r]
    # q = m (n u^τ + ν^τ) with β = 0 at τ0
    q = Vector{Float64}(undef, Nr)
    @inbounds for i in 1:Nr
        T = max(bg.T(τ0, grid.r[i]), T_MIN); ur = bg.ur(τ0, grid.r[i])
        c = cell_coeffs(α[i], T, ur, DsT, eos, mode; eps_factor=eps_factor,
                        dtT=fp_matched ? bg.dtT(τ0, grid.r[i]) : 0.0,
                        drT=fp_matched ? bg.drT(τ0, grid.r[i]) : 0.0,
                        dtur=fp_matched ? bg.dtur(τ0, grid.r[i]) : 0.0,
                        drur=fp_matched ? bg.drur(τ0, grid.r[i]) : 0.0,
                        fp_matched=fp_matched)
        αm = i==1 ? α[1] : α[i-1]; αp = i==Nr ? α[Nr] : α[i+1]
        αr = (αp-αm)/(2grid.dr)
        q[i] = meas(geom, τ0, grid.r[i]) * (c.n*c.uτ + c.B*αr + c.Sτ)
    end

    τs=[τ0]; αs=[copy(α)]; qs=[copy(q)]
    dq=similar(q); dα=similar(α); q1=similar(q); α1=similar(α); q2=similar(q); α2=similar(α)
    τ=τ0; next=τ0+save_dt
    while τ < τfinal - 1e-12
        dt = min(compute_dt(α, τ, grid, bg; DsT=DsT, eos=eos, mode=mode, CFL=CFL, CFLτ=CFLτ, eps_factor=eps_factor), τfinal-τ)
        # SSPRK3
        rhs!(dq, dα, q, α, τ, grid, bg; DsT=DsT, eos=eos, mode=mode, geom=geom, eps_factor=eps_factor, fp_matched=fp_matched)
        @. q1 = q + dt*dq;  @. α1 = α + dt*dα
        rhs!(dq, dα, q1, α1, τ+dt, grid, bg; DsT=DsT, eos=eos, mode=mode, geom=geom, eps_factor=eps_factor, fp_matched=fp_matched)
        @. q2 = 0.75q + 0.25*(q1 + dt*dq);  @. α2 = 0.75α + 0.25*(α1 + dt*dα)
        rhs!(dq, dα, q2, α2, τ+dt/2, grid, bg; DsT=DsT, eos=eos, mode=mode, geom=geom, eps_factor=eps_factor, fp_matched=fp_matched)
        @. q = q/3 + (2/3)*(q2 + dt*dq);  @. α = α/3 + (2/3)*(α2 + dt*dα)
        τ += dt
        if τ >= next-1e-12
            push!(τs, τ); push!(αs, copy(α)); push!(qs, copy(q)); next += save_dt
        end
        verbose && @info "bdnk_causal" τ=τ dt=dt
    end
    if τs[end] != τ                                  # the final state is always saved
        push!(τs, τ); push!(αs, copy(α)); push!(qs, copy(q))
    end
    return (τs=τs, αs=αs, qs=qs, grid=grid)
end

end # module bdnk_causal
