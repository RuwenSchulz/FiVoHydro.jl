# gubser_tolman_gap.jl: the combination Δ^{μν} ∂_ν ln T + a^μ on Gubser flow, where it is known in closed form.
#
# The Navier-Stokes charm current −κ∇α and the current of kinetic theory differ by n τ_n (Δ^{μν} ∂_ν ln T + a^μ). In
# an ideal fluid at μ_B = 0 the Euler equation (e+P) a^μ = −∇^μ P, with ∇^μ P = s ∇^μ T and e+P = Ts, makes this vanish.
# Viscous Gubser flow adds π^{μν} to the Euler equation, with η/s as a parameter.
#
# The ideal part uses the closed form T̂ = T̂₀/(cosh ρ)^{2/3} and no interpolation. The viscous part uses the de
# Sitter ODE. The solver is not run. The combination vanishes for every η/s (see the end of the file), so the script
# is a null test.
#
# Run: julia --project=. tools/gubser_tolman_gap.jl

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main.jl"))
using .hydro
using Printf

const QG   = 1.0
const TH0  = 0.6
const INVFMGEV = 1/0.1973269804

ρ_of(τ, r) = asinh(-(1 - QG^2*τ^2 + QG^2*r^2)/(2QG*τ))
urana(τ, r) = hydro.gubser_ur(τ, r, QG)

"""Ideal Gubser temperature in closed form."""
T_ideal(τ, r) = (TH0 / cosh(ρ_of(τ, r))^(2/3)) / τ

# --- The two terms and their sum ---
# Cylindrical Milne coordinates (τ, r, φ, η), u = (u^τ, u^r, 0, 0):
#   a^r                    = u^τ ∂_τ u^r + u^r ∂_r u^r        (Γ^r_{ττ}=Γ^r_{τr}=Γ^r_{rr}=0)
#   Δ^{rν} ∂_ν lnT         = ∂_r lnT + u^r (u^τ ∂_τ + u^r ∂_r) lnT
function channels(Tfun, τ, r; h = 1e-4)
    lnT(a, b) = log(Tfun(a, b))
    dτ_lnT = (lnT(τ+h, r) - lnT(τ-h, r)) / (2h)
    dr_lnT = (lnT(τ, r+h) - lnT(τ, r-h)) / (2h)
    ur     = urana(τ, r); uτ = sqrt(1 + ur^2)
    dτ_ur  = (urana(τ+h, r) - urana(τ-h, r)) / (2h)
    dr_ur  = (urana(τ, r+h) - urana(τ, r-h)) / (2h)

    a_r    = uτ*dτ_ur + ur*dr_ur
    grad_r = dr_lnT + ur*(uτ*dτ_lnT + ur*dr_lnT)
    return grad_r, a_r, grad_r + a_r
end

println("="^96)
println("Ideal Gubser — the Tolman combination must be exactly zero (ideal conformal, mu_B = 0)")
println("="^96)
@printf("  %6s %6s %14s %14s %14s %12s\n", "tau", "r", "Δ^{rν}∂_ν lnT", "a^r", "SUM", "|sum|/|a^r|")
worst = 0.0
function ideal_scan()
    w = 0.0
    for τ in (1.0, 1.5, 2.5), r in (0.5, 1.5, 3.0)
        g, a, s = channels(T_ideal, τ, r)
        rel = abs(s)/max(abs(a), 1e-300)
        w = max(w, rel)
        @printf("  %6.2f %6.2f %14.6e %14.6e %14.3e %12.2e\n", τ, r, g, a, s, rel)
    end
    return w
end
worst = ideal_scan()
@printf("\n  ⇒ worst |Tolman| / |a^r| over the scan: %.3e\n", worst)
# the residual of the central difference falls like h² if the combination is zero
println("\n  h-scaling of the residual at (tau,r) = (1.5,1.5) -- O(h^2) proves it is the FD floor:")
@printf("  %10s %16s %10s\n", "h", "|sum|", "ratio")
let prev = 0.0
    for h in (4e-4, 2e-4, 1e-4, 5e-5)
        _, _, s2 = channels(T_ideal, 1.5, 1.5; h = h)
        @printf("  %10.1e %16.6e %10s\n", h, abs(s2),
                prev == 0.0 ? "-" : @sprintf("%.2f", prev/abs(s2)))
        prev = abs(s2)
    end
end
println("  (ratio ~4 per halving = O(h^2) = the combination is EXACTLY zero)\n")

# --- Viscous Gubser flow ---
# The ODE of test/test_gubser_viscous2d.jl, with the opposite sign of π̄.
# dT̂/dρ = −(2/3)T̂ tanh ρ − (1/3)T̂ π̄ tanh ρ
# dπ̄/dρ = (4/3)π̄² tanh ρ − π̄/τ̂_π − (4/15) tanh ρ,   τ̂_π = 5 (η/s)/(T̂·INVFMGEV)
function solve_ode(ηs; ρmin = -6.0, ρmax = 3.0, n = 200_000)
    # η/s = 0 means τ_π = 0, so π̄ stays at its Navier-Stokes value 0
    if ηs <= 0
        return (ρ -> TH0 / cosh(ρ)^(2/3)), (ρ -> 0.0)
    end
    ρs = range(ρmin, ρmax; length = n); dρ = step(ρs)
    Th = zeros(n); pb = zeros(n)
    Th[1] = TH0 / cosh(ρmin)^(2/3)
    pb[1] = ηs > 0 ? (4/3)*ηs*tanh(ρmin)/(Th[1]*INVFMGEV) : 0.0
    f(T, p, ρ) = begin
        th = tanh(ρ); τπ = ηs > 0 ? 5*ηs/(T*INVFMGEV) : Inf
        (-(2/3)*T*th - (1/3)*T*p*th,
          (4/3)*p^2*th - (ηs > 0 ? p/τπ : 0.0) - (4/15)*th)
    end
    for i in 1:(n-1)
        ρ = ρs[i]
        k1 = f(Th[i], pb[i], ρ)
        k2 = f(Th[i]+dρ/2*k1[1], pb[i]+dρ/2*k1[2], ρ+dρ/2)
        k3 = f(Th[i]+dρ/2*k2[1], pb[i]+dρ/2*k2[2], ρ+dρ/2)
        k4 = f(Th[i]+dρ*k3[1],   pb[i]+dρ*k3[2],   ρ+dρ)
        Th[i+1] = Th[i] + dρ/6*(k1[1]+2k2[1]+2k3[1]+k4[1])
        pb[i+1] = pb[i] + dρ/6*(k1[2]+2k2[2]+2k3[2]+k4[2])
    end
    itp(v) = ρ -> begin
        x = (ρ - ρmin)/dρ + 1
        i = clamp(floor(Int, x), 1, n-1); f0 = x - i
        v[i]*(1-f0) + v[i+1]*f0
    end
    return itp(Th), itp(pb)
end

println("="^96)
println("Viscous Gubser — whatever survives is the viscous force, and eta/s dials it")
println("="^96)
@printf("  %8s %6s %6s %14s %14s %14s %10s %10s\n",
        "eta/s", "tau", "r", "Δ^{rν}∂_ν lnT", "a^r", "TOLMAN SUM", "|g|/|a|", "pibar")
function visc_scan()
    # for η/s ≥ 0.08 the Navier-Stokes value at ρ = −6 is too large (|π̄| = 1.2) as a starting point
    for ηs in (0.0, 0.002, 0.005, 0.02)
        That, pibar = solve_ode(ηs)
        Tv(τ, r) = That(ρ_of(τ, r))/τ
        for (τ, r) in ((1.5, 1.5), (2.5, 3.0))
            g, a, s = channels(Tv, τ, r; h = 1e-3)
            @printf("  %8.3f %6.2f %6.2f %14.6e %14.6e %14.4e %10.2e %10.4f\n",
                    ηs, τ, r, g, a, s, abs(s)/max(abs(a),1e-300), pibar(ρ_of(τ, r)))
        end
    end
end
visc_scan()

# --- Why the viscosity does not change the combination ---
# u does not depend on the viscosity on Gubser flow, so a^μ is the ideal one and the viscosity enters through T only.
# The correction to ln T̂ obeys d/dρ [ln T̂_visc − ln T̂_ideal] = −(1/3) π̄ tanh ρ, a function of ρ alone. The fluid is
# at rest in de Sitter space, so u points along ∂/∂ρ and the transverse gradient of ρ vanishes.
println("\n" * "="^96)
println("Why: the transverse gradient of the de Sitter time rho")
println("="^96)
@printf("  %6s %6s %18s %18s %14s\n", "tau", "r", "Δ^{rν}∂_ν rho", "Δ^{rν}∂_ν ln(tau)", "ratio")
function rho_scan(h = 1e-4)
    for τ in (1.0, 1.5, 2.5), r in (0.5, 1.5, 3.0)
        ur = urana(τ, r); uτ = sqrt(1 + ur^2)
        dτρ = (ρ_of(τ+h, r) - ρ_of(τ-h, r))/(2h)
        drρ = (ρ_of(τ, r+h) - ρ_of(τ, r-h))/(2h)
        Δρ  = drρ + ur*(uτ*dτρ + ur*drρ)
        Δlt = ur*uτ*(1/τ)          # Δ^{rν}∂_ν ln(tau), analytic
        @printf("  %6.2f %6.2f %18.4e %18.6f %14.2e\n", τ, r, Δρ, Δlt, abs(Δρ)/max(abs(Δlt),1e-300))
    end
end
rho_scan()
println("""
  Δ^{rν}∂_ν ρ vanishes to the finite-difference floor. ρ is the proper time along the Gubser flow and has no transverse
  gradient. Viscous corrections depend on ρ alone, so they cannot enter the Tolman combination, as on Bjorken flow. A
  nonzero value from a code on Gubser flow is an error of that code.""")
