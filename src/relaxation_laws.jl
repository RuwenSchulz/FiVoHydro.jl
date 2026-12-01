# src/relaxation_laws.jl: exact solutions of the scalar relaxation equations
#     τn uτ dν/dτ + (1 + δ θ) ν = ν_NS,   τΠ uτ dΠ/dτ + Π = Π_NS,   τπ uτ dπ/dτ + (1 + δπ θ) π = π_NS.
# They are references for the tests and benchmarks. The solver does not call them: it integrates
# these equations with backward Euler and more couplings in `relax_dissipative!` (src/dissipation.jl).

abstract type RelaxationLaw end

"""
Exact exponential relaxation towards the Navier–Stokes values ν_NS = -κ uτ² ∂r α,
Π_NS = -ζ θ and π_NS, with all coefficients held fixed during the step. For the shear the mixed
components (π^φ_φ, π^η_η) are updated and π^r_r follows from tracelessness.
"""
struct DefaultRelaxationLaw <: RelaxationLaw end

# --- diffusion ---
@inline function relaxation_update_nur_phys(::DefaultRelaxationLaw;
    νold_phys::Float64,
    νNS_phys::Float64,
    adv_src::Float64,
    Δ::Float64,
    τn::Float64,
    δ::Float64,
    θ::Float64,
    uτ::Float64,
)
    # τn uτ dν/dτ + (1 + δ θ) ν = ν_NS, after the transport increment `adv_src`
    τeff = posden(τn * uτ)
    g = 1 + δ * θ
    g = max(g, 1e-12)  # keeps the relaxation damping

    νpre = νold_phys + adv_src
    νeq  = νNS_phys / g
    x    = (g * Δ) / τeff
    return νeq + (νpre - νeq) * exp(-x)
end

# --- bulk ---
@inline function relaxation_update_Pi_phys(::DefaultRelaxationLaw;
    Πold_phys::Float64,
    ΠNS_phys::Float64,
    adv_src::Float64,
    Δ::Float64,
    τΠ::Float64,
    θ::Float64,
    uτ::Float64,
)
    # τΠ uτ dΠ/dτ + Π = Π_NS, Π_NS = -ζ θ
    _ = θ  # kept so that the three functions take the same arguments
    τeff = posden(τΠ * uτ)

    Πpre = Πold_phys + adv_src
    Πeq  = ΠNS_phys
    x    = Δ / τeff
    return Πeq + (Πpre - Πeq) * exp(-x)
end

# --- shear (mixed diagonal components) ---
@inline function relaxation_update_pi_phi_eta_phys(::DefaultRelaxationLaw;
    πφ_old_phys::Float64,
    πη_old_phys::Float64,
    πφNS_phys::Float64,
    πηNS_phys::Float64,
    adv_πφ::Float64,
    adv_πη::Float64,
    Δ::Float64,
    τπ::Float64,
    δπ::Float64,
    θ::Float64,
    uτ::Float64,
)
    # τπ uτ dπ/dτ + (1 + δπ θ) π = π_NS
    τeff = posden(τπ * uτ)
    g = 1 + δπ * θ
    g = max(g, 1e-12)
    x = (g * Δ) / τeff
    f = exp(-x)

    πφ_pre = πφ_old_phys + adv_πφ
    πη_pre = πη_old_phys + adv_πη
    πφ_eq  = πφNS_phys / g
    πη_eq  = πηNS_phys / g

    πφ_new = πφ_eq + (πφ_pre - πφ_eq) * f
    πη_new = πη_eq + (πη_pre - πη_eq) * f
    return πφ_new, πη_new
end
