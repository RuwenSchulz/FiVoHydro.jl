# The thermodynamically consistent first moment of the charm sector.
#
# The ν^r row of `build_IS2_system!` is the reduction, for a homogeneous medium, of
#     (D_s/T) Δ^r_λ ∇_μ T_Q^{μλ} + ν^r = 0,
#     T_Q = ε_Q u u + P₀ Δ + h (u ν + ν u),   P₀ = nT,   ε_Q + P₀ = n h,
# with h = τ_n T/D_s the enthalpy per particle (Eq. (30) of arXiv:2205.07692). In an inhomogeneous medium the
# equation has five more terms:
#     (D_s/T)(n + T ∂n/∂T) ∇_⊥T        temperature part of the pressure gradient
#     τ_n n a^r                        inertia
#     τ_n (ν·∇u)^r                     transport of the current by the flow gradient
#     τ_n ν (θ_grad + D ln h)          expansion and change of the coefficient
#     τ_n ν (u^τ/τ + u^r/r)            geometric dilution
# They are sources, so the characteristic speeds do not change. In an ideal baryon-free medium the first two cancel,
# (τ_n n/T)(∇_⊥T + T a) = 0 by the Euler equation. The switch is IS2_CONSISTENT_FM in main2IS2.jl, off by default.

# `Terms`, the per-term switches. The guard lets a script include this file on its own.
@isdefined(Terms) || include(joinpath(@__DIR__, "terms.jl"))
# The same for `safe_besselkx` of src/eos.jl.
@isdefined(_hq_besselkx) || (const _hq_besselkx = @isdefined(safe_besselkx) ? safe_besselkx : SpecialFunctions.besselkx)

"""
    hq_consistent_h_hp(T, DsT_val, τn_used, eos) -> (h, dh/dT)

Enthalpy per particle in GeV, h = τn_used·T/D_s, which is m K₃(z)/K₂(z) for the bare τ_n (z = m/T). dh/dT is a central
difference of the bare chain `_tauN`, rescaled by h/h₀. This keeps D ln h exact when τn_used/τ_n is independent of T.
With a causality clamp that acts, or a τ_n from a spline, the T-dependence of the ratio is neglected.
"""
@inline function hq_consistent_h_hp(T::Float64, DsT_val::Float64, τn_used::Float64, eos)
    h0, hp0 = hq_h_chain(T, DsT_val, eos)
    return hq_h_from_chain(T, DsT_val, τn_used, h0, hp0)
end

"h and dh/dT of the `_tauN` chain at `T`. They depend on the temperature only."
@inline function hq_h_chain(T::Float64, DsT_val::Float64, eos)
    Tm = max(T, T_MIN)
    m  = hq_mass(eos)
    hchain = function (TT)
        z = m / TT
        K1x, K2x = _bessel_kx_safe(z)
        _tauN(TT, z, DsT_val, K1x, K2x) * TT / (DsT_val / TT / fmGeV)
    end
    δ = max(1e-4, 1e-3 * Tm)
    return hchain(Tm), (hchain(Tm + δ) - hchain(Tm - δ)) / (2δ)
end

"h and dh/dT for the relaxation time `τn_used` of the row, from the chain values of `hq_h_chain`."
@inline function hq_h_from_chain(T::Float64, DsT_val::Float64, τn_used::Float64, h0::Float64, hp0::Float64)
    Tm = max(T, T_MIN)
    Ds = DsT_val / Tm / fmGeV
    h  = τn_used * Tm / Ds
    hp = hp0
    if h0 > 0.0 && isfinite(h0)
        hp *= h / h0                            # keeps D ln h under a rescaled τ_n
    end
    return h, hp
end

"""
    hq_consistent_extras(τ, r, ur, T, dtT, drT, drur, dtur, n, dn_dT, ν, τn, Ds, h, hp;
                         terms = Terms())

The five source terms of the header, with all terms of the row on the left. Add the result to src[2] of
`build_IS2_system!`, or subtract it from the target of a relaxation update. `r` must be floored. `terms` switches each
source (`fm_gradT`, `fm_inertial`, `fm_nu_gradu`, `fm_expansion`, `fm_dlnh`, see src/terms.jl).
"""
@inline function hq_consistent_extras(τ::Float64, r::Float64, ur::Float64, T::Float64,
                                      dtT::Float64, drT::Float64, drur::Float64, dtur::Float64,
                                      n::Float64, dn_dT::Float64, ν::Float64,
                                      τn::Float64, Ds::Float64, h::Float64, hp::Float64;
                                      terms::Terms = Terms())
    uτ = sqrt(1.0 + ur^2)
    t = terms
    if t.fm_gradT && t.fm_inertial && t.fm_nu_gradu && t.fm_expansion && t.fm_dlnh
        # all terms on, in one expression so that the rounding of results does not change
        #   pressure gradient and inertia
        ex = (Ds / T) * (drur * h * n * ur + dtur * h * n * uτ +
                         dtT * n * ur * uτ + dtT * dn_dT * T * ur * uτ +
                         drT * (n + dn_dT * T) * uτ^2)
        #   ν·∇u, expansion and D ln h
        ex += (Ds / T) * ν * (2.0 * drur * h + drT * hp * ur +
                              (2.0 * dtur * h * ur + dtT * hp * uτ^2) / uτ)
        #   geometric dilution
        ex += τn * ν * (uτ / τ + ur / r)
        return ex
    end
    # One switch per term, with the names of the 2-D `consistent_fm_source_2d` and τ_n = (D_s/T) h:
    #   fm_inertial   τ_n n a^r,   a^r = u^τ∂_τu^r + u^r∂_ru^r
    #   fm_gradT      (D_s/T)(n + T∂_Tn) ∇^⟨r⟩T,   ∇^⟨r⟩T = (u^τ)²∂_rT + u^r u^τ ∂_τT
    #   fm_nu_gradu   τ_n (ν·∇u)^r = τ_n ν (∂_ru^r + v ∂_τu^r)
    #   fm_expansion  τ_n θ ν,   θ = (∂_ru^r + v∂_τu^r) + u^τ/τ + u^r/r
    #   fm_dlnh       (D_s/T) h′ DT ν
    # In radial Milne coordinates fm_nu_gradu equals the flat part of fm_expansion, hence the factor 2 above.
    # test_terms1d.jl checks that the pieces add up to the expression above.
    pref = Ds / T
    gradu = pref * h * (drur + dtur * ur / uτ)                 # τ_n (∂_ru^r + v ∂_τu^r)
    ex  = t.fm_inertial  ? pref * (drur * h * n * ur + dtur * h * n * uτ) : 0.0
    ex += t.fm_gradT     ? pref * (dtT * n * ur * uτ + dtT * dn_dT * T * ur * uτ +
                                   drT * (n + dn_dT * T) * uτ^2) : 0.0
    ex += t.fm_nu_gradu  ? ν * gradu : 0.0
    ex += t.fm_expansion ? ν * gradu + τn * ν * (uτ / τ + ur / r) : 0.0
    ex += t.fm_dlnh      ? pref * ν * hp * (drT * ur + dtT * uτ) : 0.0
    return ex
end

"""
    hq_h_hprime(T, eos) -> (h, h′)

Enthalpy per particle h = m K₃(z)/K₂(z) and dh/dT in closed form, z = m/T. main.jl uses it with the bare τ_n, for which
τ_n T/D_s = h. The IS2 solver takes h from its own τ_n (`hq_consistent_h_hp`).
"""
@inline function hq_h_hprime(T::Float64, eos)
    Tm = max(T, T_MIN)
    m  = hq_mass(eos)
    z  = m / Tm
    z <= 0.0 && return (0.0, 0.0)
    K1 = _hq_besselkx(1, z)
    K2 = _hq_besselkx(2, z)
    K3 = _hq_besselkx(3, z)
    K4 = _hq_besselkx(4, z)
    abs(K2) <= TINY && return (0.0, 0.0)
    h  = m * K3 / K2
    hp = (m * z / Tm) * ((K2 + K4) * K2 - (K1 + K3) * K3) / (2.0 * K2 * K2)
    return (isfinite(h) ? h : 0.0, isfinite(hp) ? hp : 0.0)
end

"""
    hq_dn_dT(T, n, eos) -> ∂n/∂T at fixed α = (n/T)(3 + z K₁/K₂)

For the Boltzmann density n ∝ T³ z² K₂(z) e^α. A constant prefactor of n drops out.
"""
@inline function hq_dn_dT(T::Float64, n::Float64, eos)
    Tm = max(T, T_MIN)
    m  = hq_mass(eos)
    z  = m / Tm
    z <= 0.0 && return 0.0
    K1 = _hq_besselkx(1, z)
    K2 = _hq_besselkx(2, z)
    abs(K2) <= TINY && return 0.0
    v = (n / Tm) * (3.0 + z * K1 / K2)
    return isfinite(v) ? v : 0.0
end

"""
    hq_cm_force(τ, r, ur, dtur, drur, piQr, piQperp, PiQ, dtζ, drζ)

The force of the second moments on ν^r at c_M = 1, with ζ = π_Q^r + Π_Q:

    u^r u^τ ∂_τζ + (u^τ)² ∂_rζ + (u^r ∂_ru^r + u^τ ∂_τu^r) ζ
    + (u^τ)² (π_Q^r − π_Q^⊥)/r + u^r u^τ (2π_Q^r + π_Q^⊥)/τ

The c_M entries of `build_IS2_system!` do not contain the last line. The caller multiplies by c_M, adds the result to
src[2], and takes ∂_τζ from the previous RK stage, an O(dt) error. `r` must be floored.
"""
@inline function hq_cm_force(τ::Float64, r::Float64, ur::Float64, dtur::Float64, drur::Float64,
                             piQr::Float64, piQperp::Float64, PiQ::Float64,
                             dtζ::Float64, drζ::Float64)
    uτ = sqrt(1.0 + ur^2)
    ζ = piQr + PiQ
    return ur * uτ * dtζ + uτ^2 * drζ + (drur * ur + dtur * uτ) * ζ +
           uτ^2 * (piQr - piQperp) / r + ur * uτ * (2.0 * piQr + piQperp) / τ
end
