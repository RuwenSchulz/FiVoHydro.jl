# src2d/transport2d.jl — charge-diffusion transport coefficients.
#
# `τ_n` and the single-hadron normalisation depend only on (T, α, eos, D_sT, τ_D). They are
# copies of the functions in src/dissipation.jl, which cannot be included here because it
# defines the 1-D relaxation. test_charge2d.jl compares the copies with the originals.

@inline function _fluidum_single_hadron_normalization_2d(T::Float64, α::Float64, eos::LatticeHRGEOS)
    Tm = max(T, T_MIN)
    m = hq_mass(eos)
    z = m / Tm
    b2 = SpecialFunctions.besselkx(2, z)
    ex = exp(clamp(α - z, -700.0, 700.0))
    return eos.g_hq * (Tm / (2π^2)) * m^2 * ex * b2 * fmGeV3
end

@inline function _diff_tauN_impl_2d(Tm::Float64, α::Float64, eos::LatticeHRGEOS,
                                    DsT::Float64, tauD::Float64)
    m = hq_mass(eos)
    z = m / Tm
    z <= 0.0 && return 0.0

    b1 = SpecialFunctions.besselkx(1, z)
    b2 = SpecialFunctions.besselkx(2, z)
    b3 = b1 + 4.0 / z * b2
    b4 = b2 + 6.0 / z * b3
    b5 = b3 + 8.0 / z * b4
    ex = exp(clamp(α - z, -700.0, 700.0))

    # τ_n = D_s I_31/(T P_0) is a ratio of equilibrium moments, so the degeneracy must cancel.
    # `norm` carries `eos.g_hq`, and therefore `tauq` carries it as well.
    tauq = eos.g_hq * (DsT / (96.0 * π^2 * Tm^3)) * m^5 * ex * (2.0 * b1 - 3.0 * b3 + b5)
    norm = _fluidum_single_hadron_normalization_2d(Tm, α, eos)
    abs(norm) <= TINY && return 0.0

    τn = tauq / norm * (fmGeV^2)
    if !isfinite(τn)
        return 0.0
    end
    return max(τn, 0.0) * tauD
end

@inline function _diff_tauN_impl_2d(Tm::Float64, α::Float64, eos,
                                    DsT::Float64, tauD::Float64)
    m = hq_mass(eos)
    z = m / Tm
    z <= 0 && return 0.0

    # By 2K₁ - 3K₃ + K₅ = 48 K₃/z² this is τ_n = DsT z K₃/K₂ / Tm at every z. For z > 50 the
    # combination loses its digits to cancellation, so K₃/K₂ is used directly.
    if z > 50.0
        K2a = SpecialFunctions.besselkx(2, z)
        K3a = SpecialFunctions.besselkx(3, z)
        τ_GeVinv = abs(K2a) > TINY ? DsT * z * (K3a / K2a) / Tm : DsT * z / Tm
        return min((τ_GeVinv / fmGeV) * tauD, 1e20)
    end

    K1x = SpecialFunctions.besselkx(1, z)
    K2x = SpecialFunctions.besselkx(2, z)
    K3x = SpecialFunctions.besselkx(3, z)
    K5x = SpecialFunctions.besselkx(5, z)

    numerator = 2*K1x - 3*K3x + K5x
    denominator = max(abs(K2x), TINY)
    ratio = numerator / denominator * sign(K2x == 0 ? 1.0 : K2x)

    z3_over_Tm = z^3 / Tm
    if !isfinite(z3_over_Tm) || z3_over_Tm > 1e50
        z3_over_Tm = 1e50
    end

    τ_GeVinv = (DsT / 48) * z3_over_Tm * ratio

    if !isfinite(τ_GeVinv) || abs(τ_GeVinv) > 1e50
        return 1e50 * sign(τ_GeVinv)
    end

    return (τ_GeVinv / fmGeV) * tauD
end

"""
    diff_coeffs_2d(T, μ, n, model) -> (κ, τ_n, δ_N)

`κ = D_s n` and `τ_n` with `D_s = DsT/(T·fmGeV)` in fm, and `δ_N = deltaN_factor·τ_n`. `T` and
`μ` in GeV, `n` in fm⁻³. All zero when `enable_diff` is off.
"""
@inline function diff_coeffs_2d(T::Float64, μ::Float64, n::Float64,
                                model::IdealDiffVisc2DModel)
    model.enable_diff || return (0.0, 0.0, 0.0)
    Tm = posden(T)
    α  = μ / Tm
    DsT = model.kappa_coeff
    κ  = safe_div(DsT, Tm) * max(n, 0.0) / fmGeV
    τn = _diff_tauN_impl_2d(Tm, α, model.eos, DsT, model.tauN_coeff)
    δN = model.deltaN_factor * τn
    return κ, τn, δN
end

"""
    vacuum_weight_2d(n, model)

Weight of the charge sector: 0 for `n ≤ vacuum_n_lo`, 1 for `n ≥ vacuum_n_hi`, linear in
between, and 1 everywhere if `vacuum_n_hi ≤ vacuum_n_lo`.
"""
@inline function vacuum_weight_2d(n::Float64, model::IdealDiffVisc2DModel)
    lo = model.vacuum_n_lo; hi = model.vacuum_n_hi
    hi <= lo && return 1.0
    n <= lo && return 0.0
    n >= hi && return 1.0
    return (n - lo)/(hi - lo)
end

"""
    tauM_charm_2d(T, τn, m = 1.5) -> τ_M       ηM_charm_2d(T, τn) -> η_M

Relaxation time and shear coefficient of the charm second moment, tied to `τ_n`:

    τ_M = τ_n K₄K₂/(2K₃²),      η_M = T τ_n/2,      argument z = m/T.

This τ_M equals the closed form `(D_s/2)(6zK₁+(z²+24)K₂)/(zK₁+4K₂)` of the 1-D solver. `m` is
the charm mass in GeV, and the solver passes its transport mass.
"""
@inline function tauM_charm_2d(T::Float64, τn::Float64, m::Float64 = 1.5)
    Tm = max(T, T_MIN); z = m / Tm
    K2 = SpecialFunctions.besselkx(2, z); K3 = SpecialFunctions.besselkx(3, z)
    K4 = SpecialFunctions.besselkx(4, z)
    abs(K3) <= TINY && return 0.0
    v = τn * K4 * K2 / (2 * K3 * K3)
    return isfinite(v) && v > 0 ? v : 0.0
end

@inline ηM_charm_2d(T::Float64, τn::Float64) = max(T, T_MIN) * τn / 2
