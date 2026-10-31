# ==============================================================================
# src2d/transport2d.jl — charge-diffusion transport coefficients.
#
# `τ_n` and the Fluidum single-hadron normalisation are pure functions of
# (T, α, eos, D_sT, τ_D) — nothing about them is dimension-dependent. They live
# inside `src/dissipation.jl`, which cannot be included here because it also
# defines the 1-D `relax_dissipative!` and drags in `Grid1D`, `Work1D` and
# `IdealDiffViscModel`.
#
# They are therefore copied verbatim, with `_2d` suffixes so both can coexist in
# one Julia process, and `test_charge2d.jl` includes the 1-D chain and checks the copies
# agree with the originals to round-off across the production (T, α) range. That
# gate is what keeps the duplication honest: if `src/dissipation.jl` changes, the
# copy stops matching and the gate fails.
#
# Source: src/dissipation.jl:77-174 (2026-09-02, after the g_hq fix below).
# ==============================================================================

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

    # 2026-09-02: `eos.g_hq *` added. tau_n = D_s I_31/(T P_0) is a ratio of
    # equilibrium moments, so the degeneracy must cancel: tau_n = D_s z K3/K2,
    # independent of g_hq. `norm` below carries `eos.g_hq`, so `tauq` has to as
    # well. Without it tau_n came out a factor g_hq = 6 too small (measured
    # exactly 6.0000 at every T) and the diffusion signal speed sqrt(D_s/tau_n)
    # went superluminal above T = 0.4924 GeV -- inside the production IC, which
    # peaks at T_max = 0.5814.
    #
    # This is the same defect `main2.jl::diff_tauN_bg` (39da649) and `main2IS2.jl`
    # (c4fe4a0) were fixed for on 2026-07-16/21; `src/dissipation.jl` and this
    # file, its verbatim 2-D copy, were both missed in that pass and are fixed
    # together here (G3a asserts the two stay bit-identical). Note the
    # generic method below never had it -- it builds the bare ratio directly -- so
    # before this fix the two methods of this function disagreed by 6x depending on the
    # EOS type passed in. Found by gate Gk (`test_charge_dispersion2d.jl`), which
    # checks tau_n against the closed form instead of against a copy of itself;
    # see TWOD_PROGRAM.md D8 / 6aa.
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

    # 2026-09-08: the old asymptotic here was dimensionally wrong. It returned
    # `(DsT/48) m^2/Tm^2`, which is dimensionless, where tau_n is a GeV^-1. The
    # correct large-z limit follows from the identity below:
    #
    #     2K1 - 3K3 + K5 = 48 K3 / z^2      (exact, from K_{n+1} = K_{n-1} + 2n/z K_n)
    #
    # so the branch below is identically `tau_n = DsT z K3/K2 / Tm` at every z --
    # the same closed form gate Gk checks against -- and its large-z limit is
    # `DsT m/Tm^2`, not `(DsT/48) m^2/Tm^2`. The two differ by a constant factor
    # m/48 = 0.031 for m = 1.5 GeV, and measured across the branch point tau_n
    # fell 40.03 fm -> 1.20 fm, a 33x discontinuity at z = 50 (T = 30 MeV).
    #
    # Nothing shipped was affected: z > 50 means T < m/50 = 0.030 GeV, below the
    # vacuum cut T_vac_cut = 0.05 and far below freeze-out, so no production cell
    # ever reached this branch. It is fixed rather than deleted because the branch
    # still earns its place -- it is the cancellation-free form.
    #
    # `2K1 - 3K3 + K5` loses ~log10(z^2) digits to cancellation, so evaluating
    # K3/K2 directly is also strictly more accurate; the crossover is kept at
    # z = 50 only so the well-tested path below is untouched in the physical range.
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

`κ = (D_sT/T)·n/fmGeV` and `τ_n` exactly as `src/dissipation.jl` builds them in
the relaxation block (`κ = safe_div(DsT,T)*max(n,0)/fmGeV`).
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

Density gate for the charge sector: 0 in the vacuum, 1 in the fluid, linear in
between. Mirrors `main2IS2.jl:_vacuum_weight` (absolute-n branch).
"""
@inline function vacuum_weight_2d(n::Float64, model::IdealDiffVisc2DModel)
    lo = model.vacuum_n_lo; hi = model.vacuum_n_hi
    hi <= lo && return 1.0
    n <= lo && return 0.0
    n >= hi && return 1.0
    return (n - lo)/(hi - lo)
end

"""
    tauM_charm_2d(T, τn) / ηM_charm_2d(T, τn)

The charm second-moment relaxation time and shear coefficient, tied to the row's
own `τ_n` exactly as the 1-D chain ties them:

    τ_M = τ_n K₄K₂/(2K₃²),      η_M = T τ_n/2.

Measured identical to FiVo's 1-D closed form
`(D_s/2)(6zK₁+(z²+24)K₂)/(zK₁+4K₂)` to 2e-16 over T ∈ [0.1, 0.6] — they are
Bessel identities of each other (gate C0 of converge_1p1d_consistent.jl). Tying
them to τ_n rather than rebuilding from D_s is what keeps the ratio τ_M/τ_n
correct if τ_n's normalisation is ever audited again.

`m` is the charm mass in `z = m/T`. It was hardcoded to 1.5 GeV here until
2026-09-10 while every other Bessel ratio of the second moment took the model's
mass — so `transport_mass ≠ 1.5` moved A/B, dln C/dln T and λ_a but not τ_M. The
solver now passes its transport mass; the default keeps the two-argument form
(used by the comparison harnesses) at the production 1.5 GeV, bit-identically.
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
