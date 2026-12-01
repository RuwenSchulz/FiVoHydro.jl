# The thermodynamically consistent second moment of the charm sector. It replaces rows 3–5 (π_r, π_⊥, Π_Q), as
# src/hq_consistent_firstmoment.jl corrects the ν^r row.
#
# The basis is the parallel-transported triad l = (u^r, u^τ, 0, 0), φ̂ = (0, 0, 1/r, 0), η̂ = (0, 0, 0, 1/τ), in which
# Dπ is diagonal. p_l = π_r, p_φ = π_⊥ and p_η = −(p_l + p_φ) are the fields of main2IS2.jl. With
# D = u^τ∂_τ + u^r∂_r, D_l = u^r∂_τ + u^τ∂_r and s_i the eigenvalues of σ, for i ∈ {l, φ}:
#     τ_M D p_i + p_i + 2η_Q σ^ν_i + τ_M [((5/3)θ + D ln C) p_i + 2(p_i s_i − π:σ/3) + 2Π_Q s_i]
#       + 2η̄ s_i + [2λ_a a_l ν_l + (D_s/T) ν_l D_l(Th)](δ_il − 1/3) = 0
# and for the trace:
#     τ_M D Π_Q + Π_Q + ζ_Q θ_ν + τ_M ((5/3)θ + D ln C) Π_Q + (2/3)τ_M π:σ
#       + (τ_n P₀/2)[Dα + (A/B) D ln T + (5/3)θ] + (D_s A/3T) a·ν + (5D_s/6T) ν_l D_l(Th) = 0
# Coefficients, with z = m/T:
#     τ_M = τ_n K₄K₂/(2K₃²)   η_Q = T τ_n/2   ζ_Q = (5/3)η_Q   η̄ = τ_n P₀/2   P₀ = nT
#     λ_a = (D_s/2T)(m² + 6Th)   A = m² + 5Th   A/B = 5 + z K₂/K₃   D_l(Th) = (h + T h′) D_l T
#     D ln C = z[(K₃ + K₅)/(2K₄) − (K₂ + K₄)/(2K₃)] D ln T,   K₅ = K₃ + 8K₄/z
#
# The rows of `_second_moment_eigen_rhs!` have the opposite sign in the σ^ν drive and further couplings among the
# moments, so these rows replace them. The switch is IS2_CONSISTENT_M2 in main2IS2.jl, off by default.

# `Terms`, the per-term switches. The guard lets a script include this file on its own.
@isdefined(Terms) || include(joinpath(@__DIR__, "terms.jl"))
# The same for `safe_besselkx` of src/eos.jl.
@isdefined(_hq_besselkx) || (const _hq_besselkx = @isdefined(safe_besselkx) ? safe_besselkx : SpecialFunctions.besselkx)

"Scaled Bessel functions e^z K_ν(z) for ν = 2, 3, 4 at z = m/T."
@inline function hq_K234(T::Float64, m::Float64)
    z = m / max(T, T_MIN)
    return (_hq_besselkx(2, z), _hq_besselkx(3, z), _hq_besselkx(4, z))
end

"""
    hq_m2_coeffs(T, n, τn, Ds, h, m, K234 = hq_K234(T, m)) -> (; dlnC_dlnT, ηbar, λa, Aco, ABr)

Coefficients of the header other than τ_M and η_Q, which the caller takes from `transport_all`. C = I₅₂/I₄₂.
"""
@inline function hq_m2_coeffs(T::Float64, n::Float64, τn::Float64, Ds::Float64,
                              h::Float64, m::Float64, K234::NTuple{3,Float64} = hq_K234(T, m))
    Tm = max(T, T_MIN)
    z  = m / Tm
    K2, K3, K4 = K234
    K5 = K3 + 8 * K4 / z
    dlnC_dlnT = (abs(K4) > TINY && abs(K3) > TINY) ?
                z * ((K3 + K5) / (2 * K4) - (K2 + K4) / (2 * K3)) : 0.0
    ηbar = τn * n * Tm / 2                       # τ_n P₀/2, P₀ = nT
    λa   = Ds * (m^2 + 6 * Tm * h) / (2 * Tm)    # (D_s/2T)(A + B)
    Aco  = m^2 + 5 * Tm * h                      # A = I₄₁/P₀
    ABr  = (abs(K3) > TINY) ? 5 + z * K2 / K3 : 5.0   # A/B = d ln I₃₁/d ln T
    return (dlnC_dlnT = isfinite(dlnC_dlnT) ? dlnC_dlnT : 0.0,
            ηbar = ηbar, λa = λa, Aco = Aco,
            ABr = isfinite(ABr) ? ABr : 5.0)
end

"""
    hq_consistent_m2_rhs(τ, r, ur, T, dtT, drT, drur, dtur, p_l, p_φ, PiQ, ν,
                         dtα, drα, dtν, drν, drp, n, τn, Ds, h, hp, τM, ηM, m,
                         K234 = hq_K234(T, m); terms = Terms()) -> (dp_l, dp_φ, dPiQ)

∂_τ of the three second moments. The gradients are arguments, so the caller chooses the discretisation, and `drp` is
(∂_rp_l, ∂_rp_φ, ∂_rΠ_Q). `τM` and `ηM` must be those of the ν^r row. `terms` switches the single terms.
"""
@inline function hq_consistent_m2_rhs(τ::Float64, r::Float64, ur::Float64, T::Float64,
                                      dtT::Float64, drT::Float64, drur::Float64, dtur::Float64,
                                      p_l::Float64, p_φ::Float64, PiQ::Float64, ν::Float64,
                                      dtα::Float64, drα::Float64, dtν::Float64, drν::Float64,
                                      drp::NTuple{3,Float64},
                                      n::Float64, τn::Float64, Ds::Float64,
                                      h::Float64, hp::Float64,
                                      τM::Float64, ηM::Float64, m::Float64,
                                      K234::NTuple{3,Float64} = hq_K234(T, m);
                                      terms::Terms = Terms())
    Tm = max(T, T_MIN)
    uτ = sqrt(1.0 + ur^2)
    (τM > 0.0 && r > 0.0) || return (0.0, 0.0, 0.0)

    p_η = -(p_l + p_φ)

    # --- kinematics of the background in the triad ---
    Dlur = ur * dtur + uτ * drur          # D_l u^r
    θ_l  = Dlur / uτ
    θ_φ  = ur / r
    θ_η  = uτ / τ
    θ    = θ_l + θ_φ + θ_η
    s_l  = θ_l - θ / 3
    s_φ  = θ_φ - θ / 3
    s_η  = θ_η - θ / 3
    a_l  = (uτ * dtur + ur * drur) / uτ   # a·l = (D u^r)/u^τ
    ν_l  = ν / uτ

    # --- gradients of ν ---
    # (∇ν)_ll = D_l ν^r/u^τ − u^r ν^r (D_l u^r)/(u^τ)³
    Dlν  = ur * dtν + uτ * drν
    gll  = Dlν / uτ - ur * ν * Dlur / uτ^3
    gφφ  = ν / r
    # (∇ν)_ηη is not needed, since Σ_i (∇ν)_ii = θ_ν − a·ν.
    aν   = a_l * ν_l
    # θ_ν = ∂_τν^τ + ∂_rν^r + ν^τ/τ + ν^r/r with ν^τ = u^r ν/u^τ and ∂_τ(u^r/u^τ) = ∂_τu^r/(u^τ)³
    θν   = (ur / uτ) * dtν + ν * dtur / uτ^3 + drν + ur * ν / (uτ * τ) + ν / r
    trν  = θν - aν                        # the trace, removed in σ^ν
    σν_l = gll - trν / 3
    σν_φ = gφφ - trν / 3

    ηQ = ηM
    ζQ = (5.0 / 3.0) * ηQ

    cf = hq_m2_coeffs(Tm, n, τn, Ds, h, m, K234)

    DlnT = (uτ * dtT + ur * drT) / Tm
    DlnC = cf.dlnC_dlnT * DlnT
    DlTh = (h + Tm * hp) * (ur * dtT + uτ * drT)      # D_l(Th)

    πσ  = p_l * s_l + p_φ * s_φ + p_η * s_η
    geo = τM * ((5.0 / 3.0) * θ + DlnC)
    rank1 = 2 * cf.λa * a_l * ν_l + (Ds / Tm) * ν_l * DlTh

    t = terms
    if t.m2_nu_gradient && t.m2_bg_gradu && t.m2_bg_DlnT && t.m2_bg_Dalpha && t.m2_expansion &&
       t.m2_pi_sigma && t.m2_PiQ_sigma && t.m2_accel_nu && t.m2_nu_gradTh
        # all terms on, in one expression so that the rounding of results does not change
        src_l = p_l + 2 * ηQ * σν_l +
                geo * p_l + 2 * τM * (p_l * s_l - πσ / 3) + 2 * τM * PiQ * s_l +
                2 * cf.ηbar * s_l + rank1 * (2.0 / 3.0)
        src_φ = p_φ + 2 * ηQ * σν_φ +
                geo * p_φ + 2 * τM * (p_φ * s_φ - πσ / 3) + 2 * τM * PiQ * s_φ +
                2 * cf.ηbar * s_φ + rank1 * (-1.0 / 3.0)
        src_B = PiQ + ζQ * θν +
                geo * PiQ + (2.0 / 3.0) * τM * πσ +
                cf.ηbar * (cf.ABr * DlnT + (5.0 / 3.0) * θ) +
                (Ds * cf.Aco / (3 * Tm)) * aν + (5.0 / 6.0) * (Ds / Tm) * ν_l * DlTh

        # the Dα term of the trace
        src_B += cf.ηbar * (uτ * dtα + ur * drα)
    else
        # One switch per term, with the names of the 2-D `consistent_m2_source_2d`. `m2_vorticity` and `m2_projector`
        # have no counterpart, since their terms vanish in the triad. test_terms1d.jl checks that the pieces add up.
        g  = t.m2_expansion ? geo : 0.0
        r1 = (t.m2_accel_nu  ? 2 * cf.λa * a_l * ν_l : 0.0) +
             (t.m2_nu_gradTh ? (Ds / Tm) * ν_l * DlTh : 0.0)
        src_l = p_l + (t.m2_nu_gradient ? 2 * ηQ * σν_l : 0.0) +
                g * p_l + (t.m2_pi_sigma ? 2 * τM * (p_l * s_l - πσ / 3) : 0.0) +
                (t.m2_PiQ_sigma ? 2 * τM * PiQ * s_l : 0.0) +
                (t.m2_bg_gradu ? 2 * cf.ηbar * s_l : 0.0) + r1 * (2.0 / 3.0)
        src_φ = p_φ + (t.m2_nu_gradient ? 2 * ηQ * σν_φ : 0.0) +
                g * p_φ + (t.m2_pi_sigma ? 2 * τM * (p_φ * s_φ - πσ / 3) : 0.0) +
                (t.m2_PiQ_sigma ? 2 * τM * PiQ * s_φ : 0.0) +
                (t.m2_bg_gradu ? 2 * cf.ηbar * s_φ : 0.0) + r1 * (-1.0 / 3.0)
        src_B = PiQ + (t.m2_nu_gradient ? ζQ * θν : 0.0) +
                g * PiQ + (t.m2_pi_sigma ? (2.0 / 3.0) * τM * πσ : 0.0) +
                cf.ηbar * ((t.m2_bg_DlnT ? cf.ABr * DlnT : 0.0) +
                           (t.m2_bg_gradu ? (5.0 / 3.0) * θ : 0.0)) +
                (t.m2_accel_nu  ? (Ds * cf.Aco / (3 * Tm)) * aν : 0.0) +
                (t.m2_nu_gradTh ? (5.0 / 6.0) * (Ds / Tm) * ν_l * DlTh : 0.0)
        src_B += t.m2_bg_Dalpha ? cf.ηbar * (uτ * dtα + ur * drα) : 0.0
    end

    # D p_i = u^τ∂_τp_i + u^r∂_rp_i, solved for ∂_τp_i. The ∂_τν drive is part of src.
    den  = τM * uτ
    dp_l = -(τM * ur * drp[1] + src_l) / den
    dp_φ = -(τM * ur * drp[2] + src_φ) / den
    dPiQ = -(τM * ur * drp[3] + src_B) / den
    return (dp_l, dp_φ, dPiQ)
end
