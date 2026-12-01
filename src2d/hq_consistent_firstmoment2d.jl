# src2d/hq_consistent_firstmoment2d.jl — the thermodynamically consistent first moment in 2+1D.
#
# The default charge row relaxes ν^i to ν_NS^i = -κ ∇^{⟨i⟩}α. This is the limit of a homogeneous
# rest frame of
#
#     (D_s/T) Δ^i_λ ∇_μ T_Q^{μλ} + ν^i = 0
#     T_Q = ε_Q u u + P_0 Δ + h (u ν + ν u),   P_0 = nT,   ε_Q + P_0 = n h,
#
# with h the enthalpy per particle. Without that limit the row gains the source
#
#     s^i = (D_s/T)(n + T ∂n/∂T) ∇^{⟨i⟩}T      pressure gradient, T part
#         + τ_n n a^i                           inertia
#         + τ_n Δ^i_λ ν^m ∇_m u^λ               flow gradients along ν
#         + ν^i (τ_n θ + (D_s/T) h' DT)         expansion and coefficient transport
#
# with ∇^{⟨i⟩}T = ∂_i T + u^i DT, DT = u^m ∂_m T and θ = ∇_μ u^μ the full divergence. θ contains
# the geometric dilution u^τ/τ, so there is no separate dilution term. In 1-D, ν^m∇_m u^r/ν equals
# the part ∂_τu^τ + ∂_ru^r of θ. In 2-D they differ, so the two terms are built separately.
#
# Sign convention. The source stands on the left-hand side,
# τ_n Δ^i_ν Dν^ν + ν^i + κ∇^⟨i⟩α + s^i = 0, and the relaxation subtracts it.
#
# There is no back-coupling of the second moment into ν (c_M = 0). The switch is
# `IdealDiffVisc2DModel.consistent_fm`, default false, and `Terms2D` (terms2d.jl) switches the
# single terms. test_consistent_fm2d.jl compares the 1-D limit with the 1-D solver.

"""
    hq_h_hprime_2d(T, eos) -> (h, hp)

Enthalpy per particle `h = m K₃(z)/K₂(z)` in GeV and `hp = dh/dT`, for Boltzmann charm with
`z = m/T`. By `τ_n = D_s z K₃/K₂` this h equals `τ_n T/D_s`. `tauN_coeff ≠ 1` would break that
relation, and `reject_unwired_knobs_2d` refuses it together with `consistent_fm`.

    dh/dT = (m z/T) · [ (K₂+K₄)K₂ - (K₁+K₃)K₃ ] / (2 K₂²)

The scaled `besselkx` keeps the ratios finite at large z.
"""
@inline function hq_h_hprime_2d(T::Float64, eos)
    Tm = max(T, T_MIN)
    m  = hq_mass(eos)
    z  = m / Tm
    z <= 0.0 && return (0.0, 0.0)

    K1 = SpecialFunctions.besselkx(1, z)
    K2 = SpecialFunctions.besselkx(2, z)
    K3 = SpecialFunctions.besselkx(3, z)
    K4 = SpecialFunctions.besselkx(4, z)
    abs(K2) <= TINY && return (0.0, 0.0)

    h  = m * K3 / K2
    hp = (m * z / Tm) * ((K2 + K4) * K2 - (K1 + K3) * K3) / (2.0 * K2 * K2)
    return (isfinite(h) ? h : 0.0, isfinite(hp) ? hp : 0.0)
end

"""
    hq_dn_dT_2d(T, n, eos) -> ∂n/∂T at fixed α

`n ∝ T³ z² K₂(z) e^α`, so `∂n/∂T |_α = (n/T)(3 + z K₁/K₂)`.
"""
@inline function hq_dn_dT_2d(T::Float64, n::Float64, eos)
    Tm = max(T, T_MIN)
    m  = hq_mass(eos)
    z  = m / Tm
    z <= 0.0 && return 0.0
    K1 = SpecialFunctions.besselkx(1, z)
    K2 = SpecialFunctions.besselkx(2, z)
    abs(K2) <= TINY && return 0.0
    v = (n / Tm) * (3.0 + z * K1 / K2)
    return isfinite(v) ? v : 0.0
end

"""
    consistent_fm_source_2d(ux, uy, uτ, T, dxT, dyT, dtT,
                            nux, nuy, n, dn_dT, τn, Ds, h, hp,
                            θ, ax, ay, dxux, dxuy, dyux, dyuy) -> (sx, sy)

The consistent first-moment source `(s^x, s^y)` on the left-hand side of the row

    τ_n Δ^i_ν Dν^ν + ν^i + κ∇^⟨i⟩α + s^i = 0,

so the relaxation, which works with the right-hand side, subtracts it. `θ`, `a^i` and the
velocity gradients come from `kinematics_2d`, and `ν^τ` follows from `u·ν = 0`.
"""
@inline function consistent_fm_source_2d(ux::Float64, uy::Float64, uτ::Float64,
                                         T::Float64, dxT::Float64, dyT::Float64, dtT::Float64,
                                         nux::Float64, nuy::Float64,
                                         n::Float64, dn_dT::Float64,
                                         τn::Float64, Ds::Float64, h::Float64, hp::Float64,
                                         θ::Float64, ax::Float64, ay::Float64,
                                         dxux::Float64, dxuy::Float64,
                                         dyux::Float64, dyuy::Float64;
                                         terms::Terms2D = Terms2D())
    Tm = max(T, T_MIN)

    # D T = u^m ∂_m T
    DT = uτ*dtT + ux*dxT + uy*dyT

    # ∇^{⟨i⟩}T = ∂_i T + u^i DT
    gTx = dxT + ux*DT
    gTy = dyT + uy*DT

    # ν^τ from u·ν = 0
    nut = nu_tau_2d(ux, uy, uτ, nux, nuy)

    # ν^m∇_m u^i = ν^τ∂_τu^i + ν^x∂_xu^i + ν^y∂_yu^i (no Christoffel piece for a transverse i),
    # with ∂_τu^i = (a^i - u^x∂_x u^i - u^y∂_y u^i)/u^τ from a^i = u^m∂_m u^i.
    dtux = (ax - ux*dxux - uy*dyux) * safe_inv(uτ)
    dtuy = (ay - ux*dxuy - uy*dyuy) * safe_inv(uτ)
    ngux = nut*dtux + nux*dxux + nuy*dyux
    nguy = nut*dtuy + nux*dxuy + nuy*dyuy
    # The projector Δ^i_λ is the identity here, because u_λ ν^m∇_m u^λ = ½ ν^m∇_m(u·u) = 0.

    # θ is the full divergence ∇_μu^μ and contains the geometric dilution u^τ/τ.
    t = terms
    expansion = t.fm_expansion ? τn*θ             : 0.0     # τ_n θ           (× ν^i)
    dlnh      = t.fm_dlnh      ? (Ds/Tm)*hp*DT    : 0.0     # (D_s/T) h′ DT   (× ν^i)
    br = expansion + dlnh

    pref = (Ds/Tm) * (n + Tm*dn_dT)                         # = (D_s/T) n h/T
    sx = (t.fm_gradT     ? pref*gTx : 0.0) +                # (D_s/T)(n + T∂n/∂T) ∇^⟨x⟩T
         (t.fm_inertial  ? τn*n*ax  : 0.0) +                # τ_n n a^x
         (t.fm_nu_gradu  ? τn*ngux  : 0.0) +                # τ_n ν^m∇_m u^x
         nux*br                                             # ν^x (τ_n θ + (D_s/T) h′ DT)
    sy = (t.fm_gradT     ? pref*gTy : 0.0) +
         (t.fm_inertial  ? τn*n*ay  : 0.0) +
         (t.fm_nu_gradu  ? τn*nguy  : 0.0) +
         nuy*br
    return sx, sy
end
