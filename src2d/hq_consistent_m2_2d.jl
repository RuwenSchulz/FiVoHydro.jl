# src2d/hq_consistent_m2_2d.jl — the consistent charm second moment in 2+1D.
#
# π_Q is carried as a tensor, because a general transverse flow has no parallel-transported triad
# that would reduce it to scalars as in 1-D. Boost invariance, orthogonality and tracelessness
# leave three independent components, stored like the medium shear (shear2d.jl):
#
#     pQxx, pQxy, pQyy   the transverse block π_Q^{ij}
#     pQeta              π_Q^η_η = τ² π_Q^{ηη}, redundant and restored from tracelessness
#     PiQ                the trace channel
#
# The τ-row follows from u_μ π_Q^{μν} = 0.
#
# The equations, with D = u^μ∇_μ and everything on the left-hand side:
#
#     τ_M Δ Dπ_Q^{μν} + π_Q^{μν} + 2 η_Q σ_(ν)^{μν}                                (i)
#       + τ_M [ ((5/3)θ + D ln C) π_Q^{μν} + 2(π_Q^{(μ}_λ σ^{ν)λ} − Δ^{μν} π_Q:σ/3)
#               + 2 Π_Q σ^{μν} + 2 π_Q^{λ⟨μ}ω_λ^{ν⟩} ]                             (iii)
#       + 2 η̄ σ^{μν}                                                                (ii)
#       + 2 λ_a a^{⟨μ}ν^{ν⟩} + (D_s/T) ν^{⟨μ}∇^{ν⟩}(Th)                             (iv)   = 0
#
#     τ_M DΠ_Q + Π_Q + ζ_Q θ_(ν)
#       + τ_M ((5/3)θ + D ln C) Π_Q + (2/3) τ_M π_Q:σ
#       + η̄ [ Dα + (A/B) D ln T + (5/3)θ ]
#       + (D_s A/3T) a·ν + (5 D_s/6T) ν·∇(Th)                                              = 0
#
# with η̄ = τ_n P₀/2 and ζ_Q = (5/3) η_Q. The vorticity term is off by default. Dα dominates the
# trace row, so the caller must pass the physical rate.
#
# The stored components are contravariant. Every contraction, trace and symmetrisation needs the
# metric, because lowering an index of a u-orthogonal tensor brings in its τ-row. The long
# expressions below were generated symbolically for that reason.
#
# The sector reads the medium and the current and feeds back into neither (c_M = 0). The switch
# is `IdealDiffVisc2DModel.consistent_m2`, default false, independent of `consistent_fm`.

"""
    hq_m2_coeffs_2d(T, n, τn, Ds, h, m) -> NamedTuple

The scalar coefficients of the second moment, the same closed forms as the 1-D `hq_m2_coeffs`:
`dlnC_dlnT`, `ηbar = τ_n n T/2`, `λa = D_s(m² + 6Th)/(2T)`, `Aco = m² + 5Th` and
`ABr = A/B = 5 + z K₂/K₃` with `z = m/T`.
"""
@inline function hq_m2_coeffs_2d(T::Float64, n::Float64, τn::Float64, Ds::Float64,
                                 h::Float64, m::Float64)
    Tm = max(T, T_MIN)
    z  = m / Tm
    K2 = SpecialFunctions.besselkx(2, z)
    K3 = SpecialFunctions.besselkx(3, z)
    K4 = SpecialFunctions.besselkx(4, z)
    K5 = K3 + 8 * K4 / z
    dlnC_dlnT = (abs(K4) > TINY && abs(K3) > TINY) ?
                z * ((K3 + K5) / (2 * K4) - (K2 + K4) / (2 * K3)) : 0.0
    ηbar = τn * n * Tm / 2
    λa   = Ds * (m^2 + 6 * Tm * h) / (2 * Tm)
    Aco  = m^2 + 5 * Tm * h
    ABr  = (abs(K3) > TINY) ? 5 + z * K2 / K3 : 5.0
    return (dlnC_dlnT = isfinite(dlnC_dlnT) ? dlnC_dlnT : 0.0,
            ηbar = ηbar, λa = λa, Aco = Aco,
            ABr = isfinite(ABr) ? ABr : 5.0)
end

"""
    sigma_nu_2d(uxv, uyv, uT, tau, nux, nuy,
                dtnx, dxnx, dynx, dtny, dxny, dyny,
                dtux, dxux, dyux, dtuy, dxuy, dyuy)
        -> (σxx, σxy, σyy, σeta)

`σ_(ν)^{ij}`, the transverse traceless symmetric gradient of the current,
`Δ^i_a Δ^j_b ∇^{(a}ν^{b)} − (1/3)Δ^{ij}(θ_ν − a·ν)` with `θ_ν = ∂_τν^τ + ∂_iν^i + ν^τ/τ`. The
expressions were generated symbolically in Cartesian Milne coordinates.

It is not the u-shear with u → ν. The projector acts on a τ-row with `ν^τ = (u·ν_⊥)/u^τ`, which
brings in gradients of u.

`uT` is u^τ, `dtnx` is ∂_τν^x, `dxux` is ∂_xu^x, and so on. `σeta` is the mixed component
τ²σ_(ν)^{ηη}, as `pQeta` is stored.
"""
@inline function sigma_nu_2d(uxv::Float64, uyv::Float64, uT::Float64, tau::Float64,
                             nux::Float64, nuy::Float64,
                             dtnx::Float64, dxnx::Float64, dynx::Float64,
                             dtny::Float64, dxny::Float64, dyny::Float64,
                             dtux::Float64, dxux::Float64, dyux::Float64,
                             dtuy::Float64, dxuy::Float64, dyuy::Float64)
    σxx = (tau*(1 + uxv^2 + uyv^2)*(2*dtnx*uxv^3 - dtny*uyv + 2*dxnx*uT - dyny*uT - uxv^2*(dtny*uyv - 2*dxnx*uT + dyny*uT) + uxv*(2*dtnx + 3*dtnx*uyv^2 + 3*dynx*uyv*uT)) + nuy*((-1 - dtux*tau*uxv - uxv^2 + 2*dtux*tau*uxv^3)*uyv^3 - 2*tau*uxv*(1 + uxv^2)^2*(dtuy*uxv + dxuy*uT) - tau*(-1 + 2*uxv^2)*uyv^2*(dtuy + dtuy*uxv^2 - dyux*uxv*uT) + (1 + uxv^2)*uyv*(-1 + 2*dtux*tau*uxv^3 + dyuy*tau*uT + uxv^2*(-1 + 2*dxux*tau*uT - 2*dyuy*tau*uT))) + nux*(uxv^5*(-1 + 2*dtuy*tau*uyv) + tau*uyv*(1 + uyv^2)*(dtux*uyv + dyux*uT) + 2*tau*uxv^4*(-dtux - dtux*uyv^2 + dxuy*uyv*uT) - 2*tau*uxv^2*(dtux + 2*dtux*uyv^2 + dtux*uyv^4 + (-dxuy + dyux)*uyv*uT + dyux*uyv^3*uT) - uxv*(1 + dtuy*tau*uyv^3 + 2*dxux*tau*uT + uyv^2*(1 + 2*dxux*tau*uT + dyuy*tau*uT)) + uxv^3*(2*dtuy*tau*uyv + 2*dtuy*tau*uyv^3 - 2*(1 + dxux*tau*uT) + uyv^2*(-1 - 2*dxux*tau*uT + 2*dyuy*tau*uT))))/(3*tau*(1 + uxv^2 + uyv^2)^(3/2))
    σxy = (tau*(1 + uxv^2 + uyv^2)*(3*dtny*uxv^3 + 3*dynx*(1 + uyv^2)*uT + 3*(dtnx*uyv*(1 + uyv^2) + dxny*uT) + uxv^2*(dtnx*uyv + 3*dxny*uT) + uxv*(3*dtny + dtny*uyv^2 + (dxnx + dyny)*uyv*uT)) - nuy*(4*dtuy*tau*uxv^5*uyv + 3*dxuy*tau*uyv*uT + 4*tau*uxv^4*uyv*(-(dtux*uyv) + dxuy*uT) - tau*uxv^2*uyv*(-7*dxuy*uT + 2*dtux*uyv*(3 + 2*uyv^2) + dyux*uT*(3 + 4*uyv^2)) + uxv^3*(10*dtuy*tau*uyv + 4*dtuy*tau*uyv^3 + 3*dyuy*tau*uT + uyv^2*(2 - 4*dxux*tau*uT + 4*dyuy*tau*uT)) + uxv*(6*dtuy*tau*uyv + 4*dtuy*tau*uyv^3 + 2*uyv^4 + 3*dyuy*tau*uT + uyv^2*(2 - 3*dxux*tau*uT + 4*dyuy*tau*uT))) + nux*(2*uxv^4*uyv*(-1 + 2*dtuy*tau*uyv) - 3*dxux*tau*uyv*(1 + uyv^2)*uT - 4*tau*uxv^3*uyv*(dtux + dtux*uyv^2 - dxuy*uyv*uT) + uxv^2*uyv*(-2 + 6*dtuy*tau*uyv + 4*dtuy*tau*uyv^3 - 4*dxux*tau*uT + 3*dyuy*tau*uT + uyv^2*(-2 - 4*dxux*tau*uT + 4*dyuy*tau*uT)) - tau*uxv*(dyux*uT*(3 + 7*uyv^2 + 4*uyv^4) + uyv*(6*dtux + 10*dtux*uyv^2 + 4*dtux*uyv^4 - 3*dxuy*uyv*uT))))/(6*tau*(1 + uxv^2 + uyv^2)^(3/2))
    σyy = (tau*(1 + uxv^2 + uyv^2)*(-(dtnx*uxv) + 2*dtny*uyv + 3*dtny*uxv^2*uyv - dtnx*uxv*uyv^2 + 2*dtny*uyv^3 + 3*dxny*uxv*uyv*uT - dxnx*(1 + uyv^2)*uT + 2*dyny*(1 + uyv^2)*uT) + nux*(uxv^3*(-1 - dtuy*tau*uyv - uyv^2 + 2*dtuy*tau*uyv^3) - 2*tau*uyv*(1 + uyv^2)^2*(dtux*uyv + dyux*uT) - tau*uxv^2*(-1 + 2*uyv^2)*(dtux + dtux*uyv^2 - dxuy*uyv*uT) + uxv*(1 + uyv^2)*(-1 + 2*dtuy*tau*uyv^3 + dxux*tau*uT + uyv^2*(-1 - 2*dxux*tau*uT + 2*dyuy*tau*uT))) + nuy*((-1 + 2*dtux*tau*uxv)*uyv^5 + tau*uxv*(1 + uxv^2)*(dtuy*uxv + dxuy*uT) + 2*tau*uyv^4*(-dtuy - dtuy*uxv^2 + dyux*uxv*uT) - 2*tau*uyv^2*(dtuy + 2*dtuy*uxv^2 + dtuy*uxv^4 + (dxuy - dyux)*uxv*uT + dxuy*uxv^3*uT) + uyv^3*(2*dtux*tau*uxv + 2*dtux*tau*uxv^3 + uxv^2*(-1 + 2*dxux*tau*uT - 2*dyuy*tau*uT) - 2*(1 + dyuy*tau*uT)) - uyv*(1 + dtux*tau*uxv^3 + 2*dyuy*tau*uT + uxv^2*(1 + dxux*tau*uT + 2*dyuy*tau*uT))))/(3*tau*(1 + uxv^2 + uyv^2)^(3/2))
    σeta = (-dxnx - dyny + ((dtux*uxv + dtuy*uyv)*(nux*uxv + nuy*uyv))/(1 + uxv^2 + uyv^2)^(3/2) - (dtux*nux + dtuy*nuy + dtnx*uxv + dtny*uyv)/uT + (2*(nux*uxv + nuy*uyv))/(tau*uT) + nux*(dxux*uxv + dyux*uyv + dtux*uT) + nuy*(dxuy*uxv + dyuy*uyv + dtuy*uT) - ((nux*uxv + nuy*uyv)*(dxux*uxv^2 + uxv*((dxuy + dyux)*uyv + dtux*uT) + uyv*(dyuy*uyv + dtuy*uT)))/(1 + uxv^2 + uyv^2))/3
    return (σxx, σxy, σyy, σeta)
end

"""
    pi_sigma_contractions_2d(ux, uy, pxx, pxy, pyy, peta, σxx, σxy, σyy, σeta)
        -> (πσ, c_xx, c_xy, c_yy)

For symmetric, traceless, u-orthogonal π and σ, stored as transverse blocks with the entries
π^η_η and σ^η_η:

    πσ   = π_{μν}σ^{μν}              both indices lowered with the metric
    c_ij = π^{(i}_λ σ^{j)λ}           symmetrised single contraction

The products of the stored components alone, `pxx σxx + 2 pxy σxy + …`, are wrong by O(u²). The
charm second moment uses this and so do the couplings τ_ππ and λ_Ππ of the medium, with
`π^{λ⟨i}σ^{j⟩}_λ = c_ij − Δ^{ij} πσ/3`.
"""
@inline function pi_sigma_contractions_2d(ux::Float64, uy::Float64,
                                          pxx::Float64, pxy::Float64, pyy::Float64, peta::Float64,
                                          σxx::Float64, σxy::Float64, σyy::Float64, σeta::Float64)
    πσ = (2*pxy*σxy + pyy*σyy + 2*pxy*σxy*ux^2 + 2*pyy*σyy*ux^2 + pyy*σyy*ux^4 - 2*pxy*σxx*ux*uy - 2*pyy*σxy*ux*uy - 2*pxy*σyy*ux*uy - 2*pyy*σxy*ux^3*uy - 2*pxy*σyy*ux^3*uy + 2*pxy*σxy*uy^2 + pyy*σxx*ux^2*uy^2 + 4*pxy*σxy*ux^2*uy^2 - 2*pxy*σxx*ux*uy^3 + pxx*σxx*(1 + uy^2)^2 + peta*σeta*(1 + ux^2 + uy^2)^2 + pxx*ux*uy*(σyy*ux*uy - 2*σxy*(1 + uy^2)))/(1 + ux^2 + uy^2)^2
    c_xx = pxx*σxx + pxy*σxy - ((pxx*ux + pxy*uy)*(σxx*ux + σxy*uy))/(1 + ux^2 + uy^2)
    c_yy = pxy*σxy + pyy*σyy - ((pxy*ux + pyy*uy)*(σxy*ux + σyy*uy))/(1 + ux^2 + uy^2)
    c_xy = (pyy*(σxy + σxy*ux^2 - σxx*ux*uy) + pxy*(σxx + σyy + σyy*ux^2 - 2*σxy*ux*uy + σxx*uy^2) + pxx*(σxy - σyy*ux*uy + σxy*uy^2))/(2*(1 + ux^2 + uy^2))
    return πσ, c_xx, c_xy, c_yy
end

"""
    rank1_traceless_2d(Ax, Ay, Bx, By, ux, uy, uτ) -> (qxx, qxy, qyy)

`A^{⟨i}B^{j⟩}`, the symmetric traceless transverse part, for two u-orthogonal vectors. Their
τ-components follow from orthogonality and enter the trace

    tr = [A^xB^x(1+u_y²) + A^yB^y(1+u_x²) − (A^xB^y + A^yB^x)u_xu_y] / (u^τ)².
"""
@inline function rank1_traceless_2d(Ax::Float64, Ay::Float64,
                                    Bx::Float64, By::Float64,
                                    ux::Float64, uy::Float64, uτ::Float64)
    u2 = uτ*uτ
    tr = (Ay*(By + By*ux^2 - Bx*ux*uy) + Ax*(Bx - By*ux*uy + Bx*uy^2)) / u2
    qxx = Ax*Bx - (1 + ux^2)*tr/3
    qyy = Ay*By - (1 + uy^2)*tr/3
    qxy = (Ay*Bx + Ax*By)/2 - (ux*uy)*tr/3
    return (qxx, qxy, qyy)
end

"""
    consistent_m2_source_2d(...) -> (dpxx, dpxy, dpyy, dPiQ, geo)

∂_τ of the transverse block and of the trace channel, `-S/(τ_M u^τ)` with `S` the left-hand side
without the time derivative, and the expansion coefficient `geo = τ_M((5/3)θ + D ln C)`. `pQeta`
is restored by `project_shear_traceless_2d` after the update. All gradients are arguments.
"""
@inline function consistent_m2_source_2d(ux::Float64, uy::Float64, uτ::Float64, τ::Float64,
                                         T::Float64, dxT::Float64, dyT::Float64, dtT::Float64,
                                         νx::Float64, νy::Float64,
                                         pxx::Float64, pxy::Float64, pyy::Float64,
                                         peta::Float64, PiQ::Float64,
                                         dtα::Float64, dxα::Float64, dyα::Float64,
                                         θν::Float64, aνx::Float64, aνy::Float64,
                                         dtνx::Float64, dtνy::Float64,
                                         dxνx::Float64, dxνy::Float64,
                                         dyνx::Float64, dyνy::Float64,
                                         θ::Float64, ax::Float64, ay::Float64,
                                         dtux::Float64, dtuy::Float64,
                                         dxux::Float64, dxuy::Float64,
                                         dyux::Float64, dyuy::Float64,
                                         n::Float64, τn::Float64, Ds::Float64,
                                         h::Float64, hp::Float64,
                                         τM::Float64, ηM::Float64, m::Float64;
                                         terms::Terms2D = Terms2D(),
                                         cf = hq_m2_coeffs_2d(max(T, T_MIN), n, τn, Ds, h, m))
    Tm = max(T, T_MIN)
    (τM > 0.0) || return (0.0, 0.0, 0.0, 0.0, 0.0)
    t = terms

    ηQ = ηM
    ζQ = (5.0 / 3.0) * ηQ

    # σ^{μν} of the medium: ns_shear_target_2d returns -2ησ, so η = -1/2 gives σ.
    σxx, σxy, σyy, σeta = ns_shear_target_2d(ux, uy, uτ, τ, θ, ax, ay,
                                             dxux, dxuy, dyux, dyuy, -0.5)

    # a·ν = a_μ ν^μ with the τ-components from orthogonality, and the shear of the current.
    aνdot = ax*νx + ay*νy - ((ax*ux + ay*uy)*(νx*ux + νy*uy))/(uτ*uτ)
    sνxx, sνxy, sνyy, _ = sigma_nu_2d(ux, uy, uτ, τ, νx, νy,
                                      dtνx, dxνx, dyνx, dtνy, dxνy, dyνy,
                                      dtux, dxux, dyux, dtuy, dxuy, dyuy)

    # scalars of both channels
    DT   = uτ*dtT + ux*dxT + uy*dyT
    DlnT = DT / Tm
    DlnC = cf.dlnC_dlnT * DlnT
    Dα   = uτ*dtα + ux*dxα + uy*dyα
    geo  = t.m2_expansion ? τM * ((5.0/3.0)*θ + DlnC) : 0.0     # class (iii) expansion

    # π:σ and π_Q^{(i}_λ σ^{j)λ}, with the metric
    πσ, c_xx, c_xy, c_yy = pi_sigma_contractions_2d(ux, uy, pxx, pxy, pyy, peta, σxx, σxy, σyy, σeta)

    # (iv): 2 λ_a a^{⟨i}ν^{j⟩} + (D_s/T) ν^{⟨i}∇^{j⟩}(Th)
    gTx = (h + Tm*hp) * (dxT + ux*DT)          # ∇^{⟨x⟩}(Th)
    gTy = (h + Tm*hp) * (dyT + uy*DT)
    qa_xx, qa_xy, qa_yy = rank1_traceless_2d(ax, ay, νx, νy, ux, uy, uτ)
    qg_xx, qg_xy, qg_yy = rank1_traceless_2d(νx, νy, gTx, gTy, ux, uy, uτ)
    ia = t.m2_accel_nu;  ig = t.m2_nu_gradTh
    q_xx = (ia ? 2*cf.λa*qa_xx : 0.0) + (ig ? (Ds/Tm)*qg_xx : 0.0)
    q_yy = (ia ? 2*cf.λa*qa_yy : 0.0) + (ig ? (Ds/Tm)*qg_yy : 0.0)
    q_xy = (ia ? 2*cf.λa*qa_xy : 0.0) + (ig ? (Ds/Tm)*qg_xy : 0.0)

    # The traceless sources, one term per line with its `Terms2D` switch.
    i1 = t.m2_nu_gradient; i2 = t.m2_bg_gradu; i3 = t.m2_pi_sigma; i4 = t.m2_PiQ_sigma
    sxx = pxx +                                                   # relaxation
          (i1 ? 2*ηQ*sνxx : 0.0) +                                # (i)   2η_Q σ_(ν)
          geo*pxx +                                               # (iii) expansion
          (i3 ? 2*τM*(c_xx - (1 + ux*ux)*πσ/3) : 0.0) +           # (iii) 2τ_M π_Q^{λ⟨μ}σ^{ν⟩}_λ
          (i4 ? 2*τM*PiQ*σxx : 0.0) +                             # (iii) 2τ_M Π_Q σ
          (i2 ? 2*cf.ηbar*σxx : 0.0) +                            # (ii)  2η̄ σ
          q_xx                                                    # (iv)
    syy = pyy +
          (i1 ? 2*ηQ*sνyy : 0.0) +
          geo*pyy +
          (i3 ? 2*τM*(c_yy - (1 + uy*uy)*πσ/3) : 0.0) +
          (i4 ? 2*τM*PiQ*σyy : 0.0) +
          (i2 ? 2*cf.ηbar*σyy : 0.0) +
          q_yy
    sxy = pxy +
          (i1 ? 2*ηQ*sνxy : 0.0) +
          geo*pxy +
          (i3 ? 2*τM*(c_xy - (ux*uy)*πσ/3) : 0.0) +
          (i4 ? 2*τM*PiQ*σxy : 0.0) +
          (i2 ? 2*cf.ηbar*σxy : 0.0) +
          q_xy

    # (iii) vorticity coupling 2τ_M π_Q^{λ⟨μ}ω_λ^{ν⟩}, off by default
    if t.m2_vorticity
        wxx, wxy, wyy = vorticity_coupling_2d(ux, uy, uτ, τ, pxx, pxy, pyy, peta,
                                              ax, ay, dtux, dtuy, dxux, dxuy, dyux, dyuy)
        sxx += τM*wxx; sxy += τM*wxy; syy += τM*wyy
    end

    # The projector on the comoving derivative, Δ^{ij}_{αβ} Dπ^{αβ} = Dπ^{ij} − u^i c^j − u^j c^i
    # with c^j = π^{jβ} a_β, as for the medium shear (dissipation2d.jl). Zero where u^i = 0.
    if t.m2_projector
        aτ = (ux*ax + uy*ay)/uτ                                   # u·a = 0
        Πq = shear_tensor_contravariant_2d(ux, uy, uτ, τ, pxx, pxy, pyy, peta)
        cx = -Πq.tx*aτ + Πq.xx*ax + Πq.xy*ay                      # c^x = π^{xβ} a_β
        cy = -Πq.ty*aτ + Πq.xy*ax + Πq.yy*ay                      # c^y = π^{yβ} a_β
        sxx -= τM*(2*ux*cx)
        sxy -= τM*(ux*cy + uy*cx)
        syy -= τM*(2*uy*cy)
    end

    # the trace channel
    sB = PiQ +                                                    # relaxation
         (i1 ? ζQ*θν : 0.0) +                                     # (i)   ζ_Q θ_(ν)
         geo*PiQ +                                                # (iii) expansion
         (i3 ? (2.0/3.0)*τM*πσ : 0.0) +                           # (iii) (2/3) τ_M π_Q:σ
         cf.ηbar*((t.m2_bg_DlnT ? cf.ABr*DlnT : 0.0) +            # (ii)  η̄ (A/B) D ln T
                  (i2 ? (5.0/3.0)*θ : 0.0)) +                     # (ii)  (5/3) η̄ θ
         (ia ? (Ds*cf.Aco/(3*Tm))*aνdot : 0.0) +                  # (iv)  (D_s A/3T) a·ν
         (ig ? (5.0/6.0)*(Ds/Tm)*(νx*gTx + νy*gTy - ((νx*ux + νy*uy)*(gTx*ux + gTy*uy))/(uτ*uτ)) : 0.0) +
                                                                  # (iv)  (5D_s/6T) ν·∇(Th)
         (t.m2_bg_Dalpha ? cf.ηbar*Dα : 0.0)                      # (ii)  η̄ Dα

    # Solve τ_M u^τ ∂_τ X + S = 0. Each channel is affine in its own field. The coefficient is
    # not (1 + geo), because the σ coupling is linear in π as well, and
    # `relax_charm_m2_cell_2d!` takes it from one extra evaluation per channel.
    den = τM * uτ
    return (-sxx/den, -sxy/den, -syy/den, -sB/den, geo)
end

"""
    vorticity_coupling_2d(ux, uy, uτ, τ, pxx, pxy, pyy, peta,
                          ax, ay, dtux, dtuy, dxux, dxuy, dyux, dyuy) -> (Xxx, Xxy, Xyy)

The transverse block of `2 π^{λ⟨μ} ω_λ^{ν⟩}` for a traceless u-orthogonal `π`. Multiply by `τ_M`
(`τ_π` for the medium) and add it to the left-hand-side source.

    ω^{αν} = ½(∇⊥^α u^ν − ∇⊥^ν u^α),   ∇⊥^α u^ν = g^{αα} ∂_α u^ν + u^α a^ν
    2 π^{λ⟨μ} ω_λ^{ν⟩} = (π g ω) + (π g ω)ᵀ,     (π g ω)^{μν} = π^{μλ} g_{λλ} ω^{λν}

The derivative index of ω comes first, as in DNMR. Every η-component of ω vanishes by boost
invariance. The result is symmetric, traceless and u-orthogonal without a projection, and it
vanishes for a radial flow.
"""
@inline function vorticity_coupling_2d(ux::Float64, uy::Float64, uτ::Float64, τ::Float64,
                                       pxx::Float64, pxy::Float64, pyy::Float64, peta::Float64,
                                       ax::Float64, ay::Float64,
                                       dtux::Float64, dtuy::Float64,
                                       dxux::Float64, dxuy::Float64,
                                       dyux::Float64, dyuy::Float64)
    invuτ = safe_inv(uτ)
    aτ = (ux*ax + uy*ay) * invuτ                                  # u·a = 0
    # ∂_i u^τ from u^τ = √(1 + u_⊥²)
    dxuτ = (ux*dxux + uy*dxuy) * invuτ
    dyuτ = (ux*dyux + uy*dyuy) * invuτ
    # A^{αν} = ∇⊥^α u^ν on the mixed pairs; g^{ττ} = −1 flips the ∂_τ row
    Aτx = -dtux + uτ*ax;   Axτ = dxuτ + ux*aτ
    Aτy = -dtuy + uτ*ay;   Ayτ = dyuτ + uy*aτ
    Axy =  dxuy + ux*ay;   Ayx = dyux + uy*ax
    ωτx = 0.5*(Aτx - Axτ)
    ωτy = 0.5*(Aτy - Ayτ)
    ωxy = 0.5*(Axy - Ayx)
    # π^{τi} from orthogonality (shear2d.jl); π^{ττ} does not enter the ij block
    Π = shear_tensor_contravariant_2d(ux, uy, uτ, τ, pxx, pxy, pyy, peta)
    # (π g ω)^{iν} = −π^{iτ} ω^{τν} + π^{ix} ω^{xν} + π^{iy} ω^{yν},  ω^{ii} = 0
    Mxx = -Π.tx*ωτx               - Π.xy*ωxy
    Mxy = -Π.tx*ωτy + Π.xx*ωxy
    Myx = -Π.ty*ωτx               - Π.yy*ωxy
    Myy = -Π.ty*ωτy + Π.xy*ωxy
    return (2*Mxx, Mxy + Myx, 2*Myy)
end
