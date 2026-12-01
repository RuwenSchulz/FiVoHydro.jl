# src/dissipation.jl: relaxation of the charge current, the bulk pressure and the shear stress

# --- charge diffusion coefficients: κ = (DsT/T) n in fm⁻², with DsT = kappa_coeff dimensionless ---
@inline diff_kappa(T, μ, n, model::IdealDiffViscModel) =
    model.kappa_coeff * safe_div(max(n, 0.0), T) / fmGeV

@inline function diff_dn_dT_at_fixed_alpha(T::Float64, α::Float64, model::IdealDiffViscModel;
                                           relstep::Float64=1e-4,
                                           absstep::Float64=1e-6)
    T0 = max(T, T_EOS_MIN)
    h  = max(relstep * T0, absstep)

    Tp = T0 + h
    μp = α * Tp
    _, np, _ = eos_Pne(Tp, μp, model.eos)

    if T0 - h <= T_EOS_MIN
        μ0 = α * T0
        _, n0, _ = eos_Pne(T0, μ0, model.eos)
        dndT = (np - n0) / h
    else
        Tm = T0 - h
        μm = α * Tm
        _, nm, _ = eos_Pne(Tm, μm, model.eos)
        dndT = (np - nm) / (Tp - Tm)
    end

    return isfinite(dndT) ? dndT : 0.0
end

# ∂n/∂α at fixed T, or 0.0 when it cannot be evaluated. The density-frame flux -κ (u^τ)² ∂_r α acts
# on n as a diffusion with
#     D_eff = κ (u^τ)² / (∂n/∂α),
# so the explicit step needs dt ≤ C dr²/D_eff. For a Boltzmann gas ∂n/∂α = n.
# It is evaluated as n ∂ln n/∂α, because the difference of n itself overflows at large α.
# A caller that gets 0.0 must not replace D_eff by κ (u^τ)², which allows an unstable step.
@inline function diff_dn_dalpha(T::Float64, α::Float64, model::IdealDiffViscModel;
                                h::Float64=1e-4)
    T0 = max(T, T_EOS_MIN)

    _, n0, _ = eos_Pne(T0, α * T0, model.eos)
    (isfinite(n0) && n0 > 0.0) || return 0.0

    _, np, _ = eos_Pne(T0, (α + h) * T0, model.eos)
    _, nm, _ = eos_Pne(T0, (α - h) * T0, model.eos)
    (isfinite(np) && isfinite(nm) && np > 0.0 && nm > 0.0) || return 0.0

    dlnn = (log(np) - log(nm)) / (2h)          # = 1 for n ∝ e^α
    dndα = n0 * dlnn

    return (isfinite(dndα) && dndα > 0.0) ? dndα : 0.0
end

@inline function _fluidum_single_hadron_normalization(T::Float64, α::Float64, eos::LatticeHRGEOS,
                                                      b2::Float64 = safe_besselkx(2, hq_mass(eos) / max(T, T_MIN)))
    Tm = max(T, T_MIN)
    m = hq_mass(eos)
    z = m / Tm
    ex = exp(clamp(α - z, -700.0, 700.0))
    return eos.g_hq * (Tm / (2π^2)) * m^2 * ex * b2 * fmGeV3
end

@inline function _diff_tauN_impl(Tm::Float64, α::Float64, eos::LatticeHRGEOS, DsT::Float64, tauD::Float64)
    m = hq_mass(eos)
    z = m / Tm
    z <= 0.0 && return 0.0

    b1 = safe_besselkx(1, z)
    b2 = safe_besselkx(2, z)
    b3 = b1 + 4.0 / z * b2
    b4 = b2 + 6.0 / z * b3
    b5 = b3 + 8.0 / z * b4
    ex = exp(clamp(α - z, -700.0, 700.0))

    # τ_n = D_s I_31/(T P_0) = D_s z K₃/K₂ is a ratio of equilibrium moments, so g_hq stands in
    # both `tauq` and `norm` and cancels.
    tauq = eos.g_hq * (DsT / (96.0 * π^2 * Tm^3)) * m^5 * ex * (2.0 * b1 - 3.0 * b3 + b5)
    norm = Tm >= T_MIN ? _fluidum_single_hadron_normalization(Tm, α, eos, b2) :
                         _fluidum_single_hadron_normalization(Tm, α, eos)
    abs(norm) <= TINY && return 0.0

    τn = tauq / norm * (fmGeV^2)
    if !isfinite(τn)
        return 0.0
    end
    return max(τn, 0.0) * tauD
end

@inline function _diff_tauN_impl(Tm::Float64, α::Float64, eos, DsT::Float64, tauD::Float64)
    m = hq_mass(eos)
    z = m / Tm
    z <= 0 && return 0.0

    # τ_n = D_s z K₃/K₂ with D_s = DsT/T. For z ≤ 50 it is evaluated through
    # 2K₁ - 3K₃ + K₅ = 48 K₃/z². For larger z that combination loses digits to cancellation, so
    # K₃/K₂ is used directly.
    if z > 50.0
        K2a = safe_besselkx(2, z)
        K3a = safe_besselkx(3, z)
        τ_GeVinv = abs(K2a) > TINY ? DsT * z * (K3a / K2a) / Tm : DsT * z / Tm
        return min((τ_GeVinv / fmGeV) * tauD, 1e20)
    end

    K1x = safe_besselkx(1, z)
    K2x = safe_besselkx(2, z)
    K3x = safe_besselkx(3, z)
    K5x = safe_besselkx(5, z)

    # guarded against K₂ = 0 and against overflow at large z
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

@inline function diff_tauN(T, μ, model::IdealDiffViscModel)
    Tm = posden(T)
    DsT  = model.kappa_coeff
    tauD = model.tauN_coeff
    α = μ / Tm
    return _diff_tauN_impl(Tm, α, model.eos, DsT, tauD)
end

@inline diff_deltaNN(T, μ, model::IdealDiffViscModel) = model.deltaN_factor * diff_tauN(T, μ, model)

@inline function eps_from_len(len::Float64, dr::Float64; c::Float64=0.10)
    len <= 0 && return 0.0
    ϵ = c * (len/dr)^2
    return clamp(ϵ, 0.0, 0.24)
end

# --- density frame ---
# With charge_mode = :density_frame there is no ν^r field. The primitive recovery solves n u^τ = J^τ,
# and diffusion enters as the parabolic flux
#     J^r_D = -κ (u^τ)² ∂_r α ,     κ = diff_kappa = DsT n / T ,
# with a centred two-point gradient of α. `work.Fh[iDtau, i]` holds τJ^r at the face between cells i
# and i+1.
function add_density_frame_charge_flux!(work::Work1D, grid, τ::Float64, model::IdealDiffViscModel)
    L = layout(model)
    ng = grid.nghost
    Ntot = length(work.alpha)
    i0 = ng + 1
    iL = Ntot - ng
    invdr = 1.0 / grid.dr
    @inbounds for i in i0:iL
        (work.ok[i] && work.ok[i+1]) || continue
        dαdr = (work.alpha[i+1] - work.alpha[i]) * invdr
        Tf  = 0.5 * (exp(work.yT[i]) + exp(work.yT[i+1]))
        μf  = 0.5 * (work.mu[i]      + work.mu[i+1])
        nf  = 0.5 * (work.n[i]       + work.n[i+1])
        uτf = 0.5 * (cosh(work.y[i]) + cosh(work.y[i+1]))
        κf  = diff_kappa(Tf, μf, nf, model)
        JrD = -κf * uτf^2 * dαdr
        work.Fh[L.iDtau, i] += τ * JrD
    end
    return nothing
end

# --- expansion scalar, gradients and smoothing ---

# Divergence of the 3-velocity, 1/τ + (1/r) ∂_r(r v), for the conservative advection sources.
function compute_theta!(work::Work1D, grid, τ)
    ng = grid.nghost
    Ntot = length(work.vC)
    fill!(work.theta, 0.0)
    fill!(work.vF, 0.0)

    @inbounds for i in 1:(Ntot-1)
        work.vF[i] = 0.5*(work.vC[i] + work.vC[i+1])
    end

    i0 = ng+1
    work.theta[i0] = safe_inv(τ) + 2*work.vF[i0]/grid.dr

    Threads.@threads for i in (i0+1):(Ntot-ng)
        rC  = posden(grid.rC[i])
        rRp = grid.rF[i+1]
        rRm = grid.rF[i]
        div = (rRp*work.vF[i] - rRm*work.vF[i-1]) / grid.dr
        work.theta[i] = safe_inv(τ) + div / rC
    end
    return nothing
end

# Expansion scalar of the relaxation equations without its ∂_τ u^τ part,
#     θ ≈ u^τ/τ + (1/r) ∂_r (r u^r) ,   u^r = sinh(y), u^τ = cosh(y).
# The face values of u^r are left in work.vF.
function compute_theta_u!(work::Work1D, grid, τ)
    ng = grid.nghost
    Ntot = length(work.y)
    fill!(work.theta, 0.0)
    fill!(work.vF, 0.0)

    @inbounds for i in 1:(Ntot-1)
        urL = sinh(work.y[i])
        urR = sinh(work.y[i+1])
        work.vF[i] = 0.5 * (urL + urR)
    end

    invτ = safe_inv(τ)
    i0 = ng + 1
    uτ0 = cosh(work.y[i0])
    work.theta[i0] = uτ0*invτ + 2*work.vF[i0]/grid.dr

    Threads.@threads for i in (i0+1):(Ntot-ng)
        uτ = cosh(work.y[i])
        rC  = posden(grid.rC[i])
        rRp = grid.rF[i+1]
        rRm = grid.rF[i]
        div = (rRp*work.vF[i] - rRm*work.vF[i-1]) / grid.dr
        work.theta[i] = uτ*invτ + div / rC
    end
    return nothing
end

# ∂_r u^r from the face values that compute_theta_u! leaves in work.vF
function compute_durdr!(work::Work1D, grid)
    ng = grid.nghost
    Ntot = length(work.y)
    fill!(work.dvdr, 0.0)
    i0 = ng+1
    work.dvdr[i0] = (work.vF[i0] - work.vF[i0-1]) / grid.dr
    Threads.@threads for i in (i0+1):(Ntot-ng)
        work.dvdr[i] = (work.vF[i] - work.vF[i-1]) / grid.dr
    end
    return nothing
end

function smooth_alpha!(work::Work1D, grid, eps::Float64)
    eps <= 0 && return nothing
    ng = grid.nghost
    Ntot = length(work.alpha)
    copyto!(work.alpha_tmp, work.alpha)

    i0 = ng+1
    iL = Ntot-ng
    @inbounds for i in (i0+1):(iL-1)
        work.alpha[i] = work.alpha_tmp[i] + eps*(work.alpha_tmp[i-1] - 2*work.alpha_tmp[i] + work.alpha_tmp[i+1])
    end
    work.alpha[i0] = work.alpha_tmp[i0]
    work.alpha[iL] = work.alpha_tmp[iL]
    return nothing
end

function compute_alpha_grad_fv!(work::Work1D, grid; limiter=minmod)
    compute_field_grad_fv!(work.alphaF, work.gradAlpha, work.alpha, grid; limiter=limiter)
end

function compute_field_grad_fv!(face::AbstractVector, grad::AbstractVector, field::AbstractVector, grid; limiter=minmod)
    ng = grid.nghost
    Ntot = length(field)
    Nf   = Ntot - 1
    fill!(face, 0.0)
    fill!(grad, 0.0)

    slope = grad
    fill!(slope, 0.0)

    @inbounds for i in (ng+2):(Ntot-ng-1)
        dL = field[i]   - field[i-1]
        dR = field[i+1] - field[i]
        slope[i] = limiter(dL, dR)
    end

    @inbounds for i in 1:Nf
        if i <= (ng+1) || i >= (Ntot-ng-1)
            face[i] = 0.5*(field[i] + field[i+1])
        else
            fL = field[i]   + 0.5*slope[i]
            fR = field[i+1] - 0.5*slope[i+1]
            face[i] = 0.5*(fL + fR)
        end
    end

    i0 = ng + 1
    grad[i0] = (face[i0] - face[i0-1]) / grid.dr
    Threads.@threads for i in (i0+1):(Ntot-ng)
        grad[i] = (face[i] - face[i-1]) / grid.dr
    end
    return nothing
end

function smooth_field_centered!(U, idx::Int, worktmp::Vector{Float64}, grid, eps::Float64)
    eps <= 0 && return nothing
    ng = grid.nghost
    Ntot = size(U,2)
    @inbounds for i in 1:Ntot
        worktmp[i] = U[idx,i]
    end
    i0 = ng+1
    iL = Ntot-ng
    @inbounds for i in (i0+1):(iL-1)
        U[idx,i] = worktmp[i] + eps*(worktmp[i-1] - 2*worktmp[i] + worktmp[i+1])
    end
    return nothing
end

# Smooths `v` with a Gaussian of width `len` (fm), by n = 2 (len/dr)² passes of the [1,2,1]/4 stencil.
# One pass multiplies a mode by cos²(k dr/2), so n passes have σ² = n dr²/2 = len² on any grid.
# At most 256 passes are made. Returns the number of passes.
function bandlimit_centered!(v::Vector{Float64}, tmp::Vector{Float64}, grid, len::Float64)
    len <= 0 && return 0
    ng = grid.nghost
    Ntot = length(v)
    npass = min(ceil(Int, 2 * (len/grid.dr)^2), 256)
    i0 = ng + 1
    iL = Ntot - ng
    iL - i0 < 2 && return 0
    @inbounds for _ in 1:npass
        copyto!(tmp, v)
        for i in (i0+1):(iL-1)
            v[i] = 0.25*tmp[i-1] + 0.5*tmp[i] + 0.25*tmp[i+1]
        end
    end
    return npass
end

# Grid-scale content ‖∇²v‖₂/‖v‖₂ over the cells hotter than `T_min`, with the [1,-2,1] stencil. A mode
# e^{ikr} gives 2(1 - cos(k dr)), which is 0 for a smooth field and 4 for a two-cell zig-zag. The front
# at the cold edge is always sharp and is left out.
function gridscale_ratio(v::Vector{Float64}, work, grid; T_min = 0.15)
    ng = grid.nghost
    Ntot = length(v)
    y_min = log(T_min)
    num = 0.0; den = 0.0
    @inbounds for i in (ng+2):(Ntot-ng-1)
        min(work.yT[i-1], work.yT[i], work.yT[i+1]) > y_min || continue
        d2 = v[i-1] - 2*v[i] + v[i+1]
        num += d2*d2
        den += v[i]*v[i]
    end
    den <= 0 && return 0.0
    return sqrt(num/den)
end

function smooth_n_for_clip!(work::Work1D, grid; eps::Float64=0.25)
    ng = grid.nghost
    Ntot = length(work.n)
    copyto!(work.n_tmp, work.n)

    i0 = ng+1
    iL = Ntot-ng
    @inbounds for i in (i0+1):(iL-1)
        work.n_tmp[i] = work.n[i] + eps*(work.n[i-1] - 2*work.n[i] + work.n[i+1])
    end
    work.n_tmp[i0] = work.n[i0]
    work.n_tmp[iL] = work.n[iL]
    return nothing
end

function axis_project_nur_tapered!(U::AbstractMatrix, grid::Grid1D, model::IdealDiffViscModel; nfit::Int=2)
    L = layout(model)
    (!L.hasNur) && return nothing

    ng = grid.nghost
    i0 = ng + 1
    iL = size(U,2) - ng
    nfit = clamp(nfit, 2, iL - i0 + 1)

    num = 0.0
    den = 0.0
    @inbounds for k in 0:(nfit-1)
        i = i0 + k
        r = grid.rC[i]
        ν_phys = phys_from_stored(U[L.iNur,i])
        num += r * ν_phys
        den += r * r
    end
    s = num / (den + TINY)

    @inbounds for k in 0:(nfit-1)
        i = i0 + k
        r = grid.rC[i]
        νfit_phys = s * r

        ξ = k / (nfit-1)
        w = cos(0.5*pi*ξ)^2

        νold_phys = phys_from_stored(U[L.iNur,i])
        νnew_phys = (1.0 - w) * νold_phys + w * νfit_phys
        U[L.iNur,i] = stored_from_phys(νnew_phys)
    end
    return nothing
end

# --- viscosities and relaxation times ---
@inline function visc_eta(T, μ, n, e, P, model::IdealDiffViscModel)
    th = local_thermo(T, μ, n, e, P, model.eos)
    return viscosity(T, th, model.shear)
end

@inline function visc_zeta(T, μ, n, e, P, model::IdealDiffViscModel)
    th = local_thermo(T, μ, n, e, P, model.eos)
    return bulk_viscosity(T, th, model.bulk)
end

@inline function visc_tauShear(T, μ, n, e, P, model::IdealDiffViscModel)
    th = local_thermo(T, μ, n, e, P, model.eos)
    return τ_shear(T, th, model.shear)
end

@inline function visc_tauPi(T, μ, n, e, P, model::IdealDiffViscModel)
    th = local_thermo(T, μ, n, e, P, model.eos)
    return τ_bulk(T, th, model.bulk)
end

@inline function visc_deltaPi(T, μ, n, e, P, model::IdealDiffViscModel)
    return model.deltaPi_factor * visc_tauPi(T, μ, n, e, P, model)
end

@inline function visc_deltaShear(T, μ, n, e, P, model::IdealDiffViscModel)
    return model.deltaShear_factor * visc_tauShear(T, μ, n, e, P, model)
end

@inline function _clip_shear_pair(pr::Float64, pe::Float64, pimax::Float64)
    pp = -(pr + pe)
    maxabs = max(abs(pr), abs(pe), abs(pp))
    if !(isfinite(pimax) && pimax > 0.0) || !isfinite(maxabs)
        return 0.0, 0.0, 0.0, true, Inf
    end
    if maxabs <= pimax
        return pr, pe, pp, false, maxabs / (pimax + TINY)
    end
    fac = pimax / (maxabs + TINY)
    pr_new = pr * fac
    pe_new = pe * fac
    pp_new = -(pr_new + pe_new)
    return pr_new, pe_new, pp_new, true, maxabs / (pimax + TINY)
end

# --- relaxation of ν^r, Π and π (backward Euler in the relaxed field) ---
# true computes ∂_τ u^r from the last Runge–Kutta stage instead of the previous step. The result is
# far too small; the option exists only to reproduce older results.
const HYDRO_LEGACY_DTAU_UR = Ref(false)

# Value of `gridscale_ratio` above which ∂_τ u^r counts as grid-scale. Smooth runs stay below 0.15 for
# Δr ≤ 0.1 fm. A run that rings at the amplitude of the signal reaches about 2.
const DTAU_UR_GRIDSCALE_Q = 0.5
const DTAU_UR_WARNED = Ref(false)

function relax_dissipative!(U, grid, τ, Δ, model::IdealDiffViscModel, work::Work1D;
                            diag::Union{Nothing,DiagCounters}=nothing)
    L = model.layout
    Ntot = size(U,2)

    # ∂_τ u^r = (u^r - u^r_prev)/Δ uses the rapidity of the previous step. At entry work.y holds the
    # last Runge–Kutta stage, which is already at τ+Δ, so y_prev is stored at the end of this routine.
    # It starts as NaN and the ∂_τ terms are dropped on the first step. alpha_prev works the same way
    # for ∂_τ α and is stored after the diffusion block.
    if HYDRO_LEGACY_DTAU_UR[]
        copyto!(work.y_prev, work.y)
    end

    if !( (model.enable_diff && L.hasNur) || 
          (model.enable_shear && (L.hasPiR || L.hasPiEta)) || 
          (model.enable_bulk  && L.hasPi) )
        return nothing
    end

    # Recover the primitives in every cell.
    Threads.@threads for i in 1:Ntot
        tid = Threads.threadid()
        wpr = model.primrec.work[tid]

        D   = safe_div(U[L.iDtau, i], τ)
        Sr  = U[L.iSr,i]
        E   = U[L.iE,i]

        nur_phys = (L.hasNur ? phys_from_stored(U[L.iNur,i]) : 0.0)
        Pi_phys  = (L.hasPi  ? phys_from_stored(U[L.iPi,i])  : 0.0)
        piR_phys = (L.hasPiR ? phys_from_stored(U[L.iPiR,i]) : 0.0)
        piEta_phys = (L.hasPiEta ? phys_from_stored(U[L.iPiEta,i]) : 0.0)

        yT0 = work.yT[i]
        φ0  = work.phi[i]
        y0  = work.y[i]

        T, μ, ur, n, e, P, ok = cons_to_prim_ideal_phi_diff_visc!(
            wpr, D, Sr, E, nur_phys, Pi_phys, piR_phys, piEta_phys, grid.rC[i], τ, model.eos;
            yT0=yT0, φ0=φ0, y0=y0, maxit=40
        )

        if ok
            T = max(T, T_MIN)
            work.yT[i]  = log(T)
            work.mu[i]  = μ
            work.phi[i] = (μ - hq_mass(model.eos)) / T
            work.y[i]   = asinh(ur)

            work.n[i]  = n
            work.P[i]  = P
            work.e[i]  = e
            work.ok[i] = true

            uτ = sqrt(1 + ur^2)
            work.vC[i]    = safe_div(ur, uτ)
            work.alpha[i] = μ / T
        else
            work.ok[i]    = false
            work.vC[i]    = 0.0
            work.alpha[i] = 0.0
            work.n[i]     = 0.0
            work.P[i]     = 0.0
            work.e[i]     = 0.0
            work.mu[i]    = 0.0
            work.yT[i]    = log(T_MIN)
            work.y[i]     = 0.0
            work.phi[i]   = 0.0
        end
    end

    ng = grid.nghost

    # Where the recovery failed, the dissipative fields are set to zero. Large stresses in
    # near-vacuum cells would otherwise limit the time step.
    Threads.@threads for i in (ng+1):(Ntot-ng)
        if !work.ok[i]
            if L.hasNur
                U[L.iNur, i] = stored_from_phys(0.0)
            end
            if L.hasPi
                U[L.iPi, i] = stored_from_phys(0.0)
            end
            if L.hasPiR
                U[L.iPiR, i] = stored_from_phys(0.0)
            end
            if L.hasPiEta
                U[L.iPiEta, i] = stored_from_phys(0.0)
            end
        end
    end

    # ∂_τ u^r by backward difference, smoothed with a Gaussian of width `dtau_u_smooth_len` (fm,
    # default 0 = no smoothing).
    #
    # ∂_τ u^r enters θ_full, and through it Π_NS = -ζ θ_full and the shear target. Π acts back on the
    # momentum equation, and a mode e^{ikr} of the linearised split scheme obeys
    #
    #     ∂_τ δu^r [ (e+P) − i k ζ v ] = −ik δP − ζ k² δu^r ,
    #
    # so the viscous damping is reduced by (e+P)²/[(e+P)² + k²ζ²v²] and short wavelengths can grow.
    # This is an instability of the operator split: it gets worse on finer grids and a smaller Δ does
    # not remove it. The onset depends on the background and on the numerical dissipation. For an O+O
    # medium it lies between dr = 0.026 fm and dr = 0.013 fm. θ_full varies on about 1 fm, so a width
    # of 0.1 fm removes the instability and changes T by about 1e-3. A solver that treats the ∂_τ u^r
    # coefficient implicitly, such as Fluidum, does not need the smoothing.
    #
    # `gridscale_ratio` tells whether ∂_τ u^r is dominated by the grid scale; a warning is given once.
    @inbounds for i in 1:Ntot
        yp = work.y_prev[i]
        work.durdtau[i] = (isfinite(yp) && work.ok[i]) ?
                          safe_div(sinh(work.y[i]) - sinh(yp), Δ) : 0.0
    end
    bandlimit_centered!(work.durdtau, work.durdtau_tmp, grid, model.dtau_u_smooth_len)
    if diag !== nothing
        q = maximum(abs, work.durdtau) > 1e-6 ? gridscale_ratio(work.durdtau, work, grid) : 0.0      # below 1e-6/fm it is round-off
        diag.dtau_ur_q_max = max(diag.dtau_ur_q_max, q)
        if q > DTAU_UR_GRIDSCALE_Q
            diag.dtau_ur_gridscale_steps += 1
            if !DTAU_UR_WARNED[]
                DTAU_UR_WARNED[] = true
                @warn """∂_τ u^r varies on the grid scale. The profile may ring, and a finer grid makes it worse. \
                         Set `dtau_u_smooth_len` (fm), or use a coarser grid (docs/regulators.md).""" τ=τ Δ=Δ q=q threshold=DTAU_UR_GRIDSCALE_Q dr=grid.dr dtau_u_smooth_len=model.dtau_u_smooth_len
            end
        end
    end

    # ---- diffusion ----
    if model.enable_diff && L.hasNur
        @inline function _soft_project_nur_phys(ν::Float64, n::Float64, uτ::Float64)
            νbound = max(n * uτ, 0.0)
            νbound <= 0.0 && return 0.0
            # Smooth bound |ν^r| <= n u^τ, for which the primitive recovery has a solution.
            return νbound * tanh(ν / (νbound + TINY))
        end

        epsα = clamp(model.alpha_filter_eps + eps_from_len(model.alpha_smooth_len, grid.dr), 0.0, 0.24)
        epsν = clamp(model.nur_filter_eps   + eps_from_len(model.nur_smooth_len,   grid.dr), 0.0, 0.24)

        # gradients of the field that drives ν_NS
        drive = model.diffusion_drive
        if drive === :alpha
            smooth_alpha!(work, grid, epsα)
            @inbounds for g in 1:ng
                il = ng + 1 - g
                ir = ng + g
                work.alpha[il] = work.alpha[ir]
            end
            compute_field_grad_fv!(work.alphaF, work.gradAlpha, work.alpha, grid; limiter=mc_limiter)
        elseif drive === :n
            # The thermodynamic force is the density gradient at fixed α = μ/T,
            #   (∂r n)|α = ∂r n - (∂n/∂T)|α ∂r T,
            # and ∂r n alone can have the opposite sign when the temperature gradient dominates.
            @inbounds for g in 1:ng
                il = ng + 1 - g
                ir = ng + g
                work.n[il] = work.n[ir]
            end
            compute_field_grad_fv!(work.alphaF, work.n_tmp, work.n, grid; limiter=mc_limiter)

            @inbounds for i in 1:Ntot
                work.alpha_tmp[i] = exp(work.yT[i])
            end
            @inbounds for g in 1:ng
                il = ng + 1 - g
                ir = ng + g
                work.alpha_tmp[il] = work.alpha_tmp[ir]
            end
            compute_field_grad_fv!(work.alphaF, work.gradAlpha, work.alpha_tmp, grid; limiter=mc_limiter)
        else
            throw(ArgumentError("Unknown diffusion_drive=$drive. Use :alpha or :n"))
        end

        compute_theta_u!(work, grid, τ)
        compute_durdr!(work, grid)

        @inbounds for i in 1:Ntot
            work.nur_tmp[i] = phys_from_stored(U[L.iNur,i])
        end

        Threads.@threads for i in (ng+1):(Ntot-ng)
            work.ok[i] || continue

            ur = sinh(work.y[i])
            uτ = sqrt(1 + ur^2)
            v  = safe_div(ur, uτ)

            θ  = work.theta[i]

            # expansion scalar with the ∂_τ u^τ part
            durdτ = work.durdtau[i]
            duτdτ = safe_div(ur, uτ) * durdτ
            θ_full = θ + duτdτ

            # Shear rate along l = (u^r, u^τ) for the λ_NN coupling,
            #   σ_ll = ∂_r u^r + v ∂_τ u^r − θ/3.
            durdr = work.dvdr[i]
            σr = durdr + v * durdτ - θ_full / 3

            # The projected derivative Δ^r{}_ν (u·∇) ν^ν with ν^τ = (u^r/u^τ) ν^r is
            #   (u·∇)ν^r - v ν^r (u·∇)y,
            # where y is the radial flow rapidity.
            Dy = safe_div(durdτ + ur * durdr, uτ)

            T  = exp(work.yT[i])
            μ  = work.mu[i]
            n  = work.n[i]
            α  = work.alpha[i]

            DsT = model.kappa_coeff
            κ = safe_div(DsT, T) * max(n, 0.0) / fmGeV
            D = safe_div(DsT, T) / fmGeV

            τn = diff_tauN(T, μ, model)
            δ  = model.deltaN_factor * τn
            λNN = model.lambda_NN_factor * τn

            # Navier–Stokes target
            #   :alpha   ν_NS = -κ ∇^⟨r⟩α = -κ [uτ² ∂rα + u^r u^τ ∂τα]
            #            On a cooling background ∂τα ~ m|Ṫ|/T² is of order 1/fm and contributes.
            #   :n       ν_NS = -D uτ² [∂r n - (∂n/∂T)|α ∂r T]
            νNS_raw = if !model.terms.nu_gradalpha
                0.0                        # no fugacity drive
            elseif drive === :alpha
                αp = work.alpha_prev[i]
                # no ∂τα on the first step, where alpha_prev is unset
                dαdτ = (isfinite(αp) && αp != 0.0) ? safe_div(α - αp, Δ) : 0.0
                -κ * ((uτ^2) * work.gradAlpha[i] + ur * uτ * dαdτ)
            else
                dn_dr = work.n_tmp[i]
                dT_dr = work.gradAlpha[i]
                dn_dT_alpha = diff_dn_dT_at_fixed_alpha(T, α, model)
                dn_corr = dn_dr - dn_dT_alpha * dT_dr
                -D * (uτ^2) * dn_corr
            end
            # The five pressure-gradient sources of the consistent first moment
            # (src/hq_consistent_firstmoment.jl). The function returns s as a left-hand-side term,
            # τ_n Δ Dν + ν + κ∇^⟨r⟩α + s = 0, so it is subtracted here. It is explicit in ν.
            # On the first step ∂_τT and ∂_τu^r are unknown and the sources are skipped: their
            # pressure-gradient and inertial parts cancel by the Euler equation only as a pair.
            # They need τ_n T/D_s = h, so build_model_1d refuses tauN_coeff ≠ 1.
            if model.consistent_fm && isfinite(work.T_prev[i]) && isfinite(work.y_prev[i])
                Tp = work.T_prev[i]
                dtT = (T - Tp) / Δ
                drT = (exp(work.yT[i+1]) - exp(work.yT[i-1])) / (2 * grid.dr)
                h_c, hp_c = hq_h_hprime(T, model.eos)
                s_c = hq_consistent_extras(τ, posden(grid.rC[i]), ur, T, dtT, drT, durdr, durdτ,
                                           n, hq_dn_dT(T, n, model.eos), work.nur_tmp[i],
                                           τn, D, h_c, hp_c; terms = model.terms)
                νNS_raw -= s_c
            end
            νNS_phys = model.do_soft_project_nur ? _soft_project_nur_phys(νNS_raw, n, uτ) : νNS_raw

            # τn[(u^τ∂τ + u^r∂r)ν^r - v ν^r (u·∇)y] + ν^r = ν_NS^r plus the linear couplings below.
            # ∂τ is backward Euler in ν, ∂r is upwind and explicit.
            νold = work.nur_tmp[i]

            dν_dr = 0.0
            if model.relax_advect_nur
                if ur >= 0.0
                    dν_dr = (νold - work.nur_tmp[i-1]) / grid.dr
                else
                    dν_dr = (work.nur_tmp[i+1] - νold) / grid.dr
                end
            end

            A = safe_div((τn * uτ), Δ)

            # linear terms +δ ν θ + λNN ν σ_ll and, from the projected derivative, -τn v (u·∇)y ν
            damp = δ * θ_full + λNN * σr - τn * v * Dy

            denom = A + 1 + damp
            denom = max(denom, 1e-12)
            νnew_phys = (A * νold - τn * ur * dν_dr + νNS_phys) / denom

            # Keep |ν| inside the bound so that (D,S,E,ν) remains solvable.
            if model.do_soft_project_nur
                νnew_phys = _soft_project_nur_phys(νnew_phys, n, uτ)
            end

            U[L.iNur,i] = stored_from_phys(νnew_phys)
        end

        if model.do_axis_project_nur
            axis_project_nur_tapered!(U, grid, model; nfit=model.axis_project_nfit)
        end

        smooth_field_centered!(U, L.iNur, work.nur_tmp, grid, epsν)

        # Apply the bound again after the axis projection and the smoothing.
        if model.do_soft_project_nur
            Threads.@threads for i in (ng+1):(Ntot-ng)
                work.ok[i] || continue
                ur = sinh(work.y[i])
                uτ = sqrt(1 + ur^2)
                νphys = phys_from_stored(U[L.iNur,i])
                νphys = _soft_project_nur_phys(νphys, work.n[i], uτ)
                U[L.iNur,i] = stored_from_phys(νphys)
            end
        end

        if model.nur_clip_factor > 0
            smooth_n_for_clip!(work, grid)
            Threads.@threads for i in (ng+1):(Ntot-ng)
                work.ok[i] || continue
                ur  = sinh(work.y[i])
                uτ  = sqrt(1 + ur^2)
                νmax = model.nur_clip_factor * max(work.n_tmp[i] * uτ, 0.0)

                νphys = phys_from_stored(U[L.iNur,i])
                νphys = clamp(νphys, -νmax, νmax)
                U[L.iNur,i] = stored_from_phys(νphys)
            end
        end

        # α (smoothed) and T of this step, for ∂τα and ∂τT of the next one
        copyto!(work.alpha_prev, work.alpha)
        if model.consistent_fm
            @inbounds for j in 1:Ntot
                work.T_prev[j] = exp(work.yT[j])
            end
        end
    end

    # ---- bulk + shear ----
    if (model.enable_shear && (L.hasPiR || L.hasPiEta)) || (model.enable_bulk && L.hasPi)
        epsV = clamp(model.visc_filter_eps + eps_from_len(model.visc_smooth_len, grid.dr), 0.0, 0.24)

        compute_theta_u!(work, grid, τ)
        compute_durdr!(work, grid)

        if L.hasPi
            @inbounds for i in 1:Ntot
                work.visc_tmp1[i] = phys_from_stored(U[L.iPi,i])
            end
        end
        if model.enable_shear
            # The mixed components (π^φ_φ, π^η_η) are evolved; the one along l = (u^r, u^τ) follows
            # from tracelessness.
            @inbounds for i in 1:Ntot
                pr = (L.hasPiR   ? phys_from_stored(U[L.iPiR,i])   : 0.0)
                pe = (L.hasPiEta ? phys_from_stored(U[L.iPiEta,i]) : 0.0)
                work.visc_tmp2[i] = -(pr + pe)  # π^φ_φ
                work.visc_tmp3[i] = pe          # π^η_η
            end
        end

        Threads.@threads for i in (ng+1):(Ntot-ng)
            work.ok[i] || continue

            dur  = work.dvdr[i]
            θ    = work.theta[i]
            invτ = safe_inv(τ)

            ur = sinh(work.y[i])
            uτ = sqrt(1 + ur^2)

            # `compute_theta_u!` leaves out ∂τ u^τ, which is added here by backward difference.
            durdτ = work.durdtau[i]
            duτdτ = safe_div(ur, uτ) * durdτ
            θ_full = θ + duτdτ

            T = exp(work.yT[i])
            μ = work.mu[i]
            n = work.n[i]
            e = work.e[i]
            P = work.P[i]

            cap = max(e + P, 0.0)
            if cap < 1e6 * E_FLOOR
                if L.hasPi
                    U[L.iPi,i] = stored_from_phys(0.0)
                end
                if L.hasPiR
                    U[L.iPiR,i] = stored_from_phys(0.0)
                end
                if L.hasPiEta
                    U[L.iPiEta,i] = stored_from_phys(0.0)
                end
                continue
            end

            if model.enable_shear
                η  = visc_eta(T, μ, n, e, P, model)
                τπ = visc_tauShear(T, μ, n, e, P, model)
                δπ = visc_deltaShear(T, μ, n, e, P, model)
            else
                η, τπ, δπ = 0.0, 1.0, 0.0
            end

            if model.enable_bulk
                ζ  = visc_zeta(T, μ, n, e, P, model)
                τΠ = visc_tauPi(T, μ, n, e, P, model)
            else
                 ζ, τΠ = 0.0, 1.0
            end

            ΠNS_phys = -ζ * θ_full

            δΠ = visc_deltaPi(T, μ, n, e, P, model)
            λΠπ = model.lambda_Pi_pi_factor * τΠ
            τππ = model.taupi_pi_factor * τπ
            λπΠ = model.lambda_pi_Pi_factor * τπ


            v = safe_div(ur, uτ)

            # upwind ∂_r Π
            dΠ_dr = 0.0
            if model.enable_bulk && L.hasPi
                Πold = work.visc_tmp1[i]
                if model.relax_advect_Pi
                    dΠ_dr = (ur >= 0.0) ? (Πold - work.visc_tmp1[i-1]) / grid.dr : (work.visc_tmp1[i+1] - Πold) / grid.dr
                end
            end

            if model.enable_bulk && L.hasPi
                Πold = work.visc_tmp1[i]
                A = safe_div((τΠ * uτ), Δ)

                # Bulk–shear coupling. DNMR's +λ_Ππ π^{μν}σ_μν (mostly-minus metric) reads, in the
                # mostly-plus convention π_NS = −2ησ used here,
                #     τ_Π DΠ + Π = −ζθ − δ_ΠΠ Πθ − λ_Ππ π:σ .
                # On Bjorken flow π:σ = −φ/τ with φ = −τ²π^{ηη}, which gives the +λ_Ππ φ/(τ τ_Π) of
                # Jaiswal–Ryblewski–Strickland (test/test_bjorken1d.jl).
                πσ = 0.0
                if model.enable_shear && λΠπ != 0.0
                    pr = (L.hasPiR   ? phys_from_stored(U[L.iPiR,i])   : 0.0)
                    pe = (L.hasPiEta ? phys_from_stored(U[L.iPiEta,i]) : 0.0)
                    pp = -(pr + pe)

                    rC = posden(grid.rC[i])
                    σr_loc = dur + v * durdτ - θ_full / 3
                    σφ_loc = ur / rC - θ_full / 3
                    ση_loc = uτ * invτ - θ_full / 3
                    πσ = pr * σr_loc + pp * σφ_loc + pe * ση_loc
                end

                denom = A + 1 + (δΠ * θ_full)
                denom = max(denom, 1e-12)
                Πnew_phys = (A * Πold - τΠ * ur * dΠ_dr + ΠNS_phys - (λΠπ * πσ)) / denom

                U[L.iPi,i] = stored_from_phys(Πnew_phys)
            end

            if model.enable_shear
                # τπ (u^τ ∂τ + u^r ∂r) π + π = π_NS plus couplings,
                # with ∂τ backward Euler in π and ∂r upwind and explicit.

                # mixed diagonal components
                pp_old = work.visc_tmp2[i]   # π^φ_φ
                pe_old = work.visc_tmp3[i]   # π^η_η

                rC = posden(grid.rC[i])

                # shear rates
                σφ = ur / rC - θ_full / 3
                ση = uτ * invτ - θ_full / 3

                pp_NS = -2η * σφ
                pe_NS = -2η * ση

                # upwind ∂_r π
                dpp_dr = 0.0
                dpe_dr = 0.0
                if model.relax_advect_pi
                    if ur >= 0.0
                        dpp_dr = (pp_old - work.visc_tmp2[i-1]) / grid.dr
                        dpe_dr = (pe_old - work.visc_tmp3[i-1]) / grid.dr
                    else
                        dpp_dr = (work.visc_tmp2[i+1] - pp_old) / grid.dr
                        dpe_dr = (work.visc_tmp3[i+1] - pe_old) / grid.dr
                    end
                end

                A = safe_div((τπ * uτ), Δ)

                Πphys = (model.enable_bulk && L.hasPi) ? phys_from_stored(U[L.iPi,i]) : 0.0

                # Second-order couplings. DNMR's −τ_ππ π^{⟨μ}_λσ^{ν⟩λ} + λ_πΠ Π σ^{μν} (mostly-minus)
                # reads here, with π_NS = −2ησ and for the channels i ∈ {φ, η},
                #     … = −2ησ − δ_ππ θ π − τ_ππ (π_i σ_i − π:σ/3) − λ_πΠ Π σ_i .
                # On Bjorken flow this gives
                #     dφ/dτ ⊃ −(τ_ππ/3) φ/(τ τ_π) + (2/3) λ_πΠ Π/(τ τ_π)
                # (Jaiswal–Ryblewski–Strickland; test/test_bjorken1d.jl). The τ_ππ π_iσ_i part is
                # implicit, the trace is explicit in the old state.
                πσ_old = 0.0
                if τππ != 0.0
                    σl = dur + v * durdτ - θ_full / 3
                    πσ_old = (-(pp_old + pe_old)) * σl + pp_old * σφ + pe_old * ση
                end
                denom_pp = A + 1 + δπ * θ_full + τππ * σφ
                denom_pe = A + 1 + δπ * θ_full + τππ * ση
                denom_pp = max(denom_pp, 1e-12)
                denom_pe = max(denom_pe, 1e-12)

                pp_new = (A * pp_old - τπ * ur * dpp_dr + pp_NS + τππ * πσ_old / 3 - λπΠ * Πphys * σφ) / denom_pp
                pe_new = (A * pe_old - τπ * ur * dpe_dr + pe_NS + τππ * πσ_old / 3 - λπΠ * Πphys * ση) / denom_pe
                pr_new = -(pp_new + pe_new)

                if L.hasPiR
                    U[L.iPiR,i] = stored_from_phys(pr_new)
                end
                if L.hasPiEta
                    U[L.iPiEta,i] = stored_from_phys(pe_new)
                end
            end
        end

        if epsV > 0
            if model.enable_bulk && L.hasPi
                smooth_field_centered!(U, L.iPi, work.visc_tmp1, grid, epsV)
            end
            if model.enable_shear && L.hasPiR
                smooth_field_centered!(U, L.iPiR, work.visc_tmp2, grid, epsV)
            end
            if model.enable_shear && L.hasPiEta
                smooth_field_centered!(U, L.iPiEta, work.visc_tmp3, grid, epsV)
            end
        end

        # Bound on Π and π relative to e+P. A factor of 0 means 0.5, a negative factor switches it off.
        if (model.enable_bulk && L.hasPi) || (model.enable_shear && (L.hasPiR || L.hasPiEta))
            Πfac = model.Pi_clip_factor
            πfac = model.pi_clip_factor
            do_Πclip = Πfac >= 0
            do_πclip = πfac >= 0

            Πfac = (Πfac == 0) ? 0.5 : Πfac
            πfac = (πfac == 0) ? 0.5 : πfac

            # With diagnostics the pass is serial, so that clipped cells can be counted and located.
            if diag !== nothing
                PiClip = 0
                PiClipMax = 0.0
                PiClipMaxI = 0
                piClip = 0
                piClipMax = 0.0
                piClipMaxI = 0

                @inbounds for i in (ng+1):(Ntot-ng)
                    work.ok[i] || continue
                    cap = max(work.P[i] + work.e[i], 0.0)
                    cap <= 0 && continue

                    if do_Πclip && model.enable_bulk && L.hasPi
                        Πmax = Πfac * cap
                        Πold = phys_from_stored(U[L.iPi,i])
                        Πnew = clamp(Πold, -Πmax, Πmax)
                        if Πnew != Πold
                            PiClip += 1
                            ratio = abs(Πold) / (Πmax + TINY)
                            if ratio > PiClipMax
                                PiClipMax = ratio
                                PiClipMaxI = i
                            end
                            U[L.iPi,i] = stored_from_phys(Πnew)
                        end
                    end

                    if do_πclip && model.enable_shear
                        pimax = πfac * cap
                        pr_old = (L.hasPiR ? phys_from_stored(U[L.iPiR,i]) : 0.0)
                        pe_old = (L.hasPiEta ? phys_from_stored(U[L.iPiEta,i]) : 0.0)
                        pr_new, pe_new, _, clipped, ratio = _clip_shear_pair(pr_old, pe_old, pimax)
                        if clipped
                            piClip += 1
                            if ratio > piClipMax
                                piClipMax = ratio
                                piClipMaxI = i
                            end
                            if L.hasPiR
                                U[L.iPiR,i] = stored_from_phys(pr_new)
                            end
                            if L.hasPiEta
                                U[L.iPiEta,i] = stored_from_phys(pe_new)
                            end
                        end
                    end
                end

                diag_add!(diag; PiClip=PiClip, PiClipMax=PiClipMax, PiClipMaxI=PiClipMaxI,
                                piClip=piClip, piClipMax=piClipMax, piClipMaxI=piClipMaxI)
            else
                Threads.@threads for i in (ng+1):(Ntot-ng)
                    work.ok[i] || continue
                    cap = max(work.P[i] + work.e[i], 0.0)
                    if do_Πclip && model.enable_bulk && L.hasPi
                        Πmax = Πfac * cap
                        Πphys = clamp(phys_from_stored(U[L.iPi,i]), -Πmax, Πmax)
                        U[L.iPi,i] = stored_from_phys(Πphys)
                    end
                    if do_πclip && model.enable_shear
                        pimax = πfac * cap
                        pr = (L.hasPiR ? phys_from_stored(U[L.iPiR,i]) : 0.0)
                        pe = (L.hasPiEta ? phys_from_stored(U[L.iPiEta,i]) : 0.0)
                        pr, pe, _, _, _ = _clip_shear_pair(pr, pe, pimax)
                        if L.hasPiR
                            U[L.iPiR,i] = stored_from_phys(pr)
                        end
                        if L.hasPiEta
                            U[L.iPiEta,i] = stored_from_phys(pe)
                        end
                    end
                end
            end
        end
    end

    # rapidity of this step, for ∂_τ u^r of the next one
    HYDRO_LEGACY_DTAU_UR[] || copyto!(work.y_prev, work.y)
    return nothing
end

