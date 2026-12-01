# src2d/primrec2d.jl — 2+1D primitive recovery.
#
# Newton solve for x = (yT = log T, φ = (μ-m)/T, u^x, u^y):
#
#     F1 = n u^τ + (u^xν^x + u^yν^y)/u^τ           - D      (charge)
#     F2 = w_eff u^τ u^x + π^{τx}                  - S^x    (x-momentum)
#     F3 = w_eff u^τ u^y + π^{τy}                  - S^y    (y-momentum)
#     F4 = w_eff (u^τ)²  - P - Π + π^{ττ}          - E      (energy)
#
# with w_eff = e + P + Π, u^τ = sqrt(1 + (u^x)² + (u^y)²) and the τ-row of π from orthogonality
# (shear2d.jl). With π^{xy} ≠ 0 the momentum is not parallel to the flow, so both components of
# u are unknowns. A rapidity and an angle would be singular at u = 0. The components are not,
# and |v| = |u|/u^τ < 1 holds for any finite (u^x, u^y).

# ---- dense solver: Gaussian elimination with partial pivoting, n ≤ 4, no allocation ----

# ------------------------------------------------------------------------------
# Small dense solver: Gaussian elimination with partial pivoting, N ≤ 4.
# Mirrors src/utils.jl:solve3x3_gauss! (scale-aware pivot tolerance, no allocation).
# ------------------------------------------------------------------------------
@inline function solve_gauss_n!(δ::Vector{Float64}, J::Matrix{Float64},
                                F::Vector{Float64}, A::Matrix{Float64}, n::Int)
    @inbounds begin
        for r in 1:n
            for c in 1:n
                A[r,c] = J[r,c]
            end
            A[r,n+1] = -F[r]
        end

        smax = 0.0
        for r in 1:n, c in 1:n
            smax = max(smax, abs(A[r,c]))
        end
        (!isfinite(smax) || smax == 0.0) && return false
        pivtol = 1e-15 * smax

        for k in 1:n
            p = k
            amax = abs(A[k,k])
            for r in (k+1):n
                if abs(A[r,k]) > amax
                    amax = abs(A[r,k]); p = r
                end
            end
            amax < pivtol && return false
            if p != k
                for c in k:(n+1)
                    A[k,c], A[p,c] = A[p,c], A[k,c]
                end
            end
            invp = 1.0 / A[k,k]
            for r in (k+1):n
                f = A[r,k] * invp
                f == 0.0 && continue
                for c in k:(n+1)
                    A[r,c] -= f * A[k,c]
                end
            end
        end

        for r in n:-1:1
            s = A[r,n+1]
            for c in (r+1):n
                s -= A[r,c] * δ[c]
            end
            δ[r] = s / A[r,r]
        end

        for r in 1:n
            isfinite(δ[r]) || return false
        end
    end
    return true
end

# ---- the equation of state of the 2-D solver ----
#
# `eos_Pne_2d` is used wherever the charge density is needed. For `LatticeHRGEOS` it differs
# from `eos_Pne` (src/eos.jl) in two ways, both for speed.
#  1. K₂(m/T) comes from `safe_besselk2x_2d`. P and e are bit-identical to `eos_Pne` and n agrees
#     to about 1e-15.
#  2. Inside one Newton solve the T-only part (P_light, e_light, K₂) is memoised on the exact T
#     (`EOSCache2D`). 6 of the 8 evaluations of the finite-difference Jacobian keep T. The cache
#     is reset at the start of every solve, so it serves one cell and one EOS.
# The arithmetic below repeats src/eos.jl, and test_primrec2d.jl compares the two.
mutable struct EOSCache2D
    T::Vector{Float64}       # keys; NaN marks an empty slot and never matches
    Pl::Vector{Float64}      # light-sector pressure at T
    el::Vector{Float64}      # light-sector energy density at T
    K2::Vector{Float64}      # eˣ K₂(x), x = m/T
    next::Int                # round-robin slot
end
EOSCache2D() = EOSCache2D(fill(NaN, 4), zeros(4), zeros(4), zeros(4), 1)

@inline function reset_eos_cache_2d!(c::EOSCache2D)
    @inbounds for j in 1:4
        c.T[j] = NaN
    end
    c.next = 1
    return c
end

# The charm density of `eos_Pne(::Float64, ::Float64, ::LatticeHRGEOS)` from the T-only pieces.
# Change it together with src/eos.jl.
@inline function _lhrg_assemble_2d(T::Float64, μ::Float64, eos::LatticeHRGEOS,
                                   x::Float64, Pl::Float64, el::Float64, K2x::Float64)
    if !(isfinite(x)) || x <= 0.0
        return Pl, 0.0, el
    end
    m = hq_mass(eos)
    g = eos.g_hq
    A   = eos.canon_factor*g * m^2 / (2π^2)
    z   = (μ - m) / T
    z   = clamp(z, -700.0, 700.0)
    Efac = exp(z)
    n_hq = A * T   * Efac * K2x
    P_hq = 0.0                      # zero in src/eos.jl as well
    e_hq = 0.0
    if eos.hq_times_fmGeV3
        n_hq *= fmGeV3
        P_hq *= fmGeV3
        e_hq *= fmGeV3
    end
    return Pl + P_hq, n_hq, el + e_hq
end

@inline _lhrg_x_2d(T::Float64, eos::LatticeHRGEOS) = min(hq_mass(eos) / T, 10^5)
@inline _lhrg_K2_2d(x::Float64) = (!(isfinite(x)) || x <= 0.0) ? 0.0 : safe_besselk2x_2d(x)

"""
    eos_Pne_2d(T, μ, eos)        -> (P, n, e)
    eos_Pne_2d(T, μ, eos, cache) -> (P, n, e)

Pressure, charge density and energy density: `eos_Pne` with the fast K₂ for `LatticeHRGEOS`,
and with the T-only part memoised when a `cache` is given. Both forms return identical bits.
Any other EOS goes to `eos_Pne`.
"""
@inline eos_Pne_2d(T::Float64, μ::Float64, eos) = eos_Pne(T, μ, eos)
@inline eos_Pne_2d(T::Float64, μ::Float64, eos, ::EOSCache2D) = eos_Pne(T, μ, eos)

@inline function eos_Pne_2d(T::Float64, μ::Float64, eos::LatticeHRGEOS)
    T  = max(T, T_MIN)
    Pl = light_P(T, eos)
    el = -Pl + T*light_dP_dT(T, eos)          # = light_e(T, eos) without a second light_P
    x  = _lhrg_x_2d(T, eos)
    return _lhrg_assemble_2d(T, μ, eos, x, Pl, el, _lhrg_K2_2d(x))
end

@inline function eos_Pne_2d(T::Float64, μ::Float64, eos::LatticeHRGEOS, c::EOSCache2D)
    T = max(T, T_MIN)
    k = 0
    @inbounds for j in 1:4
        if c.T[j] == T
            k = j; break
        end
    end
    x = _lhrg_x_2d(T, eos)
    @inbounds if k == 0
        k = c.next
        c.next = (k == 4) ? 1 : k + 1
        Pl = light_P(T, eos)
        c.T[k]  = T
        c.Pl[k] = Pl
        c.el[k] = -Pl + T*light_dP_dT(T, eos)
        c.K2[k] = _lhrg_K2_2d(x)
    end
    @inbounds return _lhrg_assemble_2d(T, μ, eos, x, c.Pl[k], c.el[k], c.K2[k])
end

"""
    eos_Pe_2d(T, μ, eos) -> (P, e)

Pressure and energy density of `eos_Pne(T, μ, eos)`, bit for bit, without the charge density.
For `LatticeHRGEOS` this needs no Bessel function, because the charm sector contributes zero
to P and e there. The Newton seed bisects e(T) with it.
"""
@inline function eos_Pe_2d(T::Float64, μ::Float64, eos)
    P, _, e = eos_Pne(T, μ, eos)
    return P, e
end

@inline function eos_Pe_2d(T::Float64, μ::Float64, eos::LatticeHRGEOS)
    # Same P and e as `eos_Pne(::Float64, ::Float64, ::LatticeHRGEOS)`.
    T = max(T, T_MIN)
    Pl = light_P(T, eos)
    el = -Pl + T*light_dP_dT(T, eos)      # = light_e(T, eos) without a second light_P
    x = hq_mass(eos) / T
    x = min(x, 10^5)
    if !(isfinite(x)) || x <= 0.0
        return Pl, el
    end
    P_hq = 0.0
    e_hq = 0.0
    if eos.hq_times_fmGeV3
        P_hq *= fmGeV3
        e_hq *= fmGeV3
    end
    return Pl + P_hq, el + e_hq
end

# ---- per-thread scratch ----
mutable struct PrimRecWork2D
    x::Vector{Float64}
    F::Vector{Float64}
    Fp::Vector{Float64}
    Fm::Vector{Float64}
    J::Matrix{Float64}
    A::Matrix{Float64}
    δ::Vector{Float64}

    last_reason::PrimRecReason
    last_iters::Int
    last_resnorm::Float64
    last_rows::Vector{Float64}      # per-row scaled residual at exit (diagnosis)
    eosc::EOSCache2D                # EOS memo, reset at the start of every Newton solve
end

PrimRecWork2D() = PrimRecWork2D(zeros(4), zeros(4), zeros(4), zeros(4),
                                zeros(4,4), zeros(4,5), zeros(4),
                                PRR_UNSET, 0, NaN, zeros(4), EOSCache2D())

mutable struct IdealPrimRec2D
    work::Vector{PrimRecWork2D}
end
# maxthreadid(), because threadid() can exceed nthreads(:default) when there is an interactive
# thread pool.
IdealPrimRec2D(nthreads::Int = Threads.maxthreadid()) =
    IdealPrimRec2D([PrimRecWork2D() for _ in 1:nthreads])

const U_CAP_2D = 1.0e4      # bound on |u^i|

# Without a μ-dependence of the EOS, F1 cannot constrain φ and the 4×4 system is singular. Then φ
# is dropped and a 3×3 system is solved.
@inline eos_has_charge_2d(eos) = true
@inline eos_has_charge_2d(eos::ConformalHQEOS) = (eos.g_hq > 0.0)
@inline eos_has_charge_2d(eos::RunningConformalHQEOS) = (eos.g_hq > 0.0)
@inline eos_has_charge_2d(::TabulatedHQEOS) = true

# ---- Newton seed from the conserved variables ----
#
# Normally the previous step gives the guess. MOOD repair, face states and a cold start have
# none, and from a fixed seed (u = 0) the Newton stalls on fast cells. The seed uses the ideal
# relations, which invert in closed form at given P,
#     M = sqrt(Sx² + Sy²),   v = M/(E + P),   e = (E + P)(1 - v²) - P,
# and inverts e(T) at fixed φ. Shear and bulk are ignored in the seed.

"""Invert `e(T; φ)` for log T by bisection on log T. e is monotone in T."""
@inline function _invert_e_for_T(e_target::Float64, φ::Float64, eos)
    lo = log(T_MIN); hi = log(T_SOLVE_MAX)
    e_target <= 0.0 && return lo
    @inbounds for _ in 1:60
        mid = 0.5*(lo + hi)
        Tm  = exp(mid)
        _, em = eos_Pe_2d(Tm, hq_mass(eos) + Tm*φ, eos)      # no Bessel function
        if !isfinite(em) || em > e_target
            hi = mid
        else
            lo = mid
        end
    end
    return 0.5*(lo + hi)
end

"""
    seed_from_conserved_2d(E, Sx, Sy, φ, eos) -> (yT, ux, uy)

Fixed-point seed for the Newton. Three passes are enough, because the map `P -> v -> e -> T -> P`
contracts strongly for `0 < dP/de < 1`.
"""
function seed_from_conserved_2d(E::Float64, Sx::Float64, Sy::Float64, φ::Float64, eos)
    M = sqrt(Sx*Sx + Sy*Sy)
    (!isfinite(E) || E <= 0.0) && return (log(max(0.15, T_MIN)), 0.0, 0.0)

    P  = E/3          # conformal first guess
    yT = log(max(0.15, T_MIN))
    v  = 0.0
    @inbounds for _ in 1:3
        denom = E + P
        v = denom > TINY ? min(M/denom, 0.999999) : 0.0
        e = denom*(1 - v*v) - P
        e <= 0.0 && (e = max(E, TINY))
        yT = _invert_e_for_T(e, φ, eos)
        T  = exp(yT)
        Pn, _ = eos_Pe_2d(T, hq_mass(eos) + T*φ, eos)
        isfinite(Pn) || break
        P = Pn
    end

    γ  = 1/sqrt(max(1 - v*v, 1e-16))
    us = γ*v                      # |u| = γ|v|
    ux = M > TINY ? us*Sx/M : 0.0
    uy = M > TINY ? us*Sy/M : 0.0
    return (yT, clamp(ux, -U_CAP_2D, U_CAP_2D), clamp(uy, -U_CAP_2D, U_CAP_2D))
end

# ---- residual ----
"""
    evalF_2d!(F, x, D, Sx, Sy, E, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos; ncharge)

Residual of the conserved-variable map. `ncharge = false` sets `F[1] = 0`, for an EOS without
μ dependence, where the caller keeps φ = 0 (μ = m).
"""
@inline function evalF_2d!(F::Vector{Float64}, x::Vector{Float64},
                           D::Float64, Sx::Float64, Sy::Float64, E::Float64,
                           nux::Float64, nuy::Float64, Pi::Float64,
                           pixx::Float64, pixy::Float64, piyy::Float64, pieta::Float64,
                           τ::Float64, eos; ncharge::Bool = true,
                           cache::Union{Nothing,EOSCache2D} = nothing)
    yT = x[1]; φ = x[2]; ux = x[3]; uy = x[4]
    if !(isfinite(yT) && isfinite(φ) && isfinite(ux) && isfinite(uy))
        fill!(F, Inf); return
    end

    T  = exp(yT)
    μ  = hq_mass(eos) + T*φ
    uτ = sqrt(1 + ux*ux + uy*uy)

    P, n, e = cache === nothing ? eos_Pne_2d(T, μ, eos) : eos_Pne_2d(T, μ, eos, cache)
    if !(isfinite3(P, n, e))
        fill!(F, Inf); return
    end

    weff = e + P + Pi
    Ptot = P + Pi

    Π = shear_tensor_contravariant_2d(ux, uy, uτ, τ, pixx, pixy, piyy, pieta)

    F[1] = ncharge ? (n*uτ + nu_tau_2d(ux, uy, uτ, nux, nuy) - D) : 0.0
    F[2] = weff*uτ*ux + Π.tx - Sx
    F[3] = weff*uτ*uy + Π.ty - Sy
    F[4] = weff*uτ*uτ - Ptot + Π.tt - E
    return
end

# ---- staged fallback ----
#
# In the dilute tail the charge row is nearly degenerate, since n depends exponentially on φ, and
# it can fail while the rows 2-4 have converged. Such a cell keeps (yT, u^x, u^y), and φ is found
# from row 1 alone by bisection, n being monotone in φ. If D - ν^τ ≤ 0 no n ≥ 0 solves the row
# and φ goes to its floor. For `LatticeHRGEOS` dP/dμ = 0, so rows 2-4 do not contain φ and this is
# exact. For another EOS it is approximate, and it runs only after the coupled solve.

"""Bisect row 1 for φ at fixed (T, u). Returns (φ, ok)."""
@inline function _solve_phi_bisect(D::Float64, T::Float64, ux::Float64, uy::Float64,
                                   nux::Float64, nuy::Float64, eos,
                                   c::EOSCache2D = EOSCache2D())
    uτ = sqrt(1 + ux*ux + uy*uy)
    target = D - nu_tau_2d(ux, uy, uτ, nux, nuy)
    m = hq_mass(eos)
    if !(isfinite(target)) || target <= 0.0
        return -PHI_CAP, false          # no n >= 0 solves the row
    end
    lo = -PHI_CAP; hi = PHI_CAP
    @inbounds for _ in 1:200
        mid = 0.5*(lo + hi)
        _, nm, _ = eos_Pne_2d(T, m + T*mid, eos, c)
        (isfinite(nm) && nm*uτ > target) ? (hi = mid) : (lo = mid)
    end
    φ = 0.5*(lo + hi)
    _, nf, _ = eos_Pne_2d(T, m + T*φ, eos, c)
    return φ, isfinite(nf)
end

# ---- cons -> prim ----
"""
    cons_to_prim_2d!(w, D, Sx, Sy, E, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos; ...)

Recover the primitives `(T, μ, ux, uy, n, e, P, ok)`. If a warm start `(yT0, φ0, ux0, uy0)` is
given and the solve fails, it is repeated from `seed_from_conserved_2d`. An outdated warm start
can trap the Newton on a cell that is invertible. No retry follows `PRR_VACUUM`.

`D` is `J^τ = U[iDtau]/τ`. `tol_res` bounds the residual of each row relative to its own scale.
It is 1e-12 because the finite-difference Jacobian limits the residual to about 1e-14.
"""
function cons_to_prim_2d!(w::PrimRecWork2D,
                          D::Float64, Sx::Float64, Sy::Float64, E::Float64,
                          nux::Float64, nuy::Float64, Pi::Float64,
                          pixx::Float64, pixy::Float64, piyy::Float64, pieta::Float64,
                          τ::Float64, eos;
                          yT0::Float64 = NaN, φ0::Float64 = NaN,
                          ux0::Float64 = NaN, uy0::Float64 = NaN,
                          maxit::Int = 80, tol_res::Float64 = 1e-12)

    res = _cons_to_prim_attempt_2d!(w, D, Sx, Sy, E, nux, nuy, Pi,
                                    pixx, pixy, piyy, pieta, τ, eos;
                                    yT0 = yT0, φ0 = φ0, ux0 = ux0, uy0 = uy0,
                                    maxit = maxit, tol_res = tol_res)
    res[8] && return res                                   # converged
    w.last_reason === PRR_VACUUM && return res             # nothing to find
    (isfinite(yT0) && isfinite(ux0) && isfinite(uy0)) || return res   # was already cold

    return _cons_to_prim_attempt_2d!(w, D, Sx, Sy, E, nux, nuy, Pi,
                                     pixx, pixy, piyy, pieta, τ, eos;
                                     yT0 = NaN, φ0 = NaN, ux0 = NaN, uy0 = NaN,
                                     maxit = maxit, tol_res = tol_res)
end

"""
    _cons_to_prim_attempt_2d!(w, D, Sx, Sy, E, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos; ...)

One Newton solve without the retry of `cons_to_prim_2d!`, with the same arguments and return.
"""
function _cons_to_prim_attempt_2d!(w::PrimRecWork2D,
                          D::Float64, Sx::Float64, Sy::Float64, E::Float64,
                          nux::Float64, nuy::Float64, Pi::Float64,
                          pixx::Float64, pixy::Float64, piyy::Float64, pieta::Float64,
                          τ::Float64, eos;
                          yT0::Float64 = NaN, φ0::Float64 = NaN,
                          ux0::Float64 = NaN, uy0::Float64 = NaN,
                          maxit::Int = 80, tol_res::Float64 = 1e-12)

    yT_lo = log(T_MIN)
    yT_hi = log(T_SOLVE_MAX)

    w.last_reason = PRR_UNSET
    w.last_iters = 0
    w.last_resnorm = NaN

    # ---- vacuum ----
    if !isfinite(E) || E <= E_VAC || !isfinite(D) || D < D_VAC
        w.last_reason = PRR_VACUUM
        w.last_resnorm = 0.0
        T = T_MIN; μ = 0.0
        P, _, _ = eos_Pne(T, μ, eos)
        return (T, μ, 0.0, 0.0, 0.0, max(E, 0.0), P, false)
    end

    ncharge = eos_has_charge_2d(eos)
    ec = reset_eos_cache_2d!(w.eosc)       # never reused across cells

    x = w.x; F = w.F; Fp = w.Fp; Fm = w.Fm; J = w.J; A = w.A; δ = w.δ
    n_unk = ncharge ? 4 : 3          # (yT, φ, ux, uy) or (yT, ux, uy)

    x[2] = (ncharge && isfinite(φ0)) ? clamp(φ0, -PHI_CAP, PHI_CAP) : 0.0
    if isfinite(yT0) && isfinite(ux0) && isfinite(uy0)
        x[1] = clamp(yT0, yT_lo, yT_hi)
        x[3] = clamp(ux0, -U_CAP_2D, U_CAP_2D)
        x[4] = clamp(uy0, -U_CAP_2D, U_CAP_2D)
    else
        sy, sx_, syy = seed_from_conserved_2d(E, Sx, Sy, x[2], eos)
        x[1] = clamp(sy, yT_lo, yT_hi); x[3] = sx_; x[4] = syy
    end

    # index of unknown k within x (skip φ when the EOS carries no charge):
    #   ncharge:  1->1 (yT)  2->2 (φ)  3->3 (u^x)  4->4 (u^y)
    #  !ncharge:  1->1 (yT)  2->3 (u^x) 3->4 (u^y)
    slot = ncharge ? (1, 2, 3, 4) : (1, 3, 4, 4)

    evalF_2d!(F, x, D, Sx, Sy, E, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos;
              ncharge = ncharge, cache = ec)
    if !all(isfinite, F)
        w.last_reason = PRR_NONFINITE_INITIAL
        T = clamp(exp(x[1]), T_MIN, T_SOLVE_MAX); μ = hq_mass(eos)
        P, _, e = eos_Pne_2d(T, μ, eos)
        return (T, μ, 0.0, 0.0, 0.0, max(e, 0.0), P, false)
    end

    # ---- row scales ----
    # The charge row is O(n) ~ 1e-4 and the energy row O(e) ~ 1e3. Residual and Jacobian rows are
    # divided by their own scale. Otherwise the charge row is not constrained and the pivoting
    # reports a singular system. Row scaling does not change the Newton step.
    sD = max(abs(D), 1e-12)
    sS = max(abs(Sx), abs(Sy), 1e-10*abs(E), 1e-12)
    sE = max(abs(E), 1e-12)
    rs1 = 1/sD; rs2 = 1/sS; rs3 = 1/sS; rs4 = 1/sE

    converged = false
    last_nrm = NaN
    r_lo = ncharge ? 1 : 2

    @inline scaled(r, v) = v * (r == 1 ? rs1 : r == 2 ? rs2 : r == 3 ? rs3 : rs4)

    for it in 1:maxit
        # convergence on the scaled residual, active rows only
        nrm = 0.0
        for r in r_lo:4
            nrm = max(nrm, abs(scaled(r, F[r])))
        end
        last_nrm = nrm
        if nrm < tol_res
            converged = true
            w.last_reason = PRR_CONVERGED
            w.last_iters = it - 1
            break
        end

        # ---- finite-difference Jacobian (central) ----
        ok_jac = true
        for k in 1:n_unk
            s = slot[k]
            h = 1e-6 * max(1.0, abs(x[s]))
            xs = x[s]

            x[s] = xs + h
            evalF_2d!(Fp, x, D, Sx, Sy, E, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos;
                      ncharge = ncharge, cache = ec)
            x[s] = xs - h
            evalF_2d!(Fm, x, D, Sx, Sy, E, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos;
                      ncharge = ncharge, cache = ec)
            x[s] = xs

            if !(all(isfinite, Fp) && all(isfinite, Fm))
                ok_jac = false; break
            end
            inv2h = 1/(2h)
            for r in 1:n_unk
                rr = ncharge ? r : r + 1
                J[r,k] = scaled(rr, (Fp[rr] - Fm[rr]) * inv2h)
            end
        end
        if !ok_jac
            w.last_reason = PRR_NONFINITE_JACOBIAN
            break
        end

        # Pack the active residual rows into scratch. w.F is aliased to F and must not be written.
        Fact = Fm          # Fm is free once the Jacobian is assembled
        for r in 1:n_unk
            rr = ncharge ? r : r + 1
            δ[r] = 0.0
            Fact[r] = scaled(rr, F[rr])
        end

        if !solve_gauss_n!(δ, J, Fact, A, n_unk)
            w.last_reason = PRR_LINSOLVE_FAILED
            break
        end

        # ---- damped update with backtracking line search ----
        # Cap the step, then halve it until the scaled max-norm decreases. Far from the solution
        # a full Newton step can increase the residual.
        α = 1.0
        for k in 1:n_unk
            ad = abs(δ[k])
            ad > 1.0 && (α = min(α, 1.0/ad))
        end

        xs1 = x[1]; xs2 = x[2]; xs3 = x[3]; xs4 = x[4]
        accepted = false
        @inbounds for _ls in 1:12
            x[1] = xs1; x[2] = xs2; x[3] = xs3; x[4] = xs4
            for k in 1:n_unk
                x[slot[k]] += α*δ[k]
            end
            x[1] = clamp(x[1], yT_lo, yT_hi)
            ncharge && (x[2] = clamp(x[2], -PHI_CAP, PHI_CAP))
            x[3] = clamp(x[3], -U_CAP_2D, U_CAP_2D)
            x[4] = clamp(x[4], -U_CAP_2D, U_CAP_2D)

            evalF_2d!(F, x, D, Sx, Sy, E, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos;
                      ncharge = ncharge, cache = ec)
            if all(isfinite, F)
                trial = 0.0
                for r in r_lo:4
                    trial = max(trial, abs(scaled(r, F[r])))
                end
                # a small decrease is enough for a Newton direction
                if trial < nrm*(1 - 1e-4*α)
                    accepted = true
                    break
                end
            end
            α *= 0.5
        end

        if !accepted
            # No decrease along the Newton direction. The residual test below decides.
            w.last_reason = PRR_LINESEARCH_FAILED
            break
        end
    end

    w.last_resnorm = last_nrm

    T  = clamp(exp(x[1]), T_MIN, T_SOLVE_MAX)
    μ  = ncharge ? (hq_mass(eos) + T*x[2]) : hq_mass(eos)
    ux = x[3]; uy = x[4]
    P, n, e = eos_Pne_2d(T, μ, eos, ec)

    # The residual decides about acceptance, whatever ended the loop. At the residual floor the
    # line search always fails although the state has converged.
    if !converged
        w.last_reason = (w.last_reason == PRR_UNSET) ? PRR_MAXIT : w.last_reason
    end

    evalF_2d!(F, x, D, Sx, Sy, E, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos;
              ncharge = ncharge, cache = ec)
    resnorm = 0.0
    for r in r_lo:4
        w.last_rows[r] = abs(scaled(r, F[r]))
        resnorm = max(resnorm, w.last_rows[r])
    end
    w.last_resnorm = resnorm

    if !(isfinite(resnorm) && resnorm < tol_res)
        # staged fallback (see above)
        hyd = max(w.last_rows[2], w.last_rows[3], w.last_rows[4])
        if ncharge && isfinite(hyd) && hyd < tol_res
            # rows 2-4 have converged: keep them and solve row 1 alone
            φb, okb = _solve_phi_bisect(D, T, ux, uy, nux, nuy, eos, ec)
            x[2] = clamp(φb, -PHI_CAP, PHI_CAP)
            μ = hq_mass(eos) + T*x[2]
            P, n, e = eos_Pne_2d(T, μ, eos, ec)
            w.last_reason = okb ? PRR_CONVERGED : PRR_RESIDUAL_TOO_LARGE
            # Rows 2-4 hold even if the charge row has no solution.
            return (T, μ, ux, uy, max(n, 0.0), max(e, 0.0), P, true)
        end
        w.last_reason = PRR_RESIDUAL_TOO_LARGE
        return (T, μ, ux, uy, n, max(e, 0.0), P, false)
    end

    w.last_reason = PRR_CONVERGED
    return (T, μ, ux, uy, n, max(e, 0.0), P, true)
end

# ---- prim -> cons ----
"""
    prim_to_cons_2d!(Umat, col, T, μ, ux, uy, nux, nuy, Pi, pixx, pixy, piyy, pieta, τ, eos, L)

Forward map into column `col` of a conserved-state matrix. Returns `(ok, PrimIdealVisc2D)`. The
charm second moment is not written.
"""
@inline function prim_to_cons_2d!(Umat::AbstractMatrix, col::Int,
                                  T::Float64, μ::Float64, ux::Float64, uy::Float64,
                                  nux::Float64, nuy::Float64, Pi::Float64,
                                  pixx::Float64, pixy::Float64, piyy::Float64, pieta::Float64,
                                  τ::Float64, eos, L::StateLayout2D)
    Tc = max(T, T_MIN)
    uτ = sqrt(1 + ux*ux + uy*uy)

    P, n, e = eos_Pne_2d(Tc, μ, eos)
    if !(isfinite3(P, n, e)) || e <= 0.0
        return false, PrimIdealVisc2D(Tc, μ, 0.0, 0.0, 0.0, 0.0, 0.0,
                                      nux, nuy, Pi, pixx, pixy, piyy, pieta, false)
    end

    weff = e + P + Pi
    Ptot = P + Pi
    Π = shear_tensor_contravariant_2d(ux, uy, uτ, τ, pixx, pixy, piyy, pieta)

    Jt = n*uτ + nu_tau_2d(ux, uy, uτ, nux, nuy)

    @inbounds begin
        Umat[L.iDtau, col] = τ * Jt
        Umat[L.iSx,   col] = weff*uτ*ux + Π.tx
        Umat[L.iSy,   col] = weff*uτ*uy + Π.ty
        Umat[L.iE,    col] = weff*uτ*uτ - Ptot + Π.tt

        if L.hasNu
            Umat[L.iNux, col] = stored_from_phys(nux)
            Umat[L.iNuy, col] = stored_from_phys(nuy)
        end
        if L.hasPi
            Umat[L.iPi, col] = stored_from_phys(Pi)
        end
        if L.hasShear
            Umat[L.iPixx,  col] = stored_from_phys(pixx)
            Umat[L.iPixy,  col] = stored_from_phys(pixy)
            Umat[L.iPiyy,  col] = stored_from_phys(piyy)
            Umat[L.iPieta, col] = stored_from_phys(pieta)
        end
    end

    return true, PrimIdealVisc2D(Tc, μ, ux, uy, n, e, P,
                                 nux, nuy, Pi, pixx, pixy, piyy, pieta, true)
end
