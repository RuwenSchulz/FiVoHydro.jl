#!/usr/bin/env julia
# Israel–Stewart evolution of the charm current and its second moments on a given background.
#
# The fields are [α, ν^r, π_Q^r, π_Q^⊥, Π_Q] with n = n(T, α), in boost-invariant radial Milne coordinates
# (τ, r, φ, η). The background T(τ, r), u^r(τ, r) is read from a JLD2 file or given as functions. Temperatures
# are in GeV, lengths in fm, densities in fm⁻³. The entry point is `run_static_IS2_test`, the equations are in
# docs/equations1d.md.
module hydro_current_IS2

using LinearAlgebra
using Printf
using Logging
using CSV
using Tables
using JLD2
using Interpolations
using SpecialFunctions

const _SRC = joinpath(@__DIR__, "src")
include(joinpath(_SRC, "utils.jl"))
include(joinpath(_SRC, "grid.jl"))
include(joinpath(_SRC, "constants.jl"))
include(joinpath(_SRC, "eos.jl"))
include(joinpath(_SRC, "io.jl"))
include(joinpath(_SRC, "terms.jl"))                  # Terms, the per-term switches
include(joinpath(_SRC, "is2_second_moment_builder.jl"))
include(joinpath(_SRC, "hq_consistent_firstmoment.jl"))
include(joinpath(_SRC, "hq_consistent_m2.jl"))
include(joinpath(_SRC, "logging_setup.jl"))
include(joinpath(_SRC, "fields_io.jl"))              # save_fields / load_fields

const TWO_PI = 2π

# --- Switches read from the environment ---
# FIVO_FREEZE_PDE_ALPHA (default 1) drops the rate of α in the matrix system, because α comes from the charge
# transport (FIVO_USE_Q_RECOVERY). With 0 the matrix system also advances α.
const IS2_FREEZE_PDE_ALPHA = get(ENV, "FIVO_FREEZE_PDE_ALPHA", "1") == "1"
# FIVO_USE_Q_RECOVERY (default 1) recovers α after every step from the conserved charge r J^τ. 0 skips it.
const IS2_USE_Q_RECOVERY = get(ENV, "FIVO_USE_Q_RECOVERY", "1") == "1"
# FIVO_CM_SIGN (default +1) is the sign of the back-coupling c_M = D_s/T of the second moments on ν^r. +1 is the derived
# sign. The system is then hyperbolic if the consistent first and second moment are both off or both on. −1 makes it
# elliptic and ill-posed, and so does switching on only one of the two.
const IS2_CM_SIGN = parse(Float64, get(ENV, "FIVO_CM_SIGN", "+1.0"))
# FIVO_IS2_TAUM_DEGENERACY (default 0) divides τ_M and η_M by the degeneracy g_hq when set to 1. τ_n and τ_M must
# use the same convention, otherwise the kinetic ratio τ_M/τ_n = K₄K₂/(2K₃²) ≈ 0.55 is off by g_hq.
const IS2_TAUM_DEGENERACY = get(ENV, "FIVO_IS2_TAUM_DEGENERACY", "0") == "1"
# FIVO_IS2_TAUN_DEGENERACY (default 0) divides τ_n by g_hq when set to 1. Use it together with FIVO_IS2_TAUM_DEGENERACY=1
# and FIVO_IS2_CAUSAL_COEFF=0.
const IS2_TAUN_DEGENERACY = get(ENV, "FIVO_IS2_TAUN_DEGENERACY", "0") == "1"
# FIVO_IS2_TAUN_SCALE (default 1) multiplies τ_n only. Small values approach the Navier–Stokes limit ν^r → ν_NS,
# down to the floor of FIVO_IS2_CAUSAL_COEFF. τ_M is not scaled, so use it only with use_cM = false.
const IS2_TAUN_SCALE = parse(Float64, get(ENV, "FIVO_IS2_TAUN_SCALE", "1.0"))
# FIVO_IS2_TAUPI_REL (default 0) sets the relaxation time of the bulk moment Π_Q, which the 14-moment ansatz leaves
# undetermined. With 0 it is τ_M. With 1 the scalar φ_Π = k² − 3I₃₁/I₁₀ is restored, which gives
#     τ_Π/τ_M = 5/2 − (3/2) K₃²(z)/[K₂(z)K₄(z)],   z = m/T,
# about 1.14 at z = 9.6. It acts on the rows of `_second_moment_eigen_rhs!` only.
const IS2_TAUPI_REL = get(ENV, "FIVO_IS2_TAUPI_REL", "0") == "1"
# FIVO_ORIGIN_ODD_FIRST_ORDER_CELLS (default 4) is the number of cells next to the axis in which ν^r/r and π_Q^r/r
# are reconstructed with zero slope.
const IS2_ORIGIN_ODD_FIRST_ORDER_CELLS = parse(Int, get(ENV, "FIVO_ORIGIN_ODD_FIRST_ORDER_CELLS", "4"))
# FIVO_VACUUM_N_LO (default 1e-6 fm⁻³) is the density below which all rates are zero.
const IS2_VACUUM_N_LO = parse(Float64, get(ENV, "FIVO_VACUUM_N_LO", "1e-6"))
# FIVO_VACUUM_N_HI (default 2e-3 fm⁻³) is the density above which the rates are undamped. Between the two thresholds
# they are damped linearly in n. Larger values damp the freeze-out region of a dilute system. Smaller values let α run
# into its floor in the dilute exterior. 1e-2 reproduces older results.
const IS2_VACUUM_N_HI = parse(Float64, get(ENV, "FIVO_VACUUM_N_HI", "2e-3"))
# FIVO_VACUUM_T_HI and FIVO_VACUUM_T_LO (GeV, default 0, off) ramp the weight in T instead of n when T_HI > 0, from 0
# at T_LO to 1 at T_HI. The cut at N_LO stays. The damping is needed where the density is small, so a
# background with a warm dilute tail needs the density ramp.
const IS2_VACUUM_T_HI = parse(Float64, get(ENV, "FIVO_VACUUM_T_HI", "0.0"))
const IS2_VACUUM_T_LO = parse(Float64, get(ENV, "FIVO_VACUUM_T_LO", "0.0"))

# FIVO_VACUUM_N_REL_HI (default 0, off) and FIVO_VACUUM_N_REL_LO (default 1e-4) are the ends of a ramp in n/n_ref, with
# n_ref(τ) the largest density at that time, so that the thresholds follow the system size and the dilution. The weight
# w multiplies dν^r/dτ, so in a small system an absolute threshold acts like a longer relaxation time τ_n/w.
const IS2_VACUUM_N_REL_HI = parse(Float64, get(ENV, "FIVO_VACUUM_N_REL_HI", "0.0"))
const IS2_VACUUM_N_REL_LO = parse(Float64, get(ENV, "FIVO_VACUUM_N_REL_LO", "1e-4"))
# n_ref(τ), set at the start of every evaluation of `_compute_dUdt!` when the relative ramp is on.
const IS2_VACUUM_NREF = Ref(0.0)

# FIVO_IS2_NU_BOUND (default 0, off) is a bound f on |ν^r|/n, applied in `_recover_alpha_from_q!`. f = 1 is the
# kinematic bound.
const IS2_NU_BOUND = parse(Float64, get(ENV, "FIVO_IS2_NU_BOUND", "0.0"))
# FIVO_IS2_NU_BOUND_FRAME (default "lab") sets the form of the bound. "lab" is |ν^r| ≤ f n. "lrf" bounds the
# rest-frame current, |ν*_r| ≤ f n or |ν^r| ≤ f n u^τ, and is looser by u^τ at the same f.
const IS2_NU_BOUND_LRF = lowercase(get(ENV, "FIVO_IS2_NU_BOUND_FRAME", "lab")) == "lrf"
# FIVO_IS2_NU_BOUND_SMOOTH (default 0) clamps ν^r at the bound. 1 saturates smoothly instead.
const IS2_NU_BOUND_SMOOTH = get(ENV, "FIVO_IS2_NU_BOUND_SMOOTH", "0") == "1"
# FIVO_IS2_NU_BOUND_KNEE (default 0.8) is the fraction of the bound (< 1) below which the smooth map is the identity.
const IS2_NU_BOUND_KNEE = parse(Float64, get(ENV, "FIVO_IS2_NU_BOUND_KNEE", "0.8"))
# FIVO_IS2_JTAU_FLOOR (default 0) acts on cells with J^τ ≤ 0. With 0 their ν^r is set to zero. A positive value sets
# J^τ to that fraction of n_ref and keeps ν^r. It needs FIVO_IS2_NU_BOUND > 0 and FIVO_VACUUM_N_REL_HI > 0.
const IS2_JTAU_FLOOR = parse(Float64, get(ENV, "FIVO_IS2_JTAU_FLOOR", "0.0"))
# FIVO_IS2_CONE_PROJECT (default 0, off) is the f with which the pair (n, ν*_r) is projected onto |ν*_r| ≤ f n, see
# `_recover_alpha_from_q!`.
const IS2_CONE_PROJECT = parse(Float64, get(ENV, "FIVO_IS2_CONE_PROJECT", "0.0"))
const IS2_CONE_HITS    = Ref(0)
# Number of cell-steps on which the bound changed ν^r, and on which J^τ ≤ 0 was found. Both stay zero without
# FIVO_IS2_NU_BOUND.
const IS2_NU_BOUND_HITS = Ref(0)
const IS2_JTAU_NEG      = Ref(0)

# FIVO_NU_RAPIDITY (default 0, off) integrates the rapidity φ of the current instead of ν^r,
#     φ = artanh(ν^r/N),   N = n u^τ at the start of the step,
#     dφ/dτ = (dν^r/dτ)/N / (1 − (ν^r/N)²),   ν^r = N tanh φ,
# so |ν^r| < N holds in every RK4 stage. Cells that start outside the bound keep the additive update and are
# counted in `nu_rapidity_fallbacks`. `_recover_alpha_from_q!` changes n after the step, so the bound on ν^r/n can
# still be exceeded there. FIVO_IS2_NU_BOUND acts inside that routine.
const IS2_NU_RAPIDITY = get(ENV, "FIVO_NU_RAPIDITY", "0") == "1"

# FIVO_IS2_ALPHA_MIN (default −20) is the floor of α. Without it α = log(n/n_eq) runs to −∞ in the dilute exterior, and
# the exported field has jumps there. Typical charm values at freeze-out are −1 to −5. −200 reproduces older results.
# FIVO_IS2_ALPHA_MAX (default 200) is the overflow guard on the high side.
const IS2_ALPHA_MIN = parse(Float64, get(ENV, "FIVO_IS2_ALPHA_MIN", "-20.0"))
const IS2_ALPHA_MAX = parse(Float64, get(ENV, "FIVO_IS2_ALPHA_MAX", "200.0"))
# FIVO_IS2_ALPHA_SOFT (default 1) is the width of the smooth floor in units of α. 0 is a hard max().
const IS2_ALPHA_SOFT = parse(Float64, get(ENV, "FIVO_IS2_ALPHA_SOFT", "1.0"))

"""
    _alpha_floor(α) -> Float64

Apply the floor α_min and the overflow guard α_max to the fugacity. With s = `IS2_ALPHA_SOFT` > 0 the floor is
the softplus α_min + s·log1p(exp((α − α_min)/s)), which has no kink and changes α = −5 by 3e-7. Non-finite
values become α_min.
"""
@inline function _alpha_floor(α::Float64)
    isfinite(α) || return IS2_ALPHA_MIN
    if IS2_ALPHA_SOFT > 0.0
        Δ = (α - IS2_ALPHA_MIN) / IS2_ALPHA_SOFT
        # the softplus equals its argument beyond 30, and exp would overflow for large Δ
        αf = IS2_ALPHA_MIN + IS2_ALPHA_SOFT * (Δ > 30.0 ? Δ : log1p(exp(Δ)))
    else
        αf = max(α, IS2_ALPHA_MIN)
    end
    return min(αf, IS2_ALPHA_MAX)
end

"""
Weight in [0, 1] that multiplies every rate in the dilute exterior, 1 in the medium. `n` is the local charm density
in fm⁻³, `T` the floored temperature in GeV.
"""
@inline function _vacuum_weight(n::Float64, T::Float64)
    n <= IS2_VACUUM_N_LO && return 0.0          # in every mode
    if IS2_VACUUM_T_HI > 0.0
        T >= IS2_VACUUM_T_HI && return 1.0
        lo = IS2_VACUUM_T_LO
        return T <= lo ? 0.0 : clamp((T - lo) / (IS2_VACUUM_T_HI - lo), 0.0, 1.0)
    end
    if IS2_VACUUM_N_REL_HI > 0.0 && IS2_VACUUM_NREF[] > 0.0
        hi = IS2_VACUUM_N_REL_HI * IS2_VACUUM_NREF[]
        lo = max(IS2_VACUUM_N_REL_LO * IS2_VACUUM_NREF[], IS2_VACUUM_N_LO)
        n >= hi && return 1.0
        return n <= lo ? 0.0 : clamp((n - lo) / (hi - lo), 0.0, 1.0)
    end
    n >= IS2_VACUUM_N_HI && return 1.0
    return clamp((n - IS2_VACUUM_N_LO) / (IS2_VACUUM_N_HI - IS2_VACUUM_N_LO), 0.0, 1.0)
end

# FIVO_MAX_SIGNAL_SPEED (default 10) caps the signal speed in the time step. With FIVO_IS2_CAUSAL_CFL=1 it
# applies only to cells with n < N_LO, where A_t is nearly singular. It also limits the speed in the dissipation of
# FIVO_DRIVE_DISSIP.
const IS2_MAX_SIGNAL_SPEED = parse(Float64, get(ENV, "FIVO_MAX_SIGNAL_SPEED", "10.0"))
# FIVO_IS2_CAUSAL_CFL (default 1) lets the time step use the true speed of every cell with n ≥ N_LO, also above the
# cap. 0 caps all cells, which can make the explicit step unstable.
const IS2_CAUSAL_CFL = get(ENV, "FIVO_IS2_CAUSAL_CFL", "1") == "1"
@inline _cfl_speed(c::Float64, n::Float64) =
    (IS2_CAUSAL_CFL && n >= IS2_VACUUM_N_LO) ? c : min(c, IS2_MAX_SIGNAL_SPEED)
# FIVO_IS2_CAUSAL_COEFF (default 1) raises τ_n to κ/(dn/dα) where it is shorter, so that the rest-frame signal
# speed √(κ/(τ_n dn/dα)) does not exceed c. It matters at high T and α when κ is grand-canonical and n canonical.
# 0 uses the unclamped τ_n.
const IS2_CAUSAL_COEFF = get(ENV, "FIVO_IS2_CAUSAL_COEFF", "1") == "1"
# FIVO_DRIVE_DISSIP (default 1) is the coefficient of the Rusanov dissipation that goes with the drive inside the cell.
const IS2_DRIVE_DISSIP     = parse(Float64, get(ENV, "FIVO_DRIVE_DISSIP", "1.0"))
# FIVO_DRIVE_ENABLE (default 1) adds the drive B·∂_rU inside the cell (rows 1–2). 0 drops the κ∂_rα drive of ν^r.
const IS2_DRIVE_ENABLE     = get(ENV, "FIVO_DRIVE_ENABLE", "1") == "1"

# FIVO_KAPPA_RESONANCE_FACTOR (default 1) multiplies κ = D_s n. 1 is right for a single charm species with
# canon_factor = 1.
const HQ_KAPPA_RESONANCE_FACTOR = parse(Float64, get(ENV, "FIVO_KAPPA_RESONANCE_FACTOR", "1.0"))

# FIVO_IS2_CONSISTENT (default 0) adds the five source terms of the thermodynamically consistent first moment to the
# ν^r row (src/hq_consistent_firstmoment.jl) when set to 1. FIVO_HQ_CONSISTENT is a second name, read when the first
# is not set. It is a Ref, so that `run_static_IS2_test(; consistent_fm)` can set it for one solve.
const IS2_CONSISTENT_FM = Ref(get(ENV, "FIVO_IS2_CONSISTENT",
                                  get(ENV, "FIVO_HQ_CONSISTENT", "0")) == "1")
# The rate dα/dτ, stored before FIVO_FREEZE_PDE_ALPHA sets dU[1] to zero. The consistent second moment reads it.
const IS2_DTALPHA = Float64[]
# FIVO_IS2_CONSISTENT_M2 (default 0) replaces the rows of π_Q^r, π_Q^⊥ and Π_Q by the consistent second moment
# (src/hq_consistent_m2.jl) when set to 1. It is independent of the first-moment switch. The default rows have the
# opposite sign in the σ_(ν) drive and further couplings among the moments, so the two sets of rows cannot be added.
const IS2_CONSISTENT_M2 = Ref(get(ENV, "FIVO_IS2_CONSISTENT_M2", "0") == "1")
# The per-term switches (`Terms`, src/terms.jl, the names of the 2-D solver), set for one solve by
# `run_static_IS2_test(; terms = …)`. The default is all on.
#   nu_gradalpha      the drive κ∇^⟨r⟩α, At[2,1] and Ax[2,1] of the matrix
#   fm_*              the five sources of the consistent first moment
#   m2_*              the consistent second moment. m2_vorticity and m2_projector vanish in radial symmetry.
#   shear_vorticity   refused, since the background is given
const IS2_TERMS = Ref(Terms())
# HQC_CM_NFLOOR (default 1e-6 fm⁻³) is the floor in the damping n/(n + floor) of the c_M force. With IS2_CONSISTENT_FM
# and use_cM that force is the source `hq_cm_force` and the c_M entries of the matrix are zero. Its ∂_τ(π_Q^r + Π_Q)
# comes from the previous RK stage, because the second moments are updated after ν^r. The error is O(dt).
const IS2_CM_NFLOOR = parse(Float64, get(ENV, "HQC_CM_NFLOOR", "1e-6"))
const IS2_CM_DT3 = Ref(Float64[])     # dπ_Q^r/dτ of the previous stage
const IS2_CM_DT5 = Ref(Float64[])     # dΠ_Q/dτ of the previous stage

# --- Grid ---
struct IS2Grid1D
    r::Vector{Float64}
    rF::Vector{Float64}
    dr::Vector{Float64}
end

function IS2Grid1D(Nr::Int, rmax::Float64)
    dr_val = rmax / Nr
    r = [(i - 0.5) * dr_val for i in 1:Nr]
    rF = [(i - 1) * dr_val for i in 1:(Nr + 1)]
    return IS2Grid1D(r, rF, fill(dr_val, Nr))
end

# --- Background ---
struct IS2Background{TT, TU, TV, TA, TN, TNU, TK, TD, TTT, TRT, TTU, TRU}
    r_grid::Vector{Float64}
    t_grid::Vector{Float64}
    T_spl::TT
    ur_spl::TU
    v_spl::TV
    α_spl::TA
    n_spl::TN
    nur_spl::TNU
    kappa_spl::TK
    tau_diff_spl::TD
    dtT_spl::TTT       # the gradient splines are optional
    drT_spl::TRT
    dtur_spl::TTU
    drur_spl::TRU
end

function load_IS2_background(path::AbstractString)
    isfile(path) || error("Background file not found: $path")
    jldopen(path, "r") do f
        _k(s) = haskey(f, s) ? s : haskey(f, s*"1") ? s*"1" : s
        IS2Background(
            Float64.(f["r_grid"]),
            Float64.(f["t_grid"]),
            f[_k("T_spline")],
            haskey(f, "ur_spline") || haskey(f, "ur_spline1") ? f[_k("ur_spline")] :
                haskey(f, "v_spline") || haskey(f, "v_spline1") ? UrFromV(f[_k("v_spline")]) : nothing,
            haskey(f, "v_spline") || haskey(f, "v_spline1") ? f[_k("v_spline")] : nothing,
            # Without a fugacity spline `bg_alpha` returns 0, hence the warning. Some files use the ASCII key.
            let has_u = haskey(f, "α_spline") || haskey(f, "α_spline1"),
                has_a = haskey(f, "alpha_spline") || haskey(f, "alpha_spline1")
                if has_u
                    f[_k("α_spline")]
                elseif has_a
                    @warn "load_IS2_background: using ASCII \"alpha_spline\"; the Unicode \"α_spline\" is the usual key" path
                    f[_k("alpha_spline")]
                else
                    @warn "load_IS2_background: NO fugacity spline in the background — α will default to 0, which is almost never what you want (init_mode=:background then starts from α ≡ 0)" path
                    nothing
                end
            end,
            haskey(f, "n_spline") || haskey(f, "n_spline1") ? f[_k("n_spline")] : nothing,
            haskey(f, "nur_spline") || haskey(f, "nur_spline1") ? f[_k("nur_spline")] : nothing,
            haskey(f, "kappa_spline") || haskey(f, "kappa_spline1") ? f[_k("kappa_spline")] : nothing,
            haskey(f, "tau_diff_spline") || haskey(f, "tau_diff_spline1") ? f[_k("tau_diff_spline")] : nothing,
            haskey(f, "dtT_spline") || haskey(f, "dtT_spline1") ? f[_k("dtT_spline")] : nothing,
            haskey(f, "drT_spline") || haskey(f, "drT_spline1") ? f[_k("drT_spline")] : nothing,
            haskey(f, "dtur_spline") || haskey(f, "dtur_spline1") ? f[_k("dtur_spline")] : nothing,
            haskey(f, "drur_spline") || haskey(f, "drur_spline1") ? f[_k("drur_spline")] : nothing,
        )
    end
end

"""
    TauRFunction(f)

Wrap a function `f(τ, r)` so that it can be called as `spl(r, τ)`, the argument order of the background splines.
"""
struct TauRFunction{F}
    f::F
end
(s::TauRFunction)(r, τ) = s.f(τ, r)

"""
    analytic_background(; T, ur = (τ, r) -> 0.0, alpha = nothing,
                          dtT = nothing, drT = nothing, dtur = nothing, drur = nothing,
                          r_grid = collect(0.0:0.05:30.0), t_grid = collect(0.1:0.01:30.0))
        -> IS2Background

A background given by functions of (τ, r), with T in GeV and τ, r in fm. Pass it as
`run_static_IS2_test(; background = analytic_background(T = (τ, r) -> …))`.

`r_grid` and `t_grid` set the domain that lookups are clamped to. Gradients that are not given are finite
differences of `T` and `ur`. `alpha` is the fugacity that `init_mode = :background` starts from.
"""
function analytic_background(; T, ur = (τ, r) -> 0.0, alpha = nothing,
                             dtT = nothing, drT = nothing, dtur = nothing, drur = nothing,
                             r_grid = collect(0.0:0.05:30.0), t_grid = collect(0.1:0.01:30.0))
    w(f) = f === nothing ? nothing : TauRFunction(f)
    return IS2Background(Float64.(r_grid), Float64.(t_grid), w(T), w(ur), nothing, w(alpha),
                         nothing, nothing, nothing, nothing, w(dtT), w(drT), w(dtur), w(drur))
end

@inline function _u_from_v(v::Real)
    vC = clamp(Float64(v), -0.999999, 0.999999)
    uτ = 1.0 / sqrt(1.0 - vC^2 + 1e-12)
    ur = uτ * vC
    return uτ, ur, vC
end

@inline function _u_from_ur(ur::Real)
    urf = Float64(ur)
    uτ = sqrt(1.0 + urf^2)
    v = urf / uτ
    return uτ, urf, v
end

@inline function _clamp_eval(spl, r, τ, rg, tg)
    rr = clamp(Float64(r), Float64(first(rg)), Float64(last(rg)))
    tt = clamp(Float64(τ), Float64(first(tg)), Float64(last(tg)))
    return Float64(spl(rr, tt))
end

@inline function _fd_eval(spl, r, τ, rg, tg; wrt::Symbol)
    rr = clamp(Float64(r), Float64(first(rg)), Float64(last(rg)))
    tt = clamp(Float64(τ), Float64(first(tg)), Float64(last(tg)))
    if wrt === :r
        h = max(abs(rr - Float64(first(rg))), abs(Float64(last(rg)) - rr))
        h = min(h, (Float64(last(rg)) - Float64(first(rg))) / max(length(rg), 2)) * 0.5
        h = max(h, 1e-6)
        rp = clamp(rr + h, Float64(first(rg)), Float64(last(rg)))
        rm = clamp(rr - h, Float64(first(rg)), Float64(last(rg)))
        return (Float64(spl(rp, tt)) - Float64(spl(rm, tt))) / max(rp - rm, 1e-12)
    else
        h = max(abs(tt - Float64(first(tg))), abs(Float64(last(tg)) - tt))
        h = min(h, (Float64(last(tg)) - Float64(first(tg))) / max(length(tg), 2)) * 0.5
        h = max(h, 1e-6)
        tp = clamp(tt + h, Float64(first(tg)), Float64(last(tg)))
        tm = clamp(tt - h, Float64(first(tg)), Float64(last(tg)))
        return (Float64(spl(rr, tp)) - Float64(spl(rr, tm))) / max(tp - tm, 1e-12)
    end
end

@inline function bg_fields(bg::IS2Background, τ::Real, r::Real)
    T   = _clamp_eval(bg.T_spl,  r, τ, bg.r_grid, bg.t_grid)
    ur  = _clamp_eval(bg.ur_spl, r, τ, bg.r_grid, bg.t_grid)

    dtT  = bg.dtT_spl  !== nothing ? _clamp_eval(bg.dtT_spl,  r, τ, bg.r_grid, bg.t_grid) : _fd_eval(bg.T_spl,  r, τ, bg.r_grid, bg.t_grid; wrt=:t)
    drT  = bg.drT_spl  !== nothing ? _clamp_eval(bg.drT_spl,  r, τ, bg.r_grid, bg.t_grid) : _fd_eval(bg.T_spl,  r, τ, bg.r_grid, bg.t_grid; wrt=:r)
    dtur = bg.dtur_spl !== nothing ? _clamp_eval(bg.dtur_spl, r, τ, bg.r_grid, bg.t_grid) : _fd_eval(bg.ur_spl, r, τ, bg.r_grid, bg.t_grid; wrt=:t)
    drur = bg.drur_spl !== nothing ? _clamp_eval(bg.drur_spl, r, τ, bg.r_grid, bg.t_grid) : _fd_eval(bg.ur_spl, r, τ, bg.r_grid, bg.t_grid; wrt=:r)

    return T, ur, dtT, drT, drur, dtur
end

@inline bg_T(bg::IS2Background, τ, r)  = _clamp_eval(bg.T_spl,  r, τ, bg.r_grid, bg.t_grid)

@inline function bg_ur(bg::IS2Background, τ, r)
    if bg.ur_spl !== nothing
        return _clamp_eval(bg.ur_spl, r, τ, bg.r_grid, bg.t_grid)
    end
    bg.v_spl === nothing && error("Background file needs either ur_spline or v_spline")
    _, ur, _ = _u_from_v(_clamp_eval(bg.v_spl, r, τ, bg.r_grid, bg.t_grid))
    return ur
end

@inline function _bg_eval_optional(spl, bg::IS2Background, τ, r, default)
    spl === nothing && return default
    return _clamp_eval(spl, r, τ, bg.r_grid, bg.t_grid)
end

@inline bg_alpha(bg::IS2Background, τ, r, default=0.0) = _bg_eval_optional(bg.α_spl, bg, τ, r, default)
@inline bg_n(bg::IS2Background, τ, r, default=0.0) = _bg_eval_optional(bg.n_spl, bg, τ, r, default)
@inline bg_nur(bg::IS2Background, τ, r, default=0.0) = _bg_eval_optional(bg.nur_spl, bg, τ, r, default)
@inline bg_kappa(bg::IS2Background, τ, r, default=0.0) = _bg_eval_optional(bg.kappa_spl, bg, τ, r, default)
@inline bg_tau_diff(bg::IS2Background, τ, r, default=0.0) = _bg_eval_optional(bg.tau_diff_spl, bg, τ, r, default)

function initial_state_from_background(bg::IS2Background, τ0::Float64, r::Float64, T_floor::Float64, eos)
    T0 = max(bg_T(bg, τ0, r), T_floor)
    α0 = bg_alpha(bg, τ0, r, 0.0)
    μ0 = α0 * T0
    n0 = bg.n_spl === nothing ? eos_Pne(T0, μ0, eos)[2] : bg_n(bg, τ0, r, 0.0)
    νr0 = bg_nur(bg, τ0, r, 0.0)
    return α0, max(n0, 0.0), νr0
end

# --- Slope limiter ---
function build_limited_slopes!(slopes::Vector{Float64}, u::Vector{Float64}, r::Vector{Float64})
    Nr = length(u)
    fill!(slopes, 0.0)
    Nr <= 1 && return nothing
    slopes[1]  = (u[2] - u[1]) / max(r[2] - r[1], 1e-12)
    slopes[Nr] = (u[Nr] - u[Nr-1]) / max(r[Nr] - r[Nr-1], 1e-12)
    Nr <= 2 && return nothing
    @inbounds for i in 2:(Nr-1)
        ΔC = max(0.5 * (r[i+1] - r[i-1]), 1e-12)
        slopes[i] = mc_limiter(u[i] - u[i-1], u[i+1] - u[i]) / ΔC
    end
    return nothing
end

mutable struct IS2Diagnostics
    linear_failures::Int
    eigen_failures::Int
    warned_linear::Int
    warned_eigen::Int
    # cell-steps that started outside |ν^r| < n u^τ, where FIVO_NU_RAPIDITY falls back to the additive update
    nu_rapidity_fallbacks::Int
    steps::Int            # time steps taken by solve_IS2
end

IS2Diagnostics() = IS2Diagnostics(0, 0, 0, 0, 0, 0)

function _warn_or_fail_solver!(kind::Symbol, diagnostics::IS2Diagnostics, τ::Float64, r::Float64;
    message::AbstractString,
    fail_fast::Bool,
    max_solver_warnings::Int,
    details...)
    if kind === :linear
        diagnostics.linear_failures += 1
        warned = diagnostics.warned_linear
        if warned < max_solver_warnings
            diagnostics.warned_linear += 1
            @warn message τ=τ r=r details...
        end
    else
        diagnostics.eigen_failures += 1
        warned = diagnostics.warned_eigen
        if warned < max_solver_warnings
            diagnostics.warned_eigen += 1
            @warn message τ=τ r=r details...
        end
    end

    fail_fast && error("$message at τ=$τ, r=$r")
    return nothing
end

# --- Transport coefficients ---
function build_eos(kind::String)
    k = lowercase(kind)
    if k in ("lattice", "latticehrg", "lhrg")
        return LatticeHRGEOS()
    elseif k in ("conformal", "conformalhq", "chq")
        return ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
    elseif k in ("running", "runningconformal", "rconformal")
        return RunningConformalHQEOS()
    else
        @warn "Unknown EOS, falling back to LatticeHRGEOS" kind=kind
        return LatticeHRGEOS()
    end
end

@inline function _bessel_kx_safe(z)
    z <= 0.0 && return (0.0, 0.0)
    K1x = safe_besselkx(1, z)
    K2x = safe_besselkx(2, z)
    return K1x, K2x
end

# The charm density from a tabulated Bessel function. An equation of state without `hq_density` is asked directly.
@inline _density_bessel(T::Float64, eos) = 0.0
@inline _charm_density(T::Float64, μ::Float64, eos, K2n::Float64) = eos_Pne(T, μ, eos)[2]
@inline function _density_bessel(T::Float64, eos::LatticeHRGEOS)
    x = hq_bessel_argument(max(T, T_MIN), eos)
    return isfinite(x) && x > 0.0 ? safe_besselkx(2, x) : 0.0
end
@inline function _charm_density(T::Float64, μ::Float64, eos::LatticeHRGEOS, K2n::Float64)
    Tm = max(T, T_MIN)
    x = hq_bessel_argument(Tm, eos)
    return isfinite(x) && x > 0.0 ? hq_density(Tm, μ, eos, K2n) : 0.0
end

"""
    transport_all(T, α, DsT_val, eos) -> (; n, dn_dα, dn_dT, κ, τn, τM, τΠ, ηM, Ds)

Charm density in fm⁻³ and transport coefficients at temperature `T` in GeV and fugacity `α`. The relaxation times
and D_s are in fm.
"""
function transport_all(T::Float64, α::Float64, DsT_val::Float64, eos)
    K1x, K2x = _bessel_kx_safe(hq_mass(eos) / max(T, T_MIN))
    return _transport(T, α, DsT_val, eos, K1x, K2x, _density_bessel(T, eos))
end

# `transport_all` with the Bessel functions of m/T passed in.
@inline function _transport(T::Float64, α::Float64, DsT_val::Float64, eos, K1x::Float64, K2x::Float64, K2n::Float64)
    Tm = max(T, T_MIN)
    m  = hq_mass(eos)
    z  = m / Tm

    μ  = α * Tm
    n_val = max(_charm_density(Tm, μ, eos, K2n), 0.0)

    # n and its derivatives contain the canonical factor f_can of the equation of state. κ is grand-canonical.
    transport_norm = hasproperty(eos, :g_hq) ? eos.g_hq : 6.0
    cf = hasproperty(eos, :canon_factor) ? eos.canon_factor : 1.0

    # Boltzmann fugacity: dn/dα = n
    dn_dα = n_val

    dn_dT = abs(K2x) > 1e-30 ? n_val / Tm * (3.0 + z * K1x / K2x) : 0.0

    # κ = D_s n with the canonical factor divided out
    κ = DsT_val / Tm * (HQ_KAPPA_RESONANCE_FACTOR * n_val / cf) / fmGeV

    # τ_n = D_s I₃₁/(T P₀) = D_s z K₃/K₂ (Eq. (30) of arXiv:2205.07692). It is a ratio of moments, so the
    # degeneracy cancels.
    τn = _tauN(Tm, z, DsT_val, K1x, K2x)

    # optional convention with a factor 1/g_hq (FIVO_IS2_TAUN_DEGENERACY)
    if IS2_TAUN_DEGENERACY
        τn /= transport_norm
    end

    # FIVO_IS2_TAUN_SCALE, τ_M is left alone
    τn *= IS2_TAUN_SCALE

    # keep κ/(τ_n dn/dα) ≤ 1 (FIVO_IS2_CAUSAL_COEFF)
    if IS2_CAUSAL_COEFF && dn_dα > 0.0 && τn > 0.0
        τn = max(τn, κ / dn_dα)
    end

    Ds = DsT_val / Tm / fmGeV

    # τ_M = (D_s/2) [6z K₁ + (z² + 24) K₂]/[z K₁ + 4K₂] = (D_s z/2) K₄/K₃ and η_M = (D_s T z/2) K₃/K₂, both without
    # the degeneracy, as τ_n. Their ratio is τ_M/τ_n = K₄K₂/(2K₃²), 0.55 at T = 0.156 GeV and 1/2 at large z.
    denom = z * K1x + 4 * K2x
    if abs(denom) > 1e-30
        τM = Ds / 2 * (6*z*K1x + (z^2 + 24)*K2x) / denom
        ηM = abs(K2x) > 1e-30 ? (Ds*Tm/2) * (4 + z*K1x/K2x) : 0.0
        if IS2_TAUM_DEGENERACY            # only together with IS2_TAUN_DEGENERACY
            τM /= transport_norm
            ηM /= transport_norm
        end
    else
        τM = max(τn / 2, 0.0)
        ηM = 0.0
    end

    # Relaxation time of Π_Q, equal to τ_M by default. With IS2_TAUPI_REL it is τ_M [5/2 − (3/2) K₃²/(K₂K₄)], which
    # is ≥ τ_M and tends to τ_M at large z. K₃ and K₄ follow from K₁ and K₂ by the recurrence, and the
    # exponential scaling of the Bessel functions cancels in the ratio.
    τΠ = τM
    if IS2_TAUPI_REL && z > 0.0 && abs(K2x) > 1e-30
        K3x = K1x + (4 / z) * K2x
        K4x = K2x + (6 / z) * K3x
        d24 = K2x * K4x
        if abs(d24) > 1e-300
            τΠ = τM * max(1.0, 2.5 - 1.5 * K3x^2 / d24)
        end
    end

    return (n=n_val, dn_dα=dn_dα, dn_dT=dn_dT, κ=κ, τn=τn, τM=τM, τΠ=τΠ, ηM=ηM, Ds=Ds)
end

# --- The medium at one time ---
"""
    MediumColumn(nr)

What the solver needs of the medium at one time on one set of radii: T, u^r and their gradients, D_sT, the Bessel
functions of m/T and, where sources are needed, the enthalpy chain of the consistent closures. `update_medium!` refills
it when the time changes. Runge–Kutta stages 2 and 3 share a time, and so do stage 4 and the next step's stage 1.
"""
mutable struct MediumColumn
    τ::Float64
    T::Vector{Float64}
    ur::Vector{Float64}
    dtT::Vector{Float64}
    drT::Vector{Float64}
    drur::Vector{Float64}
    dtur::Vector{Float64}
    DsT::Vector{Float64}
    K1x::Vector{Float64}
    K2x::Vector{Float64}
    K2n::Vector{Float64}
    h0::Vector{Float64}
    hp0::Vector{Float64}
    K234::Vector{NTuple{3, Float64}}
end
MediumColumn(nr::Int) = MediumColumn(NaN, (zeros(nr) for _ in 1:12)..., fill((0.0, 0.0, 0.0), nr))

# Run `f(range, k)` over 1:n in chunks, k = 1, 2, … naming the chunk. The result does not depend on the chunks.
function _in_chunks(f::F, n::Int, nchunks::Int) where {F}
    nchunks <= 1 && return f(1:n, 1)
    Threads.@threads for k in 1:nchunks
        f((((k - 1) * n) ÷ nchunks + 1):((k * n) ÷ nchunks), k)
    end
    return nothing
end

function update_medium!(col::MediumColumn, τ::Float64, radii::Vector{Float64}, bg::IS2Background;
                        DsT, T_floor::Float64, eos, nchunks::Int = 1, source::Bool = true)
    col.τ === τ && return nothing
    chain = source && (IS2_CONSISTENT_FM[] || IS2_CONSISTENT_M2[])
    m2 = source && IS2_CONSISTENT_M2[]
    m = hq_mass(eos)
    _in_chunks(length(radii), nchunks) do range, _
        @inbounds for i in range
            T, ur, dtT, drT, drur, dtur = bg_fields(bg, τ, radii[i])
            T = max(T, T_floor)
            col.T[i] = T; col.ur[i] = ur
            col.dtT[i] = dtT; col.drT[i] = drT; col.drur[i] = drur; col.dtur[i] = dtur
            D = DsT isa Function ? Float64(DsT(T)) : Float64(DsT)     # a constant or a law D_sT(T)
            col.DsT[i] = D
            col.K1x[i], col.K2x[i] = _bessel_kx_safe(m / max(T, T_MIN))
            col.K2n[i] = _density_bessel(T, eos)
            chain && ((col.h0[i], col.hp0[i]) = hq_h_chain(T, D, eos))
            m2 && (col.K234[i] = hq_K234(T, m))
        end
    end
    col.τ = τ
    return nothing
end

@inline _transport_at(col::MediumColumn, i::Int, α::Float64, eos) =
    _transport(col.T[i], α, col.DsT[i], eos, col.K1x[i], col.K2x[i], col.K2n[i])

@inline function _state_to_q!(q::Vector{Float64}, α::Vector{Float64}, νr::Vector{Float64},
    grid::IS2Grid1D, col::MediumColumn; eos)
    @inbounds for i in eachindex(grid.r)
        T = col.T[i]
        n_val = _charm_density(T, α[i] * T, eos, col.K2n[i])
        uτ, ur, _ = _u_from_ur(col.ur[i])
        q[i] = grid.r[i] * (uτ * max(n_val, 0.0) + (ur / uτ) * νr[i])
    end
    return nothing
end

@inline function _build_q_flux!(flux_q::Vector{Float64}, q::Vector{Float64}, νr::Vector{Float64},
    grid::IS2Grid1D, faces::MediumColumn)
    Nr = length(grid.r)
    flux_q[1] = 0.0

    @inbounds for i in 2:Nr
        uτface, _, vface = _u_from_ur(faces.ur[i])
        if vface >= 0.0
            Jtau_up = q[i - 1] / max(grid.r[i - 1], 1e-12)
            nu_up = νr[i - 1]
        else
            Jtau_up = q[i] / max(grid.r[i], 1e-12)
            nu_up = νr[i]
        end
        Jr_face = vface * Jtau_up + nu_up / (uτface^2)
        flux_q[i] = grid.rF[i] * Jr_face
    end

    uτface, _, vface = _u_from_ur(faces.ur[Nr + 1])
    Jtau_up = q[Nr] / max(grid.r[Nr], 1e-12)
    nu_up = νr[Nr]
    Jr_face = vface * Jtau_up + nu_up / (uτface^2)
    flux_q[Nr + 1] = grid.rF[Nr + 1] * Jr_face
    return nothing
end

@inline function _transport_update_q!(q::Vector{Float64}, q_old::Vector{Float64}, flux_q::Vector{Float64},
    τ::Float64, dt::Float64, grid::IS2Grid1D)
    τ_safe = max(τ, 1e-12)
    @inbounds for i in eachindex(grid.r)
        q[i] = q_old[i] - dt * (((flux_q[i + 1] - flux_q[i]) / grid.dr[i]) + q_old[i] / τ_safe)
    end
    return nothing
end

@inline function _recover_alpha_from_q!(α::Vector{Float64}, q::Vector{Float64}, νr::Vector{Float64},
    grid::IS2Grid1D, col::MediumColumn; eos)
    @inbounds for i in eachindex(grid.r)
        r = grid.r[i]
        T = col.T[i]
        uτ, ur, _ = _u_from_ur(col.ur[i])
        Jtau = q[i] / max(r, 1e-12)
        # Bound on the current (FIVO_IS2_NU_BOUND). An oversized ν^r makes the density recovered from J^τ,
        #     n = (J − a ν)/u^τ,   a = u^r/u^τ,
        # reach its floor, and charge is lost there. n is linear in ν^r, so |ν^r| ≤ f n closes to the window
        #     −f J/(u^τ − f a) ≤ ν^r ≤ f J/(u^τ + f a).
        # In the "lrf" frame, |ν^r| ≤ f n u^τ, the u^τ in both denominators is replaced by 1.
        if IS2_NU_BOUND > 0.0
            f = IS2_NU_BOUND
            a = ur / uτ
            if Jtau <= 0.0
                IS2_JTAU_NEG[] += 1
                # the charge of this cell is inconsistent: drop the current, or floor the charge (FIVO_IS2_JTAU_FLOOR)
                if IS2_JTAU_FLOOR > 0.0 && IS2_VACUUM_NREF[] > 0.0
                    Jtau = IS2_JTAU_FLOOR * IS2_VACUUM_NREF[]
                else
                    νr[i] = 0.0
                end
            end
            if Jtau > 0.0
                den = IS2_NU_BOUND_LRF ? 1.0 : uτ
                hi = f * Jtau / (den + f * a)
                lo = (den - f * a) > 0.0 ? -f * Jtau / (den - f * a) : -hi
                (νr[i] > hi || νr[i] < lo) && (IS2_NU_BOUND_HITS[] += 1)
                # The smooth map is the identity below the knee and a tanh above it, with matched value and derivative.
                # A plain b tanh(ν/b) would damp ν^r everywhere, because the map is applied once per step.
                if IS2_NU_BOUND_SMOOTH
                    b = νr[i] >= 0.0 ? hi : -lo
                    if b > 0.0
                        κb = IS2_NU_BOUND_KNEE * b
                        x  = abs(νr[i])
                        x > κb && (νr[i] = sign(νr[i]) *
                                   (κb + (b - κb) * tanh((x - κb) / max(b - κb, 1e-300))))
                    end
                else
                    νr[i] = clamp(νr[i], lo, hi)
                end
            end
        end
        nu_tau = (ur / uτ) * νr[i]
        n_val = max((Jtau - nu_tau) / uτ, 1e-300)

        # Cone projection (FIVO_IS2_CONE_PROJECT). N^μ = n u^μ + ν^μ is timelike for |ν*_r| < n. A pair outside
        # |ν*_r| ≤ f n is moved to the closest point of that ray,
        #     (n', ν*') = (n + f|ν*|)/(1 + f²) · (1, f sign ν*),
        # which is the identity on the ray. It changes n and therefore does not conserve the charge of the cell.
        if IS2_CONE_PROJECT > 0.0
            f = IS2_CONE_PROJECT
            νstar = νr[i] / uτ
            if abs(νstar) > f * n_val
                IS2_CONE_HITS[] += 1
                np = (n_val + f * abs(νstar)) / (1.0 + f * f)
                if np > 0.0
                    n_val  = np
                    νr[i]  = sign(νstar) * f * np * uτ
                end
            end
        end
        n_eq = max(_charm_density(T, 0.0, eos, col.K2n[i]), 1e-300)
        # the evolved field itself is floored, as it is also the exported one
        α[i] = _alpha_floor(log(n_val / n_eq))
    end
    return nothing
end

@inline function _tauN(Tm, z, DsT_val, K1x, K2x)
    z <= 0.0 && return 0.0
    K3x = K1x + 4.0/z * K2x
    # the combination below cancels at large z, where it equals 48 K₃/z²
    z > 50.0 && return min(DsT_val * z * (K2x > 0.0 ? K3x / K2x : 1.0) / Tm / fmGeV, 1e20)
    K4x = K2x + 6.0/z * K3x
    K5x = K3x + 8.0/z * K4x
    num = 2*K1x - 3*K3x + K5x
    den = max(abs(K2x), TINY)
    ratio = num / den * sign(K2x == 0 ? 1.0 : K2x)
    z3_over_Tm = z^3 / Tm
    if !isfinite(z3_over_Tm) || z3_over_Tm > 1e50
        z3_over_Tm = 1e50
    end
    τ_GeVinv = (DsT_val / 48.0) * z3_over_Tm * ratio
    if !isfinite(τ_GeVinv) || abs(τ_GeVinv) > 1e50
        return 1e50 * sign(τ_GeVinv)
    end
    return τ_GeVinv / fmGeV
end

# --- The 5×5 system and its characteristic speeds ---
# The state is U = [α, ν^r, π_Q^r, π_Q^⊥, Π_Q] and the system is At ∂_τU + Ax ∂_rU + src = 0.

# Largest |eigenvalue| of B = At⁻¹Ax. Rows 3–5 of B vanish, so its spectrum is that of the leading 2×2 block and
# three zeros. For real distinct eigenvalues this is what LAPACK's geevx computes on the 5×5 matrix, operation by
# operation, with the balancing of dgebal and the real branch of dlanv2. Any other case goes to LAPACK.
@inline function _max_signal_speed(B::Matrix{Float64})
    if all(isfinite, B)
        c = _block_speed(B[1,1], B[1,2], B[2,1], B[2,2])
        isnan(c) || return c
    end
    cmax = 0.0
    for ev in eigvals(B)
        rv = abs(ev)
        isfinite(rv) && (cmax = max(cmax, rv))
    end
    return cmax
end

@inline function _block_speed(a::Float64, b::Float64, c::Float64, d::Float64)
    (b == 0.0 || c == 0.0) && return NaN
    again = true
    while again
        again = false
        for i in 1:2
            cn, rn = i == 1 ? (hypot(a, c), hypot(a, b)) : (hypot(b, d), hypot(c, d))
            (cn == 0.0 || rn == 0.0) && continue
            g = rn / 2; f = 1.0; s = cn + rn
            while cn < g
                f *= 2; cn *= 2; rn /= 2; g /= 2
            end
            g = cn / 2
            while g >= rn
                f /= 2; cn /= 2; g /= 2; rn *= 2
            end
            (cn + rn) >= 0.95 * s && continue
            again = true
            if i == 1
                b /= f; c *= f
            else
                c /= f; b *= f
            end
        end
    end
    ulp = eps(Float64)
    abs(c) <= floatmin(Float64) * (2 / ulp) && return NaN
    abs(c) <= ulp * (abs(a) + abs(d)) && return NaN
    temp = a - d
    (temp == 0.0 && (b < 0) != (c < 0)) && return NaN
    p = 0.5 * temp
    bcmax = max(abs(b), abs(c))
    bcmis = min(abs(b), abs(c)) * copysign(1.0, b) * copysign(1.0, c)
    scale = max(abs(p), bcmax)
    z = (p / scale) * p + (bcmax / scale) * bcmis
    z >= 4.0 * ulp || return NaN
    z = p + copysign(sqrt(scale) * sqrt(z), p)
    return max(abs(d + z), abs(d - (bcmax / z) * bcmis))
end

# Scratch arrays of one task.
struct IS2Workspace
    At::Matrix{Float64}
    Ax::Matrix{Float64}
    B::Matrix{Float64}
    src::Vector{Float64}
    src_term::Vector{Float64}
    ipiv::Vector{LinearAlgebra.BlasInt}
    U::Vector{Float64}
    U_left::Vector{Float64}
    U_right::Vector{Float64}
    jump::Vector{Float64}
    D::Vector{Float64}
end
IS2Workspace() = IS2Workspace(zeros(5, 5), zeros(5, 5), zeros(5, 5), zeros(5), zeros(5), zeros(LinearAlgebra.BlasInt, 5),
                              zeros(5), zeros(5), zeros(5), zeros(5), zeros(5))

# B = At⁻¹Ax and src_term = At⁻¹src. Rows 3–5 are trivial, so only the leading 2×2 block has to be eliminated.
# The operations and their order are those of LAPACK's getrf and getrs on the 5×5 system, so the result is the same to
# the last bit. Returns false where a row exchange is needed or the block is singular, and LAPACK takes over.
@inline function _solve_block!(B::Matrix{Float64}, src_term::Vector{Float64}, At::Matrix{Float64}, Ax::Matrix{Float64},
                               src::Vector{Float64})
    a11, a12, a21, a22 = At[1,1], At[1,2], At[2,1], At[2,2]
    (isfinite(a11) && abs(a11) > floatmin(Float64) && abs(a21) <= abs(a11)) || return false
    inv11 = 1 / a11
    l = a21 * inv11
    u22 = a22 - l * a12
    (isfinite(u22) && abs(u22) > floatmin(Float64)) || return false
    inv22 = 1 / u22
    @inbounds for c in 1:5
        x2 = fma(-l, Ax[1,c], Ax[2,c]) * inv22
        B[2,c] = x2
        B[1,c] = fma(-a12, x2, Ax[1,c]) * inv11
    end
    x2 = fma(-l, src[1], src[2]) / u22
    src_term[2] = x2
    src_term[1] = fma(-a12, x2, src[1]) / a11
    return true
end

# The reduced system at point `j` of the medium column `col`, radius r: fills ws.B = At⁻¹Ax and ws.src_term = At⁻¹src.
# Returns (status, largest signal speed, charm density, smallest pivot), status :ok, :linear or :eigen.
function _build_reduced_system!(
    ws::IS2Workspace,
    U::Vector{Float64},
    col::MediumColumn,
    j::Int,
    r::Float64,
    bg::IS2Background;
    T_cM_min::Float64,
    eos,
    use_cM::Bool,
    cm_dtz::Float64 = 0.0,           # ∂_τ(π_Q^r + Π_Q) of the previous stage, for the consistent c_M force
    cm_drz::Float64 = 0.0,           # ∂_r(π_Q^r + Π_Q) from the limited slopes
    source::Bool = true,             # false at the faces, where only B is used
)
    At, Ax, B, src, src_term = ws.At, ws.Ax, ws.B, ws.src, ws.src_term
    τ = col.τ
    T, ur_val = col.T[j], col.ur[j]
    dtT, drT, drur, dtur = col.dtT[j], col.drT[j], col.drur[j], col.dtur[j]

    α_safe = _alpha_floor(U[1])
    tp = _transport_at(col, j, α_safe, eos)
    κ_eff = bg.kappa_spl === nothing ? tp.κ : bg_kappa(bg, τ, r, tp.κ)
    τn_eff = bg.tau_diff_spl === nothing ? tp.τn : bg_tau_diff(bg, τ, r, tp.τn)
    # c_M = D_s/T, the back-coupling of the second moments onto ν^r, switched off below T_cM_min
    cM = (use_cM && T > T_cM_min) ? (IS2_CM_SIGN * tp.Ds / T) : 0.0
    # with the consistent first moment the c_M force is a source (below), so the matrix entries are zero
    cM_matrix = (IS2_CONSISTENT_FM[] && use_cM) ? 0.0 : cM

    r_safe = max(abs(r), 1e-6)
    r3 = r_safe^3
    r4 = r_safe^4

    build_IS2_system!(At, Ax, src,
        (α_safe, U[2], U[3], _piQperp_physical(U[4], r_safe), U[5]),
        τ, r, ur_val, T, dtT, drT, drur, dtur,
        tp.n, tp.dn_dα, tp.dn_dT, κ_eff, τn_eff, tp.τM, tp.ηM, cM_matrix)

    # terms.nu_gradalpha = false removes the drive κ∇^⟨r⟩α = κ(u^τ)²∂_rα + κu^r u^τ∂_τα of the ν^r row
    if !IS2_TERMS[].nu_gradalpha
        At[2,1] = 0.0
        Ax[2,1] = 0.0
    end

    # the five sources of the consistent first moment, which leave At and Ax as they are
    if source && IS2_CONSISTENT_FM[]
        h_hqc, hp_hqc = hq_h_from_chain(T, col.DsT[j], τn_eff, col.h0[j], col.hp0[j])
        src[2] += hq_consistent_extras(τ, r_safe, ur_val, T, dtT, drT, drur, dtur,
                                       tp.n, tp.dn_dT, U[2], τn_eff, tp.Ds, h_hqc, hp_hqc;
                                       terms = IS2_TERMS[])
        # the c_M force, damped in the dilute exterior
        if cM != 0.0
            src[2] += cM * (tp.n / (tp.n + IS2_CM_NFLOOR)) *
                      hq_cm_force(τ, r_safe, ur_val, dtur, drur,
                                  U[3], _piQperp_physical(U[4], r_safe), U[5], cm_dtz, cm_drz)
        end
    end

    ax14 = Ax[1,4]; ax24 = Ax[2,4]; ax34 = Ax[3,4]; ax44 = Ax[4,4]; ax54 = Ax[5,4]
    @inbounds for row in 1:5
        At[row,4] *= r4
        Ax[row,4] *= r4
    end
    src[1] -= ax14 * (4.0 * r3 * U[4])
    src[2] -= ax24 * (4.0 * r3 * U[4])
    src[3] -= ax34 * (4.0 * r3 * U[4])
    src[4] -= ax44 * (4.0 * r3 * U[4])
    src[5] -= ax54 * (4.0 * r3 * U[4])

    # Rows 3–5 are set by `_second_moment_eigen_rhs!`. They are made trivial here to keep the solve for (α, ν^r)
    # well conditioned.
    @inbounds for row in 3:5
        for c in 1:5
            At[row,c] = 0.0
            Ax[row,c] = 0.0
        end
        At[row,row] = 1.0
        src[row] = 0.0
    end

    if !_solve_block!(B, src_term, At, Ax, src)
        # At is overwritten by its LU factors
        _, _, info = LAPACK.getrf!(At, ws.ipiv; check = false)
        if info != 0
            pivmin = minimum(k -> abs(At[k,k]), 1:5)
            return :linear, 0.0, tp.n, pivmin
        end
        LAPACK.getrs!('N', At, ws.ipiv, copyto!(B, Ax))
        LAPACK.getrs!('N', At, ws.ipiv, copyto!(src_term, src))
    end

    cmax = try
        _max_signal_speed(B)
    catch
        return :eigen, 0.0, tp.n, NaN
    end
    # The trivial rows 3–5 hide the wave between ν^r and the second moments that c_M ≠ 0 introduces. Its speed at high k
    # is v_M² = (4/3 + 5/3)(D_s/T) η_M/(τ_n τ_M) in the rest frame, with the channels of π_Q^r and Π_Q added. It is
    # boosted to the lab frame and enters the step size. It can exceed c for T ≳ 0.42 GeV, where this closure is acausal.
    if cM != 0.0
        vM_lrf = sqrt(max(0.0, (4.0/3.0 + 5.0/3.0) * (tp.Ds / T) * tp.ηM / (τn_eff * tp.τM)))
        vflow  = abs(ur_val) / sqrt(1.0 + ur_val^2)
        vM_lab = (vM_lrf + vflow) / (1.0 + vM_lrf * vflow)
        cmax = max(cmax, vM_lab)
    end
    return :ok, cmax, tp.n, NaN
end

@inline function _set_state!(U::Vector{Float64}, αv::Real, νrv::Real, piQrv::Real, piQperpv::Real, PiQv::Real)
    U[1] = αv
    U[2] = νrv
    U[3] = piQrv
    U[4] = piQperpv
    U[5] = PiQv
    return nothing
end

@inline _piQperp_regularized(qperp::Real, r::Real) = Float64(qperp)
# π_Q^⊥ is stored as the physical eigenvalue. Storing π_Q^⊥/r⁴ would amplify noise by r⁴ at large radii.
@inline _piQperp_physical(qperp::Real, r::Real) = Float64(qperp)
@inline _odd_regularized(u::Real, r::Real) = Float64(u) / max(Float64(r), 1e-12)
@inline _odd_physical(ureg::Real, r::Real) = Float64(ureg) * Float64(r)

@inline function _reconstruct_face_left!(U::Vector{Float64}, i::Int, grid::IS2Grid1D,
    α::Vector{Float64}, νr::Vector{Float64}, piQr::Vector{Float64}, piQperp::Vector{Float64}, PiQ_field::Vector{Float64},
    slopes::NTuple{5, Vector{Float64}})
    Δ = grid.r[i] - grid.rF[i]
    _set_state!(U,
        α[i] - Δ * slopes[1][i],
        _odd_physical(_odd_regularized(νr[i], grid.r[i]) - Δ * slopes[2][i], grid.rF[i]),
        _odd_physical(_odd_regularized(piQr[i], grid.r[i]) - Δ * slopes[3][i], grid.rF[i]),
        _piQperp_regularized(piQperp[i], grid.r[i]) - Δ * slopes[4][i],
        PiQ_field[i] - Δ * slopes[5][i],
    )
    return nothing
end

@inline function _reconstruct_face_right!(U::Vector{Float64}, i::Int, grid::IS2Grid1D,
    α::Vector{Float64}, νr::Vector{Float64}, piQr::Vector{Float64}, piQperp::Vector{Float64}, PiQ_field::Vector{Float64},
    slopes::NTuple{5, Vector{Float64}})
    Δ = grid.rF[i + 1] - grid.r[i]
    _set_state!(U,
        α[i] + Δ * slopes[1][i],
        _odd_physical(_odd_regularized(νr[i], grid.r[i]) + Δ * slopes[2][i], grid.rF[i + 1]),
        _odd_physical(_odd_regularized(piQr[i], grid.r[i]) + Δ * slopes[3][i], grid.rF[i + 1]),
        _piQperp_regularized(piQperp[i], grid.r[i]) + Δ * slopes[4][i],
        PiQ_field[i] + Δ * slopes[5][i],
    )
    return nothing
end

@inline function _set_origin_boundary_state!(U::Vector{Float64}, α::Vector{Float64}, piQperp::Vector{Float64}, PiQ_field::Vector{Float64})
    U[1] = α[1]
    U[2] = 0.0
    U[3] = 0.0
    U[4] = piQperp[1]
    U[5] = PiQ_field[1]
    return nothing
end

@inline function _set_outer_boundary_state!(U::Vector{Float64}, α::Vector{Float64}, νr::Vector{Float64}, piQr::Vector{Float64}, piQperp::Vector{Float64}, PiQ_field::Vector{Float64}, i::Int)
    _set_state!(U, α[i], νr[i], piQr[i], piQperp[i], PiQ_field[i])
    return nothing
end

@inline function _midpoint_state!(U_mid::Vector{Float64}, U_left::Vector{Float64}, U_right::Vector{Float64})
    @inbounds for k in 1:5
        U_mid[k] = 0.5 * (U_left[k] + U_right[k])
    end
    return nothing
end

@inline function _jump_state!(jump::Vector{Float64}, U_left::Vector{Float64}, U_right::Vector{Float64})
    @inbounds for k in 1:5
        jump[k] = U_right[k] - U_left[k]
    end
    return nothing
end

# --- Second moments ---
# Sets dU[3:5] for the eigenvalues π_Q^r, π_Q^⊥ and Π_Q. Each field is advected with v = u^r/u^τ and relaxes to its
# Navier–Stokes value, built from the gradients of ν^r. dν^r/dτ = dU[2] has to be known when this is called.
function _second_moment_eigen_rhs!(
    dU::NTuple{5, Vector{Float64}},
    α::Vector{Float64}, νr::Vector{Float64},
    piQr::Vector{Float64}, piQperp::Vector{Float64}, PiQ_field::Vector{Float64},
    grid::IS2Grid1D, col::MediumColumn; eos, range = 2:(length(grid.r) - 1))
    τ = col.τ
    @inbounds for i in range
        r = grid.r[i]
        T, ur = col.T[i], col.ur[i]
        dtT, drT, drur, dtur = col.dtT[i], col.drT[i], col.drur[i], col.dtur[i]
        tp = _transport_at(col, i, α[i], eos)
        tauM = tp.τM; tauPi = tp.τΠ; etaM = tp.ηM; n_local = tp.n
        if !(tauM > 0.0) || !(r > 0.0)
            dU[3][i] = 0.0; dU[4][i] = 0.0; dU[5][i] = 0.0; continue
        end
        ut = sqrt(1.0 + ur^2); v = ur / ut
        nur = νr[i]; piR = piQr[i]; piP = piQperp[i]; bPi = PiQ_field[i]
        dtnur = dU[2][i]
        drnur = (νr[i+1] - νr[i-1]) / (grid.r[i+1] - grid.r[i-1])     # central, as it enters a source
        # upwind gradients for the advection
        drR = v >= 0 ? (piQr[i]-piQr[i-1])/(grid.r[i]-grid.r[i-1]) : (piQr[i+1]-piQr[i])/(grid.r[i+1]-grid.r[i])
        drP = v >= 0 ? (piQperp[i]-piQperp[i-1])/(grid.r[i]-grid.r[i-1]) : (piQperp[i+1]-piQperp[i])/(grid.r[i+1]-grid.r[i])
        drB = v >= 0 ? (PiQ_field[i]-PiQ_field[i-1])/(grid.r[i]-grid.r[i-1]) : (PiQ_field[i+1]-PiQ_field[i])/(grid.r[i+1]-grid.r[i])
        ut2 = ut*ut; ut4 = ut2*ut2; ut5 = ut4*ut
        # The rows of Fluidum's HQ_const_BG_2nd_moment system, solved for ∂_τ and with the advection −v∂_r split off.
        # They contain the drive by ∇ν and the geometric couplings among the three moments.
        SrcR = (4*etaM*r*τ*(-(dtur*nur*ur^2) + ut*(drnur - drur*nur*ur + drnur*ur^2) + dtnur*(ur + ur^3))
                + 2*piP*tauM*(r + r*ur^2 - τ*ur*ut)*ut2 - 2*bPi*tauM*(r + r*ur^2 + τ*ur*ut)*ut2
                + piR*r*ut2*(-3*τ*ut + 2*tauM*ut2)) / (3*r*τ*tauM*ut4)
        SrcP = (-2*drnur*etaM*r*τ*ut4 + piP*(-3*r*τ + 4*τ*tauM*ur + 2*r*tauM*ut)*ut4
                + 2*(drur*etaM*nur*r*τ*ur*ut2 + bPi*tauM*(2*τ*ur - r*ut)*ut4
                     + r*ut*(-(etaM*τ*ur*(dtnur - dtur*nur*ur + dtnur*ur^2)) + piR*tauM*ut4))) / (3*r*τ*tauM*ut5)
        # Row of Π_Q. Only the drive ζ_Q θ_(ν), with ζ_Q = 5η_M/3, and the relaxation −Π_Q/(τ_M u^τ) are divided by a
        # relaxation time, and there IS2_TAUPI_REL replaces τ_M by τ_Π. At τ_Π = τ_M the two branches agree, and the
        # default keeps the single expression so that results do not change in the last bits.
        SrcB = if IS2_TAUPI_REL
            A_B = 5*dtur*etaM*nur*r*τ + ut2*(5*etaM*r*τ*(dtnur*ur + drnur*ut) - 3*bPi*r*τ*ut)
            G_B = ut2*(2*bPi*τ*ur*ut - 2*piP*(r + r*ur^2 - τ*ur*ut) - 2*piR*r*ut2 + 2*bPi*r*ut2)
            (A_B / tauPi + G_B) / (3*r*τ*ut4)
        else
            (5*dtur*etaM*nur*r*τ + ut2*(2*bPi*τ*tauM*ur*ut
                + 5*etaM*r*τ*(dtnur*ur + drnur*ut) - 2*piP*tauM*(r + r*ur^2 - τ*ur*ut)
                - 2*piR*r*tauM*ut2 + bPi*r*(-3*τ*ut + 2*tauM*ut2))) / (3*r*τ*tauM*ut4)
        end
        d3 = -v*drR + SrcR
        d4 = -v*drP + SrcP
        d5 = -v*drB + SrcB

        # The consistent second moment replaces the three rows above. ∂_rα is central, as it enters a source.
        if IS2_CONSISTENT_M2[]
            dralpha = (α[i+1] - α[i-1]) / (grid.r[i+1] - grid.r[i-1])
            h_m2, hp_m2 = hq_h_from_chain(T, col.DsT[i], tp.τn, col.h0[i], col.hp0[i])
            d3, d4, d5 = hq_consistent_m2_rhs(
                τ, r, ur, T, dtT, drT, drur, dtur,
                piR, piP, bPi, nur,
                (IS2_FREEZE_PDE_ALPHA && length(IS2_DTALPHA) >= i ? IS2_DTALPHA[i] : dU[1][i]),
                dralpha, dtnur, drnur, (drR, drP, drB),
                n_local, tp.τn, tp.Ds, h_m2, hp_m2, tauM, etaM, hq_mass(eos), col.K234[i];
                terms = IS2_TERMS[])
        end
        # damping in the dilute exterior, as for ν^r
        w = _vacuum_weight(n_local, T)
        dU[3][i] = d3*w; dU[4][i] = d4*w; dU[5][i] = d5*w
    end
    return nothing
end

# --- Rates ---
# Work arrays of a solve. `face_*` belong to the faces 2:Nr, `cell_*` to the cells. `D1, D2` and `J1, J2` are the first
# two rows of B·jump and of the jump at a face.
struct IS2Work
    slopes::NTuple{5, Vector{Float64}}
    dU::NTuple{5, Vector{Float64}}
    dU2::NTuple{5, Vector{Float64}}
    U_pred::NTuple{5, Vector{Float64}}
    odd_proxy_νr::Vector{Float64}
    odd_proxy_piQr::Vector{Float64}
    qperp_proxy::Vector{Float64}
    q_old::Vector{Float64}
    q_tmp::Vector{Float64}
    flux_q::Vector{Float64}
    cells::MediumColumn
    faces::MediumColumn
    r_faces::Vector{Float64}
    cell_status::Vector{Symbol}
    cell_c::Vector{Float64}
    cell_n::Vector{Float64}
    cell_piv::Vector{Float64}
    face_status::Vector{Symbol}
    face_c::Vector{Float64}
    face_n::Vector{Float64}
    face_piv::Vector{Float64}
    D1::Vector{Float64}
    D2::Vector{Float64}
    J1::Vector{Float64}
    J2::Vector{Float64}
    ws::Vector{IS2Workspace}
end

function IS2Work(grid::IS2Grid1D; nchunks::Int = clamp(length(grid.r) ÷ 64, 1, Threads.nthreads()))
    Nr = length(grid.r)
    v() = zeros(Nr)
    v5() = ntuple(_ -> zeros(Nr), 5)
    r_faces = copy(grid.rF)
    r_faces[1] = r_faces[2]            # the face on the axis carries no flux and is not evaluated
    return IS2Work(v5(), v5(), v5(), v5(), v(), v(), v(), v(), v(), zeros(Nr + 1),
                   MediumColumn(Nr), MediumColumn(Nr + 1), r_faces,
                   fill(:ok, Nr), v(), v(), v(), fill(:ok, Nr), v(), v(), v(), v(), v(), v(), v(),
                   [IS2Workspace() for _ in 1:nchunks])
end

# The face systems in `range` (faces 2:Nr, between cells i − 1 and i).
function _face_systems!(w::IS2Work, ws::IS2Workspace, range, α, νr, piQr, piQperp, PiQ_field,
                        grid::IS2Grid1D, bg::IS2Background; T_cM_min::Float64, eos, use_cM::Bool)
    @inbounds for i in range
        i == 1 && continue
        _reconstruct_face_right!(ws.U_left, i - 1, grid, α, νr, piQr, piQperp, PiQ_field, w.slopes)
        _reconstruct_face_left!(ws.U_right, i, grid, α, νr, piQr, piQperp, PiQ_field, w.slopes)
        _midpoint_state!(ws.U, ws.U_left, ws.U_right)
        _jump_state!(ws.jump, ws.U_left, ws.U_right)
        status, c, n, piv = _build_reduced_system!(ws, ws.U, w.faces, i, grid.rF[i], bg;
                                                   T_cM_min=T_cM_min, eos=eos, use_cM=use_cM, source=false)
        w.face_status[i] = status; w.face_c[i] = c; w.face_n[i] = n; w.face_piv[i] = piv
        if status === :ok
            if use_cM                                  # the second moments enter rows 1–2
                mul!(ws.D, ws.B, ws.jump)
                w.D1[i] = ws.D[1]; w.D2[i] = ws.D[2]
            else
                w.D1[i] = fma(ws.B[1,1], ws.jump[1], ws.B[1,2] * ws.jump[2])
                w.D2[i] = fma(ws.B[2,1], ws.jump[1], ws.B[2,2] * ws.jump[2])
            end
            w.J1[i] = ws.jump[1]; w.J2[i] = ws.jump[2]
        end
    end
    return nothing
end

# dα/dτ and dν^r/dτ in the cells of `range`.
function _cell_rates!(w::IS2Work, ws::IS2Workspace, range, dU, α, νr, piQr, piQperp, PiQ_field,
                      grid::IS2Grid1D, bg::IS2Background; T_cM_min::Float64, eos, use_cM::Bool)
    Nr = length(grid.r)
    slopes = w.slopes
    @inbounds for i in range
        r = grid.r[i]
        _set_state!(ws.U, α[i], νr[i], piQr[i], piQperp[i], PiQ_field[i])
        # gradients of π_Q^r + Π_Q for the consistent c_M force, the time derivative from the previous stage
        cm_dtz = 0.0; cm_drz = 0.0
        if IS2_CONSISTENT_FM[] && use_cM
            if length(IS2_CM_DT3[]) == Nr
                cm_dtz = IS2_CM_DT3[][i] + IS2_CM_DT5[][i]
            end
            cm_drz = piQr[i] / max(r, 1e-12) + r * slopes[3][i] + slopes[5][i]
        end
        status, c_center, n_local, piv = _build_reduced_system!(ws, ws.U, w.cells, i, r, bg;
            T_cM_min=T_cM_min, eos=eos, use_cM=use_cM, cm_dtz=cm_dtz, cm_drz=cm_drz)
        w.cell_status[i] = status; w.cell_c[i] = c_center; w.cell_n[i] = n_local; w.cell_piv[i] = piv

        if status === :ok
            B = ws.B
            rhs1 = 0.0; rhs2 = 0.0
            # Path-conservative drive inside the cell. The face fluctuations below use B·(face jump), which vanishes
            # for smooth fields. For a quasi-linear system without a conservative form the smooth part B·∂_rU has to
            # be added, otherwise ν^r loses its drive κ∂_rα. Only rows 1–2 are needed here.
            if IS2_DRIVE_ENABLE
                invr = 1.0 / max(r, 1e-12)
                gα = slopes[1][i]                       # ∂_rα
                gν = νr[i] * invr + r * slopes[2][i]    # ∂_rν^r, from the slope of ν^r/r
                rhs1 += B[1,1]*gα + B[1,2]*gν
                rhs2 += B[2,1]*gα + B[2,2]*gν
                # Rusanov dissipation 0.5·c·dr·∂²_rU. It damps the 2-cell mode of the centred drive. ν^r enters as ν^r/r.
                if 1 < i < Nr && IS2_DRIVE_DISSIP > 0
                    cd = 0.5 * IS2_DRIVE_DISSIP * min(c_center, IS2_MAX_SIGNAL_SPEED) / max(grid.dr[i], 1e-12)
                    rhs1 -= cd * (α[i+1] - 2*α[i] + α[i-1])
                    qm = νr[i-1] / max(grid.r[i-1], 1e-12); qp = νr[i+1] / max(grid.r[i+1], 1e-12)
                    rhs2 -= cd * r * (qp - 2*(νr[i]*invr) + qm)
                end
            end
            if i > 1 && w.face_status[i] === :ok
                c = w.face_c[i]
                rhs1 += 0.5 * (w.D1[i] + c * w.J1[i]) / max(grid.dr[i], 1e-12)
                rhs2 += 0.5 * (w.D2[i] + c * w.J2[i]) / max(grid.dr[i], 1e-12)
            end
            if i < Nr && w.face_status[i+1] === :ok
                c = w.face_c[i+1]
                rhs1 += 0.5 * (w.D1[i+1] - c * w.J1[i+1]) / max(grid.dr[i], 1e-12)
                rhs2 += 0.5 * (w.D2[i+1] - c * w.J2[i+1]) / max(grid.dr[i], 1e-12)
            end
            dU[1][i] = -(ws.src_term[1] + rhs1)
            dU[2][i] = -(ws.src_term[2] + rhs2)
        else
            dU[1][i] = 0.0; dU[2][i] = 0.0
        end

        # Damping in the dilute exterior, where At[1,1] = dn/dα ≈ n → 0 makes α ill-conditioned.
        w_vac = _vacuum_weight(n_local, w.cells.T[i])
        if w_vac < 1.0
            dU[1][i] *= w_vac
            dU[2][i] *= w_vac
        end

        # α comes from the charge transport after each full step, so its rate is not used for α itself. The consistent
        # second moment needs Dα and reads the stored rate.
        if IS2_FREEZE_PDE_ALPHA
            IS2_DTALPHA[i] = dU[1][i]
            dU[1][i] = 0.0
        end
    end
    return nothing
end

function _report_failures!(status::Vector{Symbol}, piv::Vector{Float64}, col::MediumColumn, α::Vector{Float64},
                           r::Vector{Float64}, diagnostics::IS2Diagnostics;
                           fail_on_linear_failure::Bool, fail_on_eigen_failure::Bool, max_solver_warnings::Int)
    for i in eachindex(status)
        status[i] === :ok && continue
        if status[i] === :linear
            _warn_or_fail_solver!(:linear, diagnostics, col.τ, r[i]; message="IS2 linear solve failed",
                fail_fast=fail_on_linear_failure, max_solver_warnings=max_solver_warnings,
                pivmin=piv[i], α=α[i], T=col.T[i], ur=col.ur[i])
        else
            _warn_or_fail_solver!(:eigen, diagnostics, col.τ, r[i]; message="IS2 eigensystem failed",
                fail_fast=fail_on_eigen_failure, max_solver_warnings=max_solver_warnings,
                α=α[i], T=col.T[i], ur=col.ur[i])
        end
    end
    return nothing
end

"""
Fill `dU[k][i]` with dU/dτ of field k at cell i, from the state at time `τ`. Returns the largest signal speed.
"""
function _compute_dUdt!(
    dU::NTuple{5, Vector{Float64}},
    α::Vector{Float64},
    νr::Vector{Float64},
    piQr::Vector{Float64},
    piQperp::Vector{Float64},
    PiQ_field::Vector{Float64},
    τ::Float64,
    grid::IS2Grid1D,
    bg::IS2Background,
    w::IS2Work;
    DsT,
    T_floor::Float64,
    T_cM_min::Float64,
    eos,
    use_cM::Bool,
    σ_KO::Float64,
    diagnostics::IS2Diagnostics,
    fail_on_linear_failure::Bool,
    fail_on_eigen_failure::Bool,
    max_solver_warnings::Int,
)
    Nr = length(grid.r)
    nchunks = length(w.ws)
    slopes = w.slopes
    update_medium!(w.cells, τ, grid.r, bg; DsT=DsT, T_floor=T_floor, eos=eos, nchunks=nchunks)
    update_medium!(w.faces, τ, w.r_faces, bg; DsT=DsT, T_floor=T_floor, eos=eos, nchunks=nchunks, source=false)

    # n_ref(τ) of the relative vacuum ramp
    if IS2_VACUUM_N_REL_HI > 0.0
        nref = 0.0
        @inbounds for i in 1:Nr
            n_i = _charm_density(w.cells.T[i], α[i] * w.cells.T[i], eos, w.cells.K2n[i])
            isfinite(n_i) && n_i > nref && (nref = n_i)
        end
        IS2_VACUUM_NREF[] = nref
    end

    odd_proxy_νr, odd_proxy_piQr, qperp_proxy = w.odd_proxy_νr, w.odd_proxy_piQr, w.qperp_proxy
    build_limited_slopes!(slopes[1], α, grid.r)
    @inbounds for i in eachindex(grid.r)
        odd_proxy_νr[i] = _odd_regularized(νr[i], grid.r[i])
        odd_proxy_piQr[i] = _odd_regularized(piQr[i], grid.r[i])
        qperp_proxy[i] = _piQperp_regularized(piQperp[i], grid.r[i])
    end
    build_limited_slopes!(slopes[2], odd_proxy_νr, grid.r)
    build_limited_slopes!(slopes[3], odd_proxy_piQr, grid.r)
    build_limited_slopes!(slopes[4], qperp_proxy, grid.r)
    build_limited_slopes!(slopes[5], PiQ_field, grid.r)
    if IS2_ORIGIN_ODD_FIRST_ORDER_CELLS > 0
        nfix = min(IS2_ORIGIN_ODD_FIRST_ORDER_CELLS, Nr)
        @inbounds for i in 1:nfix
            slopes[2][i] = 0.0
            slopes[3][i] = 0.0
        end
    end

    IS2_FREEZE_PDE_ALPHA && length(IS2_DTALPHA) != Nr && resize!(IS2_DTALPHA, Nr)
    _in_chunks(Nr, nchunks) do range, k
        _face_systems!(w, w.ws[k], range, α, νr, piQr, piQperp, PiQ_field, grid, bg;
                       T_cM_min=T_cM_min, eos=eos, use_cM=use_cM)
    end
    _in_chunks(Nr, nchunks) do range, k
        _cell_rates!(w, w.ws[k], range, dU, α, νr, piQr, piQperp, PiQ_field, grid, bg;
                     T_cM_min=T_cM_min, eos=eos, use_cM=use_cM)
    end
    report = (; fail_on_linear_failure, fail_on_eigen_failure, max_solver_warnings)
    _report_failures!(w.cell_status, w.cell_piv, w.cells, α, grid.r, diagnostics; report...)
    _report_failures!(w.face_status, w.face_piv, w.faces, α, w.r_faces, diagnostics; report...)

    max_charspeed = 0.0
    @inbounds for i in 1:Nr
        w.cell_status[i] === :ok && (max_charspeed = max(max_charspeed, _cfl_speed(w.cell_c[i], w.cell_n[i])))
        if i > 1 && w.face_status[i] === :ok && (w.cell_status[i-1] === :ok || w.cell_status[i] === :ok)
            max_charspeed = max(max_charspeed, _cfl_speed(w.face_c[i], w.face_n[i]))
        end
    end

    # The second moments. dU[2] is complete here.
    _in_chunks(Nr, nchunks) do range, _
        _second_moment_eigen_rhs!(dU, α, νr, piQr, piQperp, PiQ_field, grid, w.cells;
                                  eos=eos, range=max(first(range), 2):min(last(range), Nr - 1))
    end
    for k in 3:5
        dU[k][1] = 0.0; dU[k][Nr] = 0.0
    end

    # keep dπ_Q^r/dτ and dΠ_Q/dτ for the c_M force of the next stage, before the Kreiss–Oliger term is added
    if IS2_CONSISTENT_FM[] && use_cM
        if length(IS2_CM_DT3[]) != Nr
            IS2_CM_DT3[] = zeros(Nr); IS2_CM_DT5[] = zeros(Nr)
        end
        copyto!(IS2_CM_DT3[], dU[3]); copyto!(IS2_CM_DT5[], dU[5])
    end

    # Kreiss–Oliger dissipation against grid-scale oscillations, for each field
    #     −σ_KO/(16 dr) (U[i−2] − 4U[i−1] + 6U[i] − 4U[i+1] + U[i+2])
    if σ_KO > 0 && Nr > 4
        fields = (α, νr, piQr, piQperp, PiQ_field)
        dx = grid.dr[1]
        ko_fac = σ_KO / (16.0 * dx)
        @inbounds for k in 1:5
            if k == 2
                U = odd_proxy_νr
                for i in 3:(Nr-2)
                    stencil = U[i-2] - 4*U[i-1] + 6*U[i] - 4*U[i+1] + U[i+2]
                    dU[2][i] -= ko_fac * _odd_physical(stencil, grid.r[i])
                end
            elseif k == 3
                U = odd_proxy_piQr
                for i in 3:(Nr-2)
                    stencil = U[i-2] - 4*U[i-1] + 6*U[i] - 4*U[i+1] + U[i+2]
                    dU[3][i] -= ko_fac * _odd_physical(stencil, grid.r[i])
                end
            elseif k == 4
                U = qperp_proxy
                for i in 3:(Nr-2)
                    stencil = U[i-2] - 4*U[i-1] + 6*U[i] - 4*U[i+1] + U[i+2]
                    dU[4][i] -= ko_fac * stencil
                end
            else
                U = fields[k]
                for i in 3:(Nr-2)
                    dU[k][i] -= ko_fac * (U[i-2] - 4*U[i-1] + 6*U[i] - 4*U[i+1] + U[i+2])
                end
            end
        end
    end

    return max_charspeed
end

# --- Time step ---
"""
Advance the fields by `dt` with classical RK4. RK4 is stable for imaginary eigenvalues with |ω|dt ≤ 2√2, which the
oscillatory modes of c_M ≠ 0 need. Returns the largest signal speed.
"""
function step_IS2!(
    α::Vector{Float64},
    νr::Vector{Float64},
    piQr::Vector{Float64},
    piQperp::Vector{Float64},
    PiQ_field::Vector{Float64},
    τ::Float64, dt::Float64,
    grid::IS2Grid1D,
    bg::IS2Background,
    w::IS2Work;
    DsT,
    T_floor::Float64,
    T_cM_min::Float64,
    eos,
    use_cM::Bool,
    σ_KO::Float64,
    diagnostics::IS2Diagnostics,
    fail_on_linear_failure::Bool,
    fail_on_eigen_failure::Bool,
    max_solver_warnings::Int,
)
    Nr = length(grid.r)
    dU, dU2, U_pred = w.dU, w.dU2, w.U_pred
    medium = (; DsT, T_floor, eos, nchunks = length(w.ws))
    update_medium!(w.cells, τ, grid.r, bg; medium...)
    _state_to_q!(w.q_old, α, νr, grid, w.cells; eos=eos)
    rhs_kw = (; DsT, T_floor, T_cM_min, eos, use_cM, σ_KO, diagnostics,
              fail_on_linear_failure, fail_on_eigen_failure, max_solver_warnings)

    # FIVO_NU_RAPIDITY: φ = artanh(ν^r/N) with N = n u^τ fixed during the step. φ0[i] = NaN marks a cell that starts
    # outside |ν^r| < N and keeps the additive update.
    nurap = IS2_NU_RAPIDITY
    N0   = nurap ? Vector{Float64}(undef, Nr) : Float64[]
    φ0   = nurap ? Vector{Float64}(undef, Nr) : Float64[]
    φacc = nurap ? Vector{Float64}(undef, Nr) : Float64[]
    dφ   = nurap ? Vector{Float64}(undef, Nr) : Float64[]
    if nurap
        @inbounds for i in 1:Nr
            uτ, _, _ = _u_from_ur(w.cells.ur[i])
            n_eq = max(_charm_density(w.cells.T[i], 0.0, eos, w.cells.K2n[i]), 1e-300)
            N0[i] = max(n_eq * exp(α[i]) * uτ, 1e-300)
            x = νr[i] / N0[i]
            if abs(x) < 1.0 - 1e-12
                φ0[i] = atanh(x)
            else
                φ0[i] = NaN
                diagnostics.nu_rapidity_fallbacks += 1
            end
        end
    end
    # dφ/dτ from dν^r/dτ at the state `νs`
    @inline nu_dphi(dν, νs, i) = (x = νs / N0[i]; g = 1.0 - x*x;
                                  g <= 0.0 ? 0.0 : (dν / N0[i]) / g)
    # ν^r after φ has advanced from the start of the step by `h * s`
    @inline nu_from_phi(h, s, i, νfallback) = isnan(φ0[i]) ? νfallback :
                                              N0[i] * tanh(φ0[i] + h * s)

    # dU holds the slope of the current stage, U_pred its state, dU2 the sum k1 + 2k2 + 2k3 + k4.

    # Stage 1: k1 = f(τ, U)
    max_cs = _compute_dUdt!(dU, α, νr, piQr, piQperp, PiQ_field, τ, grid, bg, w; rhs_kw...)
    @inbounds for i in 1:Nr
        dU2[1][i] = dU[1][i]; dU2[2][i] = dU[2][i]; dU2[3][i] = dU[3][i]
        dU2[4][i] = dU[4][i]; dU2[5][i] = dU[5][i]
    end
    if nurap
        @inbounds for i in 1:Nr
            dφ[i] = nu_dphi(dU[2][i], νr[i], i); φacc[i] = dφ[i]
        end
    end

    # Stage 2: k2 = f(τ + dt/2, U + dt/2 * k1)
    @inbounds for i in 1:Nr
        U_pred[1][i] = α[i]         + 0.5*dt*dU[1][i]
        U_pred[2][i] = νr[i]        + 0.5*dt*dU[2][i]
        U_pred[3][i] = piQr[i]      + 0.5*dt*dU[3][i]
        U_pred[4][i] = piQperp[i]   + 0.5*dt*dU[4][i]
        U_pred[5][i] = PiQ_field[i] + 0.5*dt*dU[5][i]
    end
    if nurap
        @inbounds for i in 1:Nr
            U_pred[2][i] = nu_from_phi(0.5*dt, dφ[i], i, U_pred[2][i])
        end
    end
    max_cs = max(max_cs, _compute_dUdt!(dU, U_pred[1], U_pred[2], U_pred[3], U_pred[4], U_pred[5],
                                         τ + 0.5*dt, grid, bg, w; rhs_kw...))
    @inbounds for i in 1:Nr
        dU2[1][i] += 2*dU[1][i]; dU2[2][i] += 2*dU[2][i]; dU2[3][i] += 2*dU[3][i]
        dU2[4][i] += 2*dU[4][i]; dU2[5][i] += 2*dU[5][i]
    end
    if nurap                       # U_pred[2] still holds the state of k2
        @inbounds for i in 1:Nr
            dφ[i] = nu_dphi(dU[2][i], U_pred[2][i], i); φacc[i] += 2*dφ[i]
        end
    end

    # Stage 3: k3 = f(τ + dt/2, U + dt/2 * k2)
    @inbounds for i in 1:Nr
        U_pred[1][i] = α[i]         + 0.5*dt*dU[1][i]
        U_pred[2][i] = νr[i]        + 0.5*dt*dU[2][i]
        U_pred[3][i] = piQr[i]      + 0.5*dt*dU[3][i]
        U_pred[4][i] = piQperp[i]   + 0.5*dt*dU[4][i]
        U_pred[5][i] = PiQ_field[i] + 0.5*dt*dU[5][i]
    end
    if nurap
        @inbounds for i in 1:Nr
            U_pred[2][i] = nu_from_phi(0.5*dt, dφ[i], i, U_pred[2][i])
        end
    end
    max_cs = max(max_cs, _compute_dUdt!(dU, U_pred[1], U_pred[2], U_pred[3], U_pred[4], U_pred[5],
                                         τ + 0.5*dt, grid, bg, w; rhs_kw...))
    @inbounds for i in 1:Nr
        dU2[1][i] += 2*dU[1][i]; dU2[2][i] += 2*dU[2][i]; dU2[3][i] += 2*dU[3][i]
        dU2[4][i] += 2*dU[4][i]; dU2[5][i] += 2*dU[5][i]
    end
    if nurap
        @inbounds for i in 1:Nr
            dφ[i] = nu_dphi(dU[2][i], U_pred[2][i], i); φacc[i] += 2*dφ[i]
        end
    end

    # Stage 4: k4 = f(τ + dt, U + dt * k3)
    @inbounds for i in 1:Nr
        U_pred[1][i] = α[i]         + dt*dU[1][i]
        U_pred[2][i] = νr[i]        + dt*dU[2][i]
        U_pred[3][i] = piQr[i]      + dt*dU[3][i]
        U_pred[4][i] = piQperp[i]   + dt*dU[4][i]
        U_pred[5][i] = PiQ_field[i] + dt*dU[5][i]
    end
    if nurap
        @inbounds for i in 1:Nr
            U_pred[2][i] = nu_from_phi(dt, dφ[i], i, U_pred[2][i])
        end
    end
    max_cs = max(max_cs, _compute_dUdt!(dU, U_pred[1], U_pred[2], U_pred[3], U_pred[4], U_pred[5],
                                         τ + dt, grid, bg, w; rhs_kw...))
    @inbounds for i in 1:Nr
        dU2[1][i] += dU[1][i]; dU2[2][i] += dU[2][i]; dU2[3][i] += dU[3][i]
        dU2[4][i] += dU[4][i]; dU2[5][i] += dU[5][i]
    end
    if nurap
        @inbounds for i in 1:Nr
            φacc[i] += nu_dphi(dU[2][i], U_pred[2][i], i)
        end
    end

    # U += dt/6 (k1 + 2k2 + 2k3 + k4)
    c = dt / 6.0
    @inbounds for i in 1:Nr
        α[i]         = _alpha_floor(α[i] + c * dU2[1][i])
        νr[i]        = nurap ? nu_from_phi(c, φacc[i], i, νr[i] + c * dU2[2][i]) :
                               νr[i] + c * dU2[2][i]
        piQr[i]      += c * dU2[3][i]
        piQperp[i]   += c * dU2[4][i]
        PiQ_field[i] += c * dU2[5][i]
    end

    # Regularity at r = 0: α, π_Q^⊥ and Π_Q are even, ν^r and π_Q^r are treated as odd.
    if Nr >= 2
        fac = grid.r[1] / max(grid.r[2], 1e-12)
        α[1]         = α[2]
        νr[1]        = νr[2] * fac
        piQr[1]      = piQr[2] * fac
        piQperp[1]   = piQperp[2]
        PiQ_field[1] = PiQ_field[2]
    end

    if IS2_USE_Q_RECOVERY
        update_medium!(w.cells, τ + dt, grid.r, bg; medium...)       # already there after stage 4
        update_medium!(w.faces, τ + dt, w.r_faces, bg; medium..., source=false)
        _build_q_flux!(w.flux_q, w.q_old, νr, grid, w.faces)
        _transport_update_q!(w.q_tmp, w.q_old, w.flux_q, τ + dt, dt, grid)
        _recover_alpha_from_q!(α, w.q_tmp, νr, grid, w.cells; eos=eos)
        if Nr >= 2
            α[1] = α[2]
        end
    end

    return max_cs
end

# The shortest relaxation time of the current in the lab, τ_n/u^τ, over the cells that evolve.
function _relaxation_step(col::MediumColumn, α::Vector{Float64}, grid::IS2Grid1D, bg::IS2Background; eos)
    dt = Inf
    @inbounds for i in eachindex(grid.r)
        tp = _transport_at(col, i, _alpha_floor(α[i]), eos)
        _vacuum_weight(tp.n, col.T[i]) > 0.0 || continue
        τn = bg.tau_diff_spl === nothing ? tp.τn : bg_tau_diff(bg, col.τ, grid.r[i], tp.τn)
        τn > 0.0 && (dt = min(dt, τn / sqrt(1.0 + col.ur[i]^2)))
    end
    return dt
end

# --- Solver loop ---
function solve_IS2(
    grid::IS2Grid1D,
    α0::Vector{Float64}, νr0::Vector{Float64},
    piQr0::Vector{Float64}, piQperp0::Vector{Float64}, PiQ0::Vector{Float64},
    τ0::Float64, τf::Float64,
    bg::IS2Background;
    CFL::Float64, CFLτ::Float64, save_dt::Float64,
    log_every::Int = 50,
    DsT, T_floor::Float64, T_cM_min::Float64,
    eos, use_cM::Bool, σ_KO::Float64,
    fail_on_linear_failure::Bool = false,
    fail_on_eigen_failure::Bool = false,
    max_solver_warnings::Int = 20,
)
    Nr = length(grid.r)

    α = copy(α0); νr = copy(νr0)
    piQr = copy(piQr0); piQperp = copy(piQperp0); PiQ_field = copy(PiQ0)

    w = IS2Work(grid)
    diagnostics = IS2Diagnostics()

    τ = τ0; it = 0; next_dump = τ0 + save_dt

    # the initial state is always saved
    τs = Float64[τ]
    αs = Vector{Float64}[copy(α)]
    νrs = Vector{Float64}[copy(νr)]
    piQrs = Vector{Float64}[copy(piQr)]
    piQperps = Vector{Float64}[copy(piQperp)]
    PiQs = Vector{Float64}[copy(PiQ_field)]

    # first estimate of the signal speed, the flow velocity
    prev_charspeed = 0.0
    for i in 1:Nr
        ur_val = bg_ur(bg, τ, grid.r[i])
        uτ = sqrt(1.0 + ur_val^2)
        prev_charspeed = max(prev_charspeed, abs(ur_val / uτ))
    end
    if use_cM
        # with c_M the characteristic speeds of the initial state
        update_medium!(w.cells, τ, grid.r, bg; DsT=DsT, T_floor=T_floor, eos=eos, nchunks=length(w.ws))
        ws = w.ws[1]
        for i in 1:max(1, Nr÷20):Nr
            _set_state!(ws.U, _alpha_floor(α[i]), νr[i], piQr[i], piQperp[i], PiQ_field[i])
            status, c_state, n_state, _ = _build_reduced_system!(ws, ws.U, w.cells, i, grid.r[i], bg;
                T_cM_min=T_cM_min, eos=eos, use_cM=use_cM)
            status === :ok && (prev_charspeed = max(prev_charspeed, _cfl_speed(c_state, n_state)))
        end
    end
    prev_charspeed = max(prev_charspeed, 1e-8)
    nsteps = 0

    while τ < τf - 1e-12
        nsteps += 1
        dt_adv = CFL * minimum(grid.dr) / prev_charspeed
        dt_tau = CFLτ * τ
        # explicit relaxation: stay inside the stability range of RK4 where τ_n is short
        update_medium!(w.cells, τ, grid.r, bg; DsT=DsT, T_floor=T_floor, eos=eos, nchunks=length(w.ws))
        Δτ = min(dt_adv, dt_tau, _relaxation_step(w.cells, α, grid, bg; eos=eos))
        if τ + Δτ > τf
            Δτ = τf - τ
        end

        τ_eval = τ + Δτ
        charspeed = step_IS2!(α, νr, piQr, piQperp, PiQ_field, τ, Δτ, grid, bg, w;
                  DsT=DsT, T_floor=T_floor, T_cM_min=T_cM_min,
                  eos=eos, use_cM=use_cM, σ_KO=σ_KO,
                  diagnostics=diagnostics,
                  fail_on_linear_failure=fail_on_linear_failure,
                  fail_on_eigen_failure=fail_on_eigen_failure,
                  max_solver_warnings=max_solver_warnings)
        prev_charspeed = max(charspeed, 1e-8)
        τ = τ_eval
        it += 1

        if τ >= next_dump - 1e-12
            push!(τs, τ); push!(αs, copy(α)); push!(νrs, copy(νr))
            push!(piQrs, copy(piQr)); push!(piQperps, copy(piQperp))
            push!(PiQs, copy(PiQ_field))
            next_dump += save_dt
        end

        if (it % log_every) == 0
            @info "IS2 progress" τ=τ Δτ=Δτ it=it charspeed=prev_charspeed
        end
    end

    if τs[end] != τ
        push!(τs, τ); push!(αs, copy(α)); push!(νrs, copy(νr))
        push!(piQrs, copy(piQr)); push!(piQperps, copy(piQperp))
        push!(PiQs, copy(PiQ_field))
    end

    diagnostics.steps = nsteps
    return τs, αs, νrs, piQrs, piQperps, PiQs, diagnostics
end

# --- Entry point ---
"""
    run_static_IS2_test(; background_file | background, terms = :default,
                          consistent_fm = nothing, consistent_m2 = nothing, kwargs...) -> Dict

Evolve the charm fields `(α, ν^r, π_Q^r, π_Q^⊥, Π_Q)` on a given background, a JLD2 file or an `IS2Background`.

`consistent_fm` and `consistent_m2` switch the consistent first and second moment, `nothing` keeps the current
setting. `terms` takes the per-term switches (any spec of `resolve_terms`, for example `without(:acceleration)`).
All three hold for this solve only. Among the other keywords, listed at `_run_static_IS2`, are `DsT` (a number or a
function of T), `τ0`, `τfinal`, `rmax` and `dump_dt` in fm, `Nr`, `init_mode`, `n_profile(r)`, `use_cM` and `eos`.

The result holds `"r_grid"`, `"t_grid"`, the arrays `"n"`, `"nur"`, `"alpha"`, `"piQr"`, `"piQperp"`, `"PiQ"`
[Nr × Nt], `"diagnostics"`, `"consistent_fm"`, `"consistent_m2"` and `"terms"`.
"""
function run_static_IS2_test(; terms = :default,
                               consistent_fm::Union{Nothing,Bool} = nothing,
                               consistent_m2::Union{Nothing,Bool} = nothing,
                               kwargs...)
    fm0 = IS2_CONSISTENT_FM[]; m20 = IS2_CONSISTENT_M2[]; t0 = IS2_TERMS[]
    try
        consistent_fm === nothing || (IS2_CONSISTENT_FM[] = consistent_fm)
        consistent_m2 === nothing || (IS2_CONSISTENT_M2[] = consistent_m2)
        son = sector_on_IS2()
        t = resolve_terms(terms; sector_on = son)
        check_terms(t, son; solver = "hydro_current_IS2")
        IS2_TERMS[] = t
        # counters of this solve
        IS2_NU_BOUND_HITS[] = 0; IS2_JTAU_NEG[] = 0; IS2_CONE_HITS[] = 0
        res = _run_static_IS2(; kwargs...)
        res["consistent_fm"] = IS2_CONSISTENT_FM[]
        res["consistent_m2"] = IS2_CONSISTENT_M2[]
        res["terms"] = t
        return res
    finally
        IS2_CONSISTENT_FM[] = fm0; IS2_CONSISTENT_M2[] = m20; IS2_TERMS[] = t0
    end
end

"""
    sector_on_IS2() -> (sector::Symbol -> Bool)

Which term sectors are on: diffusion always, the two consistent closures as set, and no medium sector.
"""
sector_on_IS2() = s -> s === :enable_diff ? true :
                       s === :consistent_fm ? IS2_CONSISTENT_FM[] :
                       s === :consistent_m2 ? IS2_CONSISTENT_M2[] : false

"""
    show_equations_IS2([io]; terms = :default, consistent_fm = nothing,
                       consistent_m2 = nothing, use_cM = false)

Print the charm system that `run_static_IS2_test` integrates with these settings. Every term is marked `[x]` or
`[ ]`, with its switch, and terms that vanish in radial symmetry are listed as such.
"""
show_equations_IS2(; kw...) = show_equations_IS2(stdout; kw...)
function show_equations_IS2(io::IO; terms = :default, consistent_fm::Union{Nothing,Bool} = nothing,
                            consistent_m2::Union{Nothing,Bool} = nothing, use_cM::Bool = false)
    fm = consistent_fm === nothing ? IS2_CONSISTENT_FM[] : consistent_fm
    m2 = consistent_m2 === nothing ? IS2_CONSISTENT_M2[] : consistent_m2
    son = s -> s === :enable_diff ? true : s === :consistent_fm ? fm : s === :consistent_m2 ? m2 : false
    t = resolve_terms(terms; sector_on = son)
    check_terms(t, son; solver = "hydro_current_IS2")
    mk(b) = b ? "[x]" : "[ ]"
    println(io, "FiVo 1+1D charm IS2 (main2IS2.jl) — on a given background T(τ,r), u^r(τ,r)")
    println(io, "  radial Milne (τ,r,φ,η), boost invariant; D = u^τ∂_τ + u^r∂_r; fields (α, ν^r, π_Q^r, π_Q^⊥, Π_Q)")
    println(io, "  charge       ∂_τ(τ r J^τ) + ∂_r(τ r J^r) = 0,  J^μ = n(α) u^μ + ν^μ   (conservative q-transport)")
    println(io, "  current      τ_n Δ^r_ν Dν^ν + ν^r = drive^r")
    for (n, s, _, what) in TERM_REGISTER
        (s === :enable_diff || s === :consistent_fm) || continue
        on = getfield(t, n) && son(s)
        println(io, "               ", mk(on), " ", what, "   terms.", n, s === :consistent_fm ? "  (consistent_fm)" : "")
    end
    fm || println(io, "               (consistent_fm = false: only the fugacity drive, the homogeneous-medium reduction)")
    println(io, "               ", mk(use_cM), " c_M D_s/T × ∇·(π_Q + Π_Q Δ)  second-moment back-coupling  use_cM")
    if m2
        println(io, "  2nd moment [x] consistent_m2: τ_M D p_i + p_i + S_i = 0 (transported triad l, φ̂, η̂)")
        for (n, s, _, what) in TERM_REGISTER
            s === :consistent_m2 || continue
            if n in ZERO_IN_RADIAL
                println(io, "               ≡0  ", what, "   terms.", n, "  (vanishes in radial symmetry)")
            else
                println(io, "               ", mk(getfield(t, n)), " ", what, "   terms.", n)
            end
        end
    else
        println(io, "  2nd moment [ ] consistent_m2 = false: the older rows (`_second_moment_eigen_rhs!`,",
                " Fluidum's HQ_const_BG_2nd_moment; not switchable term by term)")
    end
    println(io, "  regulators   vacuum ramp n_lo/n_hi = $(IS2_VACUUM_N_LO)/$(IS2_VACUUM_N_HI) fm⁻³, α floor $(IS2_ALPHA_MIN),",
            " ν bound $(IS2_NU_BOUND) ($(IS2_NU_BOUND_LRF ? "lrf" : "lab")), KO σ (kwarg σ_KO) — ENV, see README.md")
    return nothing
end

function _run_static_IS2(;
    background_file::Union{String,Nothing} = nothing,
    background::Union{IS2Background,Nothing} = nothing,
    DsT = 0.1163,   # a number or a function of T
    τ0::Float64  = 0.4,
    τfinal::Float64 = 8.0,
    Nr::Int = 300,
    rmax::Float64 = 25.0,
    CFL::Float64  = 0.15,
    CFLτ::Float64 = 0.03,
    dump_dt::Float64 = 0.1,
    T_floor::Float64 = 1e-6,
    init_mode::Symbol = :auto,
    n_profile = r -> exp(-r^2 / (2.0 * 4.0^2)),
    nur_profile = nothing,
    ic_dict = nothing,
    use_cM::Bool = false,
    T_cM_min::Float64 = 0.12,   # c_M is zero below this T [GeV], where it is stiff
    σ_KO::Float64 = 0.2,   # Kreiss–Oliger dissipation
    outdir::String = "",
    # canon_factor = 1 gives the grand-canonical density, so that κ = D_s n. Another factor multiplies n but not κ.
    eos = LatticeHRGEOS(canon_factor = 1.0),
    log_every::Int = 100,
    fail_on_linear_failure::Bool = false,
    fail_on_eigen_failure::Bool = false,
    max_solver_warnings::Int = 20,
)
    (background_file === nothing) == (background === nothing) &&
        error("run_static_IS2_test: give exactly one of `background_file` (a JLD2 bundle) " *
              "or `background` (an `IS2Background`, e.g. `analytic_background(T = (τ, r) -> …)`)")
    bg = background === nothing ? load_IS2_background(background_file) : background
    rmax_use = min(rmax, last(bg.r_grid))
    grid = IS2Grid1D(Nr, rmax_use)

    init_mode in (:auto, :background, :profile, :n_profile, :gaussian) ||
        error("run_static_IS2_test: init_mode = :$init_mode is not known (use :auto, :background or :profile)")
    (τ0 < first(bg.t_grid) - 1e-9 || τfinal > last(bg.t_grid) + 1e-9) &&
        @warn "run_static_IS2_test: the run leaves the background's time axis, where the edge values are used" τ0 τfinal t_grid = extrema(bg.t_grid)
    (bg.kappa_spl !== nothing || bg.tau_diff_spl !== nothing) &&
        @warn "run_static_IS2_test: the background's kappa_spline and tau_diff_spline replace κ and τ_n of DsT in the current"
    use_cM && !(IS2_CONSISTENT_FM[] && IS2_CONSISTENT_M2[]) &&
        @warn "run_static_IS2_test: use_cM needs consistent_fm = true and consistent_m2 = true, with one of them alone the system is ill-posed"

    use_background_ic = init_mode === :background || (init_mode === :auto && bg.α_spl !== nothing)

    # --- initial α and ν^r ---
    α = zeros(Nr)
    νr = zeros(Nr)
    for i in eachindex(grid.r)
        r = grid.r[i]
        if use_background_ic
            α[i], _, νr[i] = initial_state_from_background(bg, τ0, r, T_floor, eos)
        else
            T = max(bg_T(bg, τ0, r), T_floor)
            n_want = n_profile(r)
            _, n_eq0, _ = eos_Pne(T, 0.0, eos)
            α[i] = n_eq0 > TINY ? _alpha_floor(log(max(n_want / n_eq0, TINY))) : 0.0
            νr[i] = nur_profile === nothing ? 0.0 : Float64(nur_profile(r))
        end
    end

    # --- initial second moments, zero without `ic_dict` ---
    piQr = zeros(Nr)
    piQperp = zeros(Nr)
    PiQ_field = zeros(Nr)

    if ic_dict !== nothing
        ic_r = Float64.(ic_dict["r_grid"])
        for (field, ic_key) in ((piQr, "piQr"), (PiQ_field, "PiQ"))
            ic_vals = Float64.(ic_dict[ic_key])
            itp = extrapolate(interpolate((ic_r,), ic_vals, Gridded(Linear())), Flat())
            for i in eachindex(grid.r)
                field[i] = itp(grid.r[i])
            end
        end
        piQperp_vals = Float64.(ic_dict["piQperp"])
        piQperp_itp = extrapolate(interpolate((ic_r,), piQperp_vals, Gridded(Linear())), Flat())
        for i in eachindex(grid.r)
            piQperp[i] = piQperp_itp(grid.r[i])
        end
        if Nr >= 2
            piQperp[1] = piQperp[2]
        end
    end

    @info "Starting IS2 evolution" Nr=Nr rmax=rmax_use τ0=τ0 τfinal=τfinal DsT=DsT use_cM=use_cM T_cM_min=T_cM_min σ_KO=σ_KO

    # Drop the stored rates of a previous solve, whose arrays can have the same length.
    IS2_CM_DT3[] = Float64[]; IS2_CM_DT5[] = Float64[]

    τs, αs, νrs, piQrs, piQperps, PiQs, diagnostics = solve_IS2(
        grid, α, νr, piQr, piQperp, PiQ_field,
        τ0, τfinal, bg;
        CFL=CFL, CFLτ=CFLτ, save_dt=dump_dt, log_every=log_every,
        DsT=DsT, T_floor=T_floor, T_cM_min=T_cM_min, eos=eos, use_cM=use_cM, σ_KO=σ_KO,
        fail_on_linear_failure=fail_on_linear_failure,
        fail_on_eigen_failure=fail_on_eigen_failure,
        max_solver_warnings=max_solver_warnings)

    # --- result ---
    Nt = length(τs)
    n_arr      = zeros(Nr, Nt)
    nur_arr    = zeros(Nr, Nt)
    piQr_arr   = zeros(Nr, Nt)
    piQperp_arr = zeros(Nr, Nt)
    PiQ_arr    = zeros(Nr, Nt)
    alpha_arr  = zeros(Nr, Nt)

    for it in 1:Nt
        τ = τs[it]
        for i in 1:Nr
            T = max(bg_T(bg, τ, grid.r[i]), T_floor)
            α_val = clamp(αs[it][i], -200.0, 200.0)
            _, nv, _ = eos_Pne(max(T, T_MIN), α_val * max(T, T_MIN), eos)
            n_arr[i, it] = max(nv, 0.0)
            alpha_arr[i, it] = α_val
        end
        nur_arr[:, it]  .= νrs[it]
        piQr_arr[:, it] .= piQrs[it]
        PiQ_arr[:, it]  .= PiQs[it]
        @inbounds for i in 1:Nr
            piQperp_arr[i, it] = _piQperp_physical(piQperps[it][i], grid.r[i])
        end
    end

    results = Dict{String, Any}(
        "r_grid"  => copy(grid.r),
        "t_grid"  => copy(τs),
        "n"       => n_arr,
        "nur"     => nur_arr,
        "alpha"   => alpha_arr,
        "piQr"    => piQr_arr,
        "piQperp" => piQperp_arr,
        "PiQ"     => PiQ_arr,
        "diagnostics" => Dict(
            "steps" => diagnostics.steps,
            "linear_failures" => diagnostics.linear_failures,
            "eigen_failures" => diagnostics.eigen_failures,
            "nu_rapidity_fallbacks" => diagnostics.nu_rapidity_fallbacks,
            "nu_bound_hits" => IS2_NU_BOUND_HITS[],
            "jtau_nonpositive" => IS2_JTAU_NEG[],
            # cell-steps on which the cone projection changed the state
            "cone_projections" => IS2_CONE_HITS[],
        ),
    )

    if !isempty(outdir)
        mkpath(outdir)
        @info "IS2 results computed" τs_range=(first(τs), last(τs)) Nt=Nt diagnostics=results["diagnostics"]
    elseif diagnostics.linear_failures > 0 || diagnostics.eigen_failures > 0
        @warn "IS2 run completed with solver diagnostics" diagnostics=results["diagnostics"]
    end

    return results
end

end # module hydro_current_IS2
