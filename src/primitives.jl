# src/primitives.jl: primitive state, transport coefficients and the model struct

# --- primitives (dissipative fields in physical units) ---
struct PrimIdealVisc
    T::Float64
    mu::Float64
    ur::Float64
    n::Float64
    e::Float64
    P::Float64
    nur::Float64     # ν^r
    Pi::Float64      # Π
    piR::Float64     # shear along l = (u^r, u^τ)
    piEta::Float64   # τ² π^{ηη}
    ok::Bool
end

# --- transport models: η = ηs·s and τ_π = η/(Cs T s) ---
abstract type ShearViscosity end
abstract type BulkViscosity  end

struct LocalThermo{T}
    T::T
    mu::T
    n::T
    e::T
    P::T
    s::T
    cs2::T
end

@inline function local_thermo(T::Float64, μ::Float64, n::Float64, e::Float64, P::Float64, eos)
    s   = eos_entropy(T, μ, n, e, P)
    cs2 = eos_cs2(T, μ, eos)
    return LocalThermo(T, μ, n, e, P, s, cs2)
end

struct QGPViscosity{T} <: ShearViscosity
    ηs::T   # eta/s
    Cs::T   # C_s
end
struct ZeroViscosity <: ShearViscosity end

@inline viscosity(T, th::LocalThermo, ::ZeroViscosity) = 0.0
@inline τ_shear(T, th::LocalThermo, ::ZeroViscosity)   = 0.0

@inline function viscosity(T, th::LocalThermo, sh::QGPViscosity)
    s = max(th.s, 0.0)
    return max(sh.ηs, 0.0) * s * invfmGeV
end

@inline function τ_shear(T, th::LocalThermo, sh::QGPViscosity)
    η  = viscosity(T, th, sh)
    Ts = posden(T) * posden(th.s)
    return safe_div(η, (Ts * posden(sh.Cs)))
end

"""
    warn_if_acausal_shear(; enable_shear, eta_over_s, tauShear_coeff, solver)

Warn when the Israel–Stewart shear sector is acausal. With τ_π = η/(C_s T s) the coupling is
η/(τ_π(e+P)) = C_s at μ = 0, and for a conformal fluid causality of the longitudinal mode needs
c_s² + (4/3) C_s ≤ 1, so C_s ≤ 1/2. The bound loosens as c_s² drops below 1/3. An acausal theory is
unstable in a moving frame (Pu, Koide & Rischke, PRD 81 (2010) 114039). On viscous Gubser flow with
η/s = 0.1 the 1+1D solver is stable for C_s ≤ 0.6 and runs away at 0.8. The usual value is 0.2.
"""
function warn_if_acausal_shear(; enable_shear::Bool, eta_over_s::Real, tauShear_coeff::Real,
                               solver::AbstractString = "FiVo")
    if enable_shear && eta_over_s > 0 && tauShear_coeff > 0.5
        @warn "$solver: tauShear_coeff = C_s = $tauShear_coeff > 1/2 and the shear sector is acausal " *
              "(conformal IS needs η/(τ_π(e+P)) = C_s ≤ 1/2) and unstable in a moving frame. The usual value is 0.2." maxlog = 1
    end
    return nothing
end

struct ZeroBulkViscosity <: BulkViscosity end
@inline bulk_viscosity(T, th::LocalThermo, ::ZeroBulkViscosity) = 0.0
@inline τ_bulk(T, th::LocalThermo, ::ZeroBulkViscosity) = 0.0

# ζ/s = ζs/(1 + ((T - 0.175 GeV)/0.024 GeV)²) and τ_Π = ζ/(Cζ T s (1/3 - c_s²)²) + 0.1 fm
struct SimpleBulkViscosity{T} <: BulkViscosity
    ζs::T   # zeta/s peak height
    Cζ::T   # relaxation coefficient
end

@inline function bulk_viscosity(T, th::LocalThermo, b::SimpleBulkViscosity)
    peak = b.ζs / (1.0 + ((T - 0.175)/0.024)^2)
    return peak * invfmGeV * max(th.s, 0.0)
end

@inline function τ_bulk(T, th::LocalThermo, b::SimpleBulkViscosity)
    ζ  = bulk_viscosity(T, th, b)
    s  = posden(th.s)
    Δ  = max(abs(1/3 - th.cs2), 1e-8)
    return safe_div(ζ, (posden(T) * s * posden(b.Cζ))) * (1/Δ^2) + 0.1
end

# --- model ---
# The model holds the term switches of src/terms.jl. The guard is for scripts that include this
# file alone.
@isdefined(Terms) || include(joinpath(@__DIR__, "terms.jl"))

struct IdealDiffViscModel{EOS,LAY,PR,SH<:ShearViscosity,BU<:BulkViscosity}
    eos::EOS
    layout::LAY
    primrec::PR

    # charge diffusion
    enable_diff::Bool
    diffusion_drive::Symbol      # :alpha (ν_NS ∝ ∂r(μ/T)) or :n (density gradient at fixed α)
    kappa_coeff::Float64         # D_sT, dimensionless
    tauN_coeff::Float64
    deltaN_factor::Float64
    diff_dt_coeff::Float64
    shear_dt_coeff::Float64
    bulk_dt_coeff::Float64
    nur_clip_factor::Float64

    alpha_filter_eps::Float64
    nur_filter_eps::Float64
    alpha_smooth_len::Float64
    nur_smooth_len::Float64
    do_soft_project_nur::Bool

    do_axis_project_nur::Bool
    axis_project_nfit::Int
    advect_nur::Bool            # advect the stored ν with the fluxes
    relax_advect_nur::Bool      # advection inside the relaxation step

    # viscosity
    enable_shear::Bool
    enable_bulk::Bool
    shear::SH
    bulk::BU

    deltaPi_factor::Float64
    deltaShear_factor::Float64

    # Second-order couplings as dimensionless multiples of τΠ, τπ, τn. 0.0 switches one off.
    taupi_pi_factor::Float64      # τππ = factor * τπ
    lambda_Pi_pi_factor::Float64  # λΠπ = factor * τΠ
    lambda_pi_Pi_factor::Float64  # λπΠ = factor * τπ
    lambda_NN_factor::Float64     # λNN = factor * τn

    visc_filter_eps::Float64
    visc_smooth_len::Float64

    Pi_clip_factor::Float64
    pi_clip_factor::Float64

    advect_Pi::Bool
    advect_pi::Bool

    # advection of Π and π inside the relaxation step
    relax_advect_Pi::Bool
    relax_advect_pi::Bool

    # Closure of the charge current. :mis (default) relaxes ν^r towards ν_NS. :density_frame has no
    # ν^r field; μ follows from the charge density and diffusion is the flux
    # J^r_D = -κ (u^τ)² ∂_r α in rhs!.
    charge_mode::Symbol

    # true subtracts the five pressure-gradient sources of src/hq_consistent_firstmoment.jl from the
    # ν^r target. The default false keeps only the ∇α drive.
    consistent_fm::Bool
    # per-term switches (src/terms.jl)
    terms::Terms

    # Gaussian smoothing width (fm) of the ∂_τ u^r used in θ_full, the Navier–Stokes values and the
    # charge projector. 0.0 uses the raw backward difference. See `relax_dissipative!`.
    dtau_u_smooth_len::Float64
end


# Shorter constructors for older callers. 39 arguments end at relax_advect_pi, 40 at charge_mode and
# 42 at terms. The missing fields are :mis, false, Terms() and 0.0.
IdealDiffViscModel(eos, layout, primrec, rest::Vararg{Any,36}) =
    IdealDiffViscModel(eos, layout, primrec, rest..., :mis, false, Terms(), 0.0)
IdealDiffViscModel(eos, layout, primrec, rest::Vararg{Any,37}) =
    IdealDiffViscModel(eos, layout, primrec, rest..., false, Terms(), 0.0)
IdealDiffViscModel(eos, layout, primrec, rest::Vararg{Any,39}) =
    IdealDiffViscModel(eos, layout, primrec, rest..., 0.0)

@inline layout(model::IdealDiffViscModel) = model.layout
