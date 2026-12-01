# src/runtime_flags.jl: debugging, logging and repair switches read from the environment.
# They are read once and cached (`hydro_flags()`), and are all off by default.
# Booleans accept 1/true/yes/on and 0/false/no/off; anything else gives the default.

@inline function _env_bool(name::AbstractString, default::Bool)
    v = get(ENV, name, nothing)
    v === nothing && return default
    s = lowercase(String(v))
    s in ("1", "true", "yes", "on")  && return true
    s in ("0", "false", "no", "off") && return false
    return default
end

@inline function _env_int(name::AbstractString, default::Int)
    v = get(ENV, name, nothing)
    v === nothing && return default
    x = tryparse(Int, String(v))
    return x === nothing ? default : x
end

@inline function _env_float(name::AbstractString, default::Float64)
    v = get(ENV, name, nothing)
    v === nothing && return default
    x = tryparse(Float64, String(v))
    return x === nothing ? default : x
end

"""
    HydroFlags

Debugging, logging and repair switches. `hydro_flags()` returns the cached instance and
`hydro_flags(refresh=true)` reads the environment again. `tools/list_env_flags.jl` lists the variables.
"""
Base.@kwdef struct HydroFlags
    # admissibility and repair
    repair_theta::Bool = false                   # HYDRO_REPAIR_THETA
    srscale_margin::Float64 = 0.999              # HYDRO_SRSCALE_MARGIN

    # debug checks
    check_tcons::Bool = false                    # HYDRO_CHECK_TCONS
    check_tcons_every::Int = 50                  # HYDRO_CHECK_TCONS_EVERY
    check_tcons_i::Int = -1                      # HYDRO_CHECK_TCONS_I
    check_tcons_tol_rel::Float64 = 1e-6          # HYDRO_CHECK_TCONS_TOL_REL
    check_tcons_tol_abs::Float64 = 1e-10         # HYDRO_CHECK_TCONS_TOL_ABS

    # rescaling of S_r
    log_srscale::Bool = false                    # HYDRO_LOG_SRSCALE
    log_srscale_eps::Float64 = 0.01              # HYDRO_LOG_SRSCALE_EPS
    log_srscale_every::Int = 50                  # HYDRO_LOG_SRSCALE_EVERY
    dump_srscale::Bool = false                   # HYDRO_DUMP_SRSCALE

    # primitive recovery failures
    log_primfail::Bool = false                   # HYDRO_LOG_PRIMFAIL
    log_primfail_every::Int = 20                 # HYDRO_LOG_PRIMFAIL_EVERY
    dump_primfail::Bool = false                  # HYDRO_DUMP_PRIMFAIL

    # abort on the first event
    abort_on_first_primfail::Bool = false        # HYDRO_ABORT_ON_FIRST_PRIMFAIL
    abort_on_first_srscale::Bool = false         # HYDRO_ABORT_ON_FIRST_SRSCALE
    abort_srscale_min_tau::Float64 = 0.0         # HYDRO_ABORT_SRSCALE_MIN_TAU
    abort_srscale_eps::Float64 = 0.0             # HYDRO_ABORT_SRSCALE_EPS
    abort_srscale_post_eps::Float64 = 1e-6       # HYDRO_ABORT_SRSCALE_POST_EPS

    # debug output
    write_badmask::Bool = false                  # HYDRO_WRITE_BADMASK
end

const _HYDRO_FLAGS_CACHE = Ref{Union{Nothing,HydroFlags}}(nothing)

function hydro_flags(; refresh::Bool=false)::HydroFlags
    if refresh || (_HYDRO_FLAGS_CACHE[] === nothing)
        flags = HydroFlags(
            repair_theta = _env_bool("HYDRO_REPAIR_THETA", false),
            srscale_margin = clamp(_env_float("HYDRO_SRSCALE_MARGIN", 0.999), 0.0, 1.0),

            check_tcons = _env_bool("HYDRO_CHECK_TCONS", false),
            check_tcons_every = max(_env_int("HYDRO_CHECK_TCONS_EVERY", 50), 1),
            check_tcons_i = _env_int("HYDRO_CHECK_TCONS_I", -1),
            check_tcons_tol_rel = max(_env_float("HYDRO_CHECK_TCONS_TOL_REL", 1e-6), 0.0),
            check_tcons_tol_abs = max(_env_float("HYDRO_CHECK_TCONS_TOL_ABS", 1e-10), 0.0),

            log_srscale = _env_bool("HYDRO_LOG_SRSCALE", false),
            log_srscale_eps = max(_env_float("HYDRO_LOG_SRSCALE_EPS", 0.01), 0.0),
            log_srscale_every = max(_env_int("HYDRO_LOG_SRSCALE_EVERY", 50), 1),
            dump_srscale = _env_bool("HYDRO_DUMP_SRSCALE", false),

            log_primfail = _env_bool("HYDRO_LOG_PRIMFAIL", false),
            log_primfail_every = max(_env_int("HYDRO_LOG_PRIMFAIL_EVERY", 20), 1),
            dump_primfail = _env_bool("HYDRO_DUMP_PRIMFAIL", false),

            abort_on_first_primfail = _env_bool("HYDRO_ABORT_ON_FIRST_PRIMFAIL", false),
            abort_on_first_srscale = _env_bool("HYDRO_ABORT_ON_FIRST_SRSCALE", false),
            abort_srscale_min_tau = max(_env_float("HYDRO_ABORT_SRSCALE_MIN_TAU", 0.0), 0.0),
            abort_srscale_eps = max(_env_float("HYDRO_ABORT_SRSCALE_EPS", 0.0), 0.0),
            abort_srscale_post_eps = max(_env_float("HYDRO_ABORT_SRSCALE_POST_EPS", 1e-6), 0.0),

            write_badmask = _env_bool("HYDRO_WRITE_BADMASK", false),
        )
        _HYDRO_FLAGS_CACHE[] = flags
    end
    return _HYDRO_FLAGS_CACHE[]::HydroFlags
end

@inline sr_margin() = hydro_flags().srscale_margin

# --- axis cell ---
# The first physical cell sits at r = dr/2. With the default "1" it is treated like every other
# cell. With "0" its S_r and u^r are set to zero and its face is first order, which reproduces
# older results and makes that cell first-order accurate. The three changes are only consistent
# together (`apply_bc!`, `rhs!`, `reconstruct_muscl_prims!`).
const AXIS_CELL_EXACT = get(ENV, "FIVO_AXIS_CELL_EXACT", "1") == "1"
