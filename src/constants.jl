# src/constants.jl: global constants and the sign convention of the stored dissipative fields.
# Depends on Base only.



# --- units (GeV, fm) ---
const ħc     = 0.1973269804
const fmGeV  = 1 / ħc
const invfmGeV = ħc
const fmGeV3 = (1 / ħc)^3


const T_EOS_MIN = 1e-20  # floor of the equation-of-state evaluation (GeV)

# --- numerical limits (temperatures in GeV) ---
const T_MIN  = 1e-20

const T_SOLVE_MAX = 10.0
const Y_CAP       = 10000.0
const PHI_CAP     = 10000.0     # bound on φ = (μ - m)/T


# Vacuum values and floors
const E_VAC   = 1e-20
const D_VAC   = 0.0
const E_FLOOR = E_VAC

# Controls
const DO_MOOD         = true
const SANITIZE_SCOPE  = :local
const χ_SrE           = 0.99999999

const TINY = 1e-300  # positive in Float64

# Guard for denominators that must be positive (τ, r, uτ, T).
const EPS_POS = 1e-50

@inline posden(x::Float64) = x > EPS_POS ? x : EPS_POS
@inline safe_inv(x::Float64) = 1.0 / posden(x)
@inline safe_div(a::Float64, b::Float64) = a / posden(b)


# --- status of the primitive recovery (primrec.jl, diagnostics.jl) ---

@enum PrimRecReason::UInt8 begin
	PRR_UNSET = 0
	PRR_VACUUM = 1
	PRR_CONVERGED = 2
	PRR_NONFINITE_INITIAL = 3
	PRR_NONFINITE_JACOBIAN = 4
	PRR_LINSOLVE_FAILED = 5
	PRR_LINESEARCH_FAILED = 6
	PRR_EOS_INVALID = 7
	PRR_RESIDUAL_TOO_LARGE = 8
	PRR_MAXIT = 9
end


# --- sign convention: stored = DISS_SIGN * physical, DISS_SIGN = ±1 ---
const DISS_SIGN = 1.0

@inline phys_from_stored(x::Float64) = DISS_SIGN * x
@inline stored_from_phys(x::Float64) = DISS_SIGN * x
@inline phys_from_stored(x) = DISS_SIGN * x
@inline stored_from_phys(x) = DISS_SIGN * x
