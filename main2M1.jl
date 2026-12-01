module hydro_current_M1
# The charm current as a maximum-entropy (M1) moment system on a given background.
#
# The charm quarks are an ideal Jüttner gas with density n′, temperature T′ and flow u′ of their own,
#     N^μ = n′u′^μ,   T^{μν} = (e′ + P′)u′^μu′^ν − P′g^{μν},   e′ = n′ε̄(T′),   P′ = n′T′,
# and evolve by ∇_μ N^μ = 0 and ∇_μ T^{μν} = S^ν, with S^ν the drag and diffusion transfer. In Milne coordinates
# (boost invariant, azimuthally symmetric) with q_N = τrN^τ, Q_E = τrT^{ττ}, Q_M = τrT^{τr}:
#     ∂_τ q_N + ∂_r(τr N^r)    = 0
#     ∂_τ Q_E + ∂_r(τr T^{rτ}) = τr S^τ − r P′
#     ∂_τ Q_M + ∂_r(τr T^{rr}) = τr S^r + τ P′
# There are no relaxation times. The closure is algebraic.
#
# The primitives follow from one scalar root. With D = N^τ, X = T^{τr}/D, Y = T^{ττ}/D and h = ε̄ + T′,
#     V = X/√(h² + X²),   G(T′) = h² + X² − T′h − Y√(h² + X²) = 0,
# so |V| < 1 always. A state is realizable if T^{ττ}/N^τ ≥ √(M² + (T^{τr}/N^τ)²), the energy of a cold beam. Cells
# below that are placed on the bound and counted (`realizability_floor`).
#
# The drag rate is that of LangevInMedium.jl, η_D = T²/(M D_sT), converted to fm⁻¹ with ħc, and κ = 2MTη_D.
# The entry point is `run_static_M1_test`.

using LinearAlgebra
using Printf
using Logging
using JLD2
using SpecialFunctions

const _SRC = joinpath(@__DIR__, "src")
include(joinpath(_SRC, "utils.jl"))
include(joinpath(_SRC, "grid.jl"))
include(joinpath(_SRC, "constants.jl"))
include(joinpath(_SRC, "eos.jl"))
include(joinpath(_SRC, "io.jl"))

export run_static_M1_test, solve_M1, M1Grid1D, M1Background, load_M1_background

# --- Settings read from the environment ---
# FIVO_M1_TP_LO and FIVO_M1_TP_HI (GeV) are the range of T′ in the root search, FIVO_M1_N_FLOOR (fm⁻³) is the density
# below which a cell is empty. FIVO_M1_DSTT_LINEAR=1 (default 0) uses D_sT = SLOPE·max(T, TFO) + OFFSET instead of a
# constant. FIVO_M1_DIAG_TERMS=1 (default 0) stores the terms of the energy and momentum equations.
const M1_TP_LO   = parse(Float64, get(ENV, "FIVO_M1_TP_LO", "1e-5"))
const M1_TP_HI   = parse(Float64, get(ENV, "FIVO_M1_TP_HI", "5.0"))
const M1_N_FLOOR = parse(Float64, get(ENV, "FIVO_M1_N_FLOOR", "1e-300"))
const M1_DSTT_LINEAR = get(ENV, "FIVO_M1_DSTT_LINEAR", "0") == "1"
const M1_DSTT_SLOPE  = parse(Float64, get(ENV, "FIVO_M1_DSTT_SLOPE",  "1.765"))
const M1_DSTT_OFFSET = parse(Float64, get(ENV, "FIVO_M1_DSTT_OFFSET", "-0.159"))
const M1_DSTT_TFO    = parse(Float64, get(ENV, "FIVO_M1_DSTT_TFO",    "0.156"))
const M1_DIAG_TERMS  = get(ENV, "FIVO_M1_DIAG_TERMS", "0") == "1"
_grabdg(v, k, Nr) = (A = zeros(Nr, length(v)); for j in eachindex(v), i in 1:Nr; A[i, j] = v[j][k][i]; end; A)

# --- Grid and background ---
struct M1Grid1D
    r::Vector{Float64}
    rF::Vector{Float64}
    dr::Vector{Float64}
end

function M1Grid1D(Nr::Int, rmax::Float64)
    d = rmax/Nr
    M1Grid1D([(i - 0.5)*d for i in 1:Nr], [(i - 1)*d for i in 1:(Nr + 1)], fill(d, Nr))
end

struct M1Background
    r_grid::Vector{Float64}
    t_grid::Vector{Float64}
    T_spl::Any
    ur_spl::Any
    α_spl::Any
    n_spl::Any
    nur_spl::Any
end

function load_M1_background(path::AbstractString)
    isfile(path) || error("Background file not found: $path")
    jldopen(path, "r") do f
        _k(s) = haskey(f, s) ? s : haskey(f, s*"1") ? s*"1" : s
        _o(s) = (haskey(f, s) || haskey(f, s*"1")) ? f[_k(s)] : nothing
        v = _o("v_spline")
        ur = something(_o("ur_spline"), v === nothing ? Some(nothing) : UrFromV(v))
        ur === nothing && @warn "load_M1_background: no ur_spline and no v_spline, the medium is taken to be at rest" path
        M1Background(Float64.(f["r_grid"]), Float64.(f["t_grid"]), f[_k("T_spline")],
                     ur, something(_o("α_spline"), Some(_o("alpha_spline"))), _o("n_spline"), _o("nur_spline"))
    end
end

@inline function _clamp_eval(spl, r, τ, rg, tg)
    spl === nothing && return 0.0
    Float64(spl(clamp(Float64(r), first(rg), last(rg)), clamp(Float64(τ), first(tg), last(tg))))
end
@inline bg_T(bg::M1Background, τ, r)   = _clamp_eval(bg.T_spl,   r, τ, bg.r_grid, bg.t_grid)
@inline bg_ur(bg::M1Background, τ, r)  = _clamp_eval(bg.ur_spl,  r, τ, bg.r_grid, bg.t_grid)
@inline bg_al(bg::M1Background, τ, r)  = _clamp_eval(bg.α_spl,   r, τ, bg.r_grid, bg.t_grid)
@inline bg_n(bg::M1Background, τ, r)   = _clamp_eval(bg.n_spl,   r, τ, bg.r_grid, bg.t_grid)
@inline bg_nur(bg::M1Background, τ, r) = _clamp_eval(bg.nur_spl, r, τ, bg.r_grid, bg.t_grid)
@inline _u_from_ur(ur) = (sqrt(1.0 + Float64(ur)^2), Float64(ur))

# --- Jüttner scalars ---
@inline function _kx(z)
    zc = clamp(Float64(z), 1e-8, 700.0)
    (besselkx(1, zc), besselkx(2, zc))
end
"""Mean energy per particle of a Maxwell–Jüttner distribution at `Tp` in GeV, ε̄ = 3T′ + M K₁/K₂."""
@inline function ebar(Tp, M)
    Tc = max(Float64(Tp), M1_TP_LO)
    K1x, K2x = _kx(M/Tc)
    3*Tc + M*K1x/max(K2x, 1e-300)
end
@inline hpp(Tp, M) = ebar(Tp, M) + max(Float64(Tp), M1_TP_LO)

# h(T′), tabulated on a log grid because it is needed about 45 times per inversion.
const _NH = 8000
const _HT_LO, _HT_HI = M1_TP_LO, M1_TP_HI
const _HTAB = Ref{Vector{Float64}}(Float64[])
const _HSC  = Ref(0.0)
const _HMASS = Ref(0.0)
function _build_h_table!(M)
    (_HMASS[] == M && !isempty(_HTAB[])) && return nothing
    _HTAB[] = [hpp(T, M) for T in exp.(range(log(_HT_LO), log(_HT_HI); length = _NH))]
    _HSC[]  = (_NH - 1)/(log(_HT_HI) - log(_HT_LO))
    _HMASS[] = M
    return nothing
end
@inline function h_fast(Tp)
    t = (log(clamp(Tp, _HT_LO, _HT_HI)) - log(_HT_LO))*_HSC[] + 1
    k = clamp(floor(Int, t), 1, _NH - 1); θ = t - k
    H = _HTAB[]
    (1 - θ)*H[k] + θ*H[k + 1]
end

# --- Primitive recovery ---
"""
    recover(D, S, E, M) -> (n′, Tp, V, ok)

Rest-frame density, temperature and velocity `V = u′^r/u′^τ` of the charm gas from `D = N^τ`, `S = T^{τr}` and
`E = T^{ττ}`, by bisection on `G(T′)`. `ok = false` means that T′ left its range and was put on the edge: at the lower
one the state is not realizable, E/D < √(M² + (S/D)²).
"""
@inline function recover(D::Float64, S::Float64, E::Float64, M::Float64)
    D > M1_N_FLOOR || return (0.0, M1_TP_LO, 0.0, true)
    X = S/D; Y = E/D
    G(Tp) = (h = h_fast(Tp); h*h + X*X - Tp*h - Y*sqrt(h*h + X*X))
    if G(M1_TP_LO) > 0                       # not realizable
        h = h_fast(M1_TP_LO); R = sqrt(h*h + X*X); V = X/R
        return (D*sqrt(max(1 - V*V, 1e-300)), M1_TP_LO, V, false)
    end
    G(M1_TP_HI) < 0 && begin
        h = h_fast(M1_TP_HI); R = sqrt(h*h + X*X); V = X/R
        return (D*sqrt(max(1 - V*V, 1e-300)), M1_TP_HI, V, false)
    end
    lo, hi = M1_TP_LO, M1_TP_HI
    @inbounds for _ in 1:45                  # geometric bisection
        mid = sqrt(lo*hi)
        G(mid) < 0 ? (lo = mid) : (hi = mid)
    end
    Tp = sqrt(lo*hi)
    h  = h_fast(Tp); V = X/sqrt(h*h + X*X)
    Γ  = 1/sqrt(max(1 - V*V, 1e-300))
    return (D/Γ, Tp, V, true)
end

"""Milne fluxes (N^r, T^{rτ}, T^{rr}) and the pressure P′ from the primitives."""
@inline function fluxes(np::Float64, Tp::Float64, V::Float64)
    Γ  = 1/sqrt(max(1 - V*V, 1e-300))
    hh = h_fast(Tp)
    Pp = np*Tp
    Nr = np*Γ*V                       # N^r  = n′u′^r
    Trt = np*hh*Γ*Γ*V                 # T^{rτ} = (e′+P′)u′^r u′^τ
    Trr = np*hh*Γ*Γ*V*V + Pp          # T^{rr} = (e′+P′)(u′^r)² + P′
    return Nr, Trt, Trr, Pp
end

# --- Drag and diffusion source ---
# In the fluid rest frame, for charm with velocity w,
#     S_mom = −η_D M n w,   S_ene = η_D M n (T B − A),   A = ⟨v²⟩,   B = ⟨(3M² + 2p²)/E³⟩.
# S_mom needs no closure. A and B are tabulated over (T′, w). In equilibrium, w = 0 and T′ = T, the energy source vanishes.
const _NTP, _NWS = 96, 96
const _TPT = exp.(range(log(0.01), log(2.0); length = _NTP))
const _WST = collect(range(0.0, 0.999; length = _NWS))
const _ATAB = zeros(_NTP, _NWS)
const _BTAB = zeros(_NTP, _NWS)
const _SRC_MASS = Ref(0.0)

function _gauss_legendre(n::Int)
    x = zeros(n); w = zeros(n)
    for i in 1:n
        z = cos(π*(i - 0.25)/(n + 0.5)); pp = 0.0
        for _ in 1:100
            p0, p1 = 1.0, 0.0
            for j in 1:n
                p2 = p1; p1 = p0
                p0 = ((2j - 1)*z*p1 - (j - 1)*p2)/j
            end
            pp = n*(z*p0 - p1)/(z^2 - 1); dz = p0/pp; z -= dz
            abs(dz) < 1e-15 && break
        end
        x[i] = z; w[i] = 2/((1 - z^2)*pp^2)
    end
    (x, w)
end
const _XQ, _WQ = _gauss_legendre(160)
const _PANELS = ((0.0, 2.0), (2.0, 12.0), (12.0, 400.0))

"""`(A, B) = (⟨v²⟩, ⟨(3M² + 2p²)/E³⟩)` over the boosted Jüttner distribution at `(Tp, w)`, in the fluid frame."""
function source_moments(Tp::Float64, w::Float64, M::Float64)
    γ = 1/sqrt(max(1 - w*w, 1e-300)); a = γ/Tp; b = γ*w/Tp
    ps = M*abs(b)/sqrt(max(a*a - b*b, 1e-300))
    emax = -a*sqrt(M*M + ps*ps) + abs(b)*ps
    n = A = B = 0.0
    for (plo, phi) in _PANELS
        hw, mid = 0.5*(phi - plo), 0.5*(phi + plo)
        for i in eachindex(_XQ)
            p = mid + hw*_XQ[i]; wp = hw*_WQ[i]*p*p
            E = sqrt(M*M + p*p)
            for j in eachindex(_XQ)
                g = wp*_WQ[j]*exp(-a*E + b*p*_XQ[j] - emax)
                n += g; A += g*(p/E)^2; B += g*(3*M*M + 2*p*p)/E^3
            end
        end
    end
    (A/n, B/n)
end

function build_source_tables!(M::Float64)
    _SRC_MASS[] == M && return nothing
    Threads.@threads :static for k in 1:_NTP
        for l in 1:_NWS
            _ATAB[k, l], _BTAB[k, l] = source_moments(_TPT[k], _WST[l], M)
        end
    end
    _SRC_MASS[] = M
    return nothing
end

@inline function _bilin(T, Tp, w)
    tt = clamp((log(clamp(Tp, _TPT[1], _TPT[end])) - log(_TPT[1]))/(log(_TPT[end]) - log(_TPT[1]))*(_NTP - 1) + 1, 1, _NTP)
    ww = clamp(abs(w)/_WST[end]*(_NWS - 1) + 1, 1, _NWS)
    k = clamp(floor(Int, tt), 1, _NTP - 1); l = clamp(floor(Int, ww), 1, _NWS - 1)
    a, b = tt - k, ww - l
    (1-a)*(1-b)*T[k,l] + a*(1-b)*T[k+1,l] + (1-a)*b*T[k,l+1] + a*b*T[k+1,l+1]
end

"""Drag rate η_D in fm⁻¹ from D_sT, with 1/η_D = M·D_sT/T² as in LangevInMedium.jl."""
@inline eta_drag(T::Float64, M::Float64, DsT::Float64) = T*T/(M*max(DsT, 1e-12))*fmGeV

"""D_sT at temperature `T`. `DsT` is a number or a function of T, FIVO_M1_DSTT_LINEAR=1 uses the linear law."""
@inline function effective_DsT(T::Float64, DsT)
    DsT isa Function && return Float64(DsT(T))
    M1_DSTT_LINEAR || return Float64(DsT)
    M1_DSTT_SLOPE*max(T, M1_DSTT_TFO) + M1_DSTT_OFFSET
end

# --- Right-hand side ---
@inline minmod(a, b) = (a*b <= 0) ? 0.0 : (abs(a) < abs(b) ? a : b)

"""Minmod-limited left and right states of `u` at face `k`, between cells k and k + 1. A first-order scheme has a
numerical diffusivity λΔr/2, comparable to D_s on a typical grid."""
@inline function _faces(u, k, N)
    iL  = clamp(k, 1, N);     iR  = clamp(k + 1, 1, N)
    iLL = clamp(k - 1, 1, N); iRR = clamp(k + 2, 1, N)
    sL = minmod(u[iL] - u[iLL], u[iR] - u[iL])
    sR = minmod(u[iR] - u[iL],  u[iRR] - u[iR])
    (u[iL] + 0.5*sL, u[iR] - 0.5*sR)
end

"""
Rates of `U = (qN, QE, QM)`, the densities τr(N^τ, T^{ττ}, T^{τr}). Returns (n′, T′, V) of the cells. `nbad` counts the
cells in which `recover` returns `ok = false`.

`diag`, when given, receives per cell the flux, geometry and drag parts of ∂_τT^{τr} in slots 1–3 and of ∂_τT^{ττ} in
slots 4–6, in physical units. Contracted with ū_ν = (u^r, −u^τ) they give the force balance on the diffusion
current in the fluid rest frame, where the only source is ū_νS^ν = η_D M n w.
"""
function compute_dUdt!(dU, U, τ::Float64, grid::M1Grid1D, bg::M1Background;
                       M::Float64, DsT, T_floor::Float64, nbad::Ref{Int}, diag = nothing)
    Nr = length(grid.r); τs = max(τ, 1e-12)
    qN, QE, QM = U
    # primitives at the cell centres
    np = zeros(Nr); Tp = zeros(Nr); V = zeros(Nr)
    @inbounds for i in 1:Nr
        jac = τs*max(grid.r[i], 1e-12)
        n_, t_, v_, ok = recover(qN[i]/jac, QM[i]/jac, QE[i]/jac, M)
        np[i] = n_; Tp[i] = t_; V[i] = v_; ok || (nbad[] += 1)
    end
    for c in 1:3; fill!(dU[c], 0.0); end

    # --- fluxes ---
    # Rusanov on the physical densities, with the area in front:
    #     F = τ r_F [½(F_L + F_R) − ½λ(U_R − U_L)],   λ = 1.
    # The jump must not be taken of the τr-weighted densities. Their jump does not vanish for a constant density and
    # pumps charm through r = 0. λ = 1 bounds every characteristic speed.
    Dc = zeros(Nr); Ec = zeros(Nr); Mc = zeros(Nr)
    @inbounds for i in 1:Nr
        jac = τs*max(grid.r[i], 1e-12)
        Dc[i] = qN[i]/jac; Ec[i] = QE[i]/jac; Mc[i] = QM[i]/jac
    end
    Fp1 = Fp2 = Fp3 = 0.0
    @inbounds for k in 0:Nr
        jacf = τs*max(grid.rF[k + 1], 0.0)
        aL, aR = _faces(Dc, k, Nr); bL, bR = _faces(Ec, k, Nr); cL, cR = _faces(Mc, k, Nr)
        nL, tL, vL, _ = recover(aL, cL, bL, M)
        nR, tR, vR, _ = recover(aR, cR, bR, M)
        NrL, TrtL, TrrL, _ = fluxes(nL, tL, vL)
        NrR, TrtR, TrrR, _ = fluxes(nR, tR, vR)
        f1 = jacf*(0.5*(NrL  + NrR)  - 0.5*(aR - aL))
        f2 = jacf*(0.5*(TrtL + TrtR) - 0.5*(bR - bL))
        f3 = jacf*(0.5*(TrrL + TrrR) - 0.5*(cR - cL))
        if k >= 1
            dU[1][k] -= (f1 - Fp1)/grid.dr[k]
            dU[2][k] -= (f2 - Fp2)/grid.dr[k]
            dU[3][k] -= (f3 - Fp3)/grid.dr[k]
            if diag !== nothing
                jk = τs*max(grid.r[k], 1e-12)
                diag[1][k] = -(f3 - Fp3)/grid.dr[k]/jk
                diag[4][k] = -(f2 - Fp2)/grid.dr[k]/jk
            end
        end
        Fp1, Fp2, Fp3 = f1, f2, f3
    end

    # --- geometry and drag sources ---
    @inbounds for i in 1:Nr
        r = grid.r[i]
        Pp = np[i]*Tp[i]
        dU[2][i] -= r*Pp                      # −τr·P′/τ from Γ^τ_{ηη}T^{ηη}
        diag === nothing || (diag[5][i] = -r*Pp/(τs*max(r, 1e-12)))
        dU[3][i] += τs*Pp                     # +τr·P′/r from Γ^r_{φφ}T^{φφ}
        diag === nothing || (diag[2][i] = τs*Pp/(τs*max(r, 1e-12)))

        np[i] > M1_N_FLOOR || continue
        T = max(bg_T(bg, τ, r), T_floor)
        uτ, ur = _u_from_ur(bg_ur(bg, τ, r)); v = ur/uτ
        # velocity relative to the fluid
        w = clamp((V[i] - v)/(1 - V[i]*v), -0.999999, 0.999999)
        γw = 1/sqrt(1 - w*w)
        n_fluid = np[i]*γw                    # u·N = n′γ_w
        ηD = eta_drag(T, M, effective_DsT(T, DsT))
        A = _bilin(_ATAB, Tp[i], w); B = _bilin(_BTAB, Tp[i], w)
        Smom = -ηD*M*n_fluid*w
        Sene =  ηD*M*n_fluid*(T*B - A)
        # to Milne components: S^μ = S_ene u^μ + S_mom ū^μ with ū^μ = (u^r, u^τ)
        jac = τs*max(r, 1e-12)
        dU[2][i] += jac*(Sene*uτ + Smom*ur)
        dU[3][i] += jac*(Sene*ur + Smom*uτ)
        if diag !== nothing
            diag[3][i] = Sene*ur + Smom*uτ
            diag[6][i] = Sene*uτ + Smom*ur
        end
    end
    return np, Tp, V
end

# --- Driver ---
"""
    solve_M1(grid, α0, νr0, τ0, τf, bg; kwargs...) -> Dict

Evolve with SSP-RK2. The result has the keys of `run_static_IS2_test`, `"r_grid"`, `"t_grid"` and the [Nr × Nt] arrays
`"n"`, `"nur"`, `"alpha"`, and in addition `"Tprime"`, `"w"`, `"Ntau"` and the `"mom_*"`, `"ene_*"` diagnostics.
`"diagnostics"` holds the number of steps and `realizability_floor`, the number of cell evaluations whose T′ was put
on the edge of its range.
"""
function solve_M1(grid::M1Grid1D, α0::Vector{Float64}, νr0::Vector{Float64},
                  τ0::Float64, τf::Float64, bg::M1Background;
                  CFL::Float64 = 0.25, save_dt::Float64 = 0.1, DsT = 0.1163,
                  T_floor::Float64 = 1e-6, eos = LatticeHRGEOS(canon_factor = 1.0),
                  log_every::Int = 100, Tprime0 = nothing)
    Nr = length(grid.r); M = hq_mass(eos)
    _build_h_table!(M); build_source_tables!(M)

    # --- initial state ---
    # The boosted Jüttner state with the given (n, ν^r) at the temperature of the medium: w = ν^r/(n u^τ) and T′ = T.
    qN = zeros(Nr); QE = zeros(Nr); QM = zeros(Nr)
    for i in 1:Nr
        r = grid.r[i]; T = max(bg_T(bg, τ0, r), T_floor)
        _, n_eq, _ = eos_Pne(T, α0[i]*T, eos)
        n = max(n_eq, 0.0)
        uτ, ur = _u_from_ur(bg_ur(bg, τ0, r))
        w = n > M1_N_FLOOR ? clamp(νr0[i]/(n*uτ), -0.999999, 0.999999) : 0.0
        γw = 1/sqrt(1 - w*w)
        upτ = γw*(uτ + w*ur); upr = γw*(ur + w*uτ)
        np = n/γw                                        # so that u·N = n
        # `Tprime0` starts the charm at another temperature than the medium
        Tp0 = Tprime0 === nothing ? T : Float64(Tprime0 isa Function ? Tprime0(r) : Tprime0)
        hh = np*hpp(Tp0, M)
        jac = τ0*max(r, 1e-12)
        qN[i] = jac*np*upτ
        QE[i] = jac*(hh*upτ*upτ - np*Tp0)
        QM[i] = jac*(hh*upτ*upr)
    end

    U  = (qN, QE, QM)
    U1 = (similar(qN), similar(QE), similar(QM))
    dU = (similar(qN), similar(QE), similar(QM))
    nbad = Ref(0)
    dg = M1_DIAG_TERMS ? ntuple(_ -> zeros(Nr), 8) : nothing
    dgsnaps = Vector{NTuple{8,Vector{Float64}}}()
    τ = τ0; step = 0
    dr_min = minimum(grid.dr)
    snaps_τ = Float64[]; snaps = Vector{NTuple{6,Vector{Float64}}}()
    next_save = τ0

    while τ < τf - 1e-12
        dt = min(CFL*dr_min, τf - τ)                      # λ ≤ 1
        compute_dUdt!(dU, U, τ, grid, bg; M = M, DsT = DsT, T_floor = T_floor, nbad = nbad, diag = dg)
        # slots 7 and 8 hold ∂_τQ_E and ∂_τQ_M per unit τr
        if dg !== nothing
            for i in 1:Nr
                jj = max(τ, 1e-12)*max(grid.r[i], 1e-12)
                dg[7][i] = dU[2][i]/jj; dg[8][i] = dU[3][i]/jj
            end
        end
        for c in 1:3; @. U1[c] = U[c] + dt*dU[c]; end
        compute_dUdt!(dU, U1, τ + dt, grid, bg; M = M, DsT = DsT, T_floor = T_floor, nbad = nbad)
        for c in 1:3; @. U[c] = 0.5*(U[c] + U1[c] + dt*dU[c]); end
        τ += dt; step += 1

        if τ >= next_save - 1e-12 || τ >= τf - 1e-12
            push!(snaps_τ, τ); push!(snaps, _snapshot(U, τ, grid, bg, M, T_floor, eos))
            dg === nothing || push!(dgsnaps, ntuple(c -> copy(dg[c]), 8))
            next_save += save_dt
        end
        log_every > 0 && step % log_every == 0 &&
            @info @sprintf("M1 τ=%.3f dt=%.4f steps=%d floored=%d", τ, dt, step, nbad[])
    end

    # same keys and array orientation as `run_static_IS2_test`
    Nt = length(snaps_τ)
    grab(k) = (A = zeros(Nr, Nt); for j in 1:Nt, i in 1:Nr; A[i, j] = snaps[j][k][i]; end; A)
    return Dict{String,Any}(
        "r_grid" => copy(grid.r), "t_grid" => collect(snaps_τ),
        "n" => grab(1), "nur" => grab(2), "alpha" => grab(3),
        # temperature of the charm gas, its velocity relative to the fluid, and N^τ
        "Tprime" => grab(4), "w" => grab(5), "Ntau" => grab(6),
        "diagnostics" => Dict("realizability_floor" => nbad[], "steps" => step),
        # only with FIVO_M1_DIAG_TERMS=1
        "mom_flux" => M1_DIAG_TERMS ? _grabdg(dgsnaps, 1, Nr) : nothing,
        "mom_geom" => M1_DIAG_TERMS ? _grabdg(dgsnaps, 2, Nr) : nothing,
        "mom_drag" => M1_DIAG_TERMS ? _grabdg(dgsnaps, 3, Nr) : nothing,
        "ene_flux" => M1_DIAG_TERMS ? _grabdg(dgsnaps, 4, Nr) : nothing,
        "ene_geom" => M1_DIAG_TERMS ? _grabdg(dgsnaps, 5, Nr) : nothing,
        "ene_drag" => M1_DIAG_TERMS ? _grabdg(dgsnaps, 6, Nr) : nothing,
        "ene_ddt"  => M1_DIAG_TERMS ? _grabdg(dgsnaps, 7, Nr) : nothing,
        "mom_ddt"  => M1_DIAG_TERMS ? _grabdg(dgsnaps, 8, Nr) : nothing,
    )
end

"""Fluid-frame observables (n, ν^r, α, T′, w) and N^τ from the conserved state."""
function _snapshot(U, τ, grid::M1Grid1D, bg::M1Background, M, T_floor, eos)
    Nr = length(grid.r); τs = max(τ, 1e-12)
    n_a = zeros(Nr); ν_a = zeros(Nr); α_a = zeros(Nr); T_a = zeros(Nr); w_a = zeros(Nr)
    Nt_a = zeros(Nr)                                   # N^τ
    qN, QE, QM = U
    @inbounds for i in 1:Nr
        r = grid.r[i]; jac = τs*max(r, 1e-12)
        np, Tp, V, _ = recover(qN[i]/jac, QM[i]/jac, QE[i]/jac, M)
        T = max(bg_T(bg, τ, r), T_floor)
        uτ, ur = _u_from_ur(bg_ur(bg, τ, r)); v = ur/uτ
        w = np > M1_N_FLOOR ? clamp((V - v)/(1 - V*v), -0.999999, 0.999999) : 0.0
        γw = 1/sqrt(1 - w*w)
        n = np*γw                                   # u·N
        _, n_eq, _ = eos_Pne(T, 0.0, eos)
        n_a[i] = n
        ν_a[i] = n*w*uτ                             # the lab component, the rest-frame one is n w
        α_a[i] = n_eq > TINY && n > M1_N_FLOOR ? log(n/n_eq) : -700.0
        T_a[i] = Tp; w_a[i] = w
        Nt_a[i] = qN[i]/jac
    end
    (n_a, ν_a, α_a, T_a, w_a, Nt_a)
end

function run_static_M1_test(; background_file::String, DsT = 0.1163,
                            τ0::Float64 = 0.4, τfinal::Float64 = 8.0,
                            Nr::Int = 300, rmax::Float64 = 25.0, CFL::Float64 = 0.25,
                            dump_dt::Float64 = 0.1, T_floor::Float64 = 1e-6,
                            init_mode::Symbol = :auto,
                            n_profile = r -> exp(-r^2/(2.0*4.0^2)), nur_profile = nothing,
                            eos = LatticeHRGEOS(canon_factor = 1.0), log_every::Int = 100)
    bg = load_M1_background(background_file)
    grid = M1Grid1D(Nr, min(rmax, last(bg.r_grid)))
    use_bg = init_mode === :background || (init_mode === :auto && bg.α_spl !== nothing)

    α = zeros(Nr); νr = zeros(Nr)
    for i in 1:Nr
        r = grid.r[i]; T = max(bg_T(bg, τ0, r), T_floor)
        if use_bg
            α[i] = bg_al(bg, τ0, r); νr[i] = bg_nur(bg, τ0, r)
        else
            _, n_eq0, _ = eos_Pne(T, 0.0, eos)
            α[i] = n_eq0 > TINY ? log(max(n_profile(r)/n_eq0, TINY)) : 0.0
            νr[i] = nur_profile === nothing ? 0.0 : Float64(nur_profile(r))
        end
    end
    solve_M1(grid, α, νr, τ0, τfinal, bg; CFL = CFL, save_dt = dump_dt, DsT = DsT,
             T_floor = T_floor, eos = eos, log_every = log_every)
end

end # module hydro_current_M1
