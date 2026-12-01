# src/eos.jl: equations of state. `eos_Pne(T, μ, eos)` returns (P, n, e) with T and μ in GeV.
# Needs T_MIN, fmGeV3 and clamp, and Interpolations for TabulatedHQEOS.

const π2 = π^2

# --- scaled Bessel function e^x K_ν(x) ---
# SpecialFunctions.besselkx throws for x ≳ 1e10, and x = m_hq/T reaches 1.5e20 at the floor T_MIN.
# Above BESSELKX_ASYM_X the large-x expansion
#   e^x K_ν(x) = √(π/2x) [ 1 + (μ-1)/(8x) + (μ-1)(μ-9)/(2!(8x)²) + … ],  μ = 4ν²,
# is used, which there agrees with besselkx to 4e-16.
const BESSELKX_ASYM_X = 1.0e4

@inline function safe_besselkx(ν::Integer, x::Float64)
    (isfinite(x) && x > 0.0) || return 0.0
    x < BESSELKX_ASYM_X && return SpecialFunctions.besselkx(ν, x)
    μ  = 4.0 * float(ν)^2
    ix = 1.0 / (8.0 * x)
    s  = 1.0 + (μ - 1.0)*ix * (1.0 + (μ - 9.0)*ix/2.0 * (1.0 + (μ - 25.0)*ix/3.0))
    return sqrt(π/(2.0*x)) * s
end

# --- conformal light sector with Boltzmann heavy quarks ---
Base.@kwdef struct ConformalHQEOS
    g_eff::Float64 = 40.0
    m_hq::Float64  = 1.5
    g_hq::Float64  = 6.0

    # true converts the heavy-quark P, n and e to fm units like the light sector. The default false
    # leaves them in GeV units, as in older results.
    hq_times_fmGeV3::Bool = false
end

@inline hq_mass(eos::ConformalHQEOS) = eos.m_hq
@inline a_SB(eos::ConformalHQEOS) = (π2/90) * eos.g_eff
@inline eos_cs2(::Float64, ::Float64, ::ConformalHQEOS) = 1/3

@inline function eos_Pne(T::Float64, μ::Float64, eos::ConformalHQEOS)
    T  = max(T, T_MIN)

    Plight = a_SB(eos) * T^4 * fmGeV3
    elight = 3.0 * Plight

    m = hq_mass(eos)
    g = eos.g_hq
    x = m / T
    if !(isfinite(x)) || x <= 0.0
        return Plight, 0.0, elight
    end

    A   = g * m^2 / (2π^2)
    K2x = safe_besselkx(2, x)
    K1x = safe_besselkx(1, x)

    exp_arg = (μ - m) / T
    Efac    = exp(exp_arg)

    n_hq = A * T   * Efac * K2x
    P_hq = A * T^2 * Efac * K2x
    e_hq = A * T^2 * Efac * (3.0*K2x + x*K1x)

    if eos.hq_times_fmGeV3
        n_hq *= fmGeV3
        P_hq *= fmGeV3
        e_hq *= fmGeV3
    end

    return Plight + P_hq, n_hq, elight + e_hq
end


# --- light sector with broken conformality and Boltzmann heavy quarks ---
Base.@kwdef struct RunningConformalHQEOS
    g_eff::Float64 = 40.0
    δ::Float64     = 1e-4   # strength of the T² term
    T0::Float64    = 0.2   # GeV

    m_hq::Float64  = 1.5
    g_hq::Float64  = 6.0

    # see ConformalHQEOS
    hq_times_fmGeV3::Bool = false
end

@inline hq_mass(eos::RunningConformalHQEOS) = eos.m_hq
@inline a_SB(eos::RunningConformalHQEOS) = (π2/90) * eos.g_eff

@inline @fastmath function _Plight_elight(T::Float64, eos::RunningConformalHQEOS)
    a = a_SB(eos)
    b = a * eos.δ * eos.T0^2
    T2 = T*T
    T4 = T2*T2
    Plight = (a*T4 + b*T2) * fmGeV3
    elight = (3.0*a*T4 + b*T2) * fmGeV3
    return Plight, elight
end

@inline function eos_Pne(T::Float64, μ::Float64, eos::RunningConformalHQEOS)
    T = max(T, T_MIN)

    Plight, elight = _Plight_elight(T, eos)

    m = hq_mass(eos)
    g = eos.g_hq
    x = m / T
    if !(isfinite(x)) || x <= 0.0
        return Plight, 0.0, elight
    end

    A   = g * m^2 / (2π^2)
    K2x = safe_besselkx(2, x)
    K1x = safe_besselkx(1, x)

    exp_arg = (μ - m) / T
    Efac    = exp(exp_arg)

    n_hq = A * T   * Efac * K2x
    P_hq = A * T^2 * Efac * K2x
    e_hq = A * T^2 * Efac * (3.0*K2x + x*K1x)

    if eos.hq_times_fmGeV3
        n_hq *= fmGeV3
        P_hq *= fmGeV3
        e_hq *= fmGeV3
    end

    return Plight + P_hq, n_hq, elight + e_hq
end


@inline function eos_cs2(T::Float64, μ::Float64, eos::RunningConformalHQEOS;
                         relstep::Float64 = 1e-3,
                         absstep::Float64 = 1e-6)

    # eos_Pne is not evaluated below T_EOS_MIN
    T0 = max(T, T_EOS_MIN)

    h = max(relstep*T0, absstep)

    Pp = Pm = ep = em = NaN
    if T0 - h <= T_EOS_MIN
        P0, _, e0 = eos_Pne(T0,     μ, eos)
        Pp, _, ep = eos_Pne(T0 + h, μ, eos)
        dP = (Pp - P0) / h
        de = (ep - e0) / h
    else
        Pp, _, ep = eos_Pne(T0 + h, μ, eos)
        Pm, _, em = eos_Pne(T0 - h, μ, eos)
        dP = (Pp - Pm) / (2h)
        de = (ep - em) / (2h)
    end

    cs2 = dP / de

    # an invalid result is reported, not clamped
    bad = (!isfinite(cs2) || !isfinite(dP) || !isfinite(de) || de == 0.0)

    if bad
        if !EOS_WARN_ONCE[]
            EOS_WARN_ONCE[] = true
            @warn "eos_cs2 produced invalid result" T=T μ=μ T0=T0 h=h dP=dP de=de cs2=cs2 Pp=Pp Pm=Pm ep=ep em=em
        end
        if EOS_STRICT_THROW
            error("eos_cs2 invalid: cs2=$(cs2), dP=$(dP), de=$(de), T=$(T), μ=$(μ)")
        end
        return cs2
    end

    return cs2
end









# --- tabulated equation of state: P, n, e interpolated in (T, α) ---
struct TabulatedHQEOS{ITP}
    base
    itpP::ITP
    itpn::ITP
    itpe::ITP
    Tmin::Float64
    Tmax::Float64
    αmin::Float64
    αmax::Float64
end

@inline hq_mass(eos::TabulatedHQEOS) = hq_mass(eos.base)
@inline a_SB(eos::TabulatedHQEOS) = a_SB(eos.base)



# c_s² from a numerical derivative at fixed μ
@inline function eos_cs2(T::Float64, μ::Float64, eos::TabulatedHQEOS;
                        relstep::Float64=1e-3, absstep::Float64=1e-6)
    T0 = max(T, eos.Tmin)
    h  = max(relstep*T0, absstep)

    Pp, _, ep = eos_Pne(T0 + h, μ, eos)
    Pm, _, em = eos_Pne(max(T0 - h, eos.Tmin), μ, eos)

    dP = (Pp - Pm) / (2h)
    de = (ep - em) / (2h)

    return clamp(dP / max(de, eps(Float64)), 0.0, 1.0)
end



function TabulatedHQEOS(base;
                        Tmin::Float64=T_MIN, Tmax::Float64=0.7,
                        αmin::Float64=0.0, αmax::Float64=200.0,
                        NT::Int=500, Nα::Int=5000)

    Ts = collect(range(Tmin, Tmax; length=NT))
    αs = collect(range(αmin, αmax; length=Nα))

    P = Array{Float64}(undef, NT, Nα)
    n = Array{Float64}(undef, NT, Nα)
    e = Array{Float64}(undef, NT, Nα)

    @inbounds for j in 1:Nα, i in 1:NT
        T = Ts[i]
        α = αs[j]
        μ = α*T
        P[i,j], n[i,j], e[i,j] = eos_Pne(T, μ, base)
    end

    itpP = extrapolate(interpolate((Ts, αs), P, Gridded(Linear())), Flat())
    itpn = extrapolate(interpolate((Ts, αs), n, Gridded(Linear())), Flat())
    itpe = extrapolate(interpolate((Ts, αs), e, Gridded(Linear())), Flat())

    return TabulatedHQEOS(base, itpP, itpn, itpe, Tmin, Tmax, αmin, αmax)
end

@inline function eos_Pne(T::Float64, μ::Float64, eos::TabulatedHQEOS)
    Tuse = max(T, eos.Tmin)
    α = safe_div(μ, Tuse)

    if (Tuse < eos.Tmin) || (Tuse > eos.Tmax) || (α < eos.αmin) || (α > eos.αmax)
        return eos_Pne(Tuse, μ, eos.base)   # outside the table
    end

    return (eos.itpP(Tuse, α), eos.itpn(Tuse, α), eos.itpe(Tuse, α))
end


# --- base equation of state with a constant shift (ΔP, Δn, Δe) ---
# For a driver that adds a local correction to each cell, e.g. from a soft-pion field held fixed during
# a hydro step. Zero shifts give the base equation of state. c_s² and the quark mass are those of the
# base, because a constant shift leaves dP/dT unchanged.
struct ChiralModifiedEOS{B}
    base::B
    dP::Float64
    dn::Float64
    de::Float64
end
ChiralModifiedEOS(base) = ChiralModifiedEOS(base, 0.0, 0.0, 0.0)

@inline hq_mass(eos::ChiralModifiedEOS) = hq_mass(eos.base)
@inline eos_cs2(T::Float64, μ::Float64, eos::ChiralModifiedEOS) = eos_cs2(T, μ, eos.base)
@inline function eos_Pne(T::Float64, μ::Float64, eos::ChiralModifiedEOS)
    P, n, e = eos_Pne(T, μ, eos.base)
    return P + eos.dP, n + eos.dn, e + eos.de
end


# --- entropy density s = (e + P - μn)/T ---
@inline function eos_entropy(T::Float64, μ::Float64, n::Float64, e::Float64, P::Float64)
    T = max(T, T_MIN)
    s = (e + P - μ*n) / T
    return max(s, 0.0)
end




# --- fit of the light sector with Boltzmann charm ---
# P(T) is the lattice + hadron resonance gas fit of Fluidum (`FluiduMEoS`).
Base.@kwdef struct LatticeHRGEOS
    # light-sector fit
    a1::Float64 = -15.526548963383643
    a2::Float64 =  18.6159584620131
    a3::Float64 = -10.731808109698516
    a4::Float64 =  2.7413302179949346

    b1::Float64 = -3.3147904483107595
    b2::Float64 =  5.310983721567554
    b3::Float64 = -4.653922019495976
    b4::Float64 =  1.8600649533271152

    c::Float64  = -1.0465330501411811
    d::Float64  =  0.09551531822245873

    # heavy quark
    m_hq::Float64 = 1.5
    g_hq::Float64 = 6.0

    # true gives n in fm⁻³, false in GeV³
    hq_times_fmGeV3::Bool = true

    # Canonical suppression of the charm density, I₁(N/2)/I₀(N/2) (`canonical_factor(N)`). The default
    # is N = 21.55; pass the value of the collision system to match Fluidum.
    canon_factor::Float64 = _LHRG_CCBAR_FACT
end

const _LHRG_CCBAR = 21.55
const _LHRG_CCBAR_FACT = SpecialFunctions.besseli(1, _LHRG_CCBAR/2) / SpecialFunctions.besseli(0, _LHRG_CCBAR/2)
canonical_factor(N::Real) = SpecialFunctions.besseli(1, N/2) / SpecialFunctions.besseli(0, N/2)

@inline hq_mass(eos::LatticeHRGEOS) = eos.m_hq

# --- light pressure P(T) and its derivatives ---
@inline function light_P(T::Float64, eos::LatticeHRGEOS)
    T = max(T, T_MIN)

    k0 = 0.0005624486560000001
    k1 = 0.003652264
    k2 = 0.023716
    k3 = 0.154
    k4 = 5.208957878352717

    # exp[ -(0.01 d^2)/T^2 - (0.1 c^2)/T ]
    A  = 0.01 * eos.d^2
    B  = 0.1  * eos.c^2
    E  = -(A/(T*T)) - (B/T)
    E  = clamp(E, -700.0, 700.0)
    expE = exp(E)

    N = k0*eos.a4 + k1*eos.a3*T + k2*eos.a2*T^2 + k3*eos.a1*T^3 + k4*T^4
    D = k0*eos.b4 + k1*eos.b3*T + k2*eos.b2*T^2 + k3*eos.b1*T^3 + T^4

    return fmGeV3 * expE * (T^4) * (N/D)
end

@inline function light_dP_dT(T::Float64, eos::LatticeHRGEOS)
    T = max(T, T_MIN)

    k0 = 0.0005624486560000001
    k1 = 0.003652264
    k2 = 0.023716
    k3 = 0.154
    k4 = 5.208957878352717

    A  = 0.01 * eos.d^2
    B  = 0.1  * eos.c^2
    E  = -(A/(T*T)) - (B/T)
    E  = clamp(E, -700.0, 700.0)
    expE = exp(E)

    Ep = (2A/(T^3)) + (B/(T^2))          # dE/dT

    N  = k0*eos.a4 + k1*eos.a3*T + k2*eos.a2*T^2 + k3*eos.a1*T^3 + k4*T^4
    D  = k0*eos.b4 + k1*eos.b3*T + k2*eos.b2*T^2 + k3*eos.b1*T^3 + T^4
    Np = k1*eos.a3 + 2k2*eos.a2*T + 3k3*eos.a1*T^2 + 4k4*T^3
    Dp = k1*eos.b3 + 2k2*eos.b2*T + 3k3*eos.b1*T^2 + 4*T^3

    # F(T) = T^4 * N / D
    G  = T^4 * N
    H  = D
    Gp = 4*T^3*N + T^4*Np
    Hp = Dp

    F  = G / H
    Fp = (Gp*H - G*Hp) / (H*H)

    # P = fmGeV3 * exp(E) * F
    return fmGeV3 * expE * (Fp + F*Ep)
end

@inline function light_d2P_dT2(T::Float64, eos::LatticeHRGEOS)
    T = max(T, T_MIN)

    k0 = 0.0005624486560000001
    k1 = 0.003652264
    k2 = 0.023716
    k3 = 0.154
    k4 = 5.208957878352717

    A  = 0.01 * eos.d^2
    B  = 0.1  * eos.c^2
    E  = -(A/(T*T)) - (B/T)
    E  = clamp(E, -700.0, 700.0)
    expE = exp(E)

    Ep  = (2A/(T^3)) + (B/(T^2))          # E'
    Epp = (-6A/(T^4)) - (2B/(T^3))        # E''

    N   = k0*eos.a4 + k1*eos.a3*T + k2*eos.a2*T^2 + k3*eos.a1*T^3 + k4*T^4
    D   = k0*eos.b4 + k1*eos.b3*T + k2*eos.b2*T^2 + k3*eos.b1*T^3 + T^4

    Np  = k1*eos.a3 + 2k2*eos.a2*T + 3k3*eos.a1*T^2 + 4k4*T^3
    Dp  = k1*eos.b3 + 2k2*eos.b2*T + 3k3*eos.b1*T^2 + 4*T^3

    Npp = 2k2*eos.a2 + 6k3*eos.a1*T + 12k4*T^2
    Dpp = 2k2*eos.b2 + 6k3*eos.b1*T + 12*T^2

    # F(T) = G/H with G=T^4 N, H=D
    G   = T^4 * N
    H   = D

    Gp  = 4*T^3*N + T^4*Np
    Hp  = Dp

    Gpp = 12*T^2*N + 8*T^3*Np + T^4*Npp
    Hpp = Dpp

    F   = G / H
    Fp  = (Gp*H - G*Hp) / (H*H)

    # F'' using Q = (Gp*H - G*Hp), Q' = Gpp*H - G*Hpp
    Q   = (Gp*H - G*Hp)
    Qp  = (Gpp*H - G*Hpp)
    Fpp = (Qp*H - 2Q*Hp) / (H^3)

    # P = C exp(E) F
    # P'  = C exp(E) (F' + F E')
    # P'' = C exp(E) (F'' + 2F' E' + F (E'' + (E')^2))
    return fmGeV3 * expE * (Fpp + 2*Fp*Ep + F*(Epp + Ep*Ep))
end

# Light energy density e = -P + T dP/dT
@inline function light_e(T::Float64, eos::LatticeHRGEOS)
    P  = light_P(T, eos)
    dP = light_dP_dT(T, eos)
    return -P + T*dP
end

# c_s² = dP/de = P'/(T P''), since e' = T P''
@inline function eos_cs2(T::Float64, ::Float64, eos::LatticeHRGEOS)
    T  = max(T, T_MIN)
    Pp = light_dP_dT(T, eos)
    Ppp = light_d2P_dT2(T, eos)
    return (Ppp == 0.0) ? (1/3) : (Pp / (T*Ppp))
end

# --- (P, n, e) ---
@inline hq_bessel_argument(T::Float64, eos::LatticeHRGEOS) = min(hq_mass(eos) / T, 10^5)

"Charm density [fm⁻³] at temperature `T` and chemical potential `μ`, with K2x = e^x K₂(x) at x = `hq_bessel_argument(T, eos)`."
@inline function hq_density(T::Float64, μ::Float64, eos::LatticeHRGEOS, K2x::Float64)
    m = hq_mass(eos)
    g = eos.g_hq
    A = eos.canon_factor*g * m^2 / (2π^2)
    z = (μ - m) / T
    z = clamp(z, -700.0, 700.0)
    Efac = exp(z)
    n_hq = A * T   * Efac * K2x
    return eos.hq_times_fmGeV3 ? n_hq * fmGeV3 : n_hq
end

"(P, e, e^x K₂(x)) of `eos_Pne`, the part that depends on the temperature only."
@inline function _lattice_T_part(T::Float64, eos::LatticeHRGEOS)
    Pl = light_P(T, eos)
    el = -Pl + T*light_dP_dT(T, eos)
    x  = hq_bessel_argument(T, eos)
    return Pl, el, (isfinite(x) && x > 0.0) ? safe_besselkx(2, x) : 0.0
end

@inline function _lattice_Pne(T::Float64, μ::Float64, eos::LatticeHRGEOS, Pl::Float64, el::Float64, K2x::Float64)
    # Charm enters n only. Its P and e are zero, so the medium does not feel the charm.
    x = hq_bessel_argument(T, eos)
    (isfinite(x) && x > 0.0) || return Pl, 0.0, el
    return Pl + 0.0, hq_density(T, μ, eos, K2x), el + 0.0
end

@inline function eos_Pne(T::Float64, μ::Float64, eos::LatticeHRGEOS)
    T = max(T, T_MIN)
    return _lattice_Pne(T, μ, eos, _lattice_T_part(T, eos)...)
end

"""
    EOSCache()

The temperature-dependent part of `eos_Pne` at the last four temperatures. The Newton recovery asks
for several values at the same T, and the Bessel function is most of their cost. Call `reset!` when
the equation of state may have changed.
"""
mutable struct EOSCache
    T::Vector{Float64}
    Pl::Vector{Float64}
    el::Vector{Float64}
    K2x::Vector{Float64}
    next::Int
end
EOSCache() = EOSCache(fill(NaN, 4), zeros(4), zeros(4), zeros(4), 1)
@inline reset!(c::EOSCache) = (fill!(c.T, NaN); c.next = 1; nothing)

@inline eos_Pne(T::Float64, μ::Float64, eos, ::EOSCache) = eos_Pne(T, μ, eos)
@inline function eos_Pne(T::Float64, μ::Float64, eos::LatticeHRGEOS, c::EOSCache)
    T = max(T, T_MIN)
    @inbounds for k in 1:4
        c.T[k] === T && return _lattice_Pne(T, μ, eos, c.Pl[k], c.el[k], c.K2x[k])
    end
    Pl, el, K2x = _lattice_T_part(T, eos)
    k = c.next
    @inbounds begin
        c.T[k] = T; c.Pl[k] = Pl; c.el[k] = el; c.K2x[k] = K2x
    end
    c.next = k == 4 ? 1 : k + 1
    return _lattice_Pne(T, μ, eos, Pl, el, K2x)
end
