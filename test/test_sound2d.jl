# test/test_sound2d.jl: sound speed and attenuation in the 2+1D solver against linear theory.
#
# Uniform background at rest, periodic box, a travelling sound wave of relative amplitude 1e-3. The complex Fourier
# amplitude of the mode gives c_s from its phase and Γ from its modulus, with
#
#   c_s      = sqrt(eos_cs2)
#   Γ        = (1/2) k² [(4/3) η + ζ] / (e+P)     (Navier-Stokes)
#
# Setup
#  * The initial state is the eigenmode of the viscous equations (δu from ω/(w k), δπ from the IS relation). The
#    ideal eigenmode with π = 0 would also excite the backward wave, and the fitted Γ would be off by a few percent.
#    The fits over the two halves of the time window must agree.
#  * The wave travels. cos(kx) with u = 0 would be two counter-propagating waves.
#  * Natural units: η = (η/s) s [fm⁻³] and (e+P) [fm⁻⁴] = (e+P)[GeV/fm³] · invfmGeV. τ_π = 5 (η/s)/T is 0.06 fm, so
#    ω τ_π = 0.03 and the Navier-Stokes Γ applies.
#  * ζ is a Lorentzian in T with its peak at 0.175 GeV and a width of 0.024 GeV. The bulk test runs near the peak, and
#    the prediction uses the average of the Lorentzian over the run, because the background cools.

using Printf
using Test
using LinearAlgebra

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro2d
const H = hydro2d

const INVFMGEV = 1/0.1973269804
const ALPHA = -6.0
# large τ0, because the expansion of the background changes Γ by a term ∝ 1/τ0
const TAU0  = 320.0
const AMP   = 1e-3
const LBOX  = 6.0

lorentz(T) = 1/(1 + ((T - 0.175)/0.024)^2)

"""Sound root of the IS dispersion relation (ω² − c_s² k²)(1 − iωτ) + iωDk² = 0."""
function sound_root(k, cs2, D, τR)
    if τR <= 1e-12
        disc = cs2*k^2 - (D*k^2/2)^2
        return sqrt(max(disc, 0.0)) - im*(D*k^2/2)
    end
    c = [(-im*cs2*k^2), (-(τR*cs2*k^2 + D*k^2)), im] ./ τR
    C = [0 0 -c[1]; 1 0 -c[2]; 0 1 -c[3]]
    best = nothing
    for w in eigvals(C)
        real(w) > 1e-9 || continue
        (best === nothing || imag(w) > imag(best)) && (best = w)
    end
    return best
end

"""One sound run. Returns c_s, Γ and the average of the Lorentzian over the run."""
function sound(T0, ηs, ζs; N = 128, τrun = 12.0, dτ = 0.5)
    g = H.make_grid2d(N, N; xmax = LBOX/2, ymax = LBOX/2)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(),
            enable_shear = (ηs > 0), eta_over_s = ηs, tauShear_coeff = 0.2,
            deltaShear_factor = 4/3,
            enable_bulk = (ζs > 0), zeta_over_s = ζs, tauPi_coeff = 15.0,
            enable_diff = false)
    U = H.allocate_state(g, m); wk = H.make_work(g, m)
    k = 2π/LBOX
    P0, n0, e0 = H.eos_Pne(T0, ALPHA*T0, m.eos)
    cs2 = H.eos_cs2(T0, ALPHA*T0, m.eos)
    hT = 1e-5*T0
    _, _, ep = H.eos_Pne(T0+hT, ALPHA*(T0+hT), m.eos)
    _, _, em = H.eos_Pne(T0-hT, ALPHA*(T0-hT), m.eos)
    dedT = (ep-em)/(2hT)
    # eigenmode of the viscous equations: δu has the phase of ω, δπ is the IS response
    s0 = (e0+P0-ALPHA*T0*n0)/T0
    w_nat = (e0+P0)*INVFMGEV
    ηv = ηs*s0
    ζv = ζs*lorentz(T0)*s0
    D  = ((4/3)*ηv + ζv)/w_nat
    τR = ηs > 0 ? 5*ηs/(T0*INVFMGEV) : 0.0
    ω  = sound_root(k, cs2, D, τR)
    δe_c = dedT*AMP*T0*INVFMGEV
    δu_c = ω*δe_c/(w_nat*k)
    δπ_c = ηv > 0 ? -(4/3)*ηv*(im*k*δu_c)/(1 - im*ω*τR) : 0.0+0.0im
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        ph = cis(k*g.xC[ix])
        δT = AMP*T0*real(ph)
        pxx = real(δπ_c*ph)/INVFMGEV
        H.set_cell!(U, H.lin(g,ix,iy), T0 + δT, ALPHA, real(δu_c*ph), 0.0, TAU0, m;
                    pixx = pxx, piyy = -pxx/2, pixy = 0.0)
    end
    H.finalize_ic!(U, g, m; τ0 = TAU0)
    ng = g.nghost; iy0 = ng + g.Ny÷2 + 1
    amp() = begin
        c = 0.0 + 0.0im; Tb = 0.0
        for ix in (ng+1):(ng+g.Nx)
            T = exp(wk.yT[H.lin(g,ix,iy0)]); Tb += T; c += T*cis(-k*g.xC[ix])
        end
        2c/g.Nx, Tb/g.Nx
    end
    τ = TAU0; H.rhs_2d!(wk.k, U, g, τ, m, wk)
    ts = Float64[0.0]; la = Float64[]; ph = Float64[]; lor = Float64[]
    c0, Tb = amp(); push!(la, log(abs(c0)/Tb)); push!(ph, angle(c0)); push!(lor, lorentz(Tb))
    while τ < TAU0 + τrun - 1e-9
        r = H.run_sim_2d!(U, g, m; τ0=τ, τfinal=min(τ+dτ, TAU0+τrun),
                          CFL=0.15, CFLτ=0.05, work=wk, bc=:periodic)
        @assert r.ok; τ = r.τ; H.update_primitives_2d!(U, g, τ, m, wk; bc=:periodic)
        c, Tb = amp(); push!(ts, τ-TAU0); push!(la, log(abs(c)/Tb)); push!(ph, angle(c))
        push!(lor, lorentz(Tb))
    end
    for j in 2:length(ph)
        while ph[j]-ph[j-1] >  π; ph[j] -= 2π; end
        while ph[j]-ph[j-1] < -π; ph[j] += 2π; end
    end
    fit(x,y) = (n=length(x); mx=sum(x)/n; my=sum(y)/n;
                sum((x.-mx).*(y.-my))/sum((x.-mx).^2))
    nn = length(ts)
    Γ1 = -fit(ts[1:nn÷2], la[1:nn÷2]); Γ2 = -fit(ts[nn÷2:nn], la[nn÷2:nn])
    return (; Γ = -fit(ts,la), Γ1, Γ2, cs = -fit(ts,ph)/k, cs_exact = sqrt(cs2),
              k, eP_nat = w_nat, s0, lorbar = sum(lor)/length(lor))
end

@testset "Gs — sound speed and attenuation" begin
    # --- sound speed, ideal ---
    T0 = 0.35
    base = sound(T0, 0.0, 0.0)      # also the reference for the shear runs below
    @printf("  ideal T=%.2f: c_s measured %.5f vs exact %.5f (%.2f%%)\n",
            T0, base.cs, base.cs_exact, 100*abs(base.cs-base.cs_exact)/base.cs_exact)
    @test abs(base.cs - base.cs_exact)/base.cs_exact < 0.02
    @test abs(base.Γ) < 5e-3        # numerical damping

    # --- shear: Γ is linear in η/s with the Navier-Stokes coefficient ---
    rats = Float64[]; splits = Float64[]
    @printf("  shear at T=%.2f (floor Gamma = %.3e):\n", T0, base.Γ)
    for ηs in (0.01, 0.02, 0.04)
        r = sound(T0, ηs, 0.0)
        Γp = 0.5*r.k^2*(4/3)*(ηs*r.s0)/r.eP_nat
        g = r.Γ - base.Γ
        push!(rats, g/Γp)
        push!(splits, abs((r.Γ1-base.Γ1) - (r.Γ2-base.Γ2))/g)
        @printf("    eta/s=%.3f | Gamma-floor %.6f | NS %.6f | ratio %.5f | half-split %.4f\n",
                ηs, g, Γp, rats[end], splits[end])
    end
    for x in rats; @test 0.98 < x < 1.02; end
    # the two halves of the window agree, so the decay is exponential and only one mode is excited
    @test maximum(splits) < 0.01

    # --- bulk, at the peak of the Lorentzian and beside it ---
    bl = Float64[]
    println("  bulk (zeta/s = 0.05), across the Lorentzian:")
    for T in (0.175, 0.210)
        b = sound(T, 0.0, 0.0)
        r = sound(T, 0.0, 0.05)
        Γp = 0.5*r.k^2*(0.05*r.lorbar*r.s0)/r.eP_nat
        push!(bl, (r.Γ - b.Γ)/Γp)
        @printf("    T=%.3f <lorentz>=%.4f | Gamma-floor %.5f | NS %.5f | ratio %.3f\n",
                T, r.lorbar, r.Γ-b.Γ, Γp, bl[end])
    end
    for x in bl; @test 0.85 < x < 1.25; end
    # the ratio is the same at both temperatures, although ζ differs by a factor 2.3
    @test abs(bl[1] - bl[2])/bl[1] < 0.08
end
