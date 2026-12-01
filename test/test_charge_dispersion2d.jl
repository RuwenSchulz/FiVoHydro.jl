# test/test_charge_dispersion2d.jl: the charge dispersion relation of the 2+1D solver, against the roots of the
# linearised equations.
#
# Uniform background at rest, periodic box, no shear, no bulk. Charm is a tracer (e and P do not depend on α), so
# a small charge perturbation obeys two equations for φ = δn/n and ν^x,
#
#   ∂_τ φ + (1/n) ∂_x ν = 0                    (charge conservation)
#   τ_n ∂_τ ν + ν = −D_s n ∂_x φ               (relaxation)
#
# with D_s = κ/n = (D_sT/T)/fmGeV. One Fourier mode gives
#
#       τ_n w² + i w − D_s k² = 0,    w = [ −i ± √(4 τ_n D_s k² − 1) ] / (2 τ_n).
#
#   4 τ_n D_s k² < 1   two decaying modes, a hydrodynamic one with rate → D_s k² and a transient one with rate → 1/τ_n.
#   4 τ_n D_s k² > 1   a propagating pair w = ±Ω − i/(2 τ_n), with a damping that does not depend on k.
#
# The two regimes meet at k_* = 1/(2 √(D_s τ_n)). The reference takes D_s and τ_n from `diff_coeffs_2d`, so the test
# covers the relaxation, the flux and the splitting. The coefficients are tested in Gk-0 and in test_charge2d.jl.
#
# Setup
#  * The initial state is the eigenmode of one root, with ν_c = −i D_s n k A / (1 − i w τ_n). With ν = 0 both roots
#    would be excited. On the propagating branch the mode travels, so Ω is the slope of the Fourier phase. The
#    fits over the two halves of the time window are compared.
#  * τ0 = 3200 fm, so that n changes by ~0.6 % and T by ~0.2 % during a 20 fm run.
#  * n is far above the density threshold of `vacuum_weight_2d`, which would otherwise reduce the drive.
#  * deltaN_factor = 0, so the relaxation has no δ_N θ term.
#  * Gk-d repeats a run at smaller τ_n, where the oscillation must disappear. A numerical oscillation would stay.
#
# Run: julia -t auto --project=. test/test_charge_dispersion2d.jl

using Printf
using Test
using SpecialFunctions

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro2d
const H = hydro2d

# Background: α0 = −2 gives n = 4.9e-2, 25 times the vacuum threshold, and τ0 = 3200 makes the dilution slow.
const T0   = 0.35
const A0   = -2.0
const TAU0 = 3200.0
const AMP  = 1e-3
const LBOX = 12.0
const NX   = 192
const NY   = 16

# --- The reference: roots of  τ_n w² + i w − D k² = 0 ---

"""
    modes(k, D, τn) -> (w_slow, w_fast)

Both roots. `w_slow` is the longer-lived one. On the propagating branch the decay rates are equal and `w_slow`
is the root with `Re w >= 0`. The tests seed `w_slow`.
"""
function modes(k::Float64, D::Float64, τn::Float64)
    τn <= 1e-14 && return (-im*D*k^2, complex(Inf, -Inf))
    disc = sqrt(complex(4*τn*D*k^2 - 1.0))
    w1 = (-im + disc)/(2τn)
    w2 = (-im - disc)/(2τn)
    if abs(imag(w1) - imag(w2)) < 1e-12*max(abs(imag(w1)), 1.0)
        return real(w1) >= real(w2) ? (w1, w2) : (w2, w1)
    end
    return imag(w1) > imag(w2) ? (w1, w2) : (w2, w1)   # less negative is slower
end

"""Wavenumber `k_*` at which the two roots meet."""
kstar(D::Float64, τn::Float64) = 1/(2*sqrt(D*τn))

# τ_n = 1/(4 D_s k²) is chosen from the wanted k_*, so the regimes do not depend on the formula for τ_n.

const KFUND = 2π/LBOX          # fundamental wavenumber of the box

"""
    tauD_for_kstar(k_target; DsT) -> tauN_coeff

`tauN_coeff` for which `k_*` equals `k_target`.
"""
function tauD_for_kstar(k_target::Float64; DsT::Float64 = 0.75)
    _, n0, _ = H.eos_Pne(T0, A0*T0, H.LatticeHRGEOS())
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_diff = true,
                           kappa_coeff = DsT, tauN_coeff = 1.0)
    κ, τn1, _ = H.diff_coeffs_2d(T0, A0*T0, n0, m)
    D = κ/n0
    return 1/(4*D*k_target^2)/τn1
end

# Gk-a needs both harmonics below k_*. The other tests need m = 1 below and m ≥ 2 above.
const TAUD_OVER = tauD_for_kstar(2.5*KFUND)
const TAUD_PROP = tauD_for_kstar(1.4*KFUND)

# --- One mode run ---

"""
    run_mode(; harmonic, DsT, tauD, τrun, dτs, CFL, N)

Evolve the eigenmode of the slow root at `k = 2π·harmonic/LBOX` on a uniform background at rest and follow the
complex Fourier amplitude of `τ J^τ`, which is `τ n` at rest. Returns the measured `w` (from the slopes of the
logarithmic amplitude and of the phase), the reference roots and the drift of the background.
"""
function run_mode(; harmonic::Int = 1, DsT::Float64 = 0.75, tauD::Float64 = 1.0,
                    τrun::Float64 = 20.0, dτs::Float64 = 0.25,
                    CFL::Float64 = 0.15, N::Int = NX, vacuum::Bool = true)
    dx = LBOX/N
    g = H.make_grid2d(N, NY; xmax = LBOX/2, ymax = NY*dx/2)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_diff = true,
                           kappa_coeff = DsT, tauN_coeff = tauD,
                           deltaN_factor = 0.0,
                           vacuum_n_lo = vacuum ? 1e-6 : 0.0,
                           vacuum_n_hi = vacuum ? 2e-3 : 0.0)
    U = H.allocate_state(g, m); wk = H.make_work(g, m)

    # --- background and coefficients ---
    _, n0, _  = H.eos_Pne(T0, A0*T0, m.eos)
    κ, τn, _  = H.diff_coeffs_2d(T0, A0*T0, n0, m)
    D  = κ/n0                       # = (D_sT/T)/fmGeV
    k  = 2π*harmonic/LBOX
    w  = modes(k, D, τn)[1]

    # --- eigenvector: ν_c = −i D n k A / (1 − i w τ_n) ---
    νc = -im*D*n0*k*AMP/(1 - im*w*τn)
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        ph = cis(k*g.xC[ix])
        α  = A0 + AMP*real(ph)      # dln n/dα = 1, so φ = A cos(kx)
        H.set_cell!(U, H.lin(g, ix, iy), T0, α, 0.0, 0.0, TAU0, m;
                    nux = real(νc*ph), nuy = 0.0) || error("set_cell! rejected")
    end
    H.finalize_ic!(U, g, m; τ0 = TAU0, bc = :periodic)

    L = m.layout; ng = g.nghost; iy0 = ng + NY÷2 + 1
    # complex Fourier amplitude of the charge, divided by the mean so that the 1/τ dilution drops out
    amp() = begin
        c = 0.0 + 0.0im; b = 0.0
        for ix in (ng+1):(ng+g.Nx)
            d = U[L.iDtau, H.lin(g, ix, iy0)]
            b += d; c += d*cis(-k*g.xC[ix])
        end
        2c/(b/g.Nx)/g.Nx, b/g.Nx
    end

    τ = TAU0
    H.update_primitives_2d!(U, g, τ, m, wk; bc = :periodic)
    c0, b0 = amp()
    ts = [0.0]; la = [log(abs(c0))]; ph = [angle(c0)]
    Ts = [exp(wk.yT[H.lin(g, ng+1, iy0)])]
    while τ < TAU0 + τrun - 1e-9
        r = H.run_sim_2d!(U, g, m; τ0 = τ, τfinal = min(τ+dτs, TAU0+τrun),
                          CFL = CFL, CFLτ = 0.05, work = wk, bc = :periodic)
        r.ok || error("run_sim_2d! failed at τ = $(r.τ)")
        τ = r.τ
        H.update_primitives_2d!(U, g, τ, m, wk; bc = :periodic)
        c, _ = amp()
        push!(ts, τ-TAU0); push!(la, log(abs(c))); push!(ph, angle(c))
        push!(Ts, exp(wk.yT[H.lin(g, ng+1, iy0)]))
    end
    _, b1 = amp()

    # `amp()` reads a single row, so the spread across y must vanish
    ysprd = 0.0
    let
        for ix in (ng+1):(ng+g.Nx)
            v0 = U[L.iDtau, H.lin(g, ix, ng+1)]
            for iy in (ng+1):(ng+g.Ny)
                ysprd = max(ysprd, abs(U[L.iDtau, H.lin(g, ix, iy)] - v0)/max(abs(v0), 1e-300))
            end
        end
    end

    # unwrap the phase (needs Ω·dτs < π)
    for j in 2:length(ph)
        while ph[j]-ph[j-1] >  π; ph[j] -= 2π; end
        while ph[j]-ph[j-1] < -π; ph[j] += 2π; end
    end

    fit(x, y) = (n = length(x); mx = sum(x)/n; my = sum(y)/n;
                 sum((x .- mx).*(y .- my))/sum((x .- mx).^2))
    nn = length(ts); h = nn÷2
    wI  = fit(ts, la)                        # Im w, negative for decay
    wR  = -fit(ts, ph)                       # Re w
    wI1 = fit(ts[1:h], la[1:h]); wI2 = fit(ts[h:nn], la[h:nn])
    split = abs(wI1 - wI2)/max(abs(wI), 1e-30)

    return (; k, D, τn, n0, dx, w_meas = complex(wR, wI), w_ref = w,
              w_fast = modes(k, D, τn)[2], kstar = kstar(D, τn), split,
              Tdrift = (Ts[end]-Ts[1])/Ts[1], ndrift = (b1-b0)/b0,
              nsamp = nn, ysprd, τrun, dτs, ts, la, ph)
end

_relerr(a, b) = abs(a - b)/max(abs(b), 1e-30)

"""
    fick_excess(x)

`γ_slow / (D_s k²)` on the overdamped branch, with `x = (k/k_*)²`. It is `2[1 − √(1 − x)]/x`, larger than 1, and
goes to 1 for `x → 0`.
"""
fick_excess(x::Float64) = x >= 1 ? NaN : 2*(1 - sqrt(1 - x))/x

# Bound for the numerical diffusion of the charge flux, D_num ≈ 0.13 dx (Gk-e). It adds to the damping.
const C_NUM = 0.20

@testset "Gk — the charge dispersion relation" begin

@testset "Gk-0 — the setup is what the derivation assumes" begin
    eos = H.LatticeHRGEOS()
    # (i) e and P do not depend on α, so the two-variable system is closed
    P1, n1, e1 = H.eos_Pne(T0, -6.0*T0, eos)
    P2, n2, e2 = H.eos_Pne(T0, +1.0*T0, eos)
    @printf("  d e/d alpha = %.3e   d P/d alpha = %.3e   (over alpha = -6 .. +1)\n",
            abs(e2-e1)/e1, abs(P2-P1)/P1)
    @test abs(e2-e1)/e1 < 1e-14
    @test abs(P2-P1)/P1 < 1e-14
    # (ii) dln n/dα = 1, so a perturbation of α is one of φ
    @printf("  dln n/d alpha = %.12f\n", log(n2/n1)/7.0)
    @test abs(log(n2/n1)/7.0 - 1) < 1e-12
    # (iii) the vacuum weight is 1 at this background
    m = H.build_model_2d(; eos = eos, enable_diff = true, kappa_coeff = 0.75)
    _, n0, _ = H.eos_Pne(T0, A0*T0, eos)
    @printf("  background n = %.4e   vacuum ramp n_hi = %.1e   weight = %.4f\n",
            n0, m.vacuum_n_hi, H.vacuum_weight_2d(n0, m))
    @test H.vacuum_weight_2d(n0, m) == 1.0
    @test n0 > 10*m.vacuum_n_hi
    # (iv) δ_N = 0
    _, _, δN = H.diff_coeffs_2d(T0, A0*T0, n0, m)
    @test δN == 0.0

    # (v) τ_n against the moment ratio τ_n = D_s z K₃/K₂, in which the degeneracy g_hq cancels, computed here from
    #     Bessel functions
    bare(T, mm, DsT) = ((DsT/T)*(mm/T)*(SpecialFunctions.besselkx(3, mm/T) /
                                        SpecialFunctions.besselkx(2, mm/T)))/H.fmGeV
    worst = 0.0
    for T in (0.500, 0.300, 0.200, 0.156)
        a = H._diff_tauN_impl_2d(T, A0, eos, 0.7458, 1.0)
        b = bare(T, H.hq_mass(eos), 0.7458)
        worst = max(worst, abs(b/a - 1))
        @printf("  tau_n(T=%.3f): solver %.5f fm   bare D_s z K3/K2 %.5f fm   ratio %.4f\n", T, a, b, b/a)
    end
    @printf("  ⇒ worst departure from the bare moment ratio: %.4f  (g_hq = %.1f)\n",
            worst, eos.g_hq)
    @test worst < 1e-12
end

@testset "Gk-a — the hydrodynamic branch: rate -> D_s k^2" begin
    # two harmonics below k_*
    println("  overdamped branch (tau_n from the solver's own diff_coeffs_2d):")
    rats = Float64[]; fick = Float64[]
    for harm in (1, 2)
        r = run_mode(; harmonic = harm, DsT = 0.75, tauD = TAUD_OVER, τrun = 18.0)
        γ  = -imag(r.w_meas); γr = -imag(r.w_ref)
        xk = (r.k/r.kstar)^2
        @printf("    m=%d k=%.4f (k/k_*=%.3f) | gamma meas %.6f  ref %.6f  ratio %.5f | vs Fick meas %.4f pred %.4f (%.2f%%) | split %.4f | Re w %.2e\n",
                harm, r.k, r.k/r.kstar, γ, γr, γ/γr,
                γ/(r.D*r.k^2), fick_excess(xk),
                100*(γ/(r.D*r.k^2)/fick_excess(xk) - 1), r.split, real(r.w_meas))
        push!(rats, γ/γr); push!(fick, γ/(r.D*r.k^2)/fick_excess(xk))
        # an overdamped mode must not oscillate at all
        @test abs(real(r.w_meas)) < 0.02*γ
        @test r.split < 0.05
        @test r.Tdrift < 5e-3
        @test r.ysprd < 1e-12          # justifies reading a single row
    end
    # 2 %, because γ_slow has a square-root branch point at k_* and depends strongly on D close to it
    for x in rats; @test 0.98 < x < 1.02; end
    # the excess over D_s k² as a function of k/k_*
    for x in fick; @test 0.98 < x < 1.02; end
end

@testset "Gk-b — the propagating branch: Omega, and damping independent of k" begin
    # Above k_* the decay rate is 1/(2 τ_n) for every k, while a diffusive rate would grow like k². The numerical
    # diffusion of the scheme (first order in dx) adds to the damping, so γ has to lie between 1/(2 τ_n) and
    # 1/(2 τ_n) + C_NUM dx k².
    println("  propagating branch:")
    rs = []
    for harm in (2, 3)
        r = run_mode(; harmonic = harm, DsT = 0.75, tauD = TAUD_PROP, τrun = 18.0,
                       dτs = 0.2)
        Ω  = real(r.w_meas); Ωr = real(r.w_ref)
        γ  = -imag(r.w_meas); γ0 = 1/(2r.τn)
        @printf("    m=%d k=%.4f (k/k_*=%.3f) | Omega meas %.5f ref %.5f (%.2f%%) | gamma %.5f  floor 1/(2 tau_n) %.5f  excess %.5f = %.4f dx k^2\n",
                harm, r.k, r.k/r.kstar, Ω, Ωr, 100*(Ω/Ωr-1), γ, γ0, γ-γ0,
                (γ-γ0)/(r.dx*r.k^2))
        @test r.k > r.kstar
        @test abs(imag(r.w_ref) + 1/(2r.τn)) < 1e-10   # the reference is −i/(2 τ_n)
        @test 0.97 < Ω/Ωr < 1.03
        @test γ0 <= γ <= γ0 + C_NUM*r.dx*r.k^2
        push!(rs, (Ω, γ, r))
    end
    # Ω grows with k and γ does not
    Ω1, γ1, r1 = rs[1]; Ω2, γ2, r2 = rs[2]
    @printf("    k %.3f -> %.3f : Omega x%.3f   gamma x%.3f   (a diffusive mode would give x%.3f)\n",
            r1.k, r2.k, Ω2/Ω1, γ2/γ1, (r2.k/r1.k)^2)
    @test Ω2/Ω1 > 1.2
    @test abs(γ2/γ1 - 1) < 0.10
end

@testset "Gk-c — the collision: locating k_*" begin
    # Re w = 0 below k_* and Re w ≠ 0 above, so a scan in k brackets k_*
    DsT, tauD = 0.75, TAUD_PROP
    _, n0, _ = H.eos_Pne(T0, A0*T0, H.LatticeHRGEOS())
    mref = H.build_model_2d(; eos = H.LatticeHRGEOS(), enable_diff = true,
                              kappa_coeff = DsT, tauN_coeff = tauD)
    κ, τn, _ = H.diff_coeffs_2d(T0, A0*T0, n0, mref)
    ks = kstar(κ/n0, τn)
    @printf("  predicted k_* = %.4f 1/fm  (lambda_* = %.3f fm)   D_s = %.4f fm  tau_n = %.4f fm\n",
            ks, 2π/ks, κ/n0, τn)
    lastflat = 0.0; firstosc = Inf
    for harm in 1:6
        r = run_mode(; harmonic = harm, DsT = DsT, tauD = tauD, τrun = 10.0,
                       dτs = 0.2)
        osc = abs(real(r.w_meas)) > 0.05*abs(imag(r.w_meas))
        @printf("    m=%d k=%.4f k/k_*=%.3f | Re w %.5f  Im w %.5f | %s\n",
                harm, r.k, r.k/ks, real(r.w_meas), imag(r.w_meas),
                osc ? "PROPAGATING" : "overdamped")
        osc ? (firstosc = min(firstosc, r.k)) : (lastflat = max(lastflat, r.k))
    end
    @printf("  measured transition in (%.4f, %.4f); predicted k_* = %.4f\n",
            lastflat, firstosc, ks)
    @test lastflat < ks < firstosc
end

@testset "Gk-d — control: the oscillation is the transient mode, not the scheme" begin
    # Same k, D_s and grid, only τ_n changes. The time window follows the decay rate, which is D_s k² = 4.5/fm at
    # small τ_n.
    println("  control, k = pi/fm fixed, tau_n scanned over 400x:")
    rows = []
    for (fac, τrun, dτs) in ((1.0, 20.0, 0.2), (0.25, 6.0, 0.1), (0.0025, 1.2, 0.04))
        tauD = TAUD_PROP*fac
        r = run_mode(; harmonic = 6, DsT = 0.75, tauD = tauD, τrun = τrun, dτs = dτs)
        γ = -imag(r.w_meas); xk = (r.k/r.kstar)^2
        @printf("    tau_n = %.4f fm  k/k_* = %.3f | Re w %.5f | gamma %.5f | gamma/(D_s k^2) %.4f%s | split %.4f\n",
                r.τn, r.k/r.kstar, real(r.w_meas), γ, γ/(r.D*r.k^2),
                xk < 1 ? @sprintf(" (Fick+IS predicts %.4f)", fick_excess(xk)) : "",
                r.split)
        push!(rows, r)
    end
    # large τ_n: propagating; small τ_n: k < k_*, the mode diffuses and does not oscillate
    @test abs(real(rows[1].w_meas)) > 0.2*abs(imag(rows[1].w_meas))
    @test abs(real(rows[2].w_meas)) > 0.2*abs(imag(rows[2].w_meas))
    @test rows[3].k < rows[3].kstar
    # a fitted slope of a constant phase is ~1e-12 and not exactly zero
    @test abs(real(rows[3].w_meas)) < 1e-9*abs(imag(rows[3].w_meas))
    xk3 = (rows[3].k/rows[3].kstar)^2
    rat = -imag(rows[3].w_meas)/(rows[3].D*rows[3].k^2)/fick_excess(xk3)
    @printf("    tau_n -> 0 recovers Fick to %.2f%% (upper margin is the scheme, not the physics)\n",
            100*(rat-1))
    @test 0.98 < rat < 1.06
    # Ω = √(4 τ_n D k² − 1)/(2 τ_n) rises as τ_n falls, until k < k_*
    @test real(rows[2].w_meas) > real(rows[1].w_meas)
end

@testset "Gk-e — where the error lives: first order in dx, and only above k_*" begin
    # On the propagating branch the damping is 1/(2 τ_n), so the excess is the numerical diffusion,
    # D_num = excess/k². It is first order in dx, because the dissipative fields, ν among them, are taken
    # cell-centred at the faces and not reconstructed (src2d/rhs2d.jl). On the overdamped branch ν follows
    # −D n ∇α and the excess is absent (ii).
    println("  (i) propagating branch (m=4), dx scanned:")
    dn = Float64[]; dxs = Float64[]
    for N in (96, 192, 384)
        r = run_mode(; harmonic = 4, DsT = 0.75, tauD = TAUD_PROP, τrun = 12.0,
                       dτs = 0.2, N = N)
        γ = -imag(r.w_meas); γ0 = 1/(2r.τn)
        push!(dn, (γ-γ0)/r.k^2); push!(dxs, r.dx)
        @printf("      N=%4d dx=%.5f k/k_*=%.3f | gamma %.6f  excess %.6f | D_num %.4e = %.4f dx  (%.2f%% of D_s)\n",
                N, r.dx, r.k/r.kstar, γ, γ-γ0, dn[end], dn[end]/r.dx, 100*dn[end]/r.D)
    end
    ord = [log2(dn[i]/dn[i+1]) for i in 1:length(dn)-1]
    @printf("      observed order in dx: %s\n", join(map(o -> @sprintf("%.2f", o), ord), ", "))
    @test all(dn .> 0)                      # numerical diffusion is positive
    @test dn[2] < dn[1] && dn[3] < dn[2]
    for o in ord; @test 0.80 < o < 1.35; end   # first order

    println("  (ii) overdamped branch (m=1), same scan — NO floor:")
    devs = Float64[]
    for N in (96, 192, 384)
        r = run_mode(; harmonic = 1, DsT = 0.75, tauD = TAUD_OVER, τrun = 12.0, N = N)
        γ = -imag(r.w_meas); γr = -imag(r.w_ref)
        push!(devs, γ/γr - 1)
        @printf("      N=%4d dx=%.5f k/k_*=%.3f | gamma %.7f ref %.7f | dev %+.4f%%\n",
                N, r.dx, r.k/r.kstar, γ, γr, 100*devs[end])
    end
    # 30 times smaller than in (i), with a change of sign, so it is not a numerical diffusion
    @test maximum(abs.(devs)) < 3e-3
    @test minimum(devs) < 0 < maximum(devs)

    println("  (iii) the same error is not the timestep:")
    gs = Float64[]
    for CFL in (0.30, 0.15)
        r = run_mode(; harmonic = 4, DsT = 0.75, tauD = TAUD_PROP, τrun = 12.0,
                       dτs = 0.2, CFL = CFL)
        push!(gs, -imag(r.w_meas))
        @printf("      CFL %.3f | gamma %.6f\n", CFL, gs[end])
    end
    # halving dτ at fixed dx must change γ much less than halving dx
    dtau_effect = abs(gs[2]-gs[1])
    dx_effect   = abs(dn[2]-dn[1])*(2π*4/LBOX)^2
    @printf("      halving dtau moves gamma by %.3e; halving dx moved it by %.3e (%.0fx)\n",
            dtau_effect, dx_effect, dx_effect/max(dtau_effect, 1e-30))
    @test dtau_effect < 0.25*dx_effect
end

end # Gk
