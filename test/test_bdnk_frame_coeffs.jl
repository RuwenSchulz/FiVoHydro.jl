#!/usr/bin/env julia
# test_bdnk_frame_coeffs.jl: the general-frame BDNK coefficients of the charm current. Exits 0 on pass, 1 on
# failure.
#
# The Chapman–Enskog vector source is k^<μ>( ∇_μα + (E/T)[∇_μ lnT ∓ u̇_μ] ), in which the acceleration has the
# same moment weight E/T as the temperature gradient. Hence σ_T = κ_n z K₃/K₂ = n τ_n and σ_a = −σ_T = −n τ_n.
# The coefficient functions are compared with each other and with two exact currents (Fick's law and the lag
# in an accelerating flow). They are also tested on a hydrostatic background with u^r ≠ 0 and ∂_rT ≠ 0, where
# the current vanishes.
#
# The flag `ok` is inside a function because an assignment in a top-level `for` would make a new local.

include(joinpath(@__DIR__, "..", "main2.jl"))
using .hydro_current
const HC = hydro_current

function run_gate()
    ok   = true
    fail(msg) = (ok = false; println("  FAIL  ", msg))
    pass(msg) = println("  PASS  ", msg)

    eos  = HC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
    M    = HC.hq_mass(eos)
    DsT  = 0.116                      # constant D_s T
    Ts   = [0.16, 0.20, 0.25, 0.30, 0.40, 0.50]

    println("="^70)
    println(" BDNK general-frame coefficients of the charm current   (M = $M GeV)")
    println("="^70)

    # --- G1: σ_T = n τ_n ---
    # diff_sigmaT_bg computes κ z K₃/K₂ and diff_tauN_bg computes (DsT/48)(z³/T)(2K₁−3K₃+K₅)/K₂. They agree
    # through the identity 2K₁−3K₃+K₅ = (48/z³)(4K₂ + K₁z).
    let worst = 0.0
        for T in Ts
            n  = 1.0
            σT = HC.diff_sigmaT_bg(T, 0.0, n, DsT, eos)
            τn = HC.diff_tauN_bg(T, 0.0, DsT, eos)
            worst = max(worst, abs(σT/(n*τn) - 1))
        end
        worst < 1e-12 ? pass("G1  σ_T == n·τ_n  (two shipped functions agree)   max rel = $worst") :
                        fail("G1  σ_T != n·τ_n : max rel = $worst")
    end

    # --- G2: |σ_a| = |σ_T| ---
    # ∇_μ lnT ∓ u̇_μ vanishes in global equilibrium (Tolman–Ehrenfest), so the two coefficients are not independent.
    let worst = 0.0, tbl = String[]
        for T in Ts
            n  = 1.0
            σT = HC.diff_sigmaT_bg(T, 0.0, n, DsT, eos)
            σa = HC.diff_sigmaa_bg(T, 0.0, n, DsT, eos)
            worst = max(worst, abs(abs(σa)/abs(σT) - 1))
            push!(tbl, "        T = $T GeV,  z = $(round(M/T, digits=2)):  σ_a/σ_T = $(round(σa/σT, sigdigits=6))")
        end
        if worst < 1e-12
            pass("G2  |σ_a| == |σ_T|   max rel = $worst")
        else
            fail("G2  |σ_a| != |σ_T| : max rel dev = $worst   (expected σ_a = -σ_T = -n τ_n)")
            println.(tbl)
            println("        the ratio is not a pure number ⇒ σ_a is dimensionally wrong.")
        end
    end

    # --- A1/A2: two exact currents that fix the coefficients ---
    #   A1  Fick's law. Static, isothermal, no flow: ν^r = −D_s ∂_r n, which fixes κ_n = D_s n.
    #   A2  The lag. Uniform n and T in an accelerating flow: ν^r = −n τ_n a^r, the terminal velocity at which drag
    #       balances inertia. It fixes the sign and the size of σ_a.
    let worst = 0.0
        for T in Ts, n in (0.5, 2.0)
            κ  = HC.diff_kappa_bg(T, 0.0, n, DsT, eos)
            Ds = DsT/T*0.1973269804                       # the spatial diffusion coefficient [fm]
            # ν^r = −κ ∂_rα with ∂_rα = (∂_r n)/n at constant T, for ∂_r n = 1 fm⁻⁴
            νr   = -κ * (1.0/n)
            want = -Ds * 1.0
            worst = max(worst, abs(νr/want - 1))
        end
        worst < 1e-12 ? pass("A1  Fick: ν^r = -D_s ∂_r n on a static isothermal cell   max rel = $worst") :
                        fail("A1  κ_n is not D_s·n : max rel dev = $worst " *
                             "(D_s n/T would fail by 1/T = 2.0-6.3x here)")
    end
    let worst = 0.0
        for T in Ts
            n  = 1.0
            σa = HC.diff_sigmaa_bg(T, 0.0, n, DsT, eos)
            τn = HC.diff_tauN_bg(T, 0.0, DsT, eos)
            # uniform n, T: only the acceleration term is left, ν^r = σ_a a^r
            worst = max(worst, abs(σa/(-n*τn) - 1))
        end
        worst < 1e-12 ? pass("A2  lag:  ν^r = -n τ_n a^r on a uniform accelerating cell  max rel = $worst") :
                        fail("A2  σ_a is not -n·τ_n : max rel dev = $worst")
    end

    # --- G4: hydrostatic equilibrium ---
    # Static (∂_τ = 0), α = const, u^r = sinh θ(r), and T = T₀/cosh θ, so that (u^τ)² ∂_r lnT = −u^r ∂_r u^r.
    # In hydrostatic equilibrium the diffusion current vanishes at any flow velocity. The current is
    #     ν^r = −κ (u^τ)² ∂_rα − σ_T (u^τ)² ∂_r lnT + σ_a (u^r ∂_r u^r).
    nu_r(θ, dθ, T0, n0) = begin
        uτ, ur = cosh(θ), sinh(θ)
        T      = T0/cosh(θ)                       # hydrostatic
        dlnT   = -tanh(θ)*dθ                      # d/dr ln T
        κ      = HC.diff_kappa_bg(T, 0.0, n0, DsT, eos)
        σT     = HC.diff_sigmaT_bg(T, 0.0, n0, DsT, eos)
        σa     = HC.diff_sigmaa_bg(T, 0.0, n0, DsT, eos)
        (-σT*uτ^2*dlnT + σa*(ur*cosh(θ)*dθ), κ, σT, σa, T, uτ)
    end

    # θ(r) = θ_max tanh(r/w), with u^r up to ~1.2 and ∂_rT ≠ 0
    θmax, w, T0, n0 = 1.0, 4.0, 0.30, 1.0
    rs = range(0.5, 12.0; length = 200)
    let worst = 0.0, scale = 0.0, urmax = 0.0, dTmax = 0.0
        for r in rs
            θ  = θmax*tanh(r/w); dθ = θmax*(1 - tanh(r/w)^2)/w
            ν, κ, σT, σa, T, uτ = nu_r(θ, dθ, T0, n0)
            worst = max(worst, abs(ν))
            scale = max(scale, abs(σT*uτ^2*tanh(θ)*dθ))     # size of either term alone
            urmax = max(urmax, sinh(θ))
            dTmax = max(dTmax, abs(-tanh(θ)*dθ))
        end
        println("        background: max u^r = $(round(urmax, digits=3)), " *
                "max |∂_r lnT| = $(round(dTmax, digits=4)) fm⁻¹  (both nonzero)")
        rel = worst/max(scale, eps())
        rel < 1e-12 ? pass("G4  hydrostatic null: ν^r ≡ 0 at α = const   max|ν^r|/scale = $rel") :
                      fail("G4  hydrostatic null violated: max|ν^r|/scale = $rel " *
                           "(a medium in equilibrium is carrying a diffusion current)")
    end

    # --- G5: u^r = 0, ∂_rT = 0 ---
    # Both terms vanish here, so this background does not constrain σ_T and σ_a.
    let θ = 0.0, dθ = 0.0
        ν, κ, σT, σa, T, uτ = nu_r(θ, dθ, T0, n0)
        if abs(ν) < 1e-14
            pass("G5  blindness reproduced: on u^r = 0, ∂_rT = 0 the current is ν^r = $ν")
            println("        σ_T and σ_a are unconstrained there")
        else
            fail("G5  expected an identically zero current on the flat background, got $ν")
        end
    end

    println("="^70)
    println(ok ? " GATE PASSED" : " GATE FAILED")
    println("="^70)
    return ok
end

exit(run_gate() ? 0 : 1)
