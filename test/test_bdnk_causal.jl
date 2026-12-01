#!/usr/bin/env julia
# test_bdnk_causal.jl: tests of the causal BDNK solver (mainBDNK_causal.jl). The references are fixed
# points, conservation laws, the exact ODE of the uniform state, the exact telegraph solution and the
# characteristic speeds. Exits 0 on pass.

include(joinpath(@__DIR__, "..", "mainBDNK_causal.jl"))
using .bdnk_causal
const BC = bdnk_causal

allpass = true
fail(msg) = (global allpass; allpass = false; println("FAIL: ", msg))

bg = BC.static_bg(T0=0.3, α0=0.0)

# 1. flat α is a fixed point in Cartesian geometry
r0 = BC.run_bdnk_causal(Nr=200, rmax=20.0, τ0=1.0, τfinal=2.0, DsT=0.24, mode=:kappa,
                        bg=bg, α_init=(r->0.0), geom=:cartesian, save_dt=1.0)
fp = maximum(maximum(abs.(a)) for a in r0.αs)
fp < 1e-12 || fail("flat-α not a fixed point: max|α|=$fp")

# 2. Milne charge conservation to round-off
αp(r) = 0.15*exp(-((r-10.0)/1.0)^2)
rM = BC.run_bdnk_causal(Nr=300, rmax=20.0, τ0=1.0, τfinal=2.5, DsT=0.24, mode=:kappa,
                        bg=bg, α_init=αp, geom=:milne, save_dt=1.0)
Q(qv) = sum(qv)*rM.grid.dr
drift = abs(Q(rM.qs[end]) - Q(rM.qs[1]))/abs(Q(rM.qs[1]))
drift < 1e-10 || fail("charge not conserved: ΔQ/Q=$drift")

# 3. causal support: a pulse stays inside |x| ≤ v_sig·Δt
αpulse(r) = 0.08*exp(-((r-15.0)/0.6)^2)
Δt = 3.0
rc = BC.run_bdnk_causal(Nr=800, rmax=30.0, τ0=1.0, τfinal=1.0+Δt, DsT=0.24, mode=:kappa,
                        bg=bg, α_init=αpulse, geom=:cartesian, eps_factor=1.0, save_dt=100.0)
g = rc.grid; α = rc.αs[end]; dist = abs.(g.r .- 15.0)
cone = 1.0*Δt + 2.0      # v_sig = c for ε_ν = κ, plus a margin for the width of the pulse
leak = maximum(α[dist .> cone] .|> abs)/maximum(abs.(α))
leak < 1e-5 || fail("acausal leakage outside cone: leak=$leak")
any(isnan, α) && fail("NaN in solution")


# --- 4. Milne uniform dilution against the BDNK ODE ---
# Checks 1 and 2 do not constrain the reconstruction q -> ∂_τα in Milne coordinates. For uniform α, static T
# and u^r = 0 one has J^r = 0, so charge conservation is d_τ[τ(n + κβ)] = 0 with β = ∂_τα, κ = k1·n,
# k1 = DsT/(T·fmGeV) and n ∝ exp(α) for ConformalHQEOS. The reference integrates this ODE. The ideal dilution
# α₀ + log(τ₀/τ) differs from it by the BDNK relaxation.
let T0 = 0.3, a0 = 0.5, DsT = 0.24, τ0 = 1.0, τf = 3.0
    eosU = BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
    k1 = DsT/(T0*BC.fmGeV)
    nU(a) = BC.n_of(a, T0, eosU)
    Cq = τ0*nU(a0)                       # the solver starts with β = 0, so J^τ(τ0) = n(α0)
    f(t, y) = (Cq/(t*nU(y)) - 1)/k1
    t = τ0; y = a0; h = 1e-6
    while t < τf - 1e-13
        hh = min(h, τf - t)
        k1_ = f(t, y); k2_ = f(t+hh/2, y+hh*k1_/2)
        k3_ = f(t+hh/2, y+hh*k2_/2); k4_ = f(t+hh, y+hh*k3_)
        y += hh*(k1_+2k2_+2k3_+k4_)/6; t += hh
    end
    rU = BC.run_bdnk_causal(Nr=200, rmax=20.0, τ0=τ0, τfinal=τf, DsT=DsT, mode=:kappa,
                            bg=BC.static_bg(T0=T0, α0=a0), α_init=(r->a0), geom=:milne,
                            save_dt=100.0, CFLτ=0.002)
    err = abs(rU.αs[end][100] - y)
    err < 1e-6 || fail("Milne uniform dilution off exact BDNK ODE: |Δα|=$err (code=$(rU.αs[end][100]), exact=$y)")
    # the result must differ from ideal dilution, so that a missing BDNK term is seen
    abs(y - (a0 + log(τ0/τf))) > 1e-2 || fail("BDNK relaxation correction vanished — test is not discriminating")
end

# --- 5. Charge budget on a moving background (u^r ≠ 0) ---
# With uniform u^r = 0.5 charge leaves through the outer face, so ΔQ is compared with the time integral of
# (τ r J^r)|_{r = rmax}, computed from the saved states with the flux formula of the solver.
let urv = 0.5, Nr = 800, rmax = 20.0, τ0 = 1.0, τf = 2.0, DsT = 0.24
    eosM = BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
    bgM  = BC.CausalBG((t,r)->0.3, (t,r)->urv, r->0.0)
    ainit(r) = 0.15*exp(-((r-10.0)/1.0)^2)
    # dense snapshots, for an accurate flux integral
    rr = BC.run_bdnk_causal(Nr=Nr, rmax=rmax, τ0=τ0, τfinal=τf, DsT=DsT, mode=:kappa,
                            bg=bgM, α_init=ainit, geom=:milne, save_dt=0.005)
    any(isnan, rr.αs[end]) && fail("NaN on moving background")
    g = rr.grid; dr = g.dr
    Qf(v) = sum(v)*dr
    dQ = Qf(rr.qs[end]) - Qf(rr.qs[1])
    # outer-face flux of the solver, from a saved state
    function outer_flux(α, q, τ)
        αr_N = 0.0
        αr_N = (α[Nr] - α[Nr-1])/(2dr)               # zero gradient outside, α_{N+1} = α_N
        Tl = max(bgM.T(τ, g.r[Nr]), BC.T_MIN); ur = bgM.ur(τ, g.r[Nr])
        cf = BC.cell_coeffs(α[Nr], Tl, ur, DsT, eosM, :kappa)
        Jt = q[Nr]/BC.meas(:milne, τ, g.r[Nr])
        β  = (Jt - cf.n*cf.uτ - cf.B*αr_N)/cf.A
        Jr = cf.n*ur + cf.B*β + cf.C*αr_N
        return BC.meas(:milne, τ, g.rF[Nr+1]) * Jr
    end
    # trapezoid over the saved states
    outf = 0.0
    for k in 1:length(rr.τs)-1
        f1 = outer_flux(rr.αs[k],   rr.qs[k],   rr.τs[k])
        f2 = outer_flux(rr.αs[k+1], rr.qs[k+1], rr.τs[k+1])
        outf += 0.5*(f1+f2)*(rr.τs[k+1]-rr.τs[k])
    end
    resid = dQ + outf
    rel = abs(resid)/abs(Qf(rr.qs[1]))
    rel < 1e-4 || fail("moving-bg charge budget not closed: dQ=$dQ outflux=$outf residual/Q0=$rel")
    # there must be outflow, otherwise this repeats the u^r = 0 case
    abs(outf)/abs(Qf(rr.qs[1])) > 1e-3 ||
        fail("moving-bg test not exercising outflow (outflux/Q0=$(abs(outf)/abs(Qf(rr.qs[1]))))")
end

# --- 6. Characteristic speeds of the (α, β) system ---
# A w² − 2B k w + C k² = 0 has the roots (B ± √(B²−AC))/A. The scan requires hyperbolicity (A > 0,
# B² − AC ≥ 0) and |λ| ≤ 1, also for eps_factor < 1, where the floor ε_ν ≥ κ applies.
let eosC = BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0), worst = 0.0, nbad = 0
    for T in (0.1,0.15,0.2,0.3,0.5,0.6), a in (-2.0,-1.0,0.0,1.0,2.0,4.0),
        ur in (0.0,0.5,1.0,2.0,4.0,8.0), ef in (0.5,1.0,2.0,4.0), md in (:kappa,:is_match)
        cf = BC.cell_coeffs(a, T, ur, 0.24, eosC, md; eps_factor=ef)
        A,B,C = cf.A, cf.B, cf.C
        disc = B^2 - A*C
        if A <= 0 || disc < 0
            nbad += 1; continue
        end
        worst = max(worst, abs((B+sqrt(disc))/A), abs((B-sqrt(disc))/A))
    end
    nbad == 0 || fail("non-hyperbolic states found: $nbad")
    worst <= 1.0 + 1e-9 || fail("superluminal characteristic in state scan: max|λ|=$worst")
end

# --- 7. The coupling B (ε_ν ≠ κ, u^r ≠ 0) ---
# B = u^τu^r(ε_ν − κ) vanishes at ε_ν = κ, so the tests above do not see the B·β terms of J^τ and J^r. Here B is
# compared with this formula, and the boosted run must differ from the run at u^r = 0.
let eosB = BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0), DsT = 0.24, ef = 4.0
    cB = BC.cell_coeffs(0.5, 0.3, 1.0, DsT, eosB, :kappa; eps_factor=ef)
    uτ = sqrt(2.0)
    abs(cB.B - uτ*1.0*(cB.εν - cB.κ)) < 1e-14*max(1.0,abs(cB.B)) ||
        fail("B coefficient wrong: got $(cB.B)")
    abs(cB.B) > 1e-12 || fail("B vanished at ε_ν≠κ, u^r≠0 — test not discriminating")
    ainit(r) = 0.10*exp(-((r-10.0)/1.5)^2)
    runb(ur) = BC.run_bdnk_causal(Nr=400, rmax=20.0, τ0=1.0, τfinal=2.0, DsT=DsT, mode=:kappa,
                                  bg=BC.CausalBG((t,r)->0.3, (t,r)->ur, r->0.0),
                                  α_init=ainit, geom=:milne, eps_factor=ef, save_dt=100.0)
    a_b = runb(1.0).αs[end]; a_0 = runb(0.0).αs[end]
    any(isnan, a_b) && fail("NaN in boosted ε_ν≠κ run")
    maximum(abs.(a_b .- a_0)) > 1e-6 ||
        fail("boosted ε_ν≠κ run identical to unboosted — B-coupling appears dead")
end

# --- 8. No over- or undershoot, also for a discontinuous initial state ---
# The flux is centered and has no limiter. The telegraph damping (χβ, χ/ε_ν = 1/D) suppresses grid-scale modes.
# A much larger ε_ν, or no damping, would break this.
let bgS = BC.static_bg(T0=0.3, α0=0.0)
    for (lbl, ainit, A) in (("gaussian",  r->0.2*exp(-((r-10.0)/1.0)^2), 0.2),
                            ("sharp",     r->0.2*exp(-((r-10.0)/0.1)^2), 0.2),
                            ("square",    r->(9.0<r<11.0 ? 0.2 : 0.0),   0.2))
        rS = BC.run_bdnk_causal(Nr=600, rmax=20.0, τ0=1.0, τfinal=2.0, DsT=0.24, mode=:kappa,
                                bg=bgS, α_init=ainit, geom=:cartesian, save_dt=100.0)
        a = rS.αs[end]
        any(isnan, a) && fail("NaN on $lbl IC")
        minimum(a) < -1e-9      && fail("undershoot on $lbl IC: min=$(minimum(a))")
        maximum(a) > A + 1e-9   && fail("overshoot on $lbl IC: max=$(maximum(a)) vs A=$A")
    end
end

# --- 9. Long times: the L2 norm of the damped telegraph solution decays monotonically ---
let bgL = BC.static_bg(T0=0.3, α0=0.0)
    apL(r) = 0.10*exp(-((r-15.0)/1.5)^2)
    rL = BC.run_bdnk_causal(Nr=400, rmax=30.0, τ0=1.0, τfinal=61.0, DsT=0.24, mode=:kappa,
                            bg=bgL, α_init=apL, geom=:cartesian, save_dt=5.0)
    prev = Inf
    for (i, t) in enumerate(rL.τs)
        a = rL.αs[i]
        any(isnan, a) && fail("NaN at τ=$t in long run")
        L2 = sqrt(sum(a.^2)*rL.grid.dr)
        L2 <= prev*(1+1e-9) || fail("L2 grew at τ=$t: $L2 > $prev (telegraph must decay)")
        prev = L2
    end
end

# --- 10. Linear dynamics against the exact telegraph solution ---
#   κ s² + χ s + κ k² = 0 ⇒ s± = [−χ ± √(χ²−4κ²k²)]/(2κ); β(τ0)=0 ⇒ weights c± = ∓s∓/(s+−s−).
let eosT = BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0), T5 = 0.3, α5 = 0.5
    n5 = BC.n_of(α5, T5, eosT); κ5 = BC.kappa_of(T5, n5, 0.24); χ5 = BC.chi_alpha(α5, T5, eosT)
    function tele(rv, t, A, w, r0; Nk=4000, kmax=60.0)
        out = zeros(length(rv)); dk = kmax/Nk
        for j in 0:Nk
            k = j*dk
            ah = A*w*sqrt(pi)*exp(-k^2*w^2/4)
            disc = χ5^2 - 4*κ5*κ5*k^2
            f = if disc >= 0
                sp = (-χ5+sqrt(disc))/(2κ5); sm = (-χ5-sqrt(disc))/(2κ5)
                (-sm/(sp-sm))*exp(sp*t) + (sp/(sp-sm))*exp(sm*t)
            else
                wr = -χ5/(2κ5); wi = sqrt(-disc)/(2κ5)
                exp(wr*t)*(cos(wi*t) - (wr/wi)*sin(wi*t))
            end
            wgt = (j==0 || j==Nk) ? 0.5 : 1.0
            @inbounds for i in eachindex(rv)
                out[i] += wgt*dk/pi * ah * f * cos(k*(rv[i]-r0))
            end
        end
        return out
    end
    A = 1e-4; tfT = 4.0
    for (w, tol) in ((1.0, 1e-3), (4.0, 5e-5))
        αsm(r) = α5 + A*exp(-((r-40.0)/w)^2)
        rs = BC.run_bdnk_causal(Nr=2000, rmax=80.0, τ0=1.0, τfinal=1.0+tfT, DsT=0.24, mode=:kappa,
                                bg=BC.static_bg(T0=T5, α0=α5), α_init=αsm, geom=:cartesian, save_dt=100.0)
        g = rs.grid; dc = rs.αs[end] .- α5; de = tele(g.r, tfT, A, w, 40.0)
        lo, hi = 200, length(g.r)-200
        rel = sqrt(sum((dc[lo:hi].-de[lo:hi]).^2))/sqrt(sum(de[lo:hi].^2))
        rel < tol || fail("exact-telegraph mismatch w=$w: relL2=$rel (tol $tol)")
    end
end

# --- 11. χ_α = ∂n/∂α, which is n for ConformalHQEOS ---
# n/T is ∂n/∂μ and does not belong here, because the drive is ∂α.
let eosX = BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0)
    for T in (0.15, 0.3, 0.5), a in (0.0, 1.0)
        n = BC.n_of(a, T, eosX); χ = BC.chi_alpha(a, T, eosX)
        abs(χ/n - 1) < 1e-6 || fail("χ_α ≠ n at T=$T α=$a: χ/n=$(χ/n)")
    end
end

# --- 12. Coefficients of the temperature-gradient (σ_T) and acceleration (σ_a) terms ---
#     ν^μ = −κ Δ^{μν}∂_να − σ_T Δ^{μν}∂_ν lnT + σ_a u̇^μ,
#     σ_T = κ·z K₃(z)/K₂(z),  σ_a = −σ_T = −n τ_n
# σ_a = −σ_T because a medium in hydrostatic equilibrium carries no diffusion current (see
# test_bdnk_frame_coeffs.jl). The test compares the coefficients and the r-source with these formulas, checks
# that u̇ is orthogonal to u, and that the sources vanish for fp_matched = false.
let eosF = BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0), DsT = 0.24
    SFF = BC.hydro.SpecialFunctions
    # (a) coefficients
    for T in (0.15, 0.3, 0.5)
        n = BC.n_of(0.0, T, eosF); κ = BC.kappa_of(T, n, DsT)
        z = BC.hq_mass(eosF)/T
        want_sT = κ * z * SFF.besselkx(3,z)/SFF.besselkx(2,z)
        abs(BC.sigma_T_of(T, κ, eosF) - want_sT) < 1e-12*max(1.0,abs(want_sT)) ||
            fail("σ_T wrong at T=$T")
        abs(BC.sigma_a_of(T, κ, eosF) - (-want_sT)) < 1e-12*max(1.0,abs(want_sT)) ||
            fail("σ_a wrong at T=$T (expected -σ_T = -n τ_n)")
    end
    # (b) Sr against the fp_matched source expression of main2BDNK.jl
    for T in (0.15,0.3,0.5), ur in (0.0,0.5,1.5), dtT in (-0.05,0.02), drT in (-0.03,0.01),
        dtur in (0.0,0.03), drur in (0.0,0.05)
        n = BC.n_of(0.5, T, eosF); κ = BC.kappa_of(T, n, DsT)
        σT = BC.sigma_T_of(T, κ, eosF); σa = BC.sigma_a_of(T, κ, eosF); uτ = sqrt(1+ur^2)
        ref = -σT*(ur*uτ*(dtT/T) + uτ^2*(drT/T)) + σa*(uτ*dtur + ur*drur)
        c = BC.cell_coeffs(0.5, T, ur, DsT, eosF, :kappa;
                           dtT=dtT, drT=drT, dtur=dtur, drur=drur, fp_matched=true)
        abs(c.Sr - ref) <= 1e-12*max(abs(ref),1e-30) ||
            fail("Sr ≠ main2BDNK fp_matched form (T=$T ur=$ur): $(c.Sr) vs $ref")
        # (c) u̇ ⟂ u, so −u^τ u̇^τ + u^r u̇^r = 0 and u̇^τ = (u^r/u^τ)u̇^r
        udr = uτ*dtur + ur*drur
        abs(-uτ*((ur/uτ)*udr) + ur*udr) < 1e-12*max(1.0,abs(udr)) || fail("u̇ not ⟂ u at ur=$ur")
    end
    # (d) flag off: the sources are zero
    c0 = BC.cell_coeffs(0.5, 0.3, 0.7, DsT, eosF, :kappa;
                        dtT=-0.05, drT=-0.03, dtur=0.03, drur=0.05, fp_matched=false)
    (c0.Sτ == 0.0 && c0.Sr == 0.0) || fail("fp_matched=false leaked a source: Sτ=$(c0.Sτ) Sr=$(c0.Sr)")
end

# --- 13. Where the fp_matched terms act ---
let apF(r) = 0.2*exp(-((r-4.0)/2.0)^2)
    runf(bg, fpm; Nr=400, τf=3.0) =
        BC.run_bdnk_causal(Nr=Nr, rmax=20.0, τ0=1.0, τfinal=τf, DsT=0.24, mode=:kappa,
                           bg=bg, α_init=apF, geom=:milne, fp_matched=fpm, save_dt=100.0)
    # (a) isothermal and static: both terms vanish
    bgI = BC.static_bg(T0=0.3, α0=0.0)
    dI = maximum(abs.(runf(bgI,true).αs[end] .- runf(bgI,false).αs[end]))
    dI == 0.0 || fail("fp_matched not a no-op on isothermal static bg: max|Δ|=$dI")
    # (b) Bjorken flow: ∂_rT = 0, and u^r = 0 removes the ∂_τ lnT term, so the run is unchanged
    bgB = BC.bjorken_bg(T0=0.4, τ0=1.0, α0=0.0)
    dB = maximum(abs.(runf(bgB,true).αs[end] .- runf(bgB,false).αs[end]))
    dB == 0.0 || fail("fp_matched not a no-op on bjorken bg: max|Δ|=$dB")
    # (c) expanding medium with a radial ∂_rT, where the Soret term is the dominant one
    bgFB = BC.medium_bg(T0=0.45, T_edge=0.12, R=6.0, τ0=1.0, α0=0.0)
    rOn = runf(bgFB,true); rOff = runf(bgFB,false)
    any(isnan, rOn.αs[end]) && fail("NaN with fp_matched on the expanding medium")
    dF = maximum(abs.(rOn.αs[end] .- rOff.αs[end]))
    dF > 0.05*maximum(abs.(rOff.αs[end])) ||
        fail("fp_matched barely changes the answer (max|Δ|=$dF) — Soret term looks dead")
    # (d) charge is conserved up to the boundary outflux
    Qf(v, g) = sum(v)*g.dr
    d1 = let r = runf(bgFB,true; Nr=400); (Qf(r.qs[end],r.grid)-Qf(r.qs[1],r.grid))/abs(Qf(r.qs[1],r.grid)) end
    d2 = let r = runf(bgFB,true; Nr=800); (Qf(r.qs[end],r.grid)-Qf(r.qs[1],r.grid))/abs(Qf(r.qs[1],r.grid)) end
    abs(d1) < 1e-5 && abs(d2) < 1e-5 || fail("fp_matched charge drift too large: $d1, $d2")
    # (d2) Every term of Sτ carries a factor u^r (Δ^{ττ}=(u^r)², Δ^{τr}=u^τu^r, u̇^τ∝u^r), so Sτ is tested with
    #      radial flow, where it is 0.2 to 0.7 of Sr.
    bgFlow = BC.medium_bg(T0=0.45, T_edge=0.12, R=6.0, τ0=1.0, α0=0.0, a_flow=0.08)
    let cS = BC.cell_coeffs(0.5, 0.3, 0.5, 0.24,
                            BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0), :kappa;
                            dtT=-0.1, drT=-0.03, dtur=0.0, drur=0.08, fp_matched=true)
        abs(cS.Sτ) > 0.05*abs(cS.Sr) || fail("Sτ not live under flow (Sτ=$(cS.Sτ) Sr=$(cS.Sr))")
    end
    rF = runf(bgFlow, true; Nr=400, τf=2.0)
    any(isnan, rF.αs[end]) && fail("NaN with fp_matched + radial flow")
    # The solver starts from β = 0, i.e. q = m(n u^τ + B α_r + Sτ), and rhs! inverts this to
    # β = (J^τ − n u^τ − B α_r − Sτ)/A. After one very short step (α(τ0+dt) − α(τ0))/dt ≈ β(τ0) must be about 0.
    # Without Sτ in one of the two places it would be ±Sτ/A.
    let dtI = 1e-7
        rI = BC.run_bdnk_causal(Nr=400, rmax=20.0, τ0=1.0, τfinal=1.0+dtI, DsT=0.24, mode=:kappa,
                                bg=bgFlow, α_init=apF, geom=:milne, fp_matched=true, save_dt=1e9)
        α0v = [apF(x) for x in rI.grid.r]
        β0 = maximum(abs.(rI.αs[end] .- α0v))/dtI
        # the CFL step can be larger than dtI, so β0 includes some evolution (~3e-6); a missing Sτ gives ~12
        β0 < 1e-3 ||
            fail("β(τ0) ≠ 0 for a β=0 start (Sτ inconsistent between init and rhs!): |β(τ0)|≈$β0")
    end

    # (e) the sources do not enter A, B, C, so the characteristics stay causal
    eosC2 = BC.ConformalHQEOS(g_eff=40.0, m_hq=1.5, g_hq=6.0); worst = 0.0
    for T in (0.12,0.2,0.3,0.45), ur in (0.0,0.5,1.5,3.0), dtT in (-0.1,0.0), drT in (-0.05,0.02)
        c = BC.cell_coeffs(0.5, T, ur, 0.24, eosC2, :kappa;
                           dtT=dtT, drT=drT, dtur=0.02, drur=0.03, fp_matched=true)
        disc = c.B^2 - c.A*c.C
        (c.A > 0 && disc >= 0) || fail("non-hyperbolic with fp_matched at T=$T ur=$ur")
        worst = max(worst, abs((c.B+sqrt(disc))/c.A), abs((c.B-sqrt(disc))/c.A))
    end
    worst <= 1.0 + 1e-9 || fail("fp_matched broke causality: max|λ|=$worst")
end

# --- 14. Finite-difference background derivatives against analytic ones ---
# The 3-argument CausalBG constructor differentiates T and u^r numerically, medium_bg has analytic forms.
let Tf(τ,r) = (0.12 + (0.45-0.12)*exp(-(r/6.0)^2))*(1.0/τ)^(1/3)
    bgA = BC.medium_bg(T0=0.45, T_edge=0.12, R=6.0, τ0=1.0, α0=0.0)
    bgF = BC.CausalBG(Tf, (τ,r)->0.0, r->0.0)
    for r0 in (0.5, 2.0, 4.0, 8.0)
        for (nm, fa, ff) in (("drT", bgA.drT, bgF.drT), ("dtT", bgA.dtT, bgF.dtT))
            a = fa(1.0, r0); b = ff(1.0, r0)
            abs(b-a) <= 1e-6*max(abs(a), 1e-12) || fail("$nm FD≠analytic at r=$r0: $b vs $a")
        end
    end
end

println(allpass ? "test_bdnk_causal: PASS (fixed-point, conservation, causality, Milne-dilution, moving-bg budget, characteristics, B-coupling, monotonicity, long-time, exact-telegraph, χ_α, FP-matched σ_T/σ_a)" :
                  "test_bdnk_causal: FAIL")
exit(allpass ? 0 : 1)
