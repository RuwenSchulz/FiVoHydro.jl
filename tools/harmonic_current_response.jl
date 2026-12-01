# harmonic_current_response.jl: the charm diffusion current of the 2+1D solver against its Navier-Stokes value, in
# azimuthal harmonics.
#
# In 1+1D ∇α, u and ν all point along r, so ν and ν_NS differ only in magnitude. In 2+1D they can also differ in
# direction and from harmonic to harmonic. Over the cells above freeze-out the script forms
#
#     c_m[X] = Σ_cells (n X e^{−imφ}) / Σ_cells n ,     X = ν^r and X = ν_NS^r,
#
# and prints per harmonic
#     R_m      = |c_m[ν]| / |c_m[ν_NS]|                 the ratio of the magnitudes
#     dpsi_m   = arg(c_m[ν]) − arg(c_m[ν_NS])           the phase difference
# and the mean cosine between the vectors ν^i and ν_NS^i.
#
# Two estimates of the dependence on m: a target that decays with rate γ_m gives R_m = 1/(1 + γ_m τ_n), which falls
# with m, and a free mode is damped with 1/τ_n + D_s k_m², faster at large m. Late in the evolution ν_NS falls faster
# than ν, so R_m can exceed 1.
#
# Run: julia -t auto --project=. tools/harmonic_current_response.jl

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro2d
const H = hydro2d
using Printf

const DATA  = normpath(joinpath(_ROOT, "..", "Projects", "ALICE_IC_Creation", "PbPb", "data"))
const T_FO  = 0.1565
const MMAX  = 4

"""One run. Returns the time and the result of `analyse` at each requested time."""
function run_case(ic; N = 200, DsT = 0.1163, τf = 8.0, snaps = (1.0, 2.0, 4.0, 6.0, 8.0))
    g = H.make_grid2d(N, N; xmax = 16.0, ymax = 16.0)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(),
        enable_shear = true, eta_over_s = 0.10, tauShear_coeff = 0.2, deltaShear_factor = 4/3,
        enable_bulk  = true, zeta_over_s = 0.10, tauPi_coeff = 15.0,
        enable_diff  = true, kappa_coeff = DsT, tauN_coeff = 1.0,
        pi_clip_factor = 1.0)
    U = H.allocate_state(g, m); wk = H.make_work(g, m)
    H.initialize_from_grid_csv!(U, g, m, 0.4, joinpath(DATA, ic))
    out = []
    τ = 0.4; δ = 0.05
    for ts in snaps
        # Advance to ts − δ, store α, then step by δ, so that ∂_τα in ν_NS = −κ(∂_iα + u^i Dα) comes from a
        # backward difference. It cannot be neglected on a flowing background.
        r = H.run_sim_2d!(U, g, m; τ0 = τ, τfinal = ts-δ, CFL = 0.2, CFLτ = 0.02, work = wk)
        r.ok || break
        τ = r.τ
        H.update_primitives_2d!(U, g, τ, m, wk)
        αprev = copy(wk.alpha)
        r = H.run_sim_2d!(U, g, m; τ0 = τ, τfinal = τ+δ, CFL = 0.2, CFLτ = 0.02, work = wk)
        r.ok || break
        Δ = r.τ - τ; τ = r.τ
        H.update_primitives_2d!(U, g, τ, m, wk)
        push!(out, (τ = τ, snap = analyse(U, g, m, wk, αprev, Δ)))
    end
    return out
end

"""Harmonics of ν^r and ν_NS^r weighted with the charm density, and the alignment of the two vectors."""
function analyse(U, g, m, wk, αprev, Δ)
    L = m.layout; ng = g.nghost; dx = g.xC[2]-g.xC[1]
    cν  = zeros(ComplexF64, MMAX+1); cNS = zeros(ComplexF64, MMAX+1)
    wsum = 0.0; cosum = 0.0; cow = 0.0; Rpt = 0.0; Rw = 0.0; ncell = 0
    for ix in (ng+2):(ng+g.Nx-1), iy in (ng+2):(ng+g.Ny-1)
        i = H.lin(g, ix, iy)
        T = exp(wk.yT[i]); n = wk.n[i]
        (T <= T_FO || n <= 1e-12) && continue
        x = g.xC[ix]; y = g.yC[iy]; rr = hypot(x, y); rr < 1e-9 && continue
        ux = wk.ux[i]; uy = wk.uy[i]; uτ = sqrt(1+ux*ux+uy*uy)

        # Navier-Stokes value from the primitives of the solver
        κ, _, _ = H.diff_coeffs_2d(T, wk.mu[i], n, m)
        dxa = (wk.alpha[i+g.Nytot] - wk.alpha[i-g.Nytot])/(2dx)
        dya = (wk.alpha[i+1]       - wk.alpha[i-1])/(2dx)
        dta = (wk.alpha[i] - αprev[i])/Δ
        nsx, nsy = H.ns_diffusion_target_2d(ux, uy, uτ, dxa, dya, dta, κ)

        νx = H.phys_from_stored(U[L.iNux,i]); νy = H.phys_from_stored(U[L.iNuy,i])
        c = x/rr; s = y/rr
        νr   = νx*c + νy*s
        nsr  = nsx*c + nsy*s
        φ    = atan(y, x)
        for mm in 0:MMAX
            e = cis(-mm*φ)
            cν[mm+1]  += n*νr*e
            cNS[mm+1] += n*nsr*e
        end
        wsum += n; ncell += 1
        # direction, weighted with the charm density and the size of ν_NS
        a = hypot(νx, νy); b = hypot(nsx, nsy)
        if a > 1e-30 && b > 1e-30
            w = n*b
            cosum += w*(νx*nsx + νy*nsy)/(a*b); cow += w
            Rpt += w*(a/b); Rw += w
        end
    end
    return (cν = cν./max(wsum,1e-300), cNS = cNS./max(wsum,1e-300),
            cosθ = cosum/max(cow,1e-300), Rmag = Rpt/max(Rw,1e-300), ncell = ncell)
end

function report(label, ic)
    println("\n" * "="^100)
    println(label, "   (", ic, ")")
    println("="^100)
    # R_m has a pole where ν_NS crosses zero, so it is printed only where |c_m[ν_NS]| ≥ 5 % of the m = 0 value
    @printf("  %5s %6s %8s %9s | per m:  |c_m[nu]|  |c_m[nu_NS]|  R_m  dpsi_m[rad]\n",
            "tau", "cells", "cos", "<|nu|/|nu_NS|>")
    for rec in run_case(ic)
        s = rec.snap
        ref = abs(s.cNS[1])
        @printf("  %5.2f %6d %8.4f %9.3f |", rec.τ, s.ncell, s.cosθ, s.Rmag)
        for mm in 0:MMAX
            a = abs(s.cν[mm+1]); b = abs(s.cNS[mm+1])
            if b < 0.05*ref
                @printf("  m=%d %8.2e %8.2e   --      --", mm, a, b)
            else
                dψ = mod(angle(s.cν[mm+1]) - angle(s.cNS[mm+1]) + π, 2π) - π
                @printf("  m=%d %8.2e %8.2e %6.3f %+6.3f", mm, a, b, a/b, dψ)
            end
        end
        println()
    end
end

report("Ensemble 20-30% — eps2 by construction, eps3 ~ 0 (the control)", "ic2d_20-30.csv")
report("Single event ev02 — eps2 = 0.204, eps3 = 0.227", "ic2d_20-30_ev02.csv")
