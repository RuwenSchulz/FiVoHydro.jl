# freezeout2d.jl: freeze-out surface and Cooper-Frye pion yield of the 2+1D solver.
#
#   julia -t auto --project=. freezeout2d.jl [tag ...]
#
# The surface is boost-invariant and parameterised as τ = τ_fo(x, y), the last time at which T falls through T_fo in a
# cell. Then
#
#   dΣ_μ = τ_fo (1, −∂_x τ_fo, −∂_y τ_fo, 0) dx dy dη .
#
# A single-valued τ_fo(x,y) cannot represent a surface that folds back in time. The number of cells that heat up again
# after freezing is printed.
#
# The yield uses m_π = 0.138 GeV, T_fo = 0.156 GeV, p_T in [0.1, 5.0] GeV and the factor 2.0*2.5 (π⁺ and π⁻, feed-down):
#
#   dN/dy = f_yield/(2π ħc)³ ∫ dΣ_μ p^μ f(E*/T_fo)
#   E*    = u^τ m_T cosh η − u^x p_T cos φ − u^y p_T sin φ
#
# with Bose and with Boltzmann distributions. The case "axisym" uses the radial profile of the 1-D solver, for which the
# yield is known from the 1-D calibration.

using Printf, Statistics
const _ROOT = @__DIR__
include(joinpath(_ROOT, "main.jl"))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro
using .hydro2d
const H = hydro2d

const DATA  = normpath(joinpath(_ROOT, "..", "Projects", "ALICE_IC_Creation", "PbPb", "data"))
const T_FO  = 0.156
const M_PI  = 0.138
const FYIELD = 2.0*2.5
const PT_LO, PT_HI = 0.1, 5.0
# dΣ_μ p^μ d³p/E is in fm³ GeV³, so the phase-space factor is (2π ħc)³
const HBARC = 0.1973269804

"""Evolve and record τ_fo(x,y) and the flow there. With the crossing interpolated, dτ = 0.02 is converged to 0.1 %."""
function freeze_surface(tag; N = 200, box = 18.0, dτ = 0.02, τmax = 16.0,
                        ηs = 0.10, ζs = 0.10)
    g = H.make_grid2d(N, N; xmax = box, ymax = box)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(),
        enable_shear = true, eta_over_s = ηs, tauShear_coeff = 0.2, deltaShear_factor = 4/3,
        enable_bulk  = true, zeta_over_s = ζs, tauPi_coeff = 15.0,
        enable_diff  = true, kappa_coeff = 0.1163, tauN_coeff = 1.0, pi_clip_factor = 1.0)
    U = H.allocate_state(g, m); wk = H.make_work(g, m)
    if tag == "axisym"
        # the radial profile of the 1-D calibration
        itpT, itpF, _, _ = hydro.load_initial_interpolants(
            joinpath(_ROOT, "data", "initial_profiles_physical.csv");
            fugacity_kind = :alpha, taper_width = 1.0, interp_kind = :linear)
        for ix in 1:g.Nxtot, iy in 1:g.Nytot
            r = hypot(g.xC[ix], g.yC[iy])
            H.set_cell!(U, H.lin(g, ix, iy), Float64(itpT(r)), Float64(itpF(r)),
                        0.0, 0.0, 0.4, m)
        end
        H.finalize_ic!(U, g, m; τ0 = 0.4)
    else
        H.initialize_from_grid_csv!(U, g, m, 0.4, joinpath(DATA, "ic2d_$(tag).csv"))
    end
    ng = g.nghost
    nx, ny = g.Nx, g.Ny
    τfo = fill(NaN, nx, ny); uxf = zeros(nx, ny); uyf = zeros(nx, ny)
    wasabove = falses(nx, ny); refroze = 0
    # previous sample, for the interpolation of the crossing
    Tprev = fill(NaN, nx, ny); τprev = Ref(0.4)
    τ = 0.4
    H.rhs_2d!(wk.k, U, g, τ, m, wk)
    record!(τ) = begin
        for a in 1:nx, b in 1:ny
            i = H.lin(g, ng+a, ng+b); T = exp(wk.yT[i])
            if T > T_FO
                if !isnan(τfo[a,b]); refroze += 1; end
                wasabove[a,b] = true; τfo[a,b] = NaN          # still hot
            elseif wasabove[a,b] && isnan(τfo[a,b])
                # Linear interpolation of the crossing. The first sample below T_fo would be late by up to dτ.
                Tp = Tprev[a,b]
                τfo[a,b] = (isnan(Tp) || Tp <= T_FO) ? τ :
                           τprev[] + (τ - τprev[])*(Tp - T_FO)/(Tp - T)
                uxf[a,b] = wk.ux[i]; uyf[a,b] = wk.uy[i]
            end
            Tprev[a,b] = T
        end
        τprev[] = τ
    end
    record!(τ)
    while τ < τmax - 1e-9
        r = H.run_sim_2d!(U, g, m; τ0 = τ, τfinal = min(τ+dτ, τmax),
                          CFL = 0.15, CFLτ = 0.05, work = wk)
        @assert r.ok; τ = r.τ; H.update_primitives_2d!(U, g, τ, m, wk)
        record!(τ)
    end
    nhot = count(wasabove); nfroze = count(!isnan, τfo)
    xs = [g.xC[ng+a] for a in 1:nx]; ys = [g.yC[ng+b] for b in 1:ny]
    @printf("  %-12s cells that were ever hot %6d | froze by tau=%.1f %6d | still hot %4d | re-heated after freezing %5d\n",
            tag, nhot, τmax, nfroze, nhot-nfroze, refroze)
    return (; xs, ys, τfo, uxf, uyf, dx = g.dx, nhot, nfroze, refroze)
end

"""Central difference where both neighbours froze, one-sided where only one did, NaN if neither did."""
@inline function grad1(A, a, b, dir, dx)
    lo = dir == 1 ? A[a-1, b] : A[a, b-1]
    hi = dir == 1 ? A[a+1, b] : A[a, b+1]
    c  = A[a, b]
    if !isnan(lo) && !isnan(hi); return (hi - lo)/(2dx)
    elseif !isnan(hi);           return (hi - c)/dx
    elseif !isnan(lo);           return (c - lo)/dx
    else;                        return NaN
    end
end

"""Cooper-Frye integral on τ = τ_fo(x,y). Returns (N_boltzmann, N_bose, negative fraction)."""
function pion_yield(s; nη = 40, npt = 40, nφ = 24, ηmax = 6.0)
    xs, ys, τfo, uxf, uyf, dx = s.xs, s.ys, s.τfo, s.uxf, s.uyf, s.dx
    nx, ny = length(xs), length(ys)
    ηg = range(-ηmax, ηmax; length = nη); dη = step(ηg)
    ptg = range(PT_LO, PT_HI; length = npt); dpt = step(ptg)
    φg = range(0, 2π*(1-1/nφ); length = nφ); dφ = 2π/nφ
    tot = Threads.Atomic{Float64}(0.0); totB = Threads.Atomic{Float64}(0.0)
    negc = Threads.Atomic{Float64}(0.0); posc = Threads.Atomic{Float64}(0.0)
    Threads.@threads for a in 2:(nx-1)
        acc = 0.0; accB = 0.0; neg = 0.0; pos = 0.0
        for b in 2:(ny-1)
            isnan(τfo[a,b]) && continue
            # one-sided at the rim: cells with a neighbour that never froze carry a large part of the surface
            gx = grad1(τfo, a, b, 1, dx); gy = grad1(τfo, a, b, 2, dx)
            (isnan(gx) || isnan(gy)) && continue
            dxt = gx; dyt = gy
            τ = τfo[a,b]; ux = uxf[a,b]; uy = uyf[a,b]
            uτ = sqrt(1 + ux*ux + uy*uy)
            for pt in ptg
                mT = sqrt(pt*pt + M_PI*M_PI)
                for φ in φg
                    px = pt*cos(φ); py = pt*sin(φ)
                    for η in ηg
                        ch = cosh(η)
                        dSp = τ*(mT*ch - dxt*px - dyt*py)
                        Es  = uτ*mT*ch - ux*px - uy*py
                        x   = Es/T_FO
                        fB  = exp(-x)                       # Boltzmann
                        fb  = x > 1e-8 ? 1/(exp(x) - 1) : 0.0   # Bose
                        w   = dSp*pt*dpt*dφ*dη*dx*dx
                        acc  += w*fB; accB += w*fb
                        if dSp < 0; neg += -w*fB; else; pos += w*fB; end
                    end
                end
            end
        end
        Threads.atomic_add!(tot, acc); Threads.atomic_add!(totB, accB)
        Threads.atomic_add!(negc, neg); Threads.atomic_add!(posc, pos)
    end
    pref = FYIELD/(2π*HBARC)^3
    return (pref*tot[], pref*totB[], negc[]/max(posc[]+negc[], 1e-30))
end

function main()
    tags = isempty(ARGS) ? ["axisym", "00-05", "20-30", "30-40"] : ARGS
    println("### 2-D freeze-out surface and Cooper-Frye pion yield")
    println("    1-D calibration: N_pi_final = 1339.63 vs N_alice = 1340 (0-5%)\n")
    for tag in tags
        s = freeze_surface(tag)
        t0 = time()
        NB, Nb, negf = pion_yield(s)
        @printf("  %-12s dN_pi/dy: Boltzmann %8.2f | Bose %8.2f | negative-dSigma fraction %.4f | %5.1fs\n\n",
                tag, NB, Nb, negf, time()-t0); flush(stdout)
    end
end
if abspath(PROGRAM_FILE) == (@__FILE__)
    main()
end
