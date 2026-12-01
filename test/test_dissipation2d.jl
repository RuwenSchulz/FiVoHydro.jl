# test/test_dissipation2d.jl: shear in the 2+1D solver.
#
#   (a) the Navier-Stokes target is traceless and orthogonal to u
#   (b) it equals the 1-D target in the axisymmetric limit
#   (c) viscous Bjorken flow against an ODE integrated with RK4
#   (d) the sign of the viscous correction
#   (e) the order of the operator split
#
# Run: julia -t auto --project=. test/test_dissipation2d.jl

using Printf
using Random
using Test

include(joinpath(@__DIR__, "..", "main2D.jl"))
using .hydro2d
const H = hydro2d

const RNG = MersenneTwister(20260901)

# (a) σ^{μν} is traceless and orthogonal to u, so the projection of the transverse block of π_NS must reproduce
#     π_NS^η_η = −2η(u^τ/τ − θ/3).
@testset "G2a — NS target is traceless: projection reproduces sigma^eta_eta" begin
    worst = 0.0
    for _ in 1:4000
        τ  = 0.4 + 12*rand(RNG)
        ux = 1.5*(2rand(RNG)-1); uy = 1.5*(2rand(RNG)-1)
        uτ = sqrt(1 + ux^2 + uy^2)
        η  = 0.5 + rand(RNG)

        # random kinematics, with the θ that follows from them
        dxux = 2*(2rand(RNG)-1); dxuy = 2*(2rand(RNG)-1)
        dyux = 2*(2rand(RNG)-1); dyuy = 2*(2rand(RNG)-1)
        dtux = 2*(2rand(RNG)-1); dtuy = 2*(2rand(RNG)-1)
        dtuτ = (ux*dtux + uy*dtuy)/uτ
        θ = dtuτ + dxux + dyuy + uτ/τ
        ax = uτ*dtux + ux*dxux + uy*dyux
        ay = uτ*dtuy + ux*dxuy + uy*dyuy

        nsxx, nsxy, nsyy, nseta = H.ns_shear_target_2d(ux, uy, uτ, τ, θ, ax, ay,
                                                       dxux, dxuy, dyux, dyuy, η)
        proj, _ = H.project_shear_traceless_2d(ux, uy, uτ, nsxx, nsxy, nsyy, 0.0)
        scale = max(abs(nseta), abs(nsxx), abs(nsyy), 1e-12)
        worst = max(worst, abs(proj - nseta)/scale)
    end
    @printf("  max |projected pieta_NS - (-2eta sigma^eta_eta)| / |pi| = %.3e\n", worst)
    @test worst < 1e-11
end

# (b) src/shear_tensor.jl uses σ_φ = u^r/r − θ/3 and σ_η = u^τ/τ − θ/3. On the x-axis of a radial flow
#     d(u^y)/dy = u_r/r, so σ^{yy} equals σ_φ there.
@testset "G2b — reduces to the 1-D NS target on the symmetry axis" begin
    worst_phi = 0.0; worst_eta = 0.0
    for _ in 1:2000
        τ  = 0.4 + 12*rand(RNG)
        r  = 0.5 + 10*rand(RNG)
        ur = 1.5*(2rand(RNG)-1)
        dur_dr = 2*(2rand(RNG)-1)
        durdτ  = 2*(2rand(RNG)-1)
        η  = 0.5 + rand(RNG)

        # On the x-axis: u^x = u_r, u^y = 0,
        #   d(u^x)/dx = du_r/dr,  d(u^y)/dy = u_r/r,  d(u^x)/dy = d(u^y)/dx = 0
        ux = ur; uy = 0.0
        uτ = sqrt(1 + ux^2)
        dxux = dur_dr; dyuy = ur/r; dxuy = 0.0; dyux = 0.0
        dtux = durdτ;  dtuy = 0.0
        dtuτ = ux*dtux/uτ
        θ = dtuτ + dxux + dyuy + uτ/τ
        ax = uτ*dtux + ux*dxux
        ay = 0.0

        nsxx, nsxy, nsyy, nseta = H.ns_shear_target_2d(ux, uy, uτ, τ, θ, ax, ay,
                                                       dxux, dxuy, dyux, dyuy, η)
        # the 1-D targets
        σφ_1d = ur/r      - θ/3
        ση_1d = uτ/τ      - θ/3
        worst_phi = max(worst_phi, abs(nsyy - (-2η*σφ_1d)))
        worst_eta = max(worst_eta, abs(nseta - (-2η*ση_1d)))
        @test nsxy == 0.0          # no off-diagonal on the axis
    end
    @printf("  max |pi_NS^{yy} - 1-D pi_NS^{phi}_{phi}| = %.3e\n", worst_phi)
    @printf("  max |pi_NS^{eta} - 1-D pi_NS^{eta}_{eta}| = %.3e\n", worst_eta)
    @test worst_phi < 1e-12
    @test worst_eta < 1e-12
end

# (c) Viscous Bjorken flow. For a transversely uniform state u = 0, θ = 1/τ, a = 0, so
#     σ^{xx} = σ^{yy} = −1/(3τ),   σ^η_η = 2/(3τ),   π^η_η = −2 π^{xx},
# and the equations reduce to
#
#     de/dτ = −(e + P + Π + π^η_η)/τ
#     τ_π dπ^{xx}/dτ = −π^{xx}(1 + δ_π θ) + π_NS^{xx},   π_NS^{xx} = 2η/(3τ).
#
# The reference integrates them with RK4 at a small step, with the transport coefficients of the solver and Π = 0.

"""Invert e(T) at fixed α by bisection."""
function T_of_e(e_target, alpha, eos)
    lo, hi = 1e-4, 5.0
    for _ in 1:60
        mid = 0.5*(lo+hi)
        _, _, em = H.eos_Pne(mid, alpha*mid, eos)
        em > e_target ? (hi = mid) : (lo = mid)
    end
    return 0.5*(lo+hi)
end

function bjorken_visc_reference(; τ0, τf, T0, alpha0, eos, model, nsub = 20_000)
    e0 = let (P, n, e) = H.eos_Pne(T0, alpha0*T0, eos); e end
    y  = [e0, 0.0]                      # (e, pi^{xx})
    dτ = (τf - τ0)/nsub

    function rhs(τ, y)
        e   = y[1]; pxx = y[2]
        T   = T_of_e(e, alpha0, eos)
        μ   = alpha0*T
        P, n, _ = H.eos_Pne(T, μ, eos)
        η, τπ, δπ = H.shear_coeffs_2d(T, μ, n, e, P, model)
        θ   = 1/τ
        pieta = -2*pxx
        nsxx  = -2η*(-θ/3)              # σ^{xx} = −θ/3 at u = 0
        de    = -(e + P + pieta)/τ
        dpxx  = τπ > 0 ? (-pxx*(1 + δπ*θ) + nsxx)/τπ : 0.0
        return [de, dpxx]
    end

    τ = τ0
    for _ in 1:nsub
        k1 = rhs(τ, y)
        k2 = rhs(τ + dτ/2, y .+ (dτ/2).*k1)
        k3 = rhs(τ + dτ/2, y .+ (dτ/2).*k2)
        k4 = rhs(τ + dτ,   y .+ dτ.*k3)
        y = y .+ (dτ/6).*(k1 .+ 2k2 .+ 2k3 .+ k4)
        τ += dτ
    end
    return (e = y[1], pixx = y[2], pieta = -2*y[2])
end

function run_visc_bjorken(; CFLτ = 0.004, τ0 = 0.6, τf = 3.0, T0 = 0.45, alpha0 = -4.2,
                            eta_over_s = 0.15, eos = H.LatticeHRGEOS())
    g = H.make_grid2d(20, 20; xmax = 5.0, ymax = 5.0)
    m = H.build_model_2d(; eos = eos, enable_shear = true,
                           eta_over_s = eta_over_s, tauShear_coeff = 0.2)
    U = H.allocate_state(g, m)
    @assert H.initialize_uniform!(U, g, m, τ0; T0 = T0, alpha0 = alpha0) == 0

    res = H.run_sim_2d!(U, g, m; τ0 = τ0, τfinal = τf, CFL = 0.2, CFLτ = CFLτ)
    @assert res.ok

    L = m.layout; ng = g.nghost
    ic = H.lin(g, ng + g.Nx÷2, ng + g.Ny÷2)

    maxU = 0.0; Emin = Inf; Emax = -Inf
    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = H.lin(g, ix, iy)
        maxU = max(maxU, abs(res.work.ux[i]), abs(res.work.uy[i]))
        Emin = min(Emin, U[L.iE,i]); Emax = max(Emax, U[L.iE,i])
    end

    ref = bjorken_visc_reference(; τ0 = τ0, τf = res.τ, T0 = T0, alpha0 = alpha0,
                                  eos = eos, model = m)
    return (τ = res.τ, nsteps = res.nsteps, primfail = res.nprimfail,
            maxU = maxU, spread = (Emax - Emin)/abs(Emax),
            shear_res = res.max_shear_res,
            e = U[L.iE,ic], e_ref = ref.e,
            pixx = H.phys_from_stored(U[L.iPixx,ic]), pixx_ref = ref.pixx,
            pieta = H.phys_from_stored(U[L.iPieta,ic]), pieta_ref = ref.pieta,
            eerr = abs(U[L.iE,ic] - ref.e)/ref.e,
            perr = abs(H.phys_from_stored(U[L.iPixx,ic]) - ref.pixx)/max(abs(ref.pixx),1e-12))
end

@testset "G2c — viscous Bjorken vs independently integrated ODE" begin
    r = run_visc_bjorken()
    @printf("  steps %d  primfail %d\n", r.nsteps, r.primfail)
    @printf("  max |u|            = %.3e   (uniform state must not drift)\n", r.maxU)
    @printf("  transverse spread  = %.3e\n", r.spread)
    @printf("  shear constraint   = %.3e   (gate G1 monitor)\n", r.shear_res)
    @printf("  e     %.6e vs ref %.6e   rel %.3e\n", r.e, r.e_ref, r.eerr)
    @printf("  pi^xx %.6e vs ref %.6e   rel %.3e\n", r.pixx, r.pixx_ref, r.perr)
    @printf("  pieta %.6e vs ref %.6e\n", r.pieta, r.pieta_ref)

    @test r.primfail == 0
    @test r.maxU == 0.0
    @test r.spread < 1e-12
    @test r.shear_res < 1e-12
    @test r.eerr < 2e-3
    @test r.perr < 2e-2
end

@testset "G2d — the physical sign: shear slows Bjorken cooling" begin
    # π^η_η < 0 lowers the longitudinal pressure, so the viscous run is hotter than the ideal one at the same τ.
    # This fixes the sign π_NS = −2ησ, which the algebraic tests above do not.
    ideal = run_visc_bjorken(; eta_over_s = 0.0)
    visc  = run_visc_bjorken(; eta_over_s = 0.15)
    @printf("  e(ideal) = %.6e    e(eta/s=0.15) = %.6e    ratio %.5f\n",
            ideal.e, visc.e, visc.e/ideal.e)
    @printf("  pi^eta_eta = %.6e  (must be negative)\n", visc.pieta)
    @test visc.pieta < 0.0
    @test visc.e > ideal.e
end

@testset "G2e — convergence of the operator splitting" begin
    # backward Euler relaxation once per step, first order
    errs = [run_visc_bjorken(; CFLτ = c).eerr for c in (0.016, 0.008, 0.004)]
    p = log2(errs[2]/errs[3])
    @printf("  errors %.3e %.3e %.3e   observed order %.2f\n", errs..., p)
    @test p > 0.7
end
