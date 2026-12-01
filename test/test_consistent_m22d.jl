# test/test_consistent_m22d.jl: the consistent second moment of the 2+1D solver (src2d/hq_consistent_m2_2d.jl).
#
#   julia --project=. test/test_consistent_m22d.jl
#
# The 1-D code (src/hq_consistent_m2.jl) evolves three scalars on a triad that exists only with azimuthal symmetry.
# The 2-D code evolves the tensor components.
#
# Gm1  1-D limit. For u^y = 0, ∂_y = 0 and radial flow on the +x axis the rates of p_l, p_φ and Π_Q agree with
#      `hq_consistent_m2_rhs`.
# Gm2  Rotations. The tensor of a rotated state is π' = R π Rᵀ, and Π_Q does not change.
# Gm4  Bjorken limit. At rest without transverse gradients dπ^xx = dπ^yy, dπ^xy = 0, and the expansion terms have
#      their closed form. (π^xx is driven, since σ^{xx} = σ^{yy} = −θ/3.)
# Gm5  In a solve, consistent_m2 = true leaves the medium, the charge and the current unchanged and gives a
#      nonzero second moment.

using Printf
using Test
using LinearAlgebra

const _ROOT = normpath(joinpath(@__DIR__, ".."))

# The 1-D reference, included alone because main2IS2.jl has its own EOS and constants.
module Ref1D
    import SpecialFunctions
    const T_MIN = 1e-20
    const TINY  = 1e-300
    include(joinpath(normpath(joinpath(@__DIR__, "..")), "src", "hq_consistent_m2.jl"))
end

include(joinpath(_ROOT, "main2D.jl"))
using .hydro2d
const H2 = hydro2d

# --- Gm1: the 1-D limit ---
"Project a transverse 2-D tensor onto the 1-D l̂ direction: p_l = l_μ l_ν π^{μν}."
function project_l(ux, uy, uτ, pxx, pxy, pyy)
    ptx = (ux*pxx + uy*pxy)/uτ
    pty = (ux*pxy + uy*pyy)/uτ
    ptt = (ux*ptx + uy*pty)/uτ
    return ux^2*ptt - 2*ux*uτ*ptx + uτ^2*pxx
end
"""
The 2-D tensor source in the axisymmetric limit on the +x axis, with x = r, u^x = u^r, u^y = 0, ∂_x = ∂_r,
∂_y u^y = u^r/r and ∂_y ν^y = ν^r/r.

The 1-D scalars are components on the orthonormal triad and the 2-D fields are contravariant components. They
are related by p_φ = π^{yy}, π^{xy} = 0 and

    p_l = l_μ l_ν π^{μν}   with  l_μ = (−u^r, u^τ, 0, 0)
        = (u^r)² π^{ττ} − 2 u^r u^τ π^{τx} + (u^τ)² π^{xx}

(see `project_l`), which on the axis is π^{xx}/(u^τ)².
"""
function twod_in_1d_limit(; τ, r, ur, T, dtT, drT, drur, dtur,
                            n, dn_dT, ν, τn, Ds, h, hp, τM, ηM, m,
                            p_l, p_φ, PiQ, dtα, drα, dtν, drν)
    ux = ur; uy = 0.0
    uτ = sqrt(1 + ux*ux)
    # kinematics of u
    ax = uτ*dtur + ur*drur
    ay = 0.0
    dxux = drur; dxuy = 0.0; dyux = 0.0
    dyuy = ur/r                        # divergence in the φ direction
    dtuτ = ur*dtur/uτ
    θ = dtuτ + dxux + dyuy + uτ/τ
    # kinematics of ν (same embedding)
    dxνx = drν; dxνy = 0.0; dyνx = 0.0
    dyνy = ν/r                         # the same for ν
    # a_ν^i = Dν^i = u^τ∂_τν^i + u^j∂_jν^i
    aνx = uτ*dtν + ur*drν
    aνy = 0.0
    # θ_ν = ∂_τν^τ + ∂_jν^j + ν^τ/τ (the φ part is dyνy)
    ντ = ur*ν/uτ
    dtντ = (ur/uτ)*dtν + ν*dtur/uτ^3
    θν = dtντ + dxνx + dyνy + ντ/τ
    # π^η_η by tracelessness; π^{xx} = p_l (u^τ)² on the axis
    pxx_in = p_l * uτ^2
    peta, _ = H2.project_shear_traceless_2d(ux, uy, uτ, pxx_in, 0.0, p_φ, 0.0)

    return H2.consistent_m2_source_2d(ux, uy, uτ, τ, T, drT, 0.0, dtT,
                                      ν, 0.0, pxx_in, 0.0, p_φ, peta, PiQ,
                                      dtα, drα, 0.0,
                                      θν, aνx, aνy, dtν, 0.0, dxνx, dxνy, dyνx, dyνy,
                                      θ, ax, ay, dtur, 0.0, dxux, dxuy, dyux, dyuy,
                                      n, τn, Ds, h, hp, τM, ηM, m)
end

function gate_Gm1()
    println("\nGm1 — 1-D limit (u^y = 0, ∂_y = 0) vs src/hq_consistent_m2.jl")
    pts = [
        (τ=2.3, r=3.1, ur= 0.42, T=0.31, dtT=-0.055, drT=-0.021, drur= 0.13, dtur= 0.07,
         n=0.9, dn_dT=1.7, ν= 0.031, Ds=0.44, h=2.20, hp=-0.9,
         p_l=1.0e-3, p_φ=-4.0e-4, PiQ=2.0e-4, dtα=0.031, drα=-0.017, dtν=2.3e-4, drν=-1.1e-4),
        (τ=1.1, r=0.7, ur=-0.30, T=0.45, dtT=-0.120, drT= 0.033, drur=-0.21, dtur= 0.15,
         n=1.4, dn_dT=2.9, ν=-0.070, Ds=0.30, h=1.90, hp=-1.4,
         p_l=-7.0e-4, p_φ=3.0e-4, PiQ=-1.5e-4, dtα=-0.02, drα=0.04, dtν=-1.0e-4, drν=3.0e-4),
        (τ=5.0, r=8.0, ur= 0.90, T=0.20, dtT=-0.010, drT=-0.005, drur= 0.02, dtur= 0.01,
         n=0.3, dn_dT=0.8, ν= 0.010, Ds=0.60, h=2.60, hp=-0.5,
         p_l=5.0e-4, p_φ=6.0e-4, PiQ=9.0e-5, dtα=0.011, drα=-0.003, dtν=5.0e-5, drν=-2.0e-5),
        (τ=0.6, r=1.2, ur=-1.30, T=0.55, dtT= 0.300, drT=-0.440, drur= 0.55, dtur=-0.62,
         n=2.2, dn_dT=4.1, ν= 0.190, Ds=0.12, h=1.75, hp=-2.2,
         p_l=9.0e-4, p_φ=1.0e-4, PiQ=-5.0e-4, dtα=0.09, drα=-0.06, dtν=8.0e-4, drν=-4.0e-4),
    ]
    worst = 0.0
    for p in pts
        τn = p.Ds*p.h/p.T                      # τ_n = D_s h/T
        z  = p.T > 0 ? 1.5/p.T : 0.0
        K2 = Ref1D.SpecialFunctions.besselkx(2, z)
        K3 = Ref1D.SpecialFunctions.besselkx(3, z)
        K4 = Ref1D.SpecialFunctions.besselkx(4, z)
        τM = τn * K4 * K2 / (2*K3^2)
        ηM = p.T * τn / 2
        ref = Ref1D.hq_consistent_m2_rhs(p.τ, p.r, p.ur, p.T, p.dtT, p.drT, p.drur, p.dtur,
                                         p.p_l, p.p_φ, p.PiQ, p.ν,
                                         p.dtα, p.drα, p.dtν, p.drν, (0.0, 0.0, 0.0),
                                         p.n, τn, p.Ds, p.h, p.hp, τM, ηM, 1.5)
        got = twod_in_1d_limit(; τ=p.τ, r=p.r, ur=p.ur, T=p.T, dtT=p.dtT, drT=p.drT,
                                 drur=p.drur, dtur=p.dtur, n=p.n, dn_dT=p.dn_dT, ν=p.ν,
                                 τn=τn, Ds=p.Ds, h=p.h, hp=p.hp, τM=τM, ηM=ηM, m=1.5,
                                 p_l=p.p_l, p_φ=p.p_φ, PiQ=p.PiQ,
                                 dtα=p.dtα, drα=p.drα, dtν=p.dtν, drν=p.drν)
        # got = (dpxx, dpxy, dpyy, dPiQ) ↔ ref = (dp_l, dp_φ, dPiQ)
        uτp = sqrt(1 + p.ur^2)
        # The triad moves with the flow, so the rate of p_l = π^{xx}/(u^τ)² is
        #     dp_l/dτ = ∂_τπ^{xx}/(u^τ)² − 2 π^{xx} u^r ∂_τu^r/(u^τ)⁴ .
        # The 1-D reference has ∂_r p_l = 0, i.e. ∂_x π^{xx} = 2 π^{xx} u^r ∂_r u^r/(u^τ)². The 2-D source has no
        # advection (`relax_advect_m2` adds it in the solver), so −(u^x/u^τ)∂_xπ^{xx} is added here.
        pxx0 = p.p_l * uτp^2
        @test isapprox(project_l(p.ur, 0.0, uτp, pxx0, 0.0, p.p_φ), p.p_l; rtol = 1e-13)
        dxpxx = 2*pxx0*p.ur*p.drur/uτp^2
        rate_xx = got[1] - (p.ur/uτp)*dxpxx
        pl_out = rate_xx/uτp^2 - 2*pxx0*p.ur*p.dtur/uτp^4
        for (k, (g2, r1, nm)) in enumerate(((pl_out, ref[1], "p_l"),
                                            (got[3], ref[2], "p_φ"),
                                            (got[4], ref[3], "Π_Q")))
            rel = abs(g2 - r1)/max(abs(r1), 1e-300)
            worst = max(worst, rel)
            @printf("  r=%5.2f u^r=%+5.2f  %-4s 1-D=% .8e  2-D=% .8e  rel=%.2e\n",
                    p.r, p.ur, nm, r1, g2, rel)
        end
        @test abs(got[2]) < 1e-12 * max(abs(got[1]), 1.0)   # π^{xy} is not driven
    end
    @printf("  worst relative deviation = %.3e\n", worst)
    @test worst < 1e-10
    return worst
end

# --- Gm2: rotations ---
function gate_Gm2()
    println("\nGm2 — rotational covariance: π' = R π Rᵀ under a rotation of the state")
    ux, uy = 0.31, -0.22
    uτ = sqrt(1 + ux^2 + uy^2); τ = 2.0
    νx, νy = 0.017, 0.009
    T, dtT = 0.28, -0.04
    gT = [-0.03, 0.012]                     # (∂_xT, ∂_yT)
    G  = [0.11 -0.07; 0.05 0.09]            # G[i,j] = ∂_i u^j
    Gν = [4.0e-4 -2.0e-4; 1.0e-4 3.0e-4]    # ∂_i ν^j
    P  = [7.0e-4 2.0e-4; 2.0e-4 -3.0e-4]    # the transverse block
    a  = [0.05, -0.03]                      # a^i
    aν = [1.2e-4, -0.8e-4]                  # a_ν^i
    dtuτ, θν, PiQ = 0.02, 3.0e-4, 1.5e-4
    dα = [0.031, -0.017]; dtα = 0.05
    n, τn, Ds, h, hp, τM, ηM, m = 1.1, 0.55, 0.35, 2.1, -1.0, 0.30, 0.29, 1.5
    θ = dtuτ + (G[1,1] + G[2,2]) + uτ/τ

    dtu0 = [0.03, 0.01]; dtν0 = [1.0e-4, -0.6e-4]
    function ev(u, ν, gTv, Gm, Gnu, Pm, av, aνv, dαv, dtuv, dtνv)
        peta, _ = H2.project_shear_traceless_2d(u[1], u[2], uτ, Pm[1,1], Pm[1,2], Pm[2,2], 0.0)
        H2.consistent_m2_source_2d(u[1], u[2], uτ, τ, T, gTv[1], gTv[2], dtT,
                                   ν[1], ν[2], Pm[1,1], Pm[1,2], Pm[2,2], peta, PiQ,
                                   dtα, dαv[1], dαv[2],
                                   θν, aνv[1], aνv[2], dtνv[1], dtνv[2],
                                   Gnu[1,1], Gnu[1,2], Gnu[2,1], Gnu[2,2],
                                   θ, av[1], av[2], dtuv[1], dtuv[2],
                                   Gm[1,1], Gm[1,2], Gm[2,1], Gm[2,2],
                                   n, τn, Ds, h, hp, τM, ηM, m)
    end

    s0 = ev([ux,uy], [νx,νy], gT, G, Gν, P, a, aν, dα, dtu0, dtν0)
    S0 = [s0[1] s0[2]; s0[2] s0[3]]
    worst = 0.0
    for φ in (0.3, 1.0, 2.4, -0.8)
        c, s = cos(φ), sin(φ); R = [c -s; s c]
        s2 = ev(R*[ux,uy], R*[νx,νy], R*gT, R*G*R', R*Gν*R', R*P*R', R*a, R*aν, R*dα, R*dtu0, R*dtν0)
        S2 = [s2[1] s2[2]; s2[2] s2[3]]
        expect = R*S0*R'
        d = maximum(abs.(S2 .- expect)) / max(maximum(abs.(S0)), 1e-300)
        dtr = abs(s2[4] - s0[4]) / max(abs(s0[4]), 1e-300)   # the trace is a scalar
        worst = max(worst, d, dtr)
        @printf("  φ=%+5.2f  tensor dev = %.3e   trace dev = %.3e\n", φ, d, dtr)
    end
    @printf("  worst = %.3e\n", worst)
    @test worst < 1e-10
    return worst
end

# --- Gm4: the Bjorken limit ---
function gate_Gm4()
    println("\nGm4 — Bjorken: at rest with no transverse gradients the tensor sector is inert")
    τ, T = 3.0, 0.30
    uτ, θ = 1.0, 1.0/3.0
    s = H2.consistent_m2_source_2d(0.0, 0.0, uτ, τ, T, 0.0, 0.0, 0.0,
                                   0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                   0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                   0.0, 0.0,
                                   0.0, 0.0, 0.0, 0.0,
                                   θ, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                   1.0, 0.7, 0.4, 2.2, -1.0, 0.25, 0.24, 1.5)
    @printf("  (dpxx, dpxy, dpyy) = (%.6e, %.3e, %.6e)   dPiQ = %+.6e\n", s[1], s[2], s[3], s[4])
    # σ^{xx} = σ^{yy} = −θ/3 drives π^xx and π^yy equally, and π^xy not at all
    @test isapprox(s[1], s[3]; rtol = 1e-14)
    @test abs(s[2]) < 1e-14 * max(abs(s[1]), 1.0)
    # with ν, π_Q, Π_Q and the gradients of T and α at zero only the expansion is left:
    # dπ^xx = −2η̄σ^xx/τ_M with σ^xx = −θ/3, and dΠ_Q = −(5/3)η̄θ/τ_M, η̄ = τ_n n T/2
    ηbar = 0.7*1.0*T/2
    @test isapprox(s[1], 2ηbar*θ/3/0.25; rtol = 1e-12)
    @test isapprox(s[4], -5/3*ηbar*θ/0.25; rtol = 1e-12)
    return 0.0
end

# --- Gm5: the flag in a solve ---
function gate_Gm5()
    println("\nGm5 — consistent_m2 = false is inert; true is not")
    function run(cm2)
        g = H2.make_grid2d(48, 48; xmax=6.0, ymax=6.0)
        model = H2.build_model_2d(; eos=H2.LatticeHRGEOS(), enable_diff=true,
                                    kappa_coeff=0.2, enable_bulk=false, enable_shear=false,
                                    consistent_fm=true, consistent_m2=cm2)
        U = H2.allocate_state(g, model)
        H2.initialize_uniform!(U, g, model, 0.4; T0=0.40, alpha0=-4.2)
        ng = g.nghost
        for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
            i = H2.lin(g, ix, iy)
            U[model.layout.iDtau, i] *= 1 + 0.10*exp(-((g.xC[ix])^2 + (g.yC[iy])^2)/8)
        end
        H2.run_sim_2d!(U, g, model; τ0=0.4, τfinal=0.6, verbose=false)
        return copy(U)
    end
    A, B, C = run(false), run(false), run(true)
    @test A == B
    nb = size(A, 1)                                  # rows of both states: medium, charge and current
    @test C[1:nb, :] == A                            # the second moment is passive
    @test maximum(abs, C[nb+1:end, :]) > 0
    println("  off: two runs agree bitwise: ", A == B, "   on: medium and current unchanged: ", C[1:nb, :] == A)
    return 0.0
end

function main()
    println("="^78)
    println("Gate Gm2 — the 2+1D consistent second moment")
    println("="^78)
    @testset "consistent second moment (2-D)" begin
        gate_Gm1(); gate_Gm2(); gate_Gm4(); gate_Gm5()
    end
    println("\n", "="^78)
end

main()
