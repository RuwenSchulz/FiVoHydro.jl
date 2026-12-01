#!/usr/bin/env julia
# test_eos_consistency.jl: thermodynamic relations of LatticeHRGEOS (src/eos.jl) and the canonical charm factor
# f_can(N) = I₁(N/2)/I₀(N/2).
#
# The energy density must be e = −P + T dP/dT, and dP/dT and cs² = P'/(T P'') must agree with finite differences
# of P. P, e, n must be positive. The canonical factor is compared with its values for N = 21.55 (0.952) and
# N = 0.2747 (0.0685).
#
# Runs alone or included from runtests.jl, with the `hydro` module loaded there.
#   julia --project=. test/test_eos_consistency.jl

using Test
@isdefined(hydro) || include(joinpath(@__DIR__, "..", "main.jl"))
using .hydro

@testset "LatticeHRGEOS thermodynamic consistency" begin
    eos = hydro.LatticeHRGEOS()
    Ts  = collect(0.12:0.02:0.60)

    @testset "T = $(round(T; digits=3)) GeV" for T in Ts
        P   = hydro.light_P(T, eos)
        dP  = hydro.light_dP_dT(T, eos)
        e   = hydro.light_e(T, eos)
        cs2 = hydro.eos_cs2(T, 0.0, eos)

        # positivity (P, entropy s = dP/dT, energy density)
        @test P  > 0.0
        @test dP > 0.0
        @test e  > 0.0

        # dP/dT and d²P/dT² (through cs²) against finite differences of P
        h = 1e-4*T
        dPfd = (hydro.light_P(T + h, eos) - hydro.light_P(T - h, eos))/2h
        d2Pfd = (hydro.light_P(T + h, eos) - 2P + hydro.light_P(T - h, eos))/h^2
        @test isapprox(dP, dPfd; rtol = 1e-6)
        @test isapprox(e, -P + T*dPfd; rtol = 1e-6)
        @test isapprox(cs2, dPfd/(T*d2Pfd); rtol = 1e-4)

        # 0 < cs² < 1, below the conformal 1/3 plus a margin
        @test isfinite(cs2)
        @test 0.0 < cs2 < 1.0
        @test cs2 < 0.40
    end

    @testset "total interface eos_Pne positivity" begin
        for (T, μ) in ((0.16, 0.0), (0.25, 0.0), (0.40, 0.1), (0.55, 0.2))
            P, n, e = hydro.eos_Pne(T, μ, eos)
            @test isfinite(P) && isfinite(n) && isfinite(e)
            @test P > 0.0
            @test e > 0.0
            @test n ≥ 0.0
        end
        # charm density rises with T at fixed μ
        n_lo = hydro.eos_Pne(0.20, 0.0, eos)[2]
        n_hi = hydro.eos_Pne(0.45, 0.0, eos)[2]
        @test n_hi > n_lo
    end
end

@testset "Canonical charm-suppression factor I₁(N/2)/I₀(N/2)" begin
    # Pb+Pb, the EOS default N = 21.55
    @test isapprox(hydro.canonical_factor(21.55), 0.9524014587885938; rtol = 1e-6)
    @test 0.95 < hydro.canonical_factor(21.55) < 0.96
    # O+O
    @test isapprox(hydro.canonical_factor(0.2747), 0.0685; atol = 1e-3)
    # increases with N and goes to 1
    @test hydro.canonical_factor(0.5) < hydro.canonical_factor(5.0) < hydro.canonical_factor(50.0)
    @test hydro.canonical_factor(200.0) > 0.99
    # default of the EOS
    @test isapprox(hydro.LatticeHRGEOS().canon_factor, hydro.canonical_factor(21.55); rtol = 1e-12)
end
