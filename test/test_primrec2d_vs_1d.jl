# test/test_primrec2d_vs_1d.jl: primitive recovery of the 2+1D solver against the one of the 1-D solver, at values of
# (T, φ) on the profile data/initial_profiles_physical.csv (T ∈ [0.128, 0.563] GeV, φ = (μ−m)/T ∈ [−9.84, −4.23]).
#
# The 2-D state is the same physical state, with u^y = 0, π^{xy} = 0 and
#
#     pixx = (u^τ)² piR       piyy = π^φ_φ = -(piR + piEta)
#
# (`piR` in src/shear_tensor.jl is the local-rest-frame amplitude, so Π^{rr} = (u^τ)² piR.)
#
# The 1-D recovery accepts on one residual norm for all rows, and the charge row is much smaller than the energy
# row. The relative error of n therefore grows toward the dilute edge, up to 3e-12 at T = 0.13 GeV. The 2-D
# recovery scales its rows and stays at 1e-14. The bound is 1e-9.

using Printf
using Random
using Test
using SpecialFunctions

const _HERE = @__DIR__
const _ROOT = normpath(joinpath(_HERE, ".."))

include(joinpath(_ROOT, "src", "constants.jl"))
include(joinpath(_ROOT, "src", "utils.jl"))
include(joinpath(_ROOT, "src", "eos.jl"))
include(joinpath(_ROOT, "src", "primitives.jl"))
include(joinpath(_ROOT, "src", "state_layout.jl"))
include(joinpath(_ROOT, "src", "shear_tensor.jl"))
include(joinpath(_ROOT, "src", "primrec.jl"))          # 1-D recovery
include(joinpath(_ROOT, "src2d", "shear2d.jl"))
include(joinpath(_ROOT, "src2d", "state_layout2d.jl"))
include(joinpath(_ROOT, "src2d", "terms2d.jl"))       # Terms2D, part of the model
include(joinpath(_ROOT, "src2d", "primitives2d.jl"))
include(joinpath(_ROOT, "src2d", "bessel2d.jl"))      # fast K₂, used by primrec2d.jl
include(joinpath(_ROOT, "src2d", "primrec2d.jl"))      # 2-D recovery

const LAY1 = StateLayout([:Dtau, :Sr, :E, :nur, :Pi, :piR, :piEta])
const LAY2 = make_layout2d()

# T and φ on the profile. φ is very negative because charm is dilute (m_hq/T is large).
const LOCUS = ((0.130, -9.94), (0.200, -9.10), (0.300, -6.60),
               (0.400, -5.35), (0.500, -4.60), (0.5633, -4.26))

"""One pair of recoveries of the same state. The initial guesses are perturbed by `pert`, since the solution
itself as guess would need no iteration."""
function matched_pair(eos, w1, w2, T, φ, ur, τ, diss, rng; pert = 1e-2)
    μ = hq_mass(eos) + T*φ
    α = μ/T
    P, n, e = eos_Pne(T, μ, eos)
    (!isfinite(P) || e <= 0) && return nothing

    Pi    = diss*P*(2rand(rng) - 1)
    piR   = diss*P*(2rand(rng) - 1)
    piEta = diss*P*(2rand(rng) - 1)
    nur   = diss*n*(2rand(rng) - 1)

    # 1-D
    U1 = zeros(length(LAY1.names), 1)
    ok, _ = prim_to_cons_col_ideal_phi_diff_visc!(U1, 1, log(T), φ, asinh(ur),
                                                  nur, Pi, piR, piEta, 0.0, τ, eos, LAY1)
    ok || return nothing
    D1 = U1[LAY1.iDtau,1]/τ; Sr = U1[LAY1.iSr,1]; E1 = U1[LAY1.iE,1]

    T1, μ1, ur1, nA, _, _, o1 = cons_to_prim_ideal_phi_diff_visc!(
        w1, D1, Sr, E1, nur, Pi, piR, piEta, 0.0, τ, eos;
        yT0 = log(T) + pert*(2rand(rng)-1),
        φ0  = φ      + 10*pert*(2rand(rng)-1),
        y0  = asinh(ur) + pert*(2rand(rng)-1))

    # 2-D, same state
    uτ    = sqrt(1 + ur^2)
    pixx  = uτ^2 * piR
    piyy  = -(piR + piEta)
    pieta, _ = project_shear_traceless_2d(ur, 0.0, uτ, pixx, 0.0, piyy, 0.0)

    U2 = zeros(nvars(LAY2), 1)
    ok2, _ = prim_to_cons_2d!(U2, 1, T, μ, ur, 0.0, nur, 0.0, Pi,
                              pixx, 0.0, piyy, pieta, τ, eos, LAY2)
    ok2 || return nothing

    T2, μ2, ux2, uy2, nB, _, _, o2 = cons_to_prim_2d!(
        w2, U2[LAY2.iDtau,1]/τ, U2[LAY2.iSx,1], U2[LAY2.iSy,1], U2[LAY2.iE,1],
        nur, 0.0, Pi, pixx, 0.0, piyy, pieta, τ, eos;
        yT0 = log(T) + pert*(2rand(rng)-1),
        φ0  = φ      + 10*pert*(2rand(rng)-1),
        ux0 = ur     + pert*(2rand(rng)-1),
        uy0 = 0.0)

    return (o1 = o1, o2 = o2, E1 = E1, E2 = U2[LAY2.iE,1], n = n,
            # conserved variables of the two codes
            dE      = abs(U2[LAY2.iE,1] - E1)/max(abs(E1), 1e-300),
            dS      = abs(U2[LAY2.iSx,1] - Sr)/max(abs(Sr), 1e-300),
            dD      = abs(U2[LAY2.iDtau,1] - U1[LAY1.iDtau,1])/max(abs(U1[LAY1.iDtau,1]), 1e-300),
            dalpha1 = abs(μ1/T1 - α), dn1 = abs(nA - n)/max(n, 1e-300), dur1 = abs(ur1 - ur),
            dalpha2 = abs(μ2/T2 - α), dn2 = abs(nB - n)/max(n, 1e-300),
            dux2    = abs(ux2 - ur), duy2 = abs(uy2))
end

@testset "2-D vs 1-D primitive recovery on the production locus" begin
    eos = LatticeHRGEOS()
    w1  = PrimRecWork()
    w2  = PrimRecWork2D()

    @printf("%7s %7s %11s %11s | %-21s | %-21s\n",
            "T", "phi", "E", "n", "1-D  d(alpha)  dn/n", "2-D  d(alpha)  dn/n")

    worst_cons = 0.0
    for (T, φ) in LOCUS
        rng = MersenneTwister(2024)
        a1 = 0.0; n1 = 0.0; a2 = 0.0; n2 = 0.0
        Em = 0.0; nn = 0.0; f1 = 0; f2 = 0; wuy = 0.0; nsamp = 0
        for _ in 1:400
            r = matched_pair(eos, w1, w2, T, φ, 2.0*rand(rng), 0.4 + 12*rand(rng), 0.05, rng)
            r === nothing && continue
            nsamp += 1
            r.o1 || (f1 += 1)
            r.o2 || (f2 += 1)
            a1 = max(a1, r.dalpha1); n1 = max(n1, r.dn1)
            a2 = max(a2, r.dalpha2); n2 = max(n2, r.dn2)
            wuy = max(wuy, r.duy2); Em = max(Em, r.E1); nn = r.n
            worst_cons = max(worst_cons, r.dE, r.dS, r.dD)
        end
        @printf("%7.3f %7.2f %11.3e %11.3e | %10.2e %10.2e | %10.2e %10.2e\n",
                T, φ, Em, nn, a1, n1, a2, n2)

        @test nsamp > 0
        @test f1 == 0
        @test f2 == 0
        @test a1 < 1e-9          # the 1-D recovery reaches 3.3e-12
        @test a2 < 1e-9
        @test n1 < 1e-9
        @test n2 < 1e-9
        @test wuy == 0.0         # u^y stays zero on a 1-D state
    end

    # the two forward maps must agree, otherwise the two recoveries solve different problems
    @printf("  worst |ΔU|/|U| between the 1-D and 2-D forward maps = %.3e\n", worst_cons)
    @test worst_cons < 1e-13
end
