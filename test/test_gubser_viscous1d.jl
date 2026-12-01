# test/test_gubser_viscous1d.jl: viscous Gubser flow in the 1+1D bulk solver against the ODE solution
# (`gubser_viscous` in analytic_referees.jl).
#
# Gubser flow has a strong radial acceleration, so the test is sensitive to ∂_τu^r, which enters θ = ∇·u and the
# Navier-Stokes targets of π. Part (c) compares with the earlier evaluation of ∂_τu^r (HYDRO_LEGACY_DTAU_UR = true).
#
#   julia --project=. test/test_gubser_viscous1d.jl

using Printf
using Test

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main.jl"))
include(joinpath(@__DIR__, "analytic_referees.jl"))
using .hydro
const H = hydro

const TAU0 = 1.0
const TH0  = 0.6          # T̂ at ρ = 0 in GeV, equal to T(τ0, r = 0) for τ0 = 1
const ALPHA = 0.0         # no effect, the fluid carries no charge
const RMAX = 10.0
const RCMP = 3.0
# Charge-free conformal fluid, as in the reference.
const EOS  = H.ConformalHQEOS(m_hq = 0.0, g_hq = 0.0)
const INVFMGEV = 1/HBARC_REF

function seed!(U, g, m, τ, That, pibar)
    fill!(U, 0.0)
    for i in (g.nghost+1):(size(U,2)-g.nghost)
        r = g.rC[i]
        ρ = gubser_rho(τ, r)
        T = That(ρ)/τ
        P, _, e = H.eos_Pne(T, ALPHA*T, EOS)
        Πη = pibar(ρ)*(e + P)
        # π = Π_η[−½(l l + φ̂ φ̂) + η̂ η̂], isotropic in (l, φ̂)
        H.set_cell!(U, i, T, ALPHA, gubser_ur(τ, r), τ, m, g; piR = -Πη/2, piEta = Πη)
    end
    H.finalize_ic!(U, g, m; τ0 = τ)
end

function run_visc(Nr, ηs, τf, That, pibar; legacy::Bool = false)
    g = H.make_grid_1d(Nr; rmax = RMAX)
    m = H.build_model_1d(; eos = EOS, enable_shear = true, eta_over_s = ηs,
                           tauShear_coeff = 0.2, deltaShear_factor = 4/3)
    U = H.allocate_state(g, m)
    seed!(U, g, m, TAU0, That, pibar)
    H.HYDRO_LEGACY_DTAU_UR[] = legacy
    res = try
        H.run_sim_1d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = 0.15, CFLτ = 0.05)
    finally
        H.HYDRO_LEGACY_DTAU_UR[] = false
    end
    @test res.ok
    f = H.fields_1d(g, U, m; τ = res.τ, work = res.work)
    @test all(f.ok)
    sT = 0.0; sTa = 0.0; sp = 0.0; spa = 0.0
    for k in eachindex(f.r)
        f.r[k] <= RCMP || continue
        ρ = gubser_rho(res.τ, f.r[k])
        Ta = That(ρ)/res.τ
        sT += (f.T[k] - Ta)^2; sTa += Ta^2
        pbn = f.piEta[k]/(f.e[k] + f.P[k]); pba = pibar(ρ)
        sp += (pbn - pba)^2; spa += pba^2
    end
    return (L2T = sqrt(sT/sTa), L2p = sqrt(sp/spa))
end

function main()
    @testset "A4 — viscous Gubser (1+1D)" begin
        # (a) the reference at η/s = 0 is the analytic ideal Gubser flow
        ρs0, Th0, _ = gubser_viscous(0.0; TH0)
        Tscale = H.gubser_Tscale_from_center_T(TAU0, 1.0, Th0(0.0))
        worst = maximum(abs(Th0(gubser_rho(τ, r))/τ / H.gubser_temperature(τ, r, 1.0, Tscale) - 1)
                        for τ in (1.0, 1.5, 2.0), r in 0.0:0.25:RCMP)
        wu = maximum(abs(gubser_ur(τ, r) - H.gubser_ur(τ, r, 1.0)) for τ in (1.0, 2.0), r in 0.0:0.5:6.0)
        @printf("  (a) referee at η/s = 0 vs the code's ideal Gubser: T %.2e, u^r %.2e\n", worst, wu)
        @test worst < 1e-8 && wu < 1e-14

        # (b) the solver at three resolutions
        for ηs in (0.005, 0.02)
            _, Th, pb = gubser_viscous(ηs; TH0)
            rs = [run_visc(N, ηs, 2.0, Th, pb) for N in (200, 400, 800)]
            for (N, r) in zip((200, 400, 800), rs)
                @printf("  (b) η/s=%.3f Nr=%4d  L2(T)=%.3e  L2(π̄)=%.3e\n", ηs, N, r.L2T, r.L2p)
            end
            oT = log2(rs[2].L2T/rs[3].L2T); op = log2(rs[2].L2p/rs[3].L2p)
            @printf("      order  T: %.2f   π̄: %.2f\n", oT, op)
            @test rs[end].L2T < 2e-3
            @test rs[end].L2p < 5e-2
            @test oT > 1.0
            @test op > 0.8
            # (c) the earlier ∂_τu^r on the finest grid
            if ηs == 0.02
                old = run_visc(800, ηs, 2.0, Th, pb; legacy = true)
                @printf("  (c) old ∂_τu^r (HYDRO_LEGACY_DTAU_UR), Nr=800: L2(T)=%.3e  L2(π̄)=%.3e   (fixed: %.3e, %.3e)\n",
                        old.L2T, old.L2p, rs[end].L2T, rs[end].L2p)
                @test old.L2p > 2*rs[end].L2p
            end
        end
    end
end
main()
