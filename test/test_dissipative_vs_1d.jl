# test/test_dissipative_vs_1d.jl: the 2+1D solver with shear, bulk and diffusion against the 1-D solver (main.jl)
# on the initial profile data/initial_profiles_physical.csv.
#
# The 2-D fields are averaged over the azimuth on the 1-D radial grid. The differences are evaluated per radial
# shell, because a global L2 is dominated by the outer shells. There the fields are small and steep, and the 2-D
# solver has guards that the 1-D solver does not have (vacuum ramp, bulk positivity, E_vac_cut). In the core the
# two agree to a few percent or better. The 2-D dissipative fields at r ≳ 6 fm (T ≲ 0.19 GeV) are not reliable
# at this level. T agrees everywhere.
#
# Run: julia -t auto --project=. test/test_dissipative_vs_1d.jl

using Printf
using Test
using DelimitedFiles

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main.jl"))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro
using .hydro2d
const H = hydro2d

const IC_CSV = joinpath(_ROOT, "data", "initial_profiles_physical.csv")
const TAU0 = 0.4;  const TAUF = 2.5;  const RMAX = 20.0

# Pb+Pb parameters, passed explicitly on both sides so that the defaults do not matter.
const DST = 0.1163; const ETAS = 0.10; const TAUSH = 0.2; const DSHEAR = 4/3
const ZETAS = 0.10; const TAUPI = 15.0

const FIELDS = (:T, :alpha, :ur, :Pi, :pirr, :pieta, :nur)

function reference_1d(outdir)
    hydro.run_sim_ideal_diff_visc(outdir = outdir,
        Nr = 800, rmax = RMAX, τ0 = TAU0, τfinal = TAUF,
        CFL = 0.15, CFLτ = 0.05, dump_dt = 0.5,
        init_csv = IC_CSV, fugacity_kind = :alpha, taper_width = 1.0,
        eos = hydro.LatticeHRGEOS(),
        enable_diff  = true, kappa_coeff = DST, tauN_coeff = 1.0, deltaN_factor = 0.0,
        enable_shear = true, eta_over_s = ETAS, tauShear_coeff = TAUSH, deltaShear_factor = DSHEAR,
        enable_bulk  = true, zeta_over_s = ZETAS, tauPi_coeff = TAUPI, deltaPi_factor = 0.0,
        taupi_pi_factor = 0.0, lambda_Pi_pi_factor = 0.0,
        lambda_pi_Pi_factor = 0.0, lambda_NN_factor = 0.0,
        init_good_range = false, expand_grid = false,
        postprocess = false, log_every = 10_000_000)

    sn = sort(filter(f -> startswith(f, "snapshot_tau_") && !endswith(f, "_meta.csv"),
                     readdir(outdir)))
    raw, hdr = readdlm(joinpath(outdir, sn[end]), ','; header = true)
    c(n) = Float64.(raw[:, findfirst(==(n), vec(hdr))])
    ur = c("ur")
    return (r = c("r"), tau = c("tau")[1], T = c("T"), alpha = c("alpha"), ur = ur,
            Pi = c("Pi"),
            # piR is the LRF amplitude, so π^{rr} = (u^τ)² piR (src/shear_tensor.jl)
            pirr = [(1 + ur[k]^2)*c("piR")[k] for k in eachindex(ur)],
            pieta = c("piEta"), nur = c("nur"))
end

function run_2d(N, τf)
    itpT, itpF, _, _ = hydro.load_initial_interpolants(IC_CSV;
        fugacity_kind = :alpha, taper_width = 1.0, interp_kind = :linear)
    g = H.make_grid2d(N, N; xmax = RMAX, ymax = RMAX)
    m = H.build_model_2d(; eos = H.LatticeHRGEOS(),
        enable_shear = true, eta_over_s = ETAS, tauShear_coeff = TAUSH, deltaShear_factor = DSHEAR,
        enable_bulk  = true, zeta_over_s = ZETAS, tauPi_coeff = TAUPI, deltaPi_factor = 0.0,
        enable_diff  = true, kappa_coeff = DST, tauN_coeff = 1.0, deltaN_factor = 0.0)
    U = H.allocate_state(g, m)
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        r = hypot(g.xC[ix], g.yC[iy])
        H.set_cell!(U, H.lin(g, ix, iy), Float64(itpT(r)), Float64(itpF(r)), 0.0, 0.0, TAU0, m)
    end
    H.finalize_ic!(U, g, m; τ0 = TAU0)
    res = H.run_sim_2d!(U, g, m; τ0 = TAU0, τfinal = τf, CFL = 0.15, CFLτ = 0.05)
    @assert res.ok
    return g, m, U, res
end

"""Azimuthal average of the 2-D state on the 1-D radial grid, with the tensors projected on the radial direction."""
function binned_2d(N, ref)
    g, m, U, res = run_2d(N, ref.tau)
    L = m.layout; ng = g.nghost
    nb = length(ref.r); dr = ref.r[2] - ref.r[1]
    S = Dict(k => zeros(nb) for k in FIELDS); C = zeros(Int, nb)

    for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = H.lin(g, ix, iy)
        x = g.xC[ix]; y = g.yC[iy]; r = hypot(x, y)
        k = Int(floor(r/dr)) + 1
        (k < 1 || k > nb || r < 1e-9) && continue
        cp = x/r; sp = y/r
        pxx = H.phys_from_stored(U[L.iPixx,i]); pxy = H.phys_from_stored(U[L.iPixy,i])
        pyy = H.phys_from_stored(U[L.iPiyy,i])
        S[:T][k]     += exp(res.work.yT[i])
        S[:alpha][k] += res.work.alpha[i]
        S[:ur][k]    += res.work.ux[i]*cp + res.work.uy[i]*sp
        S[:Pi][k]    += H.phys_from_stored(U[L.iPi,i])
        S[:pirr][k]  += pxx*cp*cp + 2*pxy*sp*cp + pyy*sp*sp
        S[:pieta][k] += H.phys_from_stored(U[L.iPieta,i])
        S[:nur][k]   += H.phys_from_stored(U[L.iNux,i])*cp + H.phys_from_stored(U[L.iNuy,i])*sp
        C[k] += 1
    end
    return S, C, res
end

"""Relative L2 of (2-D − 1-D) over the radial shell [rlo, rhi), scaled by the 1-D rms, and the number of bins."""
function shell_err(S, C, ref, k, rlo, rhi)
    num = 0.0; den = 0.0; n = 0
    for j in eachindex(ref.r)
        (C[j] < 8 || ref.T[j] < 0.15) && continue
        (ref.r[j] < rlo || ref.r[j] >= rhi) && continue
        v2 = S[k][j]/C[j]; v1 = getfield(ref, k)[j]
        num += (v2 - v1)^2; den += v1^2; n += 1
    end
    return (n == 0 || den <= 0) ? 0.0 : sqrt(num/den), n
end

@testset "G7 — dissipative sectors vs the 1-D production solver (P6)" begin
    outdir = mktempdir()
    ref = reference_1d(outdir)
    @printf("  1-D reference (all sectors): tau=%.4f  T(0)=%.4f  Pi(0)=%.3e  piEta(0)=%.3e\n",
            ref.tau, ref.T[1], ref.Pi[1], ref.pieta[1])

    S, C, res = binned_2d(200, ref)
    @test res.nprimfail < 5_000

    @printf("  %-7s %10s %10s %10s %10s %10s\n", "field", "global", "r<2", "2-4", "4-6", "6-8")
    core = Dict{Symbol,Float64}()
    for k in FIELDS
        gl, _ = shell_err(S, C, ref, k, 0.0, 1e9)
        e1, _ = shell_err(S, C, ref, k, 0.0, 2.0)
        e2, _ = shell_err(S, C, ref, k, 2.0, 4.0)
        e3, _ = shell_err(S, C, ref, k, 4.0, 6.0)
        e4, _ = shell_err(S, C, ref, k, 6.0, 8.0)
        core[k] = max(e1, e2)
        @printf("  %-7s %10.2e %10.2e %10.2e %10.2e %10.2e\n", String(k), gl, e1, e2, e3, e4)
    end

    # core, r < 4 fm (bounds are about twice the values found)
    @test core[:T]     < 5e-3
    @test core[:alpha] < 2e-2
    @test core[:ur]    < 5e-2
    @test core[:Pi]    < 5e-2
    @test core[:pirr]  < 8e-2
    @test core[:pieta] < 2e-2

    # ν^r is cell-centred at the faces in the 2-D solver and converges with first order, while the other fields are
    # second order. Its test is therefore that refinement reduces the difference.
    S3, C3, res3 = binned_2d(300, ref)
    nur3 = max(shell_err(S3, C3, ref, :nur, 0.0, 2.0)[1],
               shell_err(S3, C3, ref, :nur, 2.0, 4.0)[1])
    @printf("  nu^r core: N=200 %.2e -> N=300 %.2e  (ratio %.2f, dx ratio 1.50)\n",
            core[:nur], nur3, core[:nur]/nur3)
    @test nur3 < core[:nur]
    @test nur3 < 5e-2                # bound at N = 300
    @test res3.nprimfail < 5_000

    # T must agree everywhere
    glT, _ = shell_err(S, C, ref, :T, 0.0, 1e9)
    @test glT < 5e-3

    rm(outdir; recursive = true, force = true)
end
