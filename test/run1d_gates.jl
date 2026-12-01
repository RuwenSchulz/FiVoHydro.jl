# test/run1d_gates.jl: run the 1+1D tests (bulk solver and charm IS2 solver).
#
#   julia -t auto --project=. test/run1d_gates.jl
#   FIVO1D_TIER=fast julia -t auto --project=. test/run1d_gates.jl      # the part that Pkg.test() also runs
#
# Most tests compare a solver with a closed-form solution or an ODE (test/analytic_referees.jl). Each runs
# in its own process, because several include main.jl, main2IS2.jl and main2D.jl together. The exit code
# is 1 if any test fails. A listed test whose file is missing counts as a failure.

using Printf

const HERE = @__DIR__
const PROJ = normpath(joinpath(HERE, ".."))
const TIER = lowercase(get(ENV, "FIVO1D_TIER", "full"))
TIER in ("fast", "full") || error("FIVO1D_TIER must be \"fast\" or \"full\", got \"$TIER\"")

#            name                                                file                        fast?
const GATES = [
    ("T   term switches (bulk + IS2), Euler cancellation",   "test_terms1d.jl",          true),
    ("A4  viscous Gubser vs semi-analytic ODE",              "test_gubser_viscous1d.jl", true),
    ("IO  save_fields/load_fields round-trip (1D, 2D, IS2)", "test_fields_io.jl",       true),
    ("CS  charm solvers: M2, coupled main2, IS2",             "test_charm_solvers.jl",    true),
    ("A1  ideal Bjorken: order, charge, EOS ODE",            "test_bjorken1d.jl",        false),
    ("X1  diffusion mode: 1D, IS2, 2D vs one referee",       "test_diffusion_mode.jl",   false),
    ("    IS2 drive relaxes onto Navier-Stokes",             "test_is2_drive.jl",        false),
    ("    IS2 characteristic speeds",                        "test_is2_causality.jl",    false),
    ("    density-frame flux + conservation",                "test_density_frame_flux.jl", false),
    ("    BDNK causal: exact Milne ODE + telegraph",         "test_bdnk_causal.jl",      false),
    ("    M1 moment ladder",                                 "test_m1_gates.jl",         false),
]

function main()
    nfail = 0; nrun = 0
    println("="^74)
    println("FiVo 1+1D validation ladder" * (TIER == "fast" ? "  [FAST TIER]" : ""))
    println("="^74)
    for (name, file, in_fast) in GATES
        TIER == "fast" && !in_fast && continue
        nrun += 1
        path = joinpath(HERE, file)
        if !isfile(path)
            @printf("  %-54s  %s\n", name, "FAIL (file missing: $file)")
            nfail += 1
            continue
        end
        t0 = time()
        io = IOBuffer()
        ok = try
            run(pipeline(`$(Base.julia_cmd()) -t auto --project=$PROJ $path`; stdout = io, stderr = io))
            true
        catch
            false
        end
        ok || (nfail += 1)
        out = String(take!(io))
        @printf("  %-54s  %s  (%.0f s)\n", name, ok ? (occursin("SKIP:", out) ? "PASS (part skipped)" : "PASS") : "FAIL", time() - t0)
        ok || println(out)
    end
    println("="^74)
    @printf("%d/%d gates passed  (tier: %s)\n", nrun - nfail, nrun, TIER)
    exit(nfail == 0 ? 0 : 1)
end
main()
