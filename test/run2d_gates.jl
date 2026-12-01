# test/run2d_gates.jl: run the 2+1D tests.
#
#   julia -t auto --project=. test/run2d_gates.jl
#
# Each test runs in its own process, because several include main.jl and main2D.jl together. The exit code
# is 1 if any test fails.

using Printf

const HERE = @__DIR__
const PROJ = normpath(joinpath(HERE, ".."))

# FIVO2D_TIER=fast runs only the tests marked `true` below: algebra, primitive recovery, the charm moment
# closures and a few short solves. It does not test the fluxes on a physical initial state or the regulators.
# Run the full set after changing src2d/ or main2D.jl.
const TIER = lowercase(get(ENV, "FIVO2D_TIER", "full"))
TIER in ("fast", "full") || error("FIVO2D_TIER must be \"fast\" or \"full\", got \"$TIER\"")

#            name                                 file                        in fast tier?
const GATES = [
    ("shear closure algebra",              "test_shear2d_algebra.jl",         true),
    ("primitive recovery",                 "test_primrec2d.jl",               true),
    ("recovery vs 1-D on production locus","test_primrec2d_vs_1d.jl",         true),
    ("Gc  consistent first moment",        "test_consistent_fm2d.jl",         true),
    ("Gm  consistent second moment",       "test_consistent_m22d.jl",         true),
    ("Gt  per-term switches + vorticity",  "test_terms2d.jl",                 true),
    ("Gb  evolved second moment on Bjorken", "test_bjorken_m2_2d.jl",          true),
    ("Gd  medium DNMR couplings vs 0+1D ODEs", "test_dnmr2d.jl",               false),
    ("G0  Bjorken",                        "test_bjorken2d.jl", false),
    ("G0b Bjorken + nonlinear bulk",       "test_bjorken_bulk2d.jl", false),
    ("G1  Gubser (analytic 2-D)",           "test_gubser2d.jl", false),
    ("G1v Gubser viscous (semi-analytic)",  "test_gubser_viscous2d.jl", false),
    ("Gs  sound speed + attenuation",      "test_sound2d.jl", false),
    ("G2  shear + bulk",                   "test_dissipation2d.jl", false),
    ("G3  charge / diffusion",             "test_charge2d.jl", false),
    ("G3g charge advection on Gubser",     "test_charge_gubser2d.jl", false),
    ("Gk  charge dispersion + k_*",         "test_charge_dispersion2d.jl", false),
    ("G4  reproduction vs 1-D production", "test_reproduction2d.jl", false),
    ("G5  production IC, all sectors",      "test_production_allsectors2d.jl", false),
    ("G6  non-axisymmetric IC",             "test_elliptic2d.jl", false),
    ("G7  dissipative sectors vs 1-D",      "test_dissipative_vs_1d.jl", false),
    ("G8  un-averaged production IC",       "test_unaveraged_ic2d.jl", false),
    ("G9  single-event (fluctuating) IC",   "test_fluctuating_ic2d.jl", false),
]

function main()
    nfail = 0
    nrun  = 0
    nskip = 0
    println("="^74)
    println("FiVo 2+1D validation ladder" * (TIER == "fast" ? "  [FAST TIER — smoke only]" : ""))
    TIER == "fast" && println("Algebra, recovery and a few short solves. No fluxes on a physical initial state and no regulators.")
    println("="^74)
    for (name, file, in_fast) in GATES
        TIER == "fast" && !in_fast && continue
        nrun += 1
        path = joinpath(HERE, file)
        if !isfile(path)
            # a listed test whose file is missing counts as a failure
            @printf("  %-38s  %s\n", name, "FAIL (file missing: $file)")
            nfail += 1
            continue
        end
        io = IOBuffer()
        ok = try
            run(pipeline(`$(Base.julia_cmd()) -t auto --project=$PROJ $path`;
                         stdout = io, stderr = io))
            true
        catch
            false
        end
        out = String(take!(io))
        skipped = ok && occursin("SKIP:", out)          # a test without its input has not passed
        skipped && (nskip += 1)
        @printf("  %-38s  %s\n", name, skipped ? "SKIP" : ok ? "PASS" : "FAIL")
        for ln in split(out, '\n')
            # print the result lines of the test
            (startswith(ln, "  ") && !startswith(ln, "   ")) && !isempty(strip(ln)) &&
                println("      ", strip(ln))
        end
        ok || (nfail += 1; println(out))
    end
    println("="^74)
    @printf("%d/%d gates passed%s  (tier: %s)\n", nrun - nfail - nskip, nrun, nskip > 0 ? ", $nskip skipped" : "", TIER)
    exit(nfail == 0 ? 0 : 1)
end

main()
