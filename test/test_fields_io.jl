# test/test_fields_io.jl: save_fields and load_fields (src/fields_io.jl) for the three solvers.
#
#   (1) the fields come back as the solver returned them,
#   (2) the file holds the term switches, the `show_equations` text, the scalar parameters and the git revision,
#   (3) the file has plain types only, so it can be read without FiVoHydro (part d, in a process with only JLD2).
#
#   julia --project=. test/test_fields_io.jl

using Printf
using Test
using JLD2

const _ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(_ROOT, "main.jl"))
include(joinpath(_ROOT, "main2D.jl"))
using .hydro
using .hydro2d
const H  = hydro
const H2 = hydro2d

const TMPDIR = mktempdir()

# conformal EOS, so that the primitive recovery is easy
eos1d() = H.ConformalHQEOS(m_hq = 1.5, g_hq = 6.0)

# --- 1+1D bulk ---
function make_1d()
    g = H.make_grid_1d(48; rmax = 8.0)
    m = H.build_model_1d(; eos = eos1d(), enable_shear = true, eta_over_s = 0.1,
                           tauShear_coeff = 0.2, enable_diff = true, kappa_coeff = 0.1163,
                           consistent_fm = true, terms = (fm_inertial = false,))
    U = H.allocate_state(g, m)
    H.initialize_from_radial!(U, g, m, 0.6, r -> 0.20 + 0.20exp(-r^2/8), r -> -4.0)
    res = H.run_sim_1d!(U, g, m; τ0 = 0.6, τfinal = 0.8)
    res.ok || error("1-D seed run failed at τ = $(res.τ)")
    return (m, H.fields_1d(g, U, m; τ = res.τ, work = res.work))
end

# --- 2+1D ---
function make_2d()
    g = H2.make_grid2d(24, 24; xmax = 8.0, ymax = 8.0)
    m = H2.build_model_2d(; eos = H2.ConformalHQEOS(m_hq = 1.5, g_hq = 6.0),
                            enable_shear = true, eta_over_s = 0.1,
                            enable_diff = true, kappa_coeff = 0.1163,
                            consistent_fm = true)
    U = H2.allocate_state(g, m)
    H2.initialize_from_radial!(U, g, m, 0.6, r -> 0.20 + 0.20exp(-r^2/8), r -> -4.0)
    res = H2.run_sim_2d!(U, g, m; τ0 = 0.6, τfinal = 0.8)
    res.ok || error("2-D seed run failed at τ = $(res.τ)")
    return (m, H2.fields_2d(g, U, res.work, m))
end

"""Every array of a NamedTuple of arrays, compared bit for bit (`isequal`, so NaN == NaN)."""
function same_fields(a::NamedTuple, b)
    keys(a) == keys(b) || return false
    all(isequal(getfield(a, k), getfield(b, k)) for k in keys(a))
end

function main()
    @testset "IO — save_fields / load_fields" begin

        # --- (a) 1+1D bulk ---
        m1, f1 = make_1d()
        p1 = joinpath(TMPDIR, "run1d.jld2")
        H.save_fields(p1, f1; model = m1, meta = (event = 3, note = "gate"))
        d1 = H.load_fields(p1)

        @printf("  (a) 1+1D: %d fields, %d cells, file %.1f kB\n",
                length(keys(f1)), length(f1.T), filesize(p1)/1024)
        @test same_fields(f1, d1.fields)                     # (1) the fields
        @test d1.solver == "FiVo 1+1D bulk"
        @test d1.terms == H.terms_namedtuple(m1.terms)       # (2) the terms
        @test d1.terms.fm_inertial == false                  # the switch set above
        @test d1.terms.nu_gradalpha == true
        @test occursin("consistent_fm", d1.model) || occursin("first moment", d1.model)
        @test d1.model_fields["kappa_coeff"] == repr(0.1163)
        @test d1.model_fields["consistent_fm"] == repr(true)
        @test haskey(d1.model_fields, "eos")
        @test d1.meta["event"] == 3 && d1.meta["note"] == "gate"
        @test !isempty(d1.created) && !isempty(d1.fivo_revision)

        # --- (b) 2+1D ---
        m2, f2 = make_2d()
        p2 = joinpath(TMPDIR, "run2d.jld2")
        H2.save_fields(p2, f2; model = m2)
        d2 = H2.load_fields(p2)

        @printf("  (b) 2+1D: %d fields, %dx%d cells, file %.1f kB\n",
                length(keys(f2)), size(f2.T)..., filesize(p2)/1024)
        @test same_fields(f2, d2.fields)
        @test d2.solver == "FiVo 2+1D"
        @test d2.terms == H2.terms_namedtuple(m2.terms)   # hydro2d.Terms is its own type
        @test d2.model_fields["consistent_fm"] == repr(true)
        @test d2.fields.T isa AbstractMatrix                 # the arrays stay 2-D

        # --- (c) an IS2 result ---
        # `run_static_IS2_test` returns a Dict with its own "terms". save_fields uses them and needs no model.
        is2 = Dict{String,Any}("r_grid" => collect(0.0:0.5:4.0), "t_grid" => [0.6, 0.8],
                               "n" => rand(9, 2), "nur" => rand(9, 2),
                               "terms" => H.resolve_terms(H.without(:acceleration)),
                               "consistent_fm" => true, "consistent_m2" => true)
        p3 = joinpath(TMPDIR, "is2.jld2")
        H.save_fields(p3, is2)
        d3 = H.load_fields(p3)
        @printf("  (c) IS2 Dict: solver=%s, terms recorded=%s\n", d3.solver, d3.terms !== nothing)
        @test d3.solver == "FiVo 1+1D charm IS2"
        @test d3.terms !== nothing
        @test d3.terms.fm_inertial == false                  # set by `without(:acceleration)`
        @test d3.fields["n"] == is2["n"]

        # --- (d) reading without FiVoHydro ---
        # a process that loads only JLD2; a value with a FiVoHydro type would come back as a placeholder
        probe = joinpath(TMPDIR, "probe.jl")
        write(probe, """
            # inside a function, because a top-level loop would make `ok` a new local
            using JLD2
            # An IS2 result is a Dict and carries its own `terms` NamedTuple beside the arrays,
            # so a NamedTuple of Bools is a legal leaf here too.
            plain(v) = (v isa AbstractArray && eltype(v) <: Union{Number,Bool}) ||
                       v isa Number || v isa AbstractString ||
                       (v isa NamedTuple && all(plain, values(v)))
            function check(path)
                jldopen(path, "r") do f
                    fl = f["fields"]
                    (fl isa NamedTuple || fl isa AbstractDict) || return false
                    all(plain, values(fl)) || return false
                    t = f["terms"]
                    (t === nothing || (t isa NamedTuple && all(x -> x isa Bool, values(t)))) || return false
                    f["model"] isa AbstractString || return false
                    f["model_fields"] isa AbstractDict || return false
                    f["solver"] isa AbstractString || return false
                    return true
                end
            end
            exit(all(check, ARGS) ? 0 : 1)
            """)
        JLBIN = joinpath(Sys.BINDIR, Base.julia_exename())
        plain = success(run(ignorestatus(`$JLBIN --project=$_ROOT $probe $p1 $p2 $p3`)))
        println("  (d) re-read in a process with only JLD2 loaded: ", plain ? "plain types" : "not plain")
        @test plain
    end
end
main()
