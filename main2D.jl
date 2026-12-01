# main2D.jl — FiVo 2+1D: transverse Cartesian (x, y), boost invariant, Milne coordinates.
#
# Fields: T, u^x, u^y, Π, π^{xx}, π^{xy}, π^{yy}, π^η_η, n, ν^x, ν^y, and optionally the charm
# second moment (π_Q, Π_Q). Dimension-independent files come from src/ and are shared with the
# 1-D solver (main.jl). The 2-D files are in src2d/. Equations: docs/equations2d.md. Use: docs/usage.md.
#
#   include("main2D.jl"); using .hydro2d
#   g     = hydro2d.make_grid2d(200, 200; xmax=20.0, ymax=20.0)
#   model = hydro2d.build_model_2d(; eos=hydro2d.LatticeHRGEOS())
#   U     = hydro2d.allocate_state(g, model)
#   hydro2d.initialize_uniform!(U, g, model, 0.4; T0=0.5, alpha0=-4.2)
#   hydro2d.run_sim_2d!(U, g, model; τ0=0.4, τfinal=13.0)

module hydro2d

using Printf
using SpecialFunctions
using DelimitedFiles
using Base.Threads

const _SRC   = joinpath(@__DIR__, "src")
const _SRC2D = joinpath(@__DIR__, "src2d")

# ---- shared, dimension-agnostic ----
include(joinpath(_SRC, "constants.jl"))
include(joinpath(_SRC, "utils.jl"))
include(joinpath(_SRC, "eos.jl"))
include(joinpath(_SRC, "terms.jl"))            # Terms: the shared term register (1+1D and 2+1D)
include(joinpath(_SRC, "primitives.jl"))       # transport-coefficient models
include(joinpath(_SRC, "relaxation_laws.jl"))

# ---- 2-D specific ----
include(joinpath(_SRC2D, "grid2d.jl"))
include(joinpath(_SRC2D, "shear2d.jl"))
include(joinpath(_SRC2D, "state_layout2d.jl"))
include(joinpath(_SRC2D, "terms2d.jl"))          # Terms2D — before the model that carries it
include(joinpath(_SRC2D, "primitives2d.jl"))
include(joinpath(_SRC2D, "bessel2d.jl"))       # fast K₂ for the 2-D EOS (before primrec2d)
include(joinpath(_SRC2D, "primrec2d.jl"))
include(joinpath(_SRC2D, "work2d.jl"))
include(joinpath(_SRC2D, "fluxes2d.jl"))
include(joinpath(_SRC2D, "reconstruction2d.jl"))
include(joinpath(_SRC2D, "bc2d.jl"))
include(joinpath(_SRC2D, "rhs2d.jl"))
include(joinpath(_SRC2D, "transport2d.jl"))
include(joinpath(_SRC2D, "hq_consistent_firstmoment2d.jl"))
include(joinpath(_SRC2D, "hq_consistent_m2_2d.jl"))
include(joinpath(_SRC2D, "dissipation2d.jl"))
include(joinpath(_SRC2D, "floors2d.jl"))
include(joinpath(_SRC2D, "timestepper2d.jl"))
include(joinpath(_SRC, "fields_io.jl"))            # save_fields / load_fields (shared)

export make_grid2d, make_grid_2d, make_layout2d, build_model_2d, allocate_state,
       initialize_uniform!, run_sim_2d!, LatticeHRGEOS, ConformalHQEOS,
       Terms, Terms2D, without, show_terms, show_equations, fields_2d,
       save_fields, load_fields

# ---- model and state construction ----

"""
    build_model_2d(; eos, enable_shear=false, enable_bulk=false, enable_diff=false,
                     terms=Terms2D(), kwargs...)

Assemble the model with a layout for the enabled sectors. The defaults give the bare scheme,
an ideal fluid without stabilizers.

Every other field of `IdealDiffVisc2DModel` can be passed as a keyword (docs/usage.md
lists them). `terms` switches individual terms and takes any spec `resolve_terms`
accepts (src/terms.jl): a preset (`:default`, `:homogeneous`, `:full`, `:none`),
`without(:vorticity, :acceleration)`, a `NamedTuple` such as
`(fm_inertial = false,)` or `(preset = :full, without = (:acceleration,))`, or a
`Terms`. `show_equations(model)` prints what the result integrates.
"""
function build_model_2d(; eos = LatticeHRGEOS(),
                          r_domain::Float64 = Inf,
                          enable_shear::Bool = false,
                          enable_bulk::Bool  = false,
                          enable_diff::Bool  = false,
                          with_charge::Bool  = true,
                          eta_over_s::Float64 = 0.1, tauShear_coeff::Float64 = 0.2,
                          zeta_over_s::Float64 = 0.1, tauPi_coeff::Float64 = 15.0,
                          kwargs...)
    L = make_layout2d(; with_charge = with_charge,
                        with_bulk   = enable_bulk,
                        with_shear  = enable_shear,
                        with_m2     = get(kwargs, :consistent_m2, false))
    warn_if_acausal_shear(; enable_shear, eta_over_s, tauShear_coeff, solver = "build_model_2d")
    sh = enable_shear ? QGPViscosity(eta_over_s, tauShear_coeff) : ZeroViscosity()
    bu = enable_bulk  ? SimpleBulkViscosity(zeta_over_s, tauPi_coeff) : ZeroBulkViscosity()

    # The vacuum energy cut follows from T_vac_cut [GeV] unless E_vac_cut is given.
    Evac = get(kwargs, :E_vac_cut, -1.0)
    if Evac <= 0.0
        Tvc = get(kwargs, :T_vac_cut, 0.05)
        _, _, evc = eos_Pne(Tvc, 0.0, eos)
        Evac = evc
    end

    m = IdealDiffVisc2DModel(; eos = eos, layout = L, primrec = IdealPrimRec2D(),
                               enable_shear = enable_shear, shear = sh,
                               enable_bulk  = enable_bulk,  bulk  = bu,
                               enable_diff  = enable_diff,
                               E_vac_cut = Evac, r_domain = r_domain,
                               terms = terms2d(get(kwargs, :terms, :default);
                                               sector_on = sector_on_2d(;
                                                   enable_diff, enable_shear,
                                                   consistent_fm = get(kwargs, :consistent_fm, false),
                                                   consistent_m2 = get(kwargs, :consistent_m2, false))),
                               filter(p -> !(p.first in (:E_vac_cut, :terms)), kwargs)...)
    reject_unwired_knobs_2d(m)   # primitives2d.jl
    return m
end

allocate_state(g::Grid2D, model::IdealDiffVisc2DModel) =
    zeros(Float64, nvars(model.layout), g.Ntot)

make_work(g::Grid2D, model::IdealDiffVisc2DModel) =
    Work2D(nvars(model.layout), g.Ntot)

# ---- initial conditions ----

"""
    set_cell!(U, i, T, alpha, ux, uy, τ, model; Pi=0, pixx=0, pixy=0, piyy=0)

Write one cell from primitives, with `alpha = μ/T`. `pieta` is not an argument, because
tracelessness fixes it (`project_shear_traceless_2d`). Returns whether the cell was written.
"""
function set_cell!(U::AbstractMatrix, i::Int, T::Float64, alpha::Float64,
                   ux::Float64, uy::Float64, τ::Float64,
                   model::IdealDiffVisc2DModel;
                   Pi::Float64 = 0.0, pixx::Float64 = 0.0,
                   pixy::Float64 = 0.0, piyy::Float64 = 0.0,
                   nux::Float64 = 0.0, nuy::Float64 = 0.0)
    L = model.layout
    @views fill!(U[:, i], 0.0)         # vacuum cells and the charm second moment are not written below
    uτ = sqrt(1 + ux*ux + uy*uy)
    pieta, _ = project_shear_traceless_2d(ux, uy, uτ, pixx, pixy, piyy, 0.0)
    ok, _ = prim_to_cons_2d!(U, i, T, alpha*T, ux, uy, nux, nuy, Pi,
                             pixx, pixy, piyy, pieta, τ, model.eos, L)
    return ok
end

"""
    finalize_ic!(U, g, model; bc=:outflow)

Apply the floors, the admissibility bounds and the boundary conditions to a new initial
state. An initial condition with a vacuum tail needs it, because its outer cells start below
the energy floor.
"""
function finalize_ic!(U::AbstractMatrix, g::Grid2D, model::IdealDiffVisc2DModel;
                      bc::Symbol = :outflow, Emin::Float64 = E_FLOOR, τ0::Float64 = 1.0)
    enforce_floors_2d!(U, g, model; Emin = Emin)
    enforce_S_energy_constraint_2d!(U, g, model; χ = χ_SrE, P = nothing)
    enforce_nu_charge_constraint_2d!(U, g, model, τ0)
    apply_bc_2d!(U, g, model.layout; bc = bc)
    return nothing
end

"""Transversely uniform state, the Bjorken initial condition. Returns the number of failed cells."""
function initialize_uniform!(U::AbstractMatrix, g::Grid2D, model::IdealDiffVisc2DModel,
                             τ0::Float64; T0::Float64 = 0.5, alpha0::Float64 = -4.2)
    nbad = 0
    for i in 1:g.Ntot
        set_cell!(U, i, T0, alpha0, 0.0, 0.0, τ0, model) || (nbad += 1)
    end
    finalize_ic!(U, g, model; τ0 = τ0)
    return nbad
end

"""
    initialize_from_radial!(U, g, model, τ0, Tof, alphaof)

Seed the 2-D grid from radial profiles `T(r)` in GeV and `α(r) = μ/T`, with `r` in fm and no
initial transverse flow. The state is azimuthally symmetric. Returns the number of failed cells.
"""
function initialize_from_radial!(U::AbstractMatrix, g::Grid2D, model::IdealDiffVisc2DModel,
                                 τ0::Float64, Tof, alphaof)
    nbad = 0
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        r = hypot(g.xC[ix], g.yC[iy])
        set_cell!(U, lin(g, ix, iy), Tof(r), alphaof(r), 0.0, 0.0, τ0, model) || (nbad += 1)
    end
    finalize_ic!(U, g, model; τ0 = τ0)
    return nbad
end

"""
    initialize_from_grid_csv!(U, g, model, τ0, csv; taper_width=1.0, smooth_fm=0.0)

Seed from a CSV file with one header line and the columns `x, y, T0, alpha0` (fm, fm, GeV,
1) on a complete uniform grid. The file is interpolated bilinearly. Outside its extent the
state is vacuum, and the last `taper_width` fm before its edge are tapered.

`smooth_fm > 0` blurs the `T` and `α` grids with a Gaussian of that width in fm before the
interpolation. Hot spots that the grid does not resolve drive the shear to |π| ~ P and onto the
regulators, and a blur of 0.3-0.6 fm avoids that. Blurring T is not the same as blurring the
energy density, since e ~ T⁴, and it changes ε₂ and ε₃ (example 07). Default 0, no blur.

Returns `(; nbad, nvacuum)`: cells with matter that failed, and cells that are vacuum.
"""
function initialize_from_grid_csv!(U::AbstractMatrix, g::Grid2D,
                                   model::IdealDiffVisc2DModel, τ0::Float64,
                                   csv::AbstractString; taper_width::Float64 = 1.0,
                                   smooth_fm::Float64 = 0.0)
    raw = readdlm(csv, ','; skipstart = 1)
    xs = sort(unique(Float64.(raw[:,1])))
    ys = sort(unique(Float64.(raw[:,2])))
    nx = length(xs); ny = length(ys)
    @assert size(raw,1) == nx*ny "grid CSV is not a complete uniform grid"
    Tg = zeros(nx, ny); Ag = zeros(nx, ny)
    dx = xs[2]-xs[1]; dy = ys[2]-ys[1]
    for row in 1:size(raw,1)
        ix = round(Int, (Float64(raw[row,1]) - xs[1])/dx) + 1
        iy = round(Int, (Float64(raw[row,2]) - ys[1])/dy) + 1
        Tg[ix,iy] = Float64(raw[row,3]); Ag[ix,iy] = Float64(raw[row,4])
    end

    # Separable Gaussian blur of the file grid. The kernel is normalised over the samples that
    # exist, so no vacuum is pulled in at the edges.
    if smooth_fm > 0.0
        σx = smooth_fm/dx; radx = max(1, ceil(Int, 3σx))
        σy = smooth_fm/dy; rady = max(1, ceil(Int, 3σy))
        wx = [exp(-0.5*(k/σx)^2) for k in -radx:radx]
        wy = [exp(-0.5*(k/σy)^2) for k in -rady:rady]
        for A in (Tg, Ag)
            B = similar(A)
            for j in 1:ny, i in 1:nx                    # x pass, kernel in units of dx
                acc = 0.0; wsum = 0.0
                for (kk, k) in enumerate(-radx:radx)
                    ii = i + k
                    (1 <= ii <= nx) || continue
                    acc += wx[kk]*A[ii,j]; wsum += wx[kk]
                end
                B[i,j] = acc/wsum
            end
            for j in 1:ny, i in 1:nx                    # y pass, kernel in units of dy
                acc = 0.0; wsum = 0.0
                for (kk, k) in enumerate(-rady:rady)
                    jj = j + k
                    (1 <= jj <= ny) || continue
                    acc += wy[kk]*B[i,jj]; wsum += wy[kk]
                end
                A[i,j] = acc/wsum
            end
        end
    end

    xlo, xhi = xs[1], xs[end]; ylo, yhi = ys[1], ys[end]
    rmax_data = min(xhi, yhi)
    tw = max(taper_width, 0.0)
    rt0 = max(rmax_data - tw, 0.0)

    @inline function bilin(A, x, y)
        (x <= xlo || x >= xhi || y <= ylo || y >= yhi) && return 0.0
        i = clamp(Int(floor((x - xlo)/dx)) + 1, 1, nx-1)
        j = clamp(Int(floor((y - ylo)/dy)) + 1, 1, ny-1)
        tx = (x - xs[i])/dx; ty = (y - ys[j])/dy
        return (1-tx)*(1-ty)*A[i,j] + tx*(1-ty)*A[i+1,j] +
               (1-tx)*ty*A[i,j+1]   + tx*ty*A[i+1,j+1]
    end

    # Cells beyond the file's extent are vacuum and are counted apart from failed cells.
    nbad = 0; nvac = 0
    for ix in 1:g.Nxtot, iy in 1:g.Nytot
        x = g.xC[ix]; y = g.yC[iy]; r = hypot(x, y)
        T = bilin(Tg, x, y); a = bilin(Ag, x, y)
        if r > rt0 && tw > 0
            w = 1.0 - smoothstep01_5((r - rt0)/tw)
            T = max(w*T, T_MIN); a = w*a
        end
        T = max(T, T_MIN)
        ok = set_cell!(U, lin(g, ix, iy), T, a, 0.0, 0.0, τ0, model)
        ok && continue
        T <= 10*T_MIN ? (nvac += 1) : (nbad += 1)
    end
    finalize_ic!(U, g, model; τ0 = τ0)
    return (nbad = nbad, nvacuum = nvac)
end

# ---- shear constraint ----

"""
    project_shear!(U, g, work, model) -> (max_rel_residual, mean_rel_residual)

Restore tracelessness by correcting `pieta`, and report the residual before the correction.
With `model.shear_constraint === :monitor` the residual is measured and nothing is corrected.
"""
function project_shear!(U::AbstractMatrix, g::Grid2D, work::Work2D,
                        model::IdealDiffVisc2DModel)
    L = model.layout
    L.hasShear || return (0.0, 0.0)
    correct = model.shear_constraint === :project

    maxr = 0.0; sumr = 0.0; cnt = 0
    ng = g.nghost
    @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = lin(g, ix, iy)
        ux = work.ux[i]; uy = work.uy[i]
        uτ = sqrt(1 + ux*ux + uy*uy)
        pixx  = phys_from_stored(U[L.iPixx,i])
        pixy  = phys_from_stored(U[L.iPixy,i])
        piyy  = phys_from_stored(U[L.iPiyy,i])
        pieta = phys_from_stored(U[L.iPieta,i])

        _, rel = shear_constraint_residual_2d(ux, uy, uτ, pixx, pixy, piyy, pieta)
        maxr = max(maxr, rel); sumr += rel; cnt += 1

        if correct
            new, _ = project_shear_traceless_2d(ux, uy, uτ, pixx, pixy, piyy, pieta)
            U[L.iPieta,i] = stored_from_phys(new)
        end
    end
    return maxr, (cnt > 0 ? sumr/cnt : 0.0)
end

# ---- driver ----

function _dump_2d(on_dump, U, g, τ, model, wk, relaxes::Bool, bc::Symbol)
    relaxes || update_primitives_2d!(U, g, τ, model, wk; bc = bc)
    on_dump(τ, U, wk)
    return nothing
end

"""
    run_sim_2d!(U, g, model; τ0, τfinal, CFL, CFLτ, integrator, bc, on_dump, dump_dt)

Advance `U` from `τ0` to `τfinal` (fm). `on_dump(τ, U, work)` is called at `τ0`, then at most
every `dump_dt` in proper time, and at the final time.

Returns a NamedTuple with `ok` (the run reached `τfinal`), `τ`, `nsteps`, the recovery
counters `nprimfail` and `nvacuum`, `max_shear_res`, `work`, and diagnostics of the final
state: `maxu` (largest |u| on the whole interior, dilute tail included), the charge `Q0` at
the start and `Q1` at the end, `dQ = |Q1 - Q0|/|Q0|`, and `minPtot` (smallest P + Π). `ok` says
nothing about |π|/P or the charge loss, so check the diagnostics.
"""
function run_sim_2d!(U::AbstractMatrix, g::Grid2D, model::IdealDiffVisc2DModel;
                     τ0::Float64 = 0.4, τfinal::Float64 = 13.0,
                     CFL::Float64 = 0.2, CFLτ::Float64 = 0.05,
                     integrator::Symbol = :ssprk2, bc::Symbol = :outflow,
                     work::Union{Nothing,Work2D} = nothing,
                     reset_history::Bool = (work === nothing),
                     on_dump = nothing, dump_dt::Float64 = 0.5,
                     max_steps::Int = 2_000_000, verbose::Bool = false)

    reject_unwired_knobs_2d(model)   # for models not built with build_model_2d
    wk   = work === nothing ? make_work(g, model) : work
    step = integrator === :ssprk3 ? step_ssprk3_2d! : step_ssprk2_2d!

    # The relaxation differences u^i, α, T and ν against the previous step for the ∂_τ pieces.
    # That history lives in `work`. It is cleared for a newly allocated work array and kept
    # when the caller passes one, so a run split into several calls continues where it stopped.
    # Pass `reset_history = true` to reuse a work array for an unrelated run.
    if reset_history
        fill!(wk.x0_yT, NaN); fill!(wk.x0_phi, NaN)
        fill!(wk.x0_ux, NaN); fill!(wk.x0_uy, NaN)
        # NaN marks "no previous step": the ∂_τ pieces are then dropped on the first step.
        fill!(wk.ux_prev, NaN); fill!(wk.uy_prev, NaN); fill!(wk.alpha_prev, NaN)
        fill!(wk.T_prev, NaN)     # ∂_τT, read by the consistent first/second moments
        fill!(wk.nux_prev, NaN); fill!(wk.nuy_prev, NaN)   # ∂_τν, charm second moment
    end

    # One RHS pass gives the primitives and the signal speeds for the first dt.
    rhs_2d!(wk.k, U, g, τ0, model, wk; bc = bc)

    # Charge at the start, for the drift diagnostic at the end.
    Qin = 0.0
    let L = model.layout, ng = g.nghost
        @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
            Qin += U[L.iDtau, lin(g, ix, iy)]
        end
    end

    τ = τ0
    nsteps = 0
    nprimfail = 0
    nvacuum = 0
    max_shear_res = 0.0
    next_dump = τ0
    last_dump = NaN
    # Without a dissipative sector nothing refreshes the primitives after a step, so refresh before reading.
    relaxes = model.enable_shear || model.enable_bulk || model.enable_diff
    if on_dump !== nothing
        _dump_2d(on_dump, U, g, τ, model, wk, relaxes, bc)
        last_dump = τ
        next_dump = τ0 + dump_dt
    end

    while τ < τfinal && nsteps < max_steps
        Δ = compute_dt_2d(wk, g, τ; CFL = CFL, CFLτ = CFLτ)
        Δ = min(Δ, τfinal - τ)
        Δ <= 0 && break

        ok, Δused = step(U, g, τ, Δ, model, wk; bc = bc)
        if !ok
            @warn "2-D step failed after dt halving" τ = τ Δ = Δused
            # Same NamedTuple shape as on success, so that a caller can read it without testing ok.
            return (ok = false, τ = τ, nsteps = nsteps, nprimfail = nprimfail,
                    nvacuum = nvacuum, max_shear_res = max_shear_res, work = wk,
                    maxu = NaN, dQ = NaN, Q0 = Qin, Q1 = NaN, minPtot = NaN)
        end

        τ += Δused
        nsteps += 1

        # Operator-split relaxation, once per accepted step. The primitives are refreshed
        # first, because the shear target depends on the velocity gradients.
        if relaxes
            update_primitives_2d!(U, g, τ, model, wk; bc = bc)
            relax_dissipative_2d!(U, g, τ, Δused, model, wk)
        end
        nprimfail += sum(wk.primfail_tls)
        nvacuum   += sum(wk.vacuum_tls)

        if model.layout.hasShear
            r, _ = project_shear!(U, g, wk, model)
            max_shear_res = max(max_shear_res, r)
        end

        if on_dump !== nothing && τ >= next_dump - 1e-12
            _dump_2d(on_dump, U, g, τ, model, wk, relaxes, bc)
            last_dump = τ
            next_dump += dump_dt
        end
        verbose && nsteps % 200 == 0 &&
            @printf("  step %6d  τ = %8.4f  Δτ = %.3e  primfail %d\n", nsteps, τ, Δused, nprimfail)
    end

    if on_dump !== nothing
        last_dump == τ || _dump_2d(on_dump, U, g, τ, model, wk, relaxes, bc)
    elseif !relaxes
        update_primitives_2d!(U, g, τ, model, wk; bc = bc)
    end

    # Diagnostics of the final state (see the docstring). `minPtot` is watched because the bulk
    # regulator caps Π against the pressure at relaxation time, and P + Π can become negative
    # when P falls before the next step.
    minPtot = Inf
    maxu = 0.0; Qout = 0.0
    let L = model.layout, ng = g.nghost
        @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
            i = lin(g, ix, iy)
            Qout += U[L.iDtau, i]
            u = hypot(wk.ux[i], wk.uy[i])
            u > maxu && (maxu = u)
            if wk.P[i] > 0
                pt = wk.P[i] + (L.hasPi ? phys_from_stored(U[L.iPi, i]) : 0.0)
                pt < minPtot && (minPtot = pt)
            end
        end
    end
    dQ = abs(Qin) > 0 ? abs(Qout - Qin)/abs(Qin) : 0.0

    return (ok = τ >= τfinal - 1e-12, τ = τ, nsteps = nsteps, nprimfail = nprimfail,
            nvacuum = nvacuum, max_shear_res = max_shear_res, work = wk,
            maxu = maxu, dQ = dQ, Q0 = Qin, Q1 = Qout, minPtot = minPtot)
end

# ---- readout ----

"""
    fields_2d(g, U, work, model) -> NamedTuple

The state on the interior cells as `Nx × Ny` matrices indexed `[ix, iy]` (x first), and the
cell centres `x`, `y`:

    T, mu, alpha, n, e, P, ux, uy          primitives   (GeV, fm⁻³, GeV fm⁻³)
    nux, nuy                               charge current        if `with_charge`
    Pi                                     bulk                  if `enable_bulk`
    pixx, pixy, piyy, pieta                shear, pieta = π^η_η  if `enable_shear`
    pQxx, pQxy, pQyy, pQeta, PiQ           charm second moment   if `consistent_m2`

Dissipative fields are in physical units. `work` holds the primitives: `res.work` after
`run_sim_2d!`, or the third argument of an `on_dump` callback. They are those of the last
recovery, before the final relaxation substep.

    res = run_sim_2d!(U, g, m; τ0 = 0.4, τfinal = 2.0)
    f = fields_2d(g, U, res.work, m)
    heatmap(f.x, f.y, permutedims(f.T))      # heatmap wants [iy, ix]
"""
function fields_2d(g::Grid2D, U::AbstractMatrix, work::Work2D, model::IdealDiffVisc2DModel)
    L = model.layout; ng = g.nghost
    ixs = (ng+1):(ng+g.Nx); iys = (ng+1):(ng+g.Ny)
    grab(f) = [f(lin(g, ix, iy)) for ix in ixs, iy in iys]
    prim = (x = g.xC[ixs], y = g.yC[iys],
            T  = grab(i -> exp(work.yT[i])), mu = grab(i -> work.mu[i]),
            alpha = grab(i -> work.alpha[i]), n = grab(i -> work.n[i]),
            e  = grab(i -> work.e[i]),  P  = grab(i -> work.P[i]),
            ux = grab(i -> work.ux[i]), uy = grab(i -> work.uy[i]))
    # Every stored dissipative field by its layout name. The four conserved ones come first.
    diss = [s => grab(i -> phys_from_stored(U[L.idx[s], i])) for s in L.names[5:end]]
    return merge(prim, NamedTuple(diss))
end

end # module
