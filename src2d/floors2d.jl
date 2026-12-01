# src2d/floors2d.jl — floors, the momentum and diffusion bounds, and MOOD detection.
#
# Initial conditions with a vacuum tail need these: there the temperature is tapered to
# `T_MIN`, so `E` sits at the floor and `|S|` is unbounded relative to it.

"""
    enforce_floors_2d!(U, g, model; Emin=E_FLOOR) -> (nfloorE, nfloorD, nnan)

Apply the energy and charge floors to the interior cells and blank non-finite values. Cells
with `E ≤ 1e6 Emin` lose their momenta, charge and dissipative fields, because the primitive
recovery and the relaxation are ill-conditioned there. Call `apply_bc_2d!` afterwards to
refill the ghosts.
"""
function enforce_floors_2d!(U::AbstractMatrix, g::Grid2D, model::IdealDiffVisc2DModel;
                            Emin::Float64 = E_FLOOR)
    L = model.layout
    ng = g.nghost
    # A cell below this energy becomes vacuum: the hard floor or the energy of `T_vac_cut`
    # (primitives2d.jl), whichever is larger.
    Evac = max(Emin, model.E_vac_cut)
    rdom = model.r_domain
    rdom2 = isfinite(rdom) ? rdom*rdom : Inf
    nfloorE = 0; nfloorD = 0; nnan = 0

    @inline function blank!(i)
        @inbounds begin
            U[L.iSx,i] = 0.0
            U[L.iSy,i] = 0.0
            U[L.iDtau,i] = 0.0
            if L.hasNu;    U[L.iNux,i] = 0.0;  U[L.iNuy,i] = 0.0;  end
            if L.hasPi;    U[L.iPi,i] = 0.0;                        end
            if L.hasShear
                U[L.iPixx,i] = 0.0; U[L.iPixy,i] = 0.0
                U[L.iPiyy,i] = 0.0; U[L.iPieta,i] = 0.0
            end
            if L.hasM2
                U[L.iPQxx,i] = 0.0; U[L.iPQxy,i] = 0.0; U[L.iPQyy,i] = 0.0
                U[L.iPQeta,i] = 0.0; U[L.iPiQ,i] = 0.0
            end
        end
    end

    @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = lin(g, ix, iy)

        # Outside the disc the state is held at vacuum at every stage, because the interior
        # fluxes refill it.
        if isfinite(rdom)
            x = g.xC[ix]; y = g.yC[iy]
            if x*x + y*y > rdom2
                U[L.iE,i] = Emin; blank!(i); continue
            end
        end

        Ei = U[L.iE,i]

        if !isfinite(Ei)
            nnan += 1; U[L.iE,i] = Emin; blank!(i); continue
        end
        if Ei < Evac
            # Below the vacuum cut the cell goes to the hard floor, so that the primitive
            # recovery takes its PRR_VACUUM branch.
            nfloorE += 1; U[L.iE,i] = Emin; blank!(i); continue
        end
        # Above the cut but too small to resolve. The factor 1e6 belongs to the hard floor
        # `Emin`. Applied to `E_vac_cut` it would blank most of the medium at late times.
        if Ei <= 1e6 * Emin
            blank!(i)
        end

        Di = U[L.iDtau,i]
        if !isfinite(Di) || Di < 0.0
            nfloorD += 1; U[L.iDtau,i] = 0.0
        end
        if !isfinite(U[L.iSx,i]); nnan += 1; U[L.iSx,i] = 0.0; end
        if !isfinite(U[L.iSy,i]); nnan += 1; U[L.iSy,i] = 0.0; end

        if L.hasNu
            isfinite(U[L.iNux,i]) || (nnan += 1; U[L.iNux,i] = 0.0)
            isfinite(U[L.iNuy,i]) || (nnan += 1; U[L.iNuy,i] = 0.0)
        end
        if L.hasPi
            isfinite(U[L.iPi,i]) || (nnan += 1; U[L.iPi,i] = 0.0)
        end
        if L.hasShear
            isfinite(U[L.iPixx,i])  || (nnan += 1; U[L.iPixx,i]  = 0.0)
            isfinite(U[L.iPixy,i])  || (nnan += 1; U[L.iPixy,i]  = 0.0)
            isfinite(U[L.iPiyy,i])  || (nnan += 1; U[L.iPiyy,i]  = 0.0)
            isfinite(U[L.iPieta,i]) || (nnan += 1; U[L.iPieta,i] = 0.0)
        end
    end
    return nfloorE, nfloorD, nnan
end

"""
    enforce_S_energy_constraint_2d!(U, g, model; χ=χ_SrE, P=nothing) -> (nscaled, maxratio)

Bound the transverse momentum by `|S| ≤ χ (E + P_eff)`. The vector `(S^x, S^y)` is rescaled
so that its direction is kept; a bound per component would create flow along an axis.

`P` is the pressure of the last successful recovery (`work.P`). The viscous terms enter
`P_eff` as absolute magnitudes. Returns the number of rescaled cells and the largest ratio.
"""
function enforce_S_energy_constraint_2d!(U::AbstractMatrix, g::Grid2D,
                                         model::IdealDiffVisc2DModel;
                                         χ::Float64 = χ_SrE,
                                         P::Union{Nothing,AbstractVector{Float64}} = nothing)
    L = model.layout
    ng = g.nghost
    nscaled = 0; maxratio = 0.0

    @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = lin(g, ix, iy)
        Ei = U[L.iE,i]; Sx = U[L.iSx,i]; Sy = U[L.iSy,i]
        (isfinite(Ei) && isfinite(Sx) && isfinite(Sy)) || continue
        Ei <= 0 && continue

        Peff = 0.0
        if P !== nothing
            p = P[i]
            isfinite(p) && (Peff = max(p, 0.0))
        end
        if L.hasPi
            v = phys_from_stored(U[L.iPi,i]); isfinite(v) && (Peff += abs(v))
        end
        if L.hasShear
            for k in (L.iPixx, L.iPixy, L.iPiyy, L.iPieta)
                v = phys_from_stored(U[k,i]); isfinite(v) && (Peff += abs(v))
            end
        end

        Smax = χ * (Ei + Peff)
        aS = hypot(Sx, Sy)
        if aS > Smax
            nscaled += 1
            maxratio = max(maxratio, aS/(Smax + TINY))
            sc = Smax/(aS + TINY)
            U[L.iSx,i] = Sx*sc
            U[L.iSy,i] = Sy*sc
        end
    end
    return nscaled, maxratio
end

"""
    enforce_nu_charge_constraint_2d!(U, g, model; χ=0.999) -> (nscaled, maxratio)

Bound the diffusion current by the charge it carries, `|ν_⊥| ≤ χ J^τ`. The vector is
rescaled and keeps its direction.

The charge row of the recovery is `n u^τ + ν^τ = J^τ`, so a solution with `n ≥ 0` needs
`J^τ - ν^τ > 0`. Since `|ν^τ| = |u·ν|/u^τ < |ν_⊥|`, the bound guarantees it without knowing
the velocity. Without the bound the charge row has no solution in the dilute tail and the
total charge drifts.
"""
function enforce_nu_charge_constraint_2d!(U::AbstractMatrix, g::Grid2D,
                                          model::IdealDiffVisc2DModel, τ::Float64;
                                          χ::Float64 = 0.999)
    L = model.layout
    L.hasNu || return (0, 0.0)
    ng = g.nghost
    nscaled = 0; maxratio = 0.0

    @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = lin(g, ix, iy)
        Dt = U[L.iDtau,i] / τ            # J^τ, because U stores τ J^τ
        nux = phys_from_stored(U[L.iNux,i])
        nuy = phys_from_stored(U[L.iNuy,i])
        (isfinite(Dt) && isfinite(nux) && isfinite(nuy)) || continue

        if Dt <= 0.0
            (nux != 0.0 || nuy != 0.0) && (nscaled += 1)
            U[L.iNux,i] = 0.0; U[L.iNuy,i] = 0.0
            continue
        end

        cap = χ * Dt
        aν = hypot(nux, nuy)
        if aν > cap
            nscaled += 1
            maxratio = max(maxratio, aν/(cap + TINY))
            sc = cap/(aν + TINY)
            U[L.iNux,i] = stored_from_phys(nux*sc)
            U[L.iNuy,i] = stored_from_phys(nuy*sc)
        end
    end
    return nscaled, maxratio
end

"""
    sanitize_stage_2d!(U, g, τ, model, work; Emin, χ, bc)

The repair sequence after a stage: floors, the bound on `|S|`, the bound on `|ν|`, then the
boundary conditions.
"""
function sanitize_stage_2d!(U::AbstractMatrix, g::Grid2D, τ::Float64,
                            model::IdealDiffVisc2DModel, work::Work2D;
                            Emin::Float64 = E_FLOOR, χ::Float64 = χ_SrE,
                            bc::Symbol = :outflow)
    enforce_floors_2d!(U, g, model; Emin = Emin)
    enforce_S_energy_constraint_2d!(U, g, model; χ = χ, P = work.P)
    enforce_nu_charge_constraint_2d!(U, g, model, τ)
    apply_bc_2d!(U, g, model.layout; bc = bc)
    return nothing
end

# ---- admissibility ----
#
# A cell is tested in this order, and the MOOD escalation acts on the cells that fail.
#
#   1. non-finite, or `E < Emin`, or `D < 0`                  -> inadmissible
#   2. any non-finite dissipative field                       -> inadmissible
#   3. near vacuum, `E <= 1e6 Emin` as in enforce_floors_2d!  -> admissible
#   4. |v| >= 1 in the last recovery                          -> inadmissible
#   5. `|S| <= SR_MARGIN_2D χ (E + P + |Π| + Σ|π|)`           -> admissible
#   6. otherwise run `cons_to_prim_2d!`; PRR_VACUUM counts as admissible
#
# `SR_MARGIN_2D` must stay below 1. `enforce_S_energy_constraint_2d!` rescales a cell to
# exactly `χ(E + P_eff)`, so a test at `χ` would always pass. The margin leaves a band in
# which the repaired state is checked by inversion.
const SR_MARGIN_2D = 0.98

"""
    cell_admissible_2d(U, i, τ, model, work, L; Emin, χ, v_eps) -> Bool

Whether the scheme can invert the state of cell `i`, by the tests listed above.

`work` may be `nothing`. The velocity and pressure filters are then skipped and more cells
go through the recovery, which is slower and equally safe.
"""
function cell_admissible_2d(U::AbstractMatrix, i::Int, τ::Float64,
                            model::IdealDiffVisc2DModel,
                            work::Union{Nothing,Work2D}, L::StateLayout2D;
                            Emin::Float64 = E_FLOOR, χ::Float64 = χ_SrE,
                            v_eps::Float64 = 1e-12)
    @inbounds begin
        E = U[L.iE,i]; Sx = U[L.iSx,i]; Sy = U[L.iSy,i]; Dt = U[L.iDtau,i]
        (isfinite(E) & isfinite(Sx) & isfinite(Sy) & isfinite(Dt)) || return false
        (E >= Emin) || return false
        (Dt >= 0.0) || return false

        if L.hasNu
            (isfinite(U[L.iNux,i]) & isfinite(U[L.iNuy,i])) || return false
        end
        if L.hasPi
            isfinite(U[L.iPi,i]) || return false
        end
        if L.hasShear
            (isfinite(U[L.iPixx,i]) & isfinite(U[L.iPixy,i]) &
             isfinite(U[L.iPiyy,i]) & isfinite(U[L.iPieta,i])) || return false
        end

        # `enforce_floors_2d!` has already blanked the momentum, charge and dissipative fields.
        E <= 1e6*Emin && return true

        if work !== nothing && work.ok[i]
            vx = work.vxC[i]; vy = work.vyC[i]
            (isfinite(vx) & isfinite(vy)) || return false
            (vx*vx + vy*vy) < (1 - v_eps)^2 || return false
        end

        Peff = 0.0
        if work !== nothing
            p = work.P[i]
            isfinite(p) && (Peff = max(p, 0.0))
        end
        if L.hasPi
            v = phys_from_stored(U[L.iPi,i]); isfinite(v) && (Peff += abs(v))
        end
        if L.hasShear
            for k in (L.iPixx, L.iPixy, L.iPiyy, L.iPieta)
                v = phys_from_stored(U[k,i]); isfinite(v) && (Peff += abs(v))
            end
        end
        hypot(Sx, Sy) <= SR_MARGIN_2D*χ*(E + Peff) && return true

        # Near the causal bound, decide by inverting the state.
        wpr = model.primrec.work[Threads.threadid()]
        nux, nuy, Pi, pixx, pixy, piyy, pieta = dissipatives_at(U, i, L)
        _, _, _, _, _, _, _, ok = cons_to_prim_2d!(
            wpr, safe_div(Dt, τ), Sx, Sy, E, nux, nuy, Pi,
            pixx, pixy, piyy, pieta, τ, model.eos)
        return ok || wpr.last_reason == PRR_VACUUM
    end
end

# ---- MOOD detection ----

"""
    mark_bad_2d!(bad, U, g, τ, model, work; Emin, χ) -> count

Flag every cell that `cell_admissible_2d` rejects. `state_ok_2d` uses the same predicate, so
the mask always covers the cells that made the stage fail.
"""
function mark_bad_2d!(bad::AbstractVector{Bool}, U::AbstractMatrix, g::Grid2D, τ::Float64,
                      model::IdealDiffVisc2DModel,
                      work::Union{Nothing,Work2D} = nothing;
                      Emin::Float64 = E_FLOOR, χ::Float64 = χ_SrE)
    L = model.layout
    ng = g.nghost
    fill!(bad, false)
    nbad = 0
    @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        i = lin(g, ix, iy)
        if !cell_admissible_2d(U, i, τ, model, work, L; Emin = Emin, χ = χ)
            bad[i] = true; nbad += 1
        end
    end
    return nbad
end

"""Grow the bad mask by `radius` cells in the 4-neighbour sense, so that the
first-order fallback covers the stencil of every bad cell."""
function expand_bad_2d!(bad::AbstractVector{Bool}, tmp::AbstractVector{Bool}, g::Grid2D; radius::Int = 1)
    ng = g.nghost
    for _ in 1:radius
        copyto!(tmp, bad)
        @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
            i = lin(g, ix, iy)
            tmp[i] && continue
            if bad[i-1] || bad[i+1] || bad[i-g.Nytot] || bad[i+g.Nytot]
                tmp[i] = true
            end
        end
        copyto!(bad, tmp)
    end
    return count(bad)
end
