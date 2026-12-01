# src2d/timestepper2d.jl — SSPRK2 and SSPRK3 steps and the time step.
#
# Every stage is followed by `sanitize_stage_2d!` (floors, bounds on S and ν, boundary
# conditions). If cells remain that cannot be inverted (`cell_admissible_2d`), SSPRK2 flags
# them, grows the mask and redoes the stage with piecewise-constant reconstruction there. If that
# also fails, the step is halved and retried. SSPRK3 only halves the step.

"""
    compute_dt_2d(work, g, τ; CFL, CFLτ) -> Δτ

`min(CFL min(dx, dy)/a_max, CFLτ τ)`, with `a_max` the largest HLLE signal speed of the last
`rhs_2d!`.
"""
function compute_dt_2d(work::Work2D, g::Grid2D, τ::Float64;
                       CFL::Float64 = 0.2, CFLτ::Float64 = 0.05)
    amax = 0.0
    @inbounds for v in work.amax_tls
        v > amax && (amax = v)
    end
    amax = max(amax, 1e-6)
    dt_cfl = CFL * min(g.dx, g.dy) / amax
    dt_tau = CFLτ * τ
    return min(dt_cfl, dt_tau)
end

"""
    state_ok_2d(U, g, model, work, τ; Emin, χ) -> Bool

Whether every interior cell passes `cell_admissible_2d` (floors2d.jl).
"""
function state_ok_2d(U::AbstractMatrix, g::Grid2D, model::IdealDiffVisc2DModel,
                     work::Union{Nothing,Work2D}, τ::Float64;
                     Emin::Float64 = E_FLOOR, χ::Float64 = χ_SrE)
    L = model.layout
    ng = g.nghost
    @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
        cell_admissible_2d(U, lin(g, ix, iy), τ, model, work, L;
                           Emin = Emin, χ = χ) || return false
    end
    return true
end

"""
    step_ssprk2_2d!(U, g, τ, Δτ, model, work; ...) -> (ok, Δτ_used)

Heun / SSPRK2. After an inadmissible stage the step is halved and retried up to `max_halve` times.
"""
function step_ssprk2_2d!(U::AbstractMatrix, g::Grid2D, τ::Float64, Δτ::Float64,
                         model::IdealDiffVisc2DModel, work::Work2D;
                         bc::Symbol = :outflow, max_halve::Int = 12,
                         max_mood::Int = 2)
    L = model.layout
    nv = nvars(L); Ntot = g.Ntot
    Δ = Δτ

    for _ in 0:max_halve
        copyto!(work.U2, U)                       # keep the entry state

        # `τ` is the time of the RHS and `τ + Δ` the time of the output state. The sanitiser and
        # the admissibility test use the latter, because J^τ = U[iDtau]/τ.
        ok1 = _stage_2d!(work.U1, U, work.U2, U, g, τ, τ + Δ, Δ, 1.0, 0.0, model, work, bc,
                         max_mood, nv, Ntot, L)
        if ok1
            ok2 = _stage_2d!(U, work.U1, work.U2, work.U1, g, τ + Δ, τ + Δ, Δ, 0.5, 0.5,
                             model, work, bc, max_mood, nv, Ntot, L)
            ok2 && return true, Δ
        end

        copyto!(U, work.U2)                       # restore and retry smaller
        Δ *= 0.5
    end
    return false, Δ
end

"""
One RK stage with the MOOD escalation, `Uout = wold*Uold + wnew*(Uin + Δ k)` with `k` the
right-hand side of `Ubase` at `τ`, or `Uout = Uin + Δ k` when `wnew = 0`. The result is sanitised at
`τ_state`. If cells remain inadmissible they are flagged, the mask is grown by one cell (two at the
next attempt), and the stage is redone with first-order reconstruction there.
"""
function _stage_2d!(Uout::AbstractMatrix, Uin::AbstractMatrix,
                    Uold::AbstractMatrix, Ubase::AbstractMatrix,
                    g::Grid2D, τ::Float64, τ_state::Float64, Δ::Float64,
                    wold::Float64, wnew::Float64,
                    model::IdealDiffVisc2DModel, work::Work2D, bc::Symbol,
                    max_mood::Int, nv::Int, Ntot::Int, L::StateLayout2D)
    mask = nothing
    for attempt in 0:max_mood
        rhs_2d!(work.k, Ubase, g, τ, model, work; bc = bc, force_first_order = mask)
        if wnew == 0.0
            @inbounds for i in 1:Ntot, a in 1:nv
                Uout[a,i] = Uin[a,i] + Δ*work.k[a,i]
            end
        else
            @inbounds for i in 1:Ntot, a in 1:nv
                Uout[a,i] = wold*Uold[a,i] + wnew*(Uin[a,i] + Δ*work.k[a,i])
            end
        end
        sanitize_stage_2d!(Uout, g, τ_state, model, work; bc = bc)
        state_ok_2d(Uout, g, model, work, τ_state) && return true

        attempt == max_mood && return false
        mark_bad_2d!(work.bad, Uout, g, τ_state, model, work)
        expand_bad_2d!(work.bad, work.bad_tmp, g; radius = 1 + attempt)
        mask = work.bad
    end
    return false
end

"""
    step_ssprk3_2d!(U, g, τ, Δτ, model, work; ...) -> (ok, Δτ_used)

Shu–Osher SSPRK3, without MOOD. It serves convergence tests, where the second-order step would
limit the measured spatial order.
"""
function step_ssprk3_2d!(U::AbstractMatrix, g::Grid2D, τ::Float64, Δτ::Float64,
                         model::IdealDiffVisc2DModel, work::Work2D;
                         bc::Symbol = :outflow, max_halve::Int = 12)
    L = model.layout
    nv = nvars(L); Ntot = g.Ntot
    Δ = Δτ

    for _ in 0:max_halve
        copyto!(work.U2, U)

        rhs_2d!(work.k, U, g, τ, model, work; bc = bc)
        @inbounds for i in 1:Ntot, a in 1:nv
            work.U1[a,i] = U[a,i] + Δ*work.k[a,i]
        end
        sanitize_stage_2d!(work.U1, g, τ + Δ, model, work; bc = bc)
        if !state_ok_2d(work.U1, g, model, work, τ + Δ)
            copyto!(U, work.U2); Δ *= 0.5; continue
        end

        rhs_2d!(work.k, work.U1, g, τ + Δ, model, work; bc = bc)
        @inbounds for i in 1:Ntot, a in 1:nv
            work.U1[a,i] = 0.75*work.U2[a,i] + 0.25*(work.U1[a,i] + Δ*work.k[a,i])
        end
        sanitize_stage_2d!(work.U1, g, τ + Δ, model, work; bc = bc)
        if !state_ok_2d(work.U1, g, model, work, τ + Δ)
            copyto!(U, work.U2); Δ *= 0.5; continue
        end

        rhs_2d!(work.k, work.U1, g, τ + 0.5Δ, model, work; bc = bc)
        @inbounds for i in 1:Ntot, a in 1:nv
            U[a,i] = (work.U2[a,i] + 2.0*(work.U1[a,i] + Δ*work.k[a,i]))/3.0
        end
        sanitize_stage_2d!(U, g, τ + Δ, model, work; bc = bc)
        if state_ok_2d(U, g, model, work, τ + Δ)
            return true, Δ
        end

        copyto!(U, work.U2); Δ *= 0.5
    end
    return false, Δ
end
