# src/floors.jl: floors and simple constraints on U
function enforce_floors!(U, grid, τ, model::IdealDiffViscModel;
                         Emin::Float64=E_FLOOR,
                         diag::Union{Nothing,DiagCounters}=nothing)
    L  = layout(model)
    ng = grid.nghost
    i0 = ng + 1
    iL = size(U,2) - ng

    floorE = 0
    floorD = 0
    nanfix = 0

    @inbounds for i in i0:iL
        Ei = U[L.iE,i]

        # not finite: reset the cell
        if !isfinite(Ei)
            nanfix += 1
            U[L.iE,i]    = Emin
            U[L.iSr,i]   = 0.0
            U[L.iDtau,i] = 0.0
            if L.hasNur;   U[L.iNur,i]   = 0.0; end
            if L.hasPi;    U[L.iPi,i]    = 0.0; end
            if L.hasPiR;   U[L.iPiR,i]   = 0.0; end
            if L.hasPiEta; U[L.iPiEta,i] = 0.0; end
            continue
        end

        # below the energy floor: reset the cell
        if Ei < Emin
            floorE += 1
            U[L.iE,i]    = Emin
            U[L.iSr,i]   = 0.0
            U[L.iDtau,i] = 0.0
            if L.hasNur;   U[L.iNur,i]   = 0.0; end
            if L.hasPi;    U[L.iPi,i]    = 0.0; end
            if L.hasPiR;   U[L.iPiR,i]   = 0.0; end
            if L.hasPiEta; U[L.iPiEta,i] = 0.0; end
            continue
        end

        # Near vacuum the cell is treated as empty, because the primitive recovery and the relaxation
        # are ill-conditioned there.
        if Ei <= 1e6 * Emin
            U[L.iSr,i]   = 0.0
            U[L.iDtau,i] = 0.0
            if L.hasNur;   U[L.iNur,i]   = 0.0; end
            if L.hasPi;    U[L.iPi,i]    = 0.0; end
            if L.hasPiR;   U[L.iPiR,i]   = 0.0; end
            if L.hasPiEta; U[L.iPiEta,i] = 0.0; end
        end

        Di = U[L.iDtau,i]
        if !isfinite(Di) || Di < 0.0
            floorD += 1
            U[L.iDtau,i] = 0.0
        end

        Sr = U[L.iSr,i]
        if !isfinite(Sr)
            nanfix += 1
            U[L.iSr,i] = 0.0
        end

        if L.hasNur && !isfinite(U[L.iNur,i]);     nanfix += 1; U[L.iNur,i]   = 0.0; end
        if L.hasPi  && !isfinite(U[L.iPi,i]);      nanfix += 1; U[L.iPi,i]    = 0.0; end
        if L.hasPiR && !isfinite(U[L.iPiR,i]);     nanfix += 1; U[L.iPiR,i]   = 0.0; end
        if L.hasPiEta && !isfinite(U[L.iPiEta,i]); nanfix += 1; U[L.iPiEta,i] = 0.0; end
    end

    diag === nothing || diag_add!(diag; floorE=floorE, floorD=floorD, nanfix=nanfix)
    return nothing
end

function enforce_Sr_energy_constraint!(U, grid, model::IdealDiffViscModel;
                                      χ::Float64=χ_SrE,
                                      P::Union{Nothing,AbstractVector{Float64}}=nothing,
                                      mask::Union{Nothing,AbstractVector{Bool}}=nothing,
                                      diag::Union{Nothing,DiagCounters}=nothing)
    L  = layout(model)
    ng = grid.nghost
    i0 = ng + 1
    iL = size(U,2) - ng

    scaled = 0
    maxratio = 0.0
    maxi = 0
    @inbounds for i in i0:iL
        if mask !== nothing && !mask[i]
            continue
        end

        Ei = U[L.iE,i]
        Sr = U[L.iSr,i]
        if !(isfinite(Ei) && isfinite(Sr)) || Ei <= 0
            continue
        end

        # |S_r| < E + P for an ideal fluid. P is the pressure of the last recovery if given, and the
        # dissipative stresses are added as absolute values.
        Pi_phys   = (L.hasPi  ? phys_from_stored(U[L.iPi,i])  : 0.0)
        piR_phys  = (L.hasPiR ? phys_from_stored(U[L.iPiR,i]) : 0.0)
        piEta_phys = (L.hasPiEta ? phys_from_stored(U[L.iPiEta,i]) : 0.0)

        Pguess = (P === nothing ? 0.0 : P[i])
        if !isfinite(Pguess)
            Pguess = 0.0
        end
        Pguess = max(Pguess, 0.0)

        Peff = Pguess
        if isfinite(Pi_phys)
            Peff += abs(Pi_phys)
        end
        if isfinite(piR_phys)
            Peff += abs(piR_phys)
        end
        if isfinite(piEta_phys)
            Peff += abs(piEta_phys)
        end

        Srmax = χ * (Ei + Peff)
        aSr   = abs(Sr)
        if aSr > Srmax
            scaled += 1
            ratio = aSr / (Srmax + TINY)
            if ratio > maxratio
                maxratio = ratio
                maxi = i
            end
            U[L.iSr,i] *= (Srmax / (aSr + TINY))
        end
    end

    diag === nothing || diag_add!(diag; srscaled=scaled, srscaled_maxratio=maxratio, srscaled_max_i=maxi)
    return nothing
end

# --- hook for further repairs (does nothing) ---
function sanitize_state!(U, grid, τ, model::IdealDiffViscModel;
                         Emin::Float64=E_FLOOR,
                         mask::Union{Nothing,AbstractVector{Bool}}=nothing,
                         diag::Union{Nothing,DiagCounters}=nothing)
    return nothing
end
