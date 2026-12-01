# --- boundary conditions ---
function apply_bc!(U, grid, τ, model::IdealDiffViscModel)
    L    = model.layout
    ng   = grid.nghost
    Ntot = size(U,2)

    @inbounds for g in 1:ng
        iG = ng + 1 - g
        iI = ng + g
        for a in 1:length(L.names)
            U[a,iG] = L.odd[a] ? -U[a,iI] : U[a,iI]
        end
    end

    i0 = ng + 1
    # Cell i0 sits at r = dr/2, where u^r is of order dr, so S_r is kept there. It is zeroed only
    # when `AXIS_CELL_EXACT` (src/runtime_flags.jl) is off.
    @inbounds if !AXIS_CELL_EXACT
        U[L.iSr, i0] = 0.0
    end

    # At r = 0 symmetry gives π^r_r = π^φ_φ, so tracelessness reads 2π^r_r + π^η_η = 0.
    # It is imposed on the first physical cell only, where the shear profile would otherwise
    # bend at the axis.
    if L.hasPiR && L.hasPiEta
        @inbounds begin
            piEta_phys = phys_from_stored(U[L.iPiEta, i0])
            piR_phys   = -0.5 * piEta_phys
            U[L.iPiR, i0] = stored_from_phys(piR_phys)
        end
    end

    i_last = Ntot - ng
    @inbounds for g in 1:ng
        iG = Ntot - ng + g
        for a in 1:length(L.names)
            U[a, iG] = U[a, i_last]
        end
    end
    return nothing
end
