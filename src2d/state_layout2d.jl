# src2d/state_layout2d.jl — state layout of the 2+1D solver.
#
# Conserved:    Dtau = τ J^τ,  Sx = T^{τx},  Sy = T^{τy},  E = T^{ττ}
# Dissipative:  nux, nuy (ν^x, ν^y),  Pi (Π),  pixx, pixy, piyy, pieta (pieta = π^η_η = τ²π^{ηη}, one
#               of the four is redundant, see shear2d.jl)
#
# Only Dtau carries a factor τ. For E and S^i the factor is in the geometric source. The
# dissipative fields are relaxed by operator splitting.

struct StateLayout2D
    names::Vector{Symbol}
    idx::Dict{Symbol,Int}

    iDtau::Int
    iSx::Int
    iSy::Int
    iE::Int

    hasNu::Bool
    iNux::Int
    iNuy::Int

    hasPi::Bool
    iPi::Int

    hasShear::Bool
    iPixx::Int
    iPixy::Int
    iPiyy::Int
    iPieta::Int

    hasM2::Bool
    iPQxx::Int
    iPQxy::Int
    iPQyy::Int
    iPQeta::Int
    iPiQ::Int
end

"""
    make_layout2d(; with_charge=true, with_bulk=true, with_shear=true, with_m2=false)

Build the state layout. The four conserved fields are always present. A sector that is off has
no fields in the state vector.
"""
function make_layout2d(; with_charge::Bool = true, with_bulk::Bool = true,
                         with_shear::Bool = true, with_m2::Bool = false)
    names = Symbol[:Dtau, :Sx, :Sy, :E]
    with_charge && append!(names, (:nux, :nuy))
    with_bulk   && push!(names, :Pi)
    with_shear  && append!(names, (:pixx, :pixy, :piyy, :pieta))
    # The charm second moment (consistent_m2), stored like the medium shear plus the trace
    # channel. It never enters the primitive recovery or the fluxes.
    with_m2     && append!(names, (:pQxx, :pQxy, :pQyy, :pQeta, :PiQ))

    idx = Dict(s => i for (i, s) in pairs(names))

    return StateLayout2D(
        names, idx,
        idx[:Dtau], idx[:Sx], idx[:Sy], idx[:E],
        with_charge, get(idx, :nux, 0), get(idx, :nuy, 0),
        with_bulk,   get(idx, :Pi, 0),
        with_shear,  get(idx, :pixx, 0), get(idx, :pixy, 0),
                     get(idx, :piyy, 0), get(idx, :pieta, 0),
        with_m2,     get(idx, :pQxx, 0), get(idx, :pQxy, 0),
                     get(idx, :pQyy, 0), get(idx, :pQeta, 0), get(idx, :PiQ, 0),
    )
end

@inline nvars(L::StateLayout2D) = length(L.names)

"""Physical dissipative fields of cell `i`, zero where absent."""
@inline function dissipatives_at(U::AbstractMatrix, i::Int, L::StateLayout2D)
    @inbounds begin
        nux   = L.hasNu    ? phys_from_stored(U[L.iNux,   i]) : 0.0
        nuy   = L.hasNu    ? phys_from_stored(U[L.iNuy,   i]) : 0.0
        Pi    = L.hasPi    ? phys_from_stored(U[L.iPi,    i]) : 0.0
        pixx  = L.hasShear ? phys_from_stored(U[L.iPixx,  i]) : 0.0
        pixy  = L.hasShear ? phys_from_stored(U[L.iPixy,  i]) : 0.0
        piyy  = L.hasShear ? phys_from_stored(U[L.iPiyy,  i]) : 0.0
        pieta = L.hasShear ? phys_from_stored(U[L.iPieta, i]) : 0.0
    end
    return nux, nuy, Pi, pixx, pixy, piyy, pieta
end
