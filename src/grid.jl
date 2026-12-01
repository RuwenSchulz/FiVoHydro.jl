# src/grid.jl: the radial grid

struct Grid1D
    Nr::Int
    nghost::Int
    rmin::Float64
    rmax::Float64
    dr::Float64
    rC::Vector{Float64}  # cell centres
    rF::Vector{Float64}  # faces
end

"""
    make_grid(Nr; rmax=15.0, nghost=3) -> Grid1D

Uniform radial grid of `Nr` cells up to `rmax` (fm). The axis r = 0 is a cell face, so the
physical cell centres are at (i - 1/2)dr. There are `nghost` ghost cells on both sides.
"""
function make_grid(Nr::Int; rmax::Float64 = 15.0, nghost::Int = 3)
    @assert Nr > 32
    dr   = rmax / Nr
    rmin = 0.0
    Ntot = Nr + 2*nghost

    rC = [ (rmin - nghost*dr) + (i - 0.5)*dr for i in 1:Ntot ]
    rF = [ (rmin - nghost*dr) + (i - 1)*dr   for i in 1:(Ntot + 1) ]

    return Grid1D(Nr, nghost, rmin, rmax, dr, rC, rF)
end
