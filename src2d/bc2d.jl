# src2d/bc2d.jl — boundary conditions.
#
# The transverse plane has no axis, so all four sides are plain outflow (zero-gradient)
# copies. `:periodic` serves the sound-wave benchmark.

"""
    apply_bc_2d!(U, g, L; bc = :outflow)

Fill the ghost cells. `bc` is `:outflow` or `:periodic`.
"""

function apply_bc_2d!(U::AbstractMatrix, g::Grid2D, L::StateLayout2D; bc::Symbol = :outflow)
    ng = g.nghost
    nv = nvars(L)
    ix0 = ng + 1; ix1 = ng + g.Nx
    iy0 = ng + 1; iy1 = ng + g.Ny

    if bc === :periodic
        @inbounds for k in 1:ng
            for iy in 1:g.Nytot
                iL = lin(g, ng + 1 - k, iy);  sL = lin(g, ix1 + 1 - k, iy)
                iR = lin(g, ix1 + k, iy);     sR = lin(g, ix0 - 1 + k, iy)
                for a in 1:nv
                    U[a,iL] = U[a,sL]; U[a,iR] = U[a,sR]
                end
            end
        end
        @inbounds for k in 1:ng
            for ix in 1:g.Nxtot
                iB = lin(g, ix, ng + 1 - k);  sB = lin(g, ix, iy1 + 1 - k)
                iT = lin(g, ix, iy1 + k);     sT = lin(g, ix, iy0 - 1 + k)
                for a in 1:nv
                    U[a,iB] = U[a,sB]; U[a,iT] = U[a,sT]
                end
            end
        end
        return nothing
    end

    # Outflow copies the nearest interior cell outward. The x faces come first, over the
    # full y extent with ghosts, then the y faces over the full x extent, so the corner
    # blocks take the x-edge values.
    @inbounds for k in 1:ng
        for iy in 1:g.Nytot
            iL = lin(g, ng + 1 - k, iy); sL = lin(g, ix0, iy)
            iR = lin(g, ix1 + k, iy);    sR = lin(g, ix1, iy)
            for a in 1:nv
                U[a,iL] = U[a,sL]; U[a,iR] = U[a,sR]
            end
        end
    end
    @inbounds for k in 1:ng
        for ix in 1:g.Nxtot
            iB = lin(g, ix, ng + 1 - k); sB = lin(g, ix, iy0)
            iT = lin(g, ix, iy1 + k);    sT = lin(g, ix, iy1)
            for a in 1:nv
                U[a,iB] = U[a,sB]; U[a,iT] = U[a,sT]
            end
        end
    end
    return nothing
end
