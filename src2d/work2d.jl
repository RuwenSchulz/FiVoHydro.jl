# src2d/work2d.jl — preallocated work arrays, indexed by the flat cell index.

const NPRIM_REC_2D = 4      # yT, φ, ux, uy

mutable struct Work2D
    # cell-centered primitives
    yT::Vector{Float64}
    phi::Vector{Float64}
    mu::Vector{Float64}
    alpha::Vector{Float64}
    ux::Vector{Float64}
    uy::Vector{Float64}
    P::Vector{Float64}
    n::Vector{Float64}
    e::Vector{Float64}
    ok::Vector{Bool}          # not a BitVector: threads write single entries

    # Newton warm starts from the previous step
    x0_yT::Vector{Float64}
    x0_phi::Vector{Float64}
    x0_ux::Vector{Float64}
    x0_uy::Vector{Float64}

    # Values of the previous relaxation for the ∂_τ pieces of the drives. NaN means no previous
    # step, and the ∂_τ pieces are then dropped.
    ux_prev::Vector{Float64}
    uy_prev::Vector{Float64}
    alpha_prev::Vector{Float64}
    # for ∂_τT in the consistent first and second moments
    T_prev::Vector{Float64}
    # for ∂_τν in the charm second moment
    nux_prev::Vector{Float64}
    nuy_prev::Vector{Float64}

    # MUSCL slopes and face states, per direction
    sigx::Matrix{Float64}
    sigy::Matrix{Float64}
    ULpx::Matrix{Float64}
    URpx::Matrix{Float64}
    ULpy::Matrix{Float64}
    URpy::Matrix{Float64}

    ULcx::Matrix{Float64}
    URcx::Matrix{Float64}
    ULcy::Matrix{Float64}
    URcy::Matrix{Float64}

    Fhx::Matrix{Float64}
    Fhy::Matrix{Float64}

    S::Matrix{Float64}
    diss_snap::Matrix{Float64}   # pre-relaxation copy, for the upwind stencil
    k::Matrix{Float64}
    U1::Matrix{Float64}
    U2::Matrix{Float64}

    bad::Vector{Bool}
    bad_tmp::Vector{Bool}

    # per-thread scratch
    tmpFL::Vector{Vector{Float64}}
    tmpFR::Vector{Vector{Float64}}

    # kinematics used by the relaxation substep
    theta::Vector{Float64}
    vxC::Vector{Float64}
    vyC::Vector{Float64}

    # limited face-reconstructed gradient of alpha (see dissipation2d.jl)
    slope_tmp::Vector{Float64}
    alphaFx::Vector{Float64}
    alphaFy::Vector{Float64}
    gradAx::Vector{Float64}
    gradAy::Vector{Float64}

    # tracelessness residual of each cell
    shear_res::Vector{Float64}

    # diagnostics reduction buffers
    primfail_tls::Vector{Int}
    vacuum_tls::Vector{Int}
    primfail_i_tls::Vector{Int}
    primfail_reason_tls::Vector{PrimRecReason}
    primfail_resnorm_tls::Vector{Float64}
    amax_tls::Vector{Float64}
end

# The history (`x0_*`, `*_prev`) is seeded with NaN, the marker for "no previous step". Zeros would
# give a wrong ∂_τu on the first step. A caller that passes the same `work` to several
# `run_sim_2d!` calls keeps the history (`reset_history` in main2D.jl). maxthreadid() as in
# primrec2d.jl.
function Work2D(nvar::Int, Ntot::Int; nthreads::Int = Threads.maxthreadid())
    vec()  = zeros(Float64, Ntot)
    nanv() = fill(NaN, Ntot)
    mat()  = zeros(Float64, nvar, Ntot)
    pmat() = zeros(Float64, NPRIM_REC_2D, Ntot)

    Work2D(
        vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), fill(false, Ntot),
        nanv(), nanv(), nanv(), nanv(),
        nanv(), nanv(), nanv(), nanv(), nanv(), nanv(),
        pmat(), pmat(), pmat(), pmat(), pmat(), pmat(),
        mat(), mat(), mat(), mat(),
        mat(), mat(),
        mat(), mat(), mat(), mat(), mat(),
        fill(false, Ntot), fill(false, Ntot),
        [zeros(Float64, nvar) for _ in 1:nthreads],
        [zeros(Float64, nvar) for _ in 1:nthreads],
        vec(), vec(), vec(),
        vec(), vec(), vec(), vec(), vec(),
        vec(),
        zeros(Int, nthreads), zeros(Int, nthreads), zeros(Int, nthreads),
        fill(PRR_UNSET, nthreads), zeros(Float64, nthreads),
        zeros(Float64, nthreads),
    )
end
