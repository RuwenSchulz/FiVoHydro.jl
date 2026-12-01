# src/work.jl: work arrays

mutable struct Work1D
    yT::Vector{Float64}
    phi::Vector{Float64}
    mu::Vector{Float64}
    alpha::Vector{Float64}
    y::Vector{Float64}
    y_prev::Vector{Float64}
    P::Vector{Float64}
    n::Vector{Float64}
    e::Vector{Float64}
    ok::Vector{Bool}          # not a BitVector: threads write single entries

    x0_yT::Vector{Float64}
    x0_phi::Vector{Float64}
    x0_y::Vector{Float64}

    σp::Matrix{Float64}
    ULp::Matrix{Float64}
    URp::Matrix{Float64}

    ULc::Matrix{Float64}
    URc::Matrix{Float64}
    Fh::Matrix{Float64}

    S::Matrix{Float64}
    k::Matrix{Float64}
    U1::Matrix{Float64}
    U2::Matrix{Float64}

    bad::Vector{Bool}
    bad_tmp::Vector{Bool}

    tmpFL::Vector{Vector{Float64}}
    tmpFR::Vector{Vector{Float64}}

    theta::Vector{Float64}
    vC::Vector{Float64}
    vF::Vector{Float64}
    dvdr::Vector{Float64}

    alphaF::Vector{Float64}
    gradAlpha::Vector{Float64}

    alpha_tmp::Vector{Float64}
    nur_tmp::Vector{Float64}
    n_tmp::Vector{Float64}

    visc_tmp1::Vector{Float64}
    visc_tmp2::Vector{Float64}
    visc_tmp3::Vector{Float64}

    primfail_tls::Vector{Int}
    primfail_i_tls::Vector{Int}
    primfail_tau_tls::Vector{Float64}
    primfail_Dtau_tls::Vector{Float64}
    primfail_Sr_tls::Vector{Float64}
    primfail_E_tls::Vector{Float64}
    primfail_nur_stored_tls::Vector{Float64}
    primfail_Pi_stored_tls::Vector{Float64}
    primfail_piR_stored_tls::Vector{Float64}
    primfail_piEta_stored_tls::Vector{Float64}
    primfail_reason_tls::Vector{PrimRecReason}
    primfail_iters_tls::Vector{Int}
    primfail_resnorm_tls::Vector{Float64}
    bad_tls::Vector{Bool}
    amax_tls::Vector{Float64}
    kmax_tls::Vector{Float64}

    # α of the previous step, for the ∂τα part of ∇^⟨r⟩α = u_τ² ∂rα + u^r u^τ ∂τα
    alpha_prev::Vector{Float64}

    # T of the previous step, for the ∂_τT in the sources of `consistent_fm`
    T_prev::Vector{Float64}

    # ∂_τ u^r, built once per relaxation step and used by the charge and viscous blocks
    durdtau::Vector{Float64}
    durdtau_tmp::Vector{Float64}
end

function make_work(U)
    Nvars, Ntot = size(U)
    # `Threads.@threads` may run on the interactive thread, so threadid() can exceed nthreads().
    nt = Threads.nthreads() + Threads.nthreads(:interactive)
    return Work1D(
        # yT, phi, mu, alpha, y, y_prev. NaN in y_prev means there is no previous step yet.
        zeros(Ntot), zeros(Ntot), zeros(Ntot), zeros(Ntot), zeros(Ntot), fill(NaN, Ntot),
        zeros(Ntot), zeros(Ntot), zeros(Ntot), fill(false, Ntot),

        fill(log(0.25), Ntot), zeros(Ntot), zeros(Ntot),

        zeros(3, Ntot),
        zeros(3, Ntot-1),
        zeros(3, Ntot-1),

        zeros(Nvars, Ntot-1),
        zeros(Nvars, Ntot-1),
        zeros(Nvars, Ntot-1),

        zeros(Nvars, Ntot),
        zeros(Nvars, Ntot),
        similar(U),
        similar(U),

        fill(false, Ntot),
        fill(false, Ntot),

        [zeros(Nvars) for _ in 1:nt],
        [zeros(Nvars) for _ in 1:nt],

        zeros(Ntot),
        zeros(Ntot),
        zeros(Ntot),
        zeros(Ntot),

        zeros(Ntot-1),
        zeros(Ntot),

        zeros(Ntot),
        zeros(Ntot),
        zeros(Ntot),

        zeros(Ntot),
        zeros(Ntot),
        zeros(Ntot),

        zeros(Int, nt),
        zeros(Int, nt),
        zeros(nt),
        zeros(nt),
        zeros(nt),
        zeros(nt),
        zeros(nt),
        zeros(nt),
        zeros(nt),
        zeros(nt),
        fill(PRR_UNSET, nt),
        zeros(Int, nt),
        fill(NaN, nt),
        fill(false, nt),
        fill(1e-30, nt),
        fill(0.0, nt),
        fill(NaN, Ntot),   # alpha_prev
        fill(NaN, Ntot),   # T_prev
        zeros(Ntot), zeros(Ntot),   # durdtau, durdtau_tmp
    )
end

# --- fill the primitive cache from U, needed for the first time step ---
function prime_work_from_U!(work::Work1D, U, grid, τ, model::IdealDiffViscModel)
    L   = layout(model)
    eos = model.eos
    Ntot = size(U,2)

    Threads.@threads for i in 1:Ntot
        tid = Threads.threadid()
        wpr = model.primrec.work[tid]

        D  = safe_div(U[L.iDtau, i], τ)
        Sr = U[L.iSr,i]
        E  = U[L.iE,i]

        nur_phys = (L.hasNur ? phys_from_stored(U[L.iNur,i]) : 0.0)
        Pi_phys  = (L.hasPi  ? phys_from_stored(U[L.iPi,i])  : 0.0)
        piR_phys = (L.hasPiR ? phys_from_stored(U[L.iPiR,i]) : 0.0)
        piEta_phys = (L.hasPiEta ? phys_from_stored(U[L.iPiEta,i]) : 0.0)

        T, μ, ur, n, e, P, ok = cons_to_prim_ideal_phi_diff_visc!(
            wpr, D, Sr, E, nur_phys, Pi_phys, piR_phys, piEta_phys, grid.rC[i], τ, eos;
            yT0=work.x0_yT[i], φ0=work.x0_phi[i], y0=work.x0_y[i],
            maxit=80
        )

        if ok
            Tm = max(T, T_MIN)
            φ  = clamp((μ - hq_mass(eos)) / Tm, -PHI_CAP, PHI_CAP)

            work.yT[i]    = log(Tm)
            work.phi[i]   = φ
            work.mu[i]    = μ
            work.alpha[i] = μ / Tm
            work.y[i]     = asinh(ur)

            work.P[i]     = P
            work.n[i]     = n
            work.e[i]     = e
            work.ok[i]    = true

            uτ = sqrt(1 + ur^2)
            work.vC[i]    = safe_div(ur, uτ)

            work.x0_yT[i]  = work.yT[i]
            work.x0_phi[i] = work.phi[i]
            work.x0_y[i]   = work.y[i]
        else
            # vacuum state
            Tv = T_MIN
            μv = 0.0
            Pv, _, ev = eos_Pne(Tv, μv, eos)

            work.yT[i]    = log(Tv)
            work.phi[i]   = 0.0
            work.mu[i]    = μv
            work.alpha[i] = 0.0
            work.y[i]     = 0.0

            work.P[i]     = Pv
            work.n[i]     = 0.0
            work.e[i]     = max(ev, 0.0)
            work.ok[i]    = true

            work.vC[i]    = 0.0

            # reset the initial guess of the Newton solver
            work.x0_yT[i]  = work.yT[i]
            work.x0_phi[i] = 0.0
            work.x0_y[i]   = 0.0
        end
    end

    # the axis cell starts from u^r = 0
    i0 = grid.nghost + 1
    work.y[i0]  = 0.0
    work.vC[i0] = 0.0
    return nothing
end
