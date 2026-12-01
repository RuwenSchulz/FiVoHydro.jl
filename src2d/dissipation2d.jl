# src2d/dissipation2d.jl — Navier–Stokes targets and Israel–Stewart relaxation in 2+1D.
#
# The equations, term by term with their switches, are in docs/equations2d.md.
#
# Shear tensor. Milne coordinates (τ, x, y, η) with g = diag(-1, 1, 1, τ²), u^η = 0, ∂_η = 0.
# With D = u^α ∂_α and the four-acceleration a^μ = Du^μ,
#
#     θ      = ∂_τ u^τ + ∂_x u^x + ∂_y u^y + u^τ/τ
#     σ^{ij} = ½(∂_i u^j + ∂_j u^i) + ½(u^i a^j + u^j a^i) - ⅓(δ^{ij} + u^i u^j) θ
#     σ^η_η  = τ²σ^{ηη} = u^τ/τ - θ/3
#
# The Navier–Stokes values are π_NS = -2ησ and Π_NS = -ζθ. For Bjorken flow σ^η_η = 2/(3τ), so
# π^η_η = -4η/(3τ) and the longitudinal pressure is reduced.
#
# Projected derivative. With u_α π^{αβ} = 0 and g_{αβ} π^{αβ} = 0,
#
#     Δ^{ij}_{αβ} Dπ^{αβ} = Dπ^{ij} - u^i c^j - u^j c^i
#     c^j = π^{jβ} a_β    = -π^{jτ}a^τ + π^{jx}a^x + π^{jy}a^y
#
# The correction vanishes where u^i = 0.
#
# Charge. With u_ν ν^ν = 0,
#
#     ν_NS^i     = -κ Δ^{iν}∂_ν α = -κ(∂_i α + u^i Dα)
#     Δ^i_ν Dν^ν = Dν^i - u^i (ν·a),      ν·a = -ν^τ a^τ + ν^x a^x + ν^y a^y
#
# The dissipative fields are advected here by upwinding (`relax_advect_*`). The alternative,
# as passive scalars in the finite-volume flux (`advect_*`), is off by default.

# ---- transport coefficients (wrappers on the models of src/primitives.jl) ----

@inline function _thermo_2d(T, μ, n, e, P, eos)
    local_thermo(T, μ, n, e, P, eos)
end

@inline function shear_coeffs_2d(T, μ, n, e, P, model::IdealDiffVisc2DModel)
    model.enable_shear || return (0.0, 0.0, 0.0)
    th = _thermo_2d(T, μ, n, e, P, model.eos)
    η  = viscosity(T, th, model.shear)
    τπ = τ_shear(T, th, model.shear)
    δπ = model.deltaShear_factor * τπ
    return η, τπ, δπ
end

@inline function bulk_coeffs_2d(T, μ, n, e, P, model::IdealDiffVisc2DModel)
    model.enable_bulk || return (0.0, 0.0)
    th = _thermo_2d(T, μ, n, e, P, model.eos)
    ζ  = bulk_viscosity(T, th, model.bulk)
    τΠ = τ_bulk(T, th, model.bulk)
    return ζ, τΠ
end

# ---- kinematics ----

"""
    kinematics_2d(work, g, i, Δ, τ) -> (θ, ax, ay, aτ, dxux, dxuy, dyux, dyuy)

Expansion scalar, four-acceleration and velocity gradients at cell `i`. `∂_τ u^i` is the
difference to `work.ux_prev` and `work.uy_prev` over `Δ`, and zero when they are NaN.
"""
@inline function kinematics_2d(work::Work2D, g::Grid2D, i::Int, Δ::Float64, τ::Float64)
    invdx = 1/(2*g.dx); invdy = 1/(2*g.dy)
    ixm = i - g.Nytot; ixp = i + g.Nytot

    @inbounds begin
        dxux = (work.ux[ixp] - work.ux[ixm]) * invdx
        dxuy = (work.uy[ixp] - work.uy[ixm]) * invdx
        dyux = (work.ux[i+1] - work.ux[i-1]) * invdy
        dyuy = (work.uy[i+1] - work.uy[i-1]) * invdy

        ux = work.ux[i]; uy = work.uy[i]
        uτ = sqrt(1 + ux*ux + uy*uy)

        uxp = work.ux_prev[i]; uyp = work.uy_prev[i]
        have_prev = isfinite(uxp) && isfinite(uyp)
        dtux = have_prev ? (ux - uxp)/Δ : 0.0
        dtuy = have_prev ? (uy - uyp)/Δ : 0.0
        dtuτ = (ux*dtux + uy*dtuy) * safe_inv(uτ)      # u^τ = sqrt(1 + u_⊥²)

        θ = dtuτ + dxux + dyuy + uτ*safe_inv(τ)

        ax = uτ*dtux + ux*dxux + uy*dyux
        ay = uτ*dtuy + ux*dxuy + uy*dyuy
        aτ = (ux*ax + uy*ay) * safe_inv(uτ)            # u·a = 0
    end
    return θ, ax, ay, aτ, dxux, dxuy, dyux, dyuy
end

"""
    ns_shear_target_2d(ux, uy, uτ, τ, θ, ax, ay, dxux, dxuy, dyux, dyuy, η)
        -> (pixx_NS, pixy_NS, piyy_NS, pieta_NS)

`π_NS^{ij} = -2η σ^{ij}` and `π_NS^η_η = -2η(u^τ/τ - θ/3)`. With `η = -0.5` it returns σ itself.
The solver takes `pieta` from the traceless projection. `pieta_NS` serves the tests and the
contractions of σ.
"""
@inline function ns_shear_target_2d(ux::Float64, uy::Float64, uτ::Float64, τ::Float64,
                                    θ::Float64, ax::Float64, ay::Float64,
                                    dxux::Float64, dxuy::Float64,
                                    dyux::Float64, dyuy::Float64, η::Float64)
    third = θ/3
    σxx = dxux + ux*ax - third*(1 + ux*ux)
    σyy = dyuy + uy*ay - third*(1 + uy*uy)
    σxy = 0.5*(dxuy + dyux) + 0.5*(ux*ay + uy*ax) - third*(ux*uy)
    σeta = uτ*safe_inv(τ) - third

    return (-2η*σxx, -2η*σxy, -2η*σyy, -2η*σeta)
end

"""
    ns_diffusion_target_2d(ux, uy, uτ, dxa, dya, dta, κ) -> (nux_NS, nuy_NS)

`ν_NS^i = -κ ∇^{⟨i⟩}α = -κ(∂_i α + u^i Dα)` with `Dα = u^τ∂_τα + u^k∂_kα`.
"""
@inline function ns_diffusion_target_2d(ux::Float64, uy::Float64, uτ::Float64,
                                        dxa::Float64, dya::Float64, dta::Float64,
                                        κ::Float64)
    Dα = uτ*dta + ux*dxa + uy*dya
    return (-κ*(dxa + ux*Dα), -κ*(dya + uy*Dα))
end

"""
    compute_alpha_grad_fv_2d!(work, g; limiter=mc_limiter)

Gradient of the fugacity `α` in both directions: limited slopes, then face values, then the
difference of the two faces. A plain central difference oscillates where `α` is steep, and
the oscillating `ν_NS` makes the primitive recovery fail.
"""
function compute_alpha_grad_fv_2d!(work::Work2D, g::Grid2D; limiter = mc_limiter)
    ng = g.nghost
    a = work.alpha

    for (dir, st, face, grad, invd) in ((:x, g.Nytot, work.alphaFx, work.gradAx, 1/g.dx),
                                        (:y, 1,       work.alphaFy, work.gradAy, 1/g.dy))
        sl = work.slope_tmp
        fill!(sl, 0.0); fill!(face, 0.0); fill!(grad, 0.0)

        lo, hi = (dir === :x) ? (2, g.Nxtot-1) : (1, g.Nxtot)
        ylo, yhi = (dir === :x) ? (1, g.Nytot) : (2, g.Nytot-1)
        @inbounds for ix in lo:hi, iy in ylo:yhi
            i = lin(g, ix, iy)
            sl[i] = limiter(a[i] - a[i-st], a[i+st] - a[i])
        end

        flo, fhi = (dir === :x) ? (1, g.Nxtot-1) : (1, g.Nxtot)
        gylo, gyhi = (dir === :x) ? (1, g.Nytot) : (1, g.Nytot-1)
        @inbounds for ix in flo:fhi, iy in gylo:gyhi
            i = lin(g, ix, iy); ip = i + st
            k    = (dir === :x) ? ix : iy
            kmax = (dir === :x) ? g.Nxtot : g.Nytot
            if k <= ng || k >= kmax - ng
                face[i] = 0.5*(a[i] + a[ip])
            else
                face[i] = 0.5*((a[i] + 0.5*sl[i]) + (a[ip] - 0.5*sl[ip]))
            end
        end

        @inbounds for ix in (ng+1):(ng+g.Nx), iy in (ng+1):(ng+g.Ny)
            i = lin(g, ix, iy)
            grad[i] = (face[i] - face[i-st]) * invd
        end
    end
    return nothing
end

# ---- the relaxation substep: one driver and one function per sector and cell ----

"""
    relax_dissipative_2d!(U, g, τ, Δ, model, work)

Operator-split relaxation of `(Π, π^{ij}, ν^i)`, and of the charm second moment
`(π_Q^{ij}, Π_Q)` when `consistent_m2` is on, toward the Navier–Stokes values. It is applied
once after a full RK step. Backward Euler in the comoving derivative with `A = τ_π u^τ/Δ`,
the `δ_ππ θ` damping in the denominator, and the second-order couplings explicit in the
numerator. Returns the number of interior cells.
"""
function relax_dissipative_2d!(U::AbstractMatrix, g::Grid2D, τ::Float64, Δ::Float64,
                               model::IdealDiffVisc2DModel, work::Work2D)
    L = model.layout
    (model.enable_shear || model.enable_bulk || model.enable_diff) || return 0
    ng = g.nghost

    # Snapshot before the in-place updates, because the upwind stencil reads neighbours.
    copyto!(work.diss_snap, U)
    Q = work.diss_snap
    model.enable_diff && compute_alpha_grad_fv_2d!(work, g)
    invdx = 1/g.dx; invdy = 1/g.dy

    # Upwind u^k ∂_k of the stored row `a` at cell `i`.
    @inline function upw(a::Int, i::Int, ux::Float64, uy::Float64)
        @inbounds begin
            dqx = ux >= 0 ? (Q[a,i] - Q[a,i-g.Nytot])*invdx : (Q[a,i+g.Nytot] - Q[a,i])*invdx
            dqy = uy >= 0 ? (Q[a,i] - Q[a,i-1])*invdy       : (Q[a,i+1] - Q[a,i])*invdy
        end
        return ux*dqx + uy*dqy
    end

    # :greedy for load balance, as in `_primitive_pass!` (rhs2d.jl)
    @inbounds Threads.@threads :greedy for ix in (ng+1):(ng+g.Nx)
        for iy in (ng+1):(ng+g.Ny)
            i = lin(g, ix, iy)
            work.ok[i] || continue

            ux = work.ux[i]; uy = work.uy[i]
            uτ = sqrt(1 + ux*ux + uy*uy)

            # θ, a^i, a^τ and the velocity gradients, shared by all sectors
            kin = kinematics_2d(work, g, i, Δ, τ)

            T = exp(work.yT[i]); μ = work.mu[i]
            n = work.n[i]; e = work.e[i]; P = work.P[i]

            if model.enable_bulk && L.hasPi
                relax_bulk_cell_2d!(U, i, model, ux, uy, uτ, τ, kin, T, μ, n, e, P, Δ, upw)
            end
            if model.enable_shear && L.hasShear
                relax_shear_cell_2d!(U, i, model, ux, uy, uτ, τ, kin, T, μ, n, e, P, Δ, upw)
            end
            if model.enable_diff && L.hasNu
                relax_charge_cell_2d!(U, Q, i, g, work, model, ux, uy, uτ, τ, kin, T, μ, n,
                                      Δ, upw, invdx, invdy)
            end
        end
    end

    # The state this step relaxed with, for the ∂_τ of the next step.
    copyto!(work.ux_prev, work.ux)
    copyto!(work.uy_prev, work.uy)
    copyto!(work.alpha_prev, work.alpha)
    @inbounds for j in eachindex(work.T_prev)
        work.T_prev[j] = exp(work.yT[j])
    end
    # ν^i for the ∂_τν of the charm second moment.
    if model.consistent_m2 && model.layout.hasNu
        @inbounds for j in 1:g.Ntot
            work.nux_prev[j] = phys_from_stored(U[model.layout.iNux, j])
            work.nuy_prev[j] = phys_from_stored(U[model.layout.iNuy, j])
        end
    end


    return g.Nx*g.Ny
end

# ---- bulk ----
"""
    relax_bulk_cell_2d!(U, i, model, ux, uy, uτ, τ, kin, T, μ, n, e, P, Δ, upw)

    τ_Π (u^τ ∂_τ + u^k ∂_k) Π + Π = −ζ θ − δ_ΠΠ θ Π − λ_Ππ π:σ

Backward Euler in `u^τ∂_τ` with `A = τ_Π u^τ/Δ`. The transverse advection is upwinded from the
snapshot (`relax_advect_Pi`). Then come the guard `P + Π ≥ 0.01 P` and the optional clip
`Pi_clip_factor`.
"""
@inline function relax_bulk_cell_2d!(U::AbstractMatrix, i::Int, model::IdealDiffVisc2DModel,
                                     ux::Float64, uy::Float64, uτ::Float64, τ::Float64, kin,
                                     T::Float64, μ::Float64, n::Float64, e::Float64, P::Float64,
                                     Δ::Float64, upw)
    L = model.layout
    θ = kin[1]
    @inbounds begin
        Pi_new = phys_from_stored(U[L.iPi,i])
        ζ, τΠ = bulk_coeffs_2d(T, μ, n, e, P, model)
        ΠNS = -ζ*θ
        A   = safe_div(τΠ*uτ, Δ)
        advΠ = model.relax_advect_Pi ? -τΠ*upw(L.iPi, i, ux, uy) : 0.0
        # The second-order couplings, both 0 by default: −δ_ΠΠ θ Π in the denominator and
        # −λ_Ππ π:σ explicit, with the shear before its own update. The sign is for the
        # mostly-plus metric. DNMR write +λ_Ππ π:σ in the mostly-minus metric.
        δΠ = model.deltaPi_factor * τΠ
        if model.lambda_Pi_pi_factor != 0.0 && model.enable_shear && L.hasShear
            θ_, ax, ay, _, dxux, dxuy, dyux, dyuy = kin
            σxx, σxy, σyy, ση = ns_shear_target_2d(ux, uy, uτ, τ, θ_, ax, ay, dxux, dxuy, dyux, dyuy, -0.5)
            πσ, _, _, _ = pi_sigma_contractions_2d(ux, uy,
                phys_from_stored(U[L.iPixx,i]), phys_from_stored(U[L.iPixy,i]),
                phys_from_stored(U[L.iPiyy,i]), phys_from_stored(U[L.iPieta,i]), σxx, σxy, σyy, ση)
            advΠ -= model.lambda_Pi_pi_factor * τΠ * πσ
        end
        Pi_new = δΠ == 0.0 ? (A*Pi_new + ΠNS + advΠ)/(A + 1) :
                             (A*Pi_new + ΠNS + advΠ)/max(A + 1 + δΠ*θ, 0.5*(A + 1))
        # Keep P + Π > 0. A negative total pressure makes the effective enthalpy and the
        # sound speed meaningless.
        Pi_new = max(Pi_new, -0.99*max(P, 0.0))
        if model.Pi_clip_factor > 0
            cap = model.Pi_clip_factor * abs(P)
            Pi_new = clamp(Pi_new, -cap, cap)
        end
        U[L.iPi,i] = stored_from_phys(Pi_new)
    end
    return nothing
end

# ---- shear ----
"""
    relax_shear_cell_2d!(U, i, model, ux, uy, uτ, τ, kin, T, μ, n, e, P, Δ, upw)

    τ_π (u^τ ∂_τ + u^k ∂_k) π^{ij} + π^{ij}
        = −2η σ^{ij} − δ_ππ θ π^{ij} + τ_π (u^i c^j + u^j c^i)
          − τ_ππ π^{λ⟨i}σ^{j⟩}_λ − λ_πΠ Π σ^{ij} − 2τ_π π^{λ⟨i}ω_λ^{j⟩},   c^j = π^{jβ} a_β

The term with `c^j` comes from the projector `Δ^{ij}_{αβ}` on `Dπ^{αβ}` (file header). Evolves
`(π^{xx}, π^{xy}, π^{yy})` and sets `π^η_η` from tracelessness.
"""
@inline function relax_shear_cell_2d!(U::AbstractMatrix, i::Int, model::IdealDiffVisc2DModel,
                                      ux::Float64, uy::Float64, uτ::Float64, τ::Float64, kin,
                                      T::Float64, μ::Float64, n::Float64, e::Float64, P::Float64,
                                      Δ::Float64, upw)
    L = model.layout
    θ, ax, ay, aτ, dxux, dxuy, dyux, dyuy = kin
    @inbounds begin
        η, τπ, δπ = shear_coeffs_2d(T, μ, n, e, P, model)

        pixx = phys_from_stored(U[L.iPixx,i])
        pixy = phys_from_stored(U[L.iPixy,i])
        piyy = phys_from_stored(U[L.iPiyy,i])
        pieta = phys_from_stored(U[L.iPieta,i])

        nsxx, nsxy, nsyy, _ = ns_shear_target_2d(ux, uy, uτ, τ, θ, ax, ay,
                                                 dxux, dxuy, dyux, dyuy, η)

        # c^j = π^{jβ}Du_β, the correction of the projected comoving derivative
        Π = shear_tensor_contravariant_2d(ux, uy, uτ, τ, pixx, pixy, piyy, pieta)
        cx = -Π.tx*aτ + Π.xx*ax + Π.xy*ay
        cy = -Π.ty*aτ + Π.xy*ax + Π.yy*ay

        A = safe_div(τπ*uτ, Δ)
        # Without the floor a large compression (θ < 0) could make the denominator vanish.
        # The floor limits the effect of δ_ππ θ to a factor 2.
        den = max(A + 1 + δπ*θ, 0.5*(A + 1))

        pd = model.shear_projected_deriv ? τπ : 0.0
        ra = model.relax_advect_pi
        axx = ra ? -τπ*upw(L.iPixx, i, ux, uy) : 0.0
        axy = ra ? -τπ*upw(L.iPixy, i, ux, uy) : 0.0
        ayy = ra ? -τπ*upw(L.iPiyy, i, ux, uy) : 0.0

        # Vorticity coupling 2τ_π π^{λ⟨i}ω_λ^{j⟩} on the left-hand side (terms.shear_vorticity,
        # off by default). Its coefficient is fixed by the kinetic derivation: DNMR write
        # +2τ_π π_λ^⟨μ ω^ν⟩λ on the right in the mostly-minus metric. It vanishes for a radial
        # flow. The charm second moment uses the same function.
        if model.terms.shear_vorticity
            iuτ = safe_inv(uτ)
            dtux = (ax - ux*dxux - uy*dyux) * iuτ           # a^i = u^m ∂_m u^i
            dtuy = (ay - ux*dxuy - uy*dyuy) * iuτ
            wxx, wxy, wyy = vorticity_coupling_2d(ux, uy, uτ, τ, pixx, pixy, piyy, pieta,
                                                  ax, ay, dtux, dtuy, dxux, dxuy, dyux, dyuy)
            axx -= τπ*wxx; axy -= τπ*wxy; ayy -= τπ*wyy
        end

        # The couplings τ_ππ π^{λ⟨i}σ^{j⟩}_λ + λ_πΠ Π σ^{ij} on the left-hand side, both 0 by
        # default. DNMR write −τ_ππ π^⟨μ_λσ^ν⟩λ + λ_πΠ Πσ^μν on the right in the mostly-minus
        # metric; in the mostly-plus metric the second one changes sign. Both are explicit,
        # with the shear before and the bulk after its update. The projection of the
        # symmetrised contraction is c_ij − Δ^{ij} π:σ/3 (`pi_sigma_contractions_2d`).
        if model.taupi_pi_factor != 0.0 || model.lambda_pi_Pi_factor != 0.0
            σxx, σxy, σyy, ση = ns_shear_target_2d(ux, uy, uτ, τ, θ, ax, ay, dxux, dxuy, dyux, dyuy, -0.5)
            if model.taupi_pi_factor != 0.0
                τππ = model.taupi_pi_factor * τπ
                πσ, c_xx, c_xy, c_yy = pi_sigma_contractions_2d(ux, uy, pixx, pixy, piyy, pieta,
                                                                σxx, σxy, σyy, ση)
                axx -= τππ*(c_xx - (1 + ux*ux)*πσ/3)
                axy -= τππ*(c_xy - (ux*uy)*πσ/3)
                ayy -= τππ*(c_yy - (1 + uy*uy)*πσ/3)
            end
            if model.lambda_pi_Pi_factor != 0.0 && model.enable_bulk && L.hasPi
                λΠ = model.lambda_pi_Pi_factor * τπ * phys_from_stored(U[L.iPi,i])
                axx -= λΠ*σxx; axy -= λΠ*σxy; ayy -= λΠ*σyy
            end
        end

        pixx = (A*pixx + nsxx + pd*(2*ux*cx)      + axx) / den
        pixy = (A*pixy + nsxy + pd*(ux*cy + uy*cx) + axy) / den
        piyy = (A*piyy + nsyy + pd*(2*uy*cy)      + ayy) / den

        if model.pi_clip_factor > 0
            cap = model.pi_clip_factor * abs(P)
            pixx = clamp(pixx, -cap, cap)
            pixy = clamp(pixy, -cap, cap)
            piyy = clamp(piyy, -cap, cap)
        end

        # tracelessness gives pieta
        pieta_new, _ = project_shear_traceless_2d(ux, uy, uτ, pixx, pixy, piyy, pieta)

        U[L.iPixx,i]  = stored_from_phys(pixx)
        U[L.iPixy,i]  = stored_from_phys(pixy)
        U[L.iPiyy,i]  = stored_from_phys(piyy)
        U[L.iPieta,i] = stored_from_phys(pieta_new)
    end
    return nothing
end

# ---- charge diffusion (the charm first moment) ----
"""
    relax_charge_cell_2d!(U, Q, i, g, work, model, ux, uy, uτ, τ, kin, T, μ, n,
                          Δ, upw, invdx, invdy)

    τ_n (u^τ ∂_τ + u^k ∂_k) ν^i + ν^i
        = w·[ −κ ∇^⟨i⟩α − s^i_consistent ] + τ_n u^i (ν·a)

`w` is the vacuum ramp in the density, which also multiplies `τ_n`. `s` is the consistent
first-moment source (`consistent_fm`), written on the left-hand side of the row, so it enters
here with a minus. The last term is the projector acting on `Dν`. Every drive term has a
`Terms2D` switch. The charm second moment of the same cell follows if `consistent_m2` is on.
"""
@inline function relax_charge_cell_2d!(U::AbstractMatrix, Q::AbstractMatrix, i::Int,
                                       g::Grid2D, work::Work2D, model::IdealDiffVisc2DModel,
                                       ux::Float64, uy::Float64, uτ::Float64, τ::Float64, kin,
                                       T::Float64, μ::Float64, n::Float64,
                                       Δ::Float64, upw, invdx::Float64, invdy::Float64)
    L = model.layout
    θ, ax, ay, aτ, dxux, dxuy, dyux, dyuy = kin
    @inbounds begin
        wv = vacuum_weight_2d(n, model)
        if wv <= 0.0
            # vacuum: no charge and no current
            U[L.iNux,i] = 0.0
            U[L.iNuy,i] = 0.0
            return nothing
        end

        κ, τn, δN = diff_coeffs_2d(T, μ, n, model)

        nux = phys_from_stored(U[L.iNux,i])
        nuy = phys_from_stored(U[L.iNuy,i])

        # ∇^{⟨i⟩}α = ∂_i α + u^i Dα with the limited gradient
        dxa = work.gradAx[i]
        dya = work.gradAy[i]
        αp  = work.alpha_prev[i]
        dta = isfinite(αp) ? (work.alpha[i] - αp)/Δ : 0.0

        # −κ∇^⟨i⟩α, the fugacity drive
        nsx, nsy = model.terms.nu_gradalpha ?
                   ns_diffusion_target_2d(ux, uy, uτ, dxa, dya, dta, κ) : (0.0, 0.0)

        # The consistent first moment (hq_consistent_firstmoment2d.jl). Its sources carry the
        # same vacuum ramp as ν_NS, because an unramped drive makes |ν|/n diverge in the
        # dilute tail.
        if model.consistent_fm
            Tp = work.T_prev[i]
            # Without a previous step ∂_τT is dropped, as kinematics_2d does for ∂_τu^i.
            dtT = isfinite(Tp) ? (T - Tp)/Δ : 0.0
            dxT = (exp(work.yT[i+g.Nytot]) - exp(work.yT[i-g.Nytot]))/(2*g.dx)
            dyT = (exp(work.yT[i+1])       - exp(work.yT[i-1]))/(2*g.dy)
            h, hp = hq_h_hprime_2d(T, model.eos)
            dn_dT = hq_dn_dT_2d(T, n, model.eos)
            Ds    = safe_div(model.kappa_coeff, T) / fmGeV   # D_s from D_sT
            csx, csy = consistent_fm_source_2d(ux, uy, uτ, T, dxT, dyT, dtT,
                                               nux, nuy, n, dn_dT, τn, Ds, h, hp,
                                               θ, ax, ay, dxux, dxuy, dyux, dyuy;
                                               terms = model.terms)
            # The source is on the left-hand side, τ_n Δ Dν + ν + κ∇^⟨i⟩α + s = 0, so it is
            # subtracted from the drive.
            nsx -= csx; nsy -= csy
        end

        nsx *= wv; nsy *= wv        # ramp the drive

        # The ramp also multiplies τ_n and δ_N (vacuum_ramp_relax). With the full τ_n a current
        # made earlier stays in the tail while n drops, |ν|/n diverges and the charge row
        # n u^τ + ν^τ = J^τ has no solution. The fixed point wv·ν_NS does not change, only the
        # rate of approach. The ramp band can reach above the freeze-out temperature.
        # `vacuum_ramp_relax = false` keeps the full τ_n.
        if model.vacuum_ramp_relax
            τn = wv*τn; δN = wv*δN
        end

        # ν·a with ν^τ from orthogonality
        nut = nu_tau_2d(ux, uy, uτ, nux, nuy)
        nua = -nut*aτ + nux*ax + nuy*ay

        A = safe_div(τn*uτ, Δ)
        den = max(A + 1 + δN*θ, 0.5*(A + 1))   # floor as in the shear update

        pdn = model.diff_projected_deriv ? τn : 0.0
        anx = model.relax_advect_nu ? -τn*upw(L.iNux, i, ux, uy) : 0.0
        any_ = model.relax_advect_nu ? -τn*upw(L.iNuy, i, ux, uy) : 0.0
        nux = (A*nux + nsx + pdn*ux*nua + anx) / den
        nuy = (A*nuy + nsy + pdn*uy*nua + any_) / den

        # causality guard |ν| ≤ nu_clip_factor n u^τ
        if model.nu_clip_factor > 0
            cap = model.nu_clip_factor * max(n, 0.0) * uτ
            mag = hypot(nux, nuy)
            if mag > cap && mag > TINY
                sc = cap/mag
                nux *= sc; nuy *= sc
            end
        end

        U[L.iNux,i] = stored_from_phys(nux)
        U[L.iNuy,i] = stored_from_phys(nuy)

        # The second moment gets the ramped τ_n, so for n < vacuum_n_hi its τ_M, η_M and η̄
        # carry the same weight.
        if model.consistent_m2 && L.hasM2
            relax_charm_m2_cell_2d!(U, Q, i, g, work, model, ux, uy, uτ, τ, kin, T, n, τn,
                                    nux, nuy, dta, dxa, dya, Δ, upw, invdx, invdy)
        end
    end
    return nothing
end

# ---- the charm second moment ----
"""
    relax_charm_m2_cell_2d!(U, Q, i, g, work, model, ux, uy, uτ, τ, kin, T, n, τn,
                            nux, nuy, dta, dxa, dya, Δ, upw, invdx, invdy)

    τ_M (u^τ ∂_τ + u^k ∂_k) X + S(X) = 0,    X ∈ {π_Q^{xx}, π_Q^{xy}, π_Q^{yy}, Π_Q}

`S` comes from `consistent_m2_source_2d`, where every term has a `Terms2D` switch. Each channel
is affine in its own field, so one extra source evaluation gives its coefficient and the
backward-Euler step is exact in it. `π_Q^η_η` follows from tracelessness. The second moment
reads the current and the medium and feeds back into neither.
"""
@inline function relax_charm_m2_cell_2d!(U::AbstractMatrix, Q::AbstractMatrix, i::Int,
                                         g::Grid2D, work::Work2D, model::IdealDiffVisc2DModel,
                                         ux::Float64, uy::Float64, uτ::Float64, τ::Float64, kin,
                                         T::Float64, n::Float64, τn::Float64,
                                         nux::Float64, nuy::Float64,
                                         dta::Float64, dxa::Float64, dya::Float64,
                                         Δ::Float64, upw, invdx::Float64, invdy::Float64)
    L = model.layout
    θ, ax, ay, aτ, dxux, dxuy, dyux, dyuy = kin
    @inbounds begin
        pQxx = phys_from_stored(U[L.iPQxx,i]); pQxy = phys_from_stored(U[L.iPQxy,i])
        pQyy = phys_from_stored(U[L.iPQyy,i]); pQeta = phys_from_stored(U[L.iPQeta,i])
        PiQv = phys_from_stored(U[L.iPiQ,i])
        # the charm mass of the transport coefficients (`transport_mass`, primitives2d.jl)
        mq_transport = model.transport_mass > 0.0 ? model.transport_mass :
                                                    hq_mass(model.eos)
        τMq = tauM_charm_2d(T, τn, mq_transport)
        # The update waits for the ∂_τ history. Without it Dα and D ln T would be zero, and
        # these are the dominant terms of the trace channel, so the first step would overshoot.
        have_hist = isfinite(work.alpha_prev[i]) && isfinite(work.T_prev[i])
        if τMq > 0.0 && have_hist
            # spatial gradients of ν from the snapshot, so that every cell sees the same stage
            dtnx = isfinite(work.nux_prev[i]) ? (nux - work.nux_prev[i])/Δ : 0.0
            dtny = isfinite(work.nuy_prev[i]) ? (nuy - work.nuy_prev[i])/Δ : 0.0
            ixm = i - g.Nytot; ixp = i + g.Nytot
            dxnx = (phys_from_stored(Q[L.iNux,ixp]) - phys_from_stored(Q[L.iNux,ixm]))*0.5*invdx
            dxny = (phys_from_stored(Q[L.iNuy,ixp]) - phys_from_stored(Q[L.iNuy,ixm]))*0.5*invdx
            dynx = (phys_from_stored(Q[L.iNux,i+1]) - phys_from_stored(Q[L.iNux,i-1]))*0.5*invdy
            dyny = (phys_from_stored(Q[L.iNuy,i+1]) - phys_from_stored(Q[L.iNuy,i-1]))*0.5*invdy
            dtux2 = isfinite(work.ux_prev[i]) ? (ux - work.ux_prev[i])/Δ : 0.0
            dtuy2 = isfinite(work.uy_prev[i]) ? (uy - work.uy_prev[i])/Δ : 0.0
            aνx = uτ*dtnx + ux*dxnx + uy*dynx
            aνy = uτ*dtny + ux*dxny + uy*dyny
            nut2 = nu_tau_2d(ux, uy, uτ, nux, nuy)
            # θ_ν = ∂_μ ν^μ + ν^τ/τ. ∂_τ of ν^τ = (u·ν)/u^τ also acts on the denominator u^τ,
            # which gives the term with nut2/(u^τ)².
            θν  = (ux*dtnx + uy*dtny + nux*dtux2 + nuy*dtuy2)*safe_inv(uτ) -
                  nut2*(ux*dtux2 + uy*dtuy2)*safe_inv(uτ*uτ) +
                  dxnx + dyny + nut2*safe_inv(τ)
            # T gradients, independent of the consistent_fm block
            Tp2   = work.T_prev[i]
            dtT2  = isfinite(Tp2) ? (T - Tp2)/Δ : 0.0
            dxT2  = (exp(work.yT[ixp]) - exp(work.yT[ixm]))*0.5*invdx
            dyT2  = (exp(work.yT[i+1]) - exp(work.yT[i-1]))*0.5*invdy
            h2, hp2 = hq_h_hprime_2d(T, model.eos)
            Ds2 = safe_div(model.kappa_coeff, T) / fmGeV
            tm = model.terms
            cf2 = hq_m2_coeffs_2d(max(T, T_MIN), n, τn, Ds2, h2, mq_transport)
            pQeta0 = pQeta
            sxx, sxy, syy, sB, geo2 = consistent_m2_source_2d(
                ux, uy, uτ, τ, T, dxT2, dyT2, dtT2,
                nux, nuy, pQxx, pQxy, pQyy, pQeta, PiQv,
                dta, dxa, dya, θν, aνx, aνy, dtnx, dtny,
                dxnx, dxny, dynx, dyny,
                θ, ax, ay, dtux2, dtuy2, dxux, dxuy, dyux, dyuy,
                n, τn, Ds2, h2, hp2, τMq, ηM_charm_2d(T, τn), mq_transport; terms = tm, cf = cf2)
            # Backward Euler for τ_M u^τ ∂_τ X = -S(X). The source returns s = -S/(τ_M u^τ), and
            # S = c X + R in each channel. The coefficient c is not (1 + τ_M(5/3 θ + D ln C))
            # alone, because the coupling π^{λ⟨i}σ^{j⟩}_λ is also linear in π. It is the slope
            # of the source under a small change of the field. Then X_new = (A X - R)/(A + c).
            A2   = safe_div(τMq*uτ, Δ)
            # One perturbation per channel. Perturbing all four at once would add the
            # cross-couplings, such as π^xx in the trace channel, to the diagonal coefficient.
            δp = 1e-7 * max(one(pQxx), abs(pQxx), abs(pQxy),
                            abs(pQyy), abs(PiQv))
            m2at(a, b, c, e) = consistent_m2_source_2d(
                ux, uy, uτ, τ, T, dxT2, dyT2, dtT2,
                nux, nuy, a, b, c, pQeta0, e,
                dta, dxa, dya, θν, aνx, aνy, dtnx, dtny,
                dxnx, dxny, dynx, dyny,
                θ, ax, ay, dtux2, dtuy2, dxux, dxuy, dyux, dyuy,
                n, τn, Ds2, h2, hp2, τMq, ηM_charm_2d(T, τn), mq_transport; terms = tm, cf = cf2)
            # ∂(rate)/∂(field) = -c/(τ_M u^τ)
            cxx = -(m2at(pQxx+δp, pQxy, pQyy, PiQv)[1] - sxx)/δp * τMq*uτ
            cxy = -(m2at(pQxx, pQxy+δp, pQyy, PiQv)[2] - sxy)/δp * τMq*uτ
            cyy = -(m2at(pQxx, pQxy, pQyy+δp, PiQv)[3] - syy)/δp * τMq*uτ
            cB  = -(m2at(pQxx, pQxy, pQyy, PiQv+δp)[4] - sB )/δp * τMq*uτ
            dn(c) = max(A2 + c, 0.5*(A2 + 1))   # floor as in the shear update
            # τ_M u^k ∂_k X, the transverse advection. These fields have no flux entries.
            ram  = model.relax_advect_m2
            amxx = ram ? -τMq*upw(L.iPQxx, i, ux, uy) : 0.0
            amxy = ram ? -τMq*upw(L.iPQxy, i, ux, uy) : 0.0
            amyy = ram ? -τMq*upw(L.iPQyy, i, ux, uy) : 0.0
            amB  = ram ? -τMq*upw(L.iPiQ,  i, ux, uy) : 0.0
            Rxx  = -τMq*uτ*sxx - cxx*pQxx - amxx
            Rxy  = -τMq*uτ*sxy - cxy*pQxy - amxy
            Ryy  = -τMq*uτ*syy - cyy*pQyy - amyy
            RB   = -τMq*uτ*sB  - cB *PiQv  - amB
            pQxx = (A2*pQxx - Rxx) / dn(cxx)
            pQxy = (A2*pQxy - Rxy) / dn(cxy)
            pQyy = (A2*pQyy - Ryy) / dn(cyy)
            PiQv = (A2*PiQv - RB)  / dn(cB)
            # tracelessness corrects pQeta alone
            pQeta, _ = project_shear_traceless_2d(ux, uy, uτ, pQxx, pQxy, pQyy, pQeta)
            U[L.iPQxx,i]  = stored_from_phys(pQxx)
            U[L.iPQxy,i]  = stored_from_phys(pQxy)
            U[L.iPQyy,i]  = stored_from_phys(pQyy)
            U[L.iPQeta,i] = stored_from_phys(pQeta)
            U[L.iPiQ,i]   = stored_from_phys(PiQv)
        end
    end
    return nothing
end
