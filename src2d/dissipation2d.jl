# ==============================================================================
# src2d/dissipation2d.jl — Navier–Stokes targets and IS relaxation in 2+1D.
#
# Counterpart of the shear/bulk half of src/dissipation.jl.
#
# Reading guide. The equations as integrated, term by term with their switches
# and gates: EQUATIONS2D.md (§2 shear, §3 bulk, §4 charge, §5 charm second
# moment). In this file: `kinematics_2d` (θ, a^μ, ∇u — one definition for every
# sector), the NS targets, then `relax_dissipative_2d!` and the four per-cell
# updates `relax_{bulk,shear,charge,charm_m2}_cell_2d!`, each opening with the
# equation it integrates. The derivations below are the long form.
#
# ------------------------------------------------------------------------------
# The shear target — derivation, and why it agrees with the 1-D code exactly
# ------------------------------------------------------------------------------
# In Milne (τ,x,y,η) with g = diag(-1,1,1,τ²), u^η = 0, ∂_η = 0, the only non-zero
# Christoffels are Γ^τ_{ηη} = τ and Γ^η_{τη} = 1/τ. Hence ∇_μ u^ν = ∂_μ u^ν for
# μ,ν ∈ {τ,x,y}, and ∇_η u^η = u^τ/τ, so
#
#     θ = ∂_τ u^τ + ∂_x u^x + ∂_y u^y + u^τ/τ.
#
# With Δ^{μν} = g^{μν} + u^μu^ν and D = u^α∂_α,
#
#     Δ^{iα}∇_α u^j = ∂_i u^j + u^i D u^j        (i,j transverse)
#
# so, writing a^μ = Du^μ for the four-acceleration,
#
#     σ^{ij} = ½(∂_i u^j + ∂_j u^i) + ½(u^i a^j + u^j a^i) - ⅓(δ^{ij} + u^i u^j) θ
#     σ^η_η  = τ²σ^{ηη} = u^τ/τ - θ/3
#
# `σ^η_η` reproduces `src/shear_tensor.jl`'s `ση` term for term. More importantly,
# setting u^y = 0 gives `σ^{yy} = ∂_y u^y - θ/3`, whose radial counterpart is
# `u^r/r - θ/3` — the 1-D code's `σφ`, exactly.
#
# That is not a coincidence and it explains a subtlety worth recording: the 1-D
# solver's NS target looks as though it drops the acceleration piece `u^i Du^j`,
# but it does not. It evolves only π^φ_φ and π^η_η and reconstructs π^r_r by
# tracelessness — and for those two components u^φ = u^η = 0, so the acceleration
# term vanishes identically. The 1-D form is exact for what it evolves.
#
# In 2-D the stored components are lab-frame π^{xx}, π^{xy}, π^{yy}, and there
# u^i ≠ 0, so the acceleration term is genuinely present and must be carried.
# That is the one real difference between the two solvers' shear targets, and it
# is measured rather than assumed by `test_dissipation2d.jl`.
#
# ------------------------------------------------------------------------------
# The projected comoving derivative
# ------------------------------------------------------------------------------
# The IS equation is  τ_π Δ^{μν}_{αβ} D π^{αβ} + π^{μν} = π_NS^{μν}.  Using
# u_α π^{αβ} = 0 (so u_α Dπ^{αβ} = -π^{αβ}Du_α) and g_{αβ}π^{αβ} = 0 (so the
# trace part of the projector drops out entirely),
#
#     Δ^{ij}_{αβ} Dπ^{αβ} = Dπ^{ij} - u^i c^j - u^j c^i,
#     c^j ≡ π^{jβ}Du_β = -π^{jτ}a^τ + π^{jx}a^x + π^{jy}a^y.
#
# So the equation actually integrated is
#
#     τ_π D π^{ij} + π^{ij} = π_NS^{ij} + τ_π (u^i c^j + u^j c^i).
#
# The correction vanishes when u^i = 0 — which is again why it is absent from the
# 1-D code. Dropping it here would be a physics error of order τ_π·a·π, not a
# constraint violation, so it is carried explicitly.
#
# ------------------------------------------------------------------------------
# The charge sector (closes D2)
# ------------------------------------------------------------------------------
# ν_NS^μ = -κ ∇^{⟨μ⟩}α = -κ Δ^{μν}∂_ν α. For a transverse index,
#
#     Δ^{iν}∂_ν α = ∂_i α + u^i (u^α ∂_α α) = ∂_i α + u^i Dα.
#
# Setting u^y = 0 gives -κ(∂_r α + u^r(u^τ∂_τα + u^r∂_rα)) = -κ((u^τ)²∂_rα +
# u^r u^τ ∂_τα), using 1 + (u^r)² = (u^τ)². That is exactly the 1-D expression in
# src/dissipation.jl, temporal piece included — the one whose omission the comment
# there records as leaving ν^r "≈2x under-driven vs Fluidum". So D2 is closed by
# derivation, and gated in the u^y = 0 limit by test_charge2d.jl.
#
# Projected relaxation, from u_ν ν^ν = 0 ⇒ u_ν Dν^ν = -ν^ν Du_ν:
#
#     Δ^i_ν Dν^ν = Dν^i - u^i (ν·a),      ν·a = -ν^τ a^τ + ν^x a^x + ν^y a^y
#
# so  τ_n D ν^i + ν^i = ν_NS^i + τ_n u^i (ν·a).
#
# Note: the 1-D code writes this term via `Dy = (∂_τu^r + u^r ∂_ru^r)/u^τ`
# (src/dissipation.jl, the `- τn v Dy` entry in `damp`). With y = asinh u^r the
# comoving derivative is Dy = u^τ∂_τ y + u^r∂_r y = ∂_τu^r + (u^r/u^τ)∂_ru^r — the
# ∂_τ piece should not carry the 1/u^τ. TWOD_PROGRAM.md D5: closed 2026-09-02 as
# negligible, measured on a real 1-D run — the `Dy`-form error is 5.9e-5 of the
# ν-update denominator (the whole term is 4.8e-4), swamped by the backward-Euler
# weight A ≈ 80. Real algebra, production untouched on purpose.
#
# ------------------------------------------------------------------------------
# Transport: the dissipative dofs are advected inside this substep by upwinding
# (`relax_advect_*`), not as passive scalars through the finite-volume flux. That
# is main.jl's production convention (advect_* = false, relax_advect_* = true,
# main.jl:540-564). See TWOD_PROGRAM.md §6e for what getting it backwards cost.
#
# ------------------------------------------------------------------------------
# Sign convention:  π_NS = -2 η σ,  Π_NS = -ζ θ.
#
# This matches src/shear_tensor.jl (`shear_NS_target_contravariant`) and is fixed
# by physics, not taste: for Bjorken, σ^η_η = u^τ/τ - θ/3 = 2/(3τ) > 0 while the
# longitudinal pressure must be reduced, π^η_η = -4η/(3τ). Gate G2 checks this
# against the analytic viscous-Bjorken solution.
# ==============================================================================

# ---- transport coefficients (thin wrappers on the shared 1-D models) ----------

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

# ---- kinematics --------------------------------------------------------------

"""
    kinematics_2d(work, g, i, Δ, τ) -> (θ, ax, ay, aτ, dxux, dxuy, dyux, dyuy)

Velocity gradients, expansion scalar and four-acceleration at cell `i`.

`∂_τ u^i` comes from `work.ux_prev` / `work.uy_prev`, the same device the 1-D
solver uses for `∂_τ u^r` and `∂_τ α`. The comment in `src/dissipation.jl` records
that dropping the `∂_τ α` piece left `ν^r` ≈2× under-driven against Fluidum, so
the temporal pieces are carried here from the start rather than added later.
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
        dtuτ = (ux*dtux + uy*dtuy) * safe_inv(uτ)      # from u^τ = sqrt(1+u_⊥²)

        θ = dtuτ + dxux + dyuy + uτ*safe_inv(τ)

        ax = uτ*dtux + ux*dxux + uy*dyux
        ay = uτ*dtuy + ux*dxuy + uy*dyuy
        aτ = (ux*ax + uy*ay) * safe_inv(uτ)            # from u·a = 0
    end
    return θ, ax, ay, aτ, dxux, dxuy, dyux, dyuy
end

"""
    ns_shear_target_2d(ux, uy, θ, ax, ay, dxux, dxuy, dyux, dyuy, η)
        -> (pixx_NS, pixy_NS, piyy_NS, pieta_NS)

`π_NS^{ij} = -2η σ^{ij}` from the derivation in this file's header, plus the
independently computed `π_NS^η_η = -2η(u^τ/τ - θ/3)`.

`pieta_NS` is returned for checking only. Because `σ^{μν}` is traceless and
u-orthogonal by construction, projecting `π_NS^{ij}` must reproduce it — an
analytic identity that `test_dissipation2d.jl` verifies numerically. The solver
itself always takes `pieta` from the projection, never from this value.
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

Extracted so gate `test_charge2d.jl` can check the 1-D limit directly: with
`u^y = 0` this must equal the production expression
`-κ[(u^τ)²∂_rα + u^r u^τ ∂_τα]` (src/dissipation.jl), since
`1 + (u^x)² = (u^τ)²`. That identity is what closes D2.
"""
@inline function ns_diffusion_target_2d(ux::Float64, uy::Float64, uτ::Float64,
                                        dxa::Float64, dya::Float64, dta::Float64,
                                        κ::Float64)
    Dα = uτ*dta + ux*dxa + uy*dya
    return (-κ*(dxa + ux*Dα), -κ*(dya + uy*Dα))
end

"""
    compute_alpha_grad_fv_2d!(work, g; limiter=mc_limiter)

Limited, face-reconstructed gradient of the fugacity `α`, in both directions.

This is not a raw central difference, and the difference matters. `src/dissipation.jl`
builds `work.gradAlpha` with `compute_field_grad_fv!`: MC-limited slopes -> face
values -> face difference, a TVD construction. `α` on the production IC is steep
(the profile runs -1.75 to +1.89 and the loader then tapers it to 0), and a raw
central difference there produces oscillatory gradients, hence oscillatory
`ν_NS`, hence conserved states the recovery cannot invert. Measured on the
production IC: raw central differences gave 40k recovery failures in the charge
sector where every other sector had ~50.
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

# ---- the relaxation substep --------------------------------------------------
#
# One driver (`relax_dissipative_2d!`) and one function per sector per cell,
# each opening with the equation it integrates:
#
#     relax_bulk_cell_2d!      τ_Π DΠ + Π = −ζθ
#     relax_shear_cell_2d!     τ_π Δ Dπ^{ij} + π^{ij} = −2ησ^{ij} − δ_ππ θ π^{ij}
#     relax_charge_cell_2d!    τ_n Δ Dν^i + ν^i = −κ∇^⟨i⟩α − s^i_consistent
#     relax_charm_m2_cell_2d!  τ_M Δ Dπ_Q + π_Q + S(π_Q, …) = 0   (and Π_Q)
#
# Until 2026-09-10 these four were one 400-line threaded loop body; they were
# split without changing a single floating-point operation (the regression
# harness compares every field of five sector configurations bit for bit).
# EQUATIONS2D.md is the term-by-term reference.

"""
    relax_dissipative_2d!(U, g, τ, Δ, model, work)

Operator-split relaxation of `(Π, π^{ij}, ν^i)` — and of the charm second moment
`(π_Q^{ij}, Π_Q)` when `consistent_m2` is on — toward their Navier–Stokes
targets, applied once at the end of a full RK step — the same splitting the 1-D
solver uses (`src/timestepper.jl:139`).

Discretisation mirrors `relax_dissipative!`: backward Euler in the comoving
derivative with `A = τ_π u^τ/Δ`, the `δ_ππ θ` damping in the denominator, and the
explicit second-order couplings in the numerator.

Returns the number of interior cells (a plain count: accumulating inside the
threaded loop would be a race, and a bare `ncell += 1` in Julia's soft scope
would silently create a new local — the soft-scope trap that also breaks gate flags).
"""
function relax_dissipative_2d!(U::AbstractMatrix, g::Grid2D, τ::Float64, Δ::Float64,
                               model::IdealDiffVisc2DModel, work::Work2D)
    L = model.layout
    (model.enable_shear || model.enable_bulk || model.enable_diff) || return 0
    ng = g.nghost

    # Snapshot before any in-place update: the upwind transport stencil below
    # reads neighbours, which threads would otherwise see half-relaxed. This is
    # the role `work.nur_tmp` plays in the 1-D `relax_dissipative!`.
    copyto!(work.diss_snap, U)
    Q = work.diss_snap
    model.enable_diff && compute_alpha_grad_fv_2d!(work, g)
    invdx = 1/g.dx; invdy = 1/g.dy

    # Upwind advective derivative of stored row `a` at cell `i`, following
    # src/dissipation.jl: `ur >= 0 ? (q[i]-q[i-1])/dr : (q[i+1]-q[i])/dr`.
    @inline function upw(a::Int, i::Int, ux::Float64, uy::Float64)
        @inbounds begin
            dqx = ux >= 0 ? (Q[a,i] - Q[a,i-g.Nytot])*invdx : (Q[a,i+g.Nytot] - Q[a,i])*invdx
            dqy = uy >= 0 ? (Q[a,i] - Q[a,i-1])*invdy       : (Q[a,i+1] - Q[a,i])*invdy
        end
        return ux*dqx + uy*dqy
    end

    # :greedy for the same load-balance reason as `_primitive_pass!` (rhs2d.jl)
    @inbounds Threads.@threads :greedy for ix in (ng+1):(ng+g.Nx)
        for iy in (ng+1):(ng+g.Ny)
            i = lin(g, ix, iy)
            work.ok[i] || continue

            ux = work.ux[i]; uy = work.uy[i]
            uτ = sqrt(1 + ux*ux + uy*uy)

            # θ, a^i, a^τ and the four transverse velocity gradients, one
            # definition shared by every sector below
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

    # store the current velocity for the next step's ∂_τ u^i
    copyto!(work.ux_prev, work.ux)
    copyto!(work.uy_prev, work.uy)
    # Note: alpha_prev and T_prev are not written here. They are captured in
    # run_sim_2d!, before update_primitives_2d! advances the primitives -- writing
    # them here sets them to the values the next step differences against itself,
    # since this routine never writes work.alpha or work.yT. See the note there.
    # ν history for the charm second moment's ∂_τν, on the same schedule.
    if model.consistent_m2 && model.layout.hasNu
        @inbounds for j in 1:g.Ntot
            work.nux_prev[j] = phys_from_stored(U[model.layout.iNux, j])
            work.nuy_prev[j] = phys_from_stored(U[model.layout.iNuy, j])
        end
    end


    return g.Nx*g.Ny
end

# ------------------------------------------------------------------------------
# bulk
# ------------------------------------------------------------------------------
"""
    relax_bulk_cell_2d!(U, i, model, ux, uy, uτ, τ, kin, T, μ, n, e, P, Δ, upw)

    τ_Π (u^τ ∂_τ + u^k ∂_k) Π + Π = −ζ θ − δ_ΠΠ θ Π − λ_Ππ π:σ

Backward Euler in `u^τ∂_τ` (`A = τ_Π u^τ/Δ`), the transverse advection upwinded
from the pre-relaxation snapshot (`relax_advect_Pi`), then the positivity guard
`P + Π > 0` and the optional `Pi_clip_factor`.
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
        # the DNMR couplings (2026-09-11; EQUATIONS2D §3), both default 0:
        #   −δ_ΠΠ θ Π (implicit, in the denominator) and −λ_Ππ π:σ (explicit, on the shear
        #   as it stands before this step's shear update — the cell loop runs bulk first,
        #   as the 1-D solver does). Mostly-plus: DNMR's "+λ_Ππ π:σ" flips sign.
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
        # Positivity of the total pressure. Not a tuning knob: measured on
        # the production IC with bulk+diffusion, |Pi|/P reached 3.50 and
        # min(P+Pi) went negative (-2.7e-4), which makes the effective
        # enthalpy and the sound speed meaningless. Keep P + Pi > 0.
        Pi_new = max(Pi_new, -0.99*max(P, 0.0))
        if model.Pi_clip_factor > 0
            cap = model.Pi_clip_factor * abs(P)
            Pi_new = clamp(Pi_new, -cap, cap)
        end
        U[L.iPi,i] = stored_from_phys(Pi_new)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# shear
# ------------------------------------------------------------------------------
"""
    relax_shear_cell_2d!(U, i, model, ux, uy, uτ, τ, kin, T, μ, n, e, P, Δ, upw)

    τ_π (u^τ ∂_τ + u^k ∂_k) π^{ij} + π^{ij}
        = −2η σ^{ij} − δ_ππ θ π^{ij} + τ_π (u^i c^j + u^j c^i)
          − τ_ππ π^{λ⟨i}σ^{j⟩}_λ − λ_πΠ Π σ^{ij} − 2τ_π π^{λ⟨i}ω_λ^{j⟩},   c^j = π^{jβ} a_β

(the last term is the projector `Δ^{ij}_{αβ}` acting on `Dπ^{αβ}`, see this file's
header). Evolves the transverse block `(π^{xx}, π^{xy}, π^{yy})`; `π^η_η` is then
restored from tracelessness, never evolved.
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

        # projected-comoving-derivative correction: c^j = π^{jβ}Du_β
        Π = shear_tensor_contravariant_2d(ux, uy, uτ, τ, pixx, pixy, piyy, pieta)
        cx = -Π.tx*aτ + Π.xx*ax + Π.xy*ay
        cy = -Π.ty*aτ + Π.xy*ax + Π.yy*ay

        A = safe_div(τπ*uτ, Δ)
        # The second-order δ_ππθ term must not be able to cancel, let alone
        # invert, the relaxation operator itself. Flooring at 1e-12 (as this
        # did until 2026-09-08) turns a near-singular denominator into a
        # ~1e12 amplification with nothing reporting it; flooring at half the
        # first-order denominator bounds the term's effect at a factor 2.
        # Inert in production — A ≈ 100 against |δ_ππθ| ≈ 2 — and the ladder
        # is unchanged by it; it exists so that a compressive θ in a violent
        # cell degrades gracefully instead of exploding silently.
        den = max(A + 1 + δπ*θ, 0.5*(A + 1))

        pd = model.shear_projected_deriv ? τπ : 0.0
        ra = model.relax_advect_pi
        axx = ra ? -τπ*upw(L.iPixx, i, ux, uy) : 0.0
        axy = ra ? -τπ*upw(L.iPixy, i, ux, uy) : 0.0
        ayy = ra ? -τπ*upw(L.iPiyy, i, ux, uy) : 0.0

        # The medium's vorticity coupling  2τ_π π^{λ⟨i}ω_λ^{j⟩}  (terms.shear_vorticity,
        # off by default; added 2026-09-11). On the left of the equation with a plus,
        # like the charm second moment's twin (hq_consistent_m2_2d.jl): it is the
        # antisymmetric half of the kinematic contraction π^{λ⟨i}∇_λu^{j⟩} that the
        # Boltzmann streaming term produces, and its coefficient is fixed (2τ_π), not
        # a transport coefficient — DNMR's "+2τ_π π_λ^⟨μ ω^ν⟩λ" on the right in the
        # mostly-minus metric is this term. Same function as the charm's, so gate Gt4
        # (brute-force index algebra, 1e-14) covers its sign and normalisation, and
        # Gt8 ties the two call sites together. Zero for any radial (1-D) flow.
        # Not carried by Fluidum (EQUATIONS2D §7); off so every number stays put.
        if model.terms.shear_vorticity
            iuτ = safe_inv(uτ)
            dtux = (ax - ux*dxux - uy*dyux) * iuτ           # from a^i = u^m ∂_m u^i
            dtuy = (ay - ux*dxuy - uy*dyuy) * iuτ
            wxx, wxy, wyy = vorticity_coupling_2d(ux, uy, uτ, τ, pixx, pixy, piyy, pieta,
                                                  ax, ay, dtux, dtuy, dxux, dxuy, dyux, dyuy)
            axx -= τπ*wxx; axy -= τπ*wxy; ayy -= τπ*wyy
        end

        # The DNMR couplings τ_ππ and λ_πΠ (2026-09-11; EQUATIONS2D §2), both default 0.
        # On the left: τ_ππ π^{λ⟨i}σ^{j⟩}_λ + λ_πΠ Π σ^{ij} — DNMR's "−τ_ππ π^⟨μ_λσ^ν⟩λ +
        # λ_πΠ Πσ^μν" in the mostly-plus metric, where the first keeps its sign and the
        # second flips; the same form, with the same signs, as the 1-D solver (whose own
        # λ signs and τ_ππ trace were corrected the same day). Explicit, on the shear
        # before this update and the bulk after its own (bulk runs first). The ⟨⟩ projection
        # of the symmetrised contraction is c_ij − Δ^{ij} π:σ/3, the helper the charm
        # second moment's class-(iii) coupling uses (`pi_sigma_contractions_2d`).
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

        # tracelessness closes the system: pieta is derived, never evolved
        pieta_new, _ = project_shear_traceless_2d(ux, uy, uτ, pixx, pixy, piyy, pieta)

        U[L.iPixx,i]  = stored_from_phys(pixx)
        U[L.iPixy,i]  = stored_from_phys(pixy)
        U[L.iPiyy,i]  = stored_from_phys(piyy)
        U[L.iPieta,i] = stored_from_phys(pieta_new)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# charge diffusion (the charm first moment)
# ------------------------------------------------------------------------------
"""
    relax_charge_cell_2d!(U, Q, i, g, work, model, ux, uy, uτ, τ, kin, T, μ, n,
                          Δ, upw, invdx, invdy)

    τ_n (u^τ ∂_τ + u^k ∂_k) ν^i + ν^i
        = w·[ −κ ∇^⟨i⟩α − s^i_consistent ] + τ_n u^i (ν·a)

with `w` the density-gated vacuum ramp (which also ramps `τ_n`, D9), `s` the
consistent first-moment sources (`consistent_fm`, source-on-the-LHS, hence the
minus), and the last term the projector acting on `Dν`. Every drive term is
behind a `Terms2D` switch. Then the charm second moment of the same cell, if
`consistent_m2` is on (`relax_charm_m2_cell_2d!`).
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
            # true-vacuum backstop: no charge, no current
            U[L.iNux,i] = 0.0
            U[L.iNuy,i] = 0.0
            return nothing
        end

        κ, τn, δN = diff_coeffs_2d(T, μ, n, model)

        nux = phys_from_stored(U[L.iNux,i])
        nuy = phys_from_stored(U[L.iNuy,i])

        # ∇^{⟨i⟩}α = ∂_i α + u^i Dα, with the limited gradient
        dxa = work.gradAx[i]
        dya = work.gradAy[i]
        αp  = work.alpha_prev[i]
        dta = isfinite(αp) ? (work.alpha[i] - αp)/Δ : 0.0

        # −κ∇^⟨i⟩α, the fugacity drive (the whole drive of the shipped row)
        nsx, nsy = model.terms.nu_gradalpha ?
                   ns_diffusion_target_2d(ux, uy, uτ, dxa, dya, dta, κ) : (0.0, 0.0)

        # The consistent first moment (src2d/hq_consistent_firstmoment2d.jl).
        # The five full-∇P sources ride on the same vacuum ramp as ν_NS: they
        # are part of the same drive, and leaving them unramped would push a
        # current into exactly the dilute cells the ramp exists to protect
        # (D6/D9 in TWOD_PROGRAM.md — an unramped drive out there is how
        # |ν|/n diverges and the charge row goes degenerate).
        if model.consistent_fm
            Tp = work.T_prev[i]
            # No previous step ⇒ no ∂_τT. Dropping it is the same choice
            # kinematics_2d makes for ∂_τu^i, and for the same reason:
            # differencing against a fiction manufactures a spurious source.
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
            # Fixed 2026-09-10. Subtract, not add. The source is returned in the
            # source-on-the-LHS convention of the row it was derived from,
            #     τ_n Δ Dν + ν + κ∇^⟨i⟩α + s = 0 ,
            # exactly as the 1-D `hq_consistent_extras` (added to src[2] of a
            # system whose update is dU = −At⁻¹(src + …), main2IS2.jl) and
            # Fluidum's `hq2d_matrices_consistent` (header: "source-on-the-LHS")
            # use it. This relaxation's numerator is the right-hand side, so
            # `s` enters it with a minus. It read `nsx += csx` from 2026-09-08
            # until 2026-09-10: every consistent term had the wrong sign, the
            # expansion term τ_n θ ν anti-damped the current instead of diluting
            # it, and the at-rest T drive pushed charm up the temperature
            # gradient. Measured on a uniform Bjorken state with an initial
            # uniform ν^x: τ·ν^x grew 1.00 -> 1.63 over τ = 0.4 -> 1.2, and the
            # solver tracked τ_n dν/dτ = −(1 − b)ν to 1e-3 where the derived row
            # is −(1 + b)ν (b = τ_nθ + (D_s/T)h′DT ≈ 0.95 at τ = 0.4). Every
            # RHS gate compares the source at a fixed state, and the source was
            # right; only how the update consumes it was wrong — the same blind
            # spot as the second moment's four update defects of 2026-09-09.
            # Gate Gc7 (test_consistent_fm2d.jl) now evolves that Bjorken state.
            nsx -= csx; nsy -= csy
        end

        nsx *= wv; nsy *= wv        # ramp the drive out through the tail

        # 2026-09-02 (D9): ramp the relaxation time by the same weight,
        # not just the drive.
        #
        # The ramp was written to kill ν_NS in the dilute tail, and that
        # was sufficient only while τ_n was 6x too short (D8): killing the
        # drive killed the current, because ν relaxed to the new target
        # within a step. At the corrected τ_n it does not. ν made earlier
        # in the fluid is then frozen into the tail while n collapses
        # around it, |ν|/n diverges, and the charge row `n u^τ + ν^τ = J^τ`
        # goes degenerate -- D6's mechanism, reached from the other side.
        # Measured at N=300 on the production IC: primfail 0 -> 12292 with
        # the corrected τ_n, every failure in the tail, and turning
        # diffusion off restores every field exactly.
        #
        # With τ_eff = wv τ_n the tail relaxes to wv ν_NS -> 0 fast instead
        # of freezing, and the deep-vacuum limit is ν -> 0 in one step.
        #
        # Not inert. An earlier version of this note claimed it was "bitwise identical
        # wherever the fluid is"; that was wrong -- measured, not argued. The
        # ramp band reaches above freeze-out: on the production IC at
        # N=300 the minimum wv over cells with T > T_fo is 0.22 (0.41 at
        # the old τ_n), so this acts where observables come from.
        #
        # What is true, and is the licence:
        #   * it does not move the fixed point. Both variants relax toward
        #     the same ramped target wv·ν_NS; only the approach rate
        #     differs. A clip would move the answer; this moves the rate.
        #   * in the regime where the solver was healthy (the pre-D8 τ_n,
        #     primfail 0 either way) the A/B is T 1.5e-6, n 1.4e-4,
        #     ν 2.4e-3 -- it changes no conclusion there.
        #   * at the corrected τ_n it is the difference between a run that
        #     works and one that fails in 12292 cells.
        # `vacuum_ramp_relax = false` reproduces the old behaviour for A/B.
        # δ_N = deltaN_factor·τ_n by construction, so ramping τ_n without
        # ramping δ_N would leave the two halves of the same relaxation
        # operator on different clocks. Inert at the default
        # deltaN_factor = 0, but wrong the moment anyone sets it.
        if model.vacuum_ramp_relax
            τn = wv*τn; δN = wv*δN
        end

        # projected-derivative correction: ν·a with ν^τ from orthogonality
        nut = nu_tau_2d(ux, uy, uτ, nux, nuy)
        nua = -nut*aτ + nux*ax + nuy*ay

        A = safe_div(τn*uτ, Δ)
        den = max(A + 1 + δN*θ, 0.5*(A + 1))   # see the shear block above

        pdn = model.diff_projected_deriv ? τn : 0.0
        anx = model.relax_advect_nu ? -τn*upw(L.iNux, i, ux, uy) : 0.0
        any_ = model.relax_advect_nu ? -τn*upw(L.iNuy, i, ux, uy) : 0.0
        nux = (A*nux + nsx + pdn*ux*nua + anx) / den
        nuy = (A*nuy + nsy + pdn*uy*nua + any_) / den

        # causality guard, as in the 1-D `nur_clip_factor`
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

        # Note: the second moment is handed the ramped τ_n (τn = wv·τ_n above when
        # vacuum_ramp_relax is on), so in the ramp band n < vacuum_n_hi its τ_M, η_M
        # and η̄ are scaled by the same weight. Identical to 1 wherever the fluid is
        # dense; recorded (2026-09-10) because nothing said so.
        if model.consistent_m2 && L.hasM2
            relax_charm_m2_cell_2d!(U, Q, i, g, work, model, ux, uy, uτ, τ, kin, T, n, τn,
                                    nux, nuy, dta, dxa, dya, Δ, upw, invdx, invdy)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# the charm second moment
# ------------------------------------------------------------------------------
"""
    relax_charm_m2_cell_2d!(U, Q, i, g, work, model, ux, uy, uτ, τ, kin, T, n, τn,
                            nux, nuy, dta, dxa, dya, Δ, upw, invdx, invdy)

    τ_M (u^τ ∂_τ + u^k ∂_k) X + S(X) = 0,    X ∈ {π_Q^{xx}, π_Q^{xy}, π_Q^{yy}, Π_Q}

with `S` from `consistent_m2_source_2d` (every term behind a `Terms2D` switch).
Each channel is affine in its own field; its coefficient is measured by one extra
source evaluation and the backward-Euler step is then exact. `π_Q^η_η` is
restored from tracelessness. Passive at c_M = 0: reads the current and the
medium, feeds back into neither.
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
        # ── The charm second moment (src2d/hq_consistent_m2_2d.jl) ────────
        # Passive at c_M = 0: it reads the current and the medium but feeds
        # back into neither, so it relaxes here and never enters primitive
        # recovery or the fluxes. Backward Euler on the same pattern as the
        # medium shear, with the source supplying the drive.
        pQxx = phys_from_stored(U[L.iPQxx,i]); pQxy = phys_from_stored(U[L.iPQxy,i])
        pQyy = phys_from_stored(U[L.iPQyy,i]); pQeta = phys_from_stored(U[L.iPQeta,i])
        PiQv = phys_from_stored(U[L.iPiQ,i])
        # the transport charm mass -- see `transport_mass` in primitives2d.jl
        mq_transport = model.transport_mass > 0.0 ? model.transport_mass :
                                                    hq_mass(model.eos)
        τMq = tauM_charm_2d(T, τn, mq_transport)
        # Fixed 2026-09-09. Skip the update until the D_tau history exists.
        # On the first substep `alpha_prev` and `T_prev` are NaN-seeded,
        # so `dta` and `dtT2` fall back to zero and the row is driven by
        # a D alpha and a D ln T that are not merely inaccurate but
        # absent. Those two are the dominant terms of the trace channel
        # (etabar*(A/B DlnT + 5/3 theta + D alpha) with A/B ~ 6.8), and
        # with both zeroed the instantaneous fixed point comes out
        # -0.169 against a steady -0.011: a fifteenfold overshoot on
        # step one. Measured, Pi_Q then spends the whole run climbing
        # back out of that hole and crosses zero at tau ~ 0.55, ending
        # positive where the drive and the closed-form fixed point are
        # both negative -- which is exactly the cos = -0.995 against
        # Fluidum. Starting the moments one step later costs nothing:
        # they are initialised to zero anyway and tau_M ~ 0.26 fm is
        # many steps.
        have_hist = isfinite(work.alpha_prev[i]) && isfinite(work.T_prev[i])
        if τMq > 0.0 && have_hist
            # a_ν^i = Dν^i, from the pre-relaxation snapshot so every
            # cell sees the same stage (the reason `Q` exists).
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
            # theta_nu = d_mu nu^mu. The tau-row is d_tau of
            # nu^tau = (u.nu)/u^tau, and that is a quotient: the
            # denominator carries u^tau(tau) too. FiVo dropped the
            # second half of the quotient rule here until 2026-09-09 --
            # the -nu^tau (u^x dtu^x + u^y dtu^y)/(u^tau)^2 below --
            # which Fluidum's `thnu` has always had. It is invisible to
            # the RHS gates, which take theta_nu as an input rather than
            # building it, and it hits the trace channel hardest because
            # zeta_Q*theta_nu is that row's dominant drive: it left Pi_Q
            # a factor ~10 low against Fluidum on the physical IC.
            θν  = (ux*dtnx + uy*dtny + nux*dtux2 + nuy*dtuy2)*safe_inv(uτ) -
                  nut2*(ux*dtux2 + uy*dtuy2)*safe_inv(uτ*uτ) +
                  dxnx + dyny + nut2*safe_inv(τ)
            # T gradients, computed here so the m2 sector does not
            # depend on the consistent_fm block having run.
            Tp2   = work.T_prev[i]
            dtT2  = isfinite(Tp2) ? (T - Tp2)/Δ : 0.0
            dxT2  = (exp(work.yT[ixp]) - exp(work.yT[ixm]))*0.5*invdx
            dyT2  = (exp(work.yT[i+1]) - exp(work.yT[i-1]))*0.5*invdy
            h2, hp2 = hq_h_hprime_2d(T, model.eos)
            Ds2 = safe_div(model.kappa_coeff, T) / fmGeV
            tm = model.terms
            sxx, sxy, syy, sB, geo2 = consistent_m2_source_2d(
                ux, uy, uτ, τ, T, dxT2, dyT2, dtT2,
                nux, nuy, pQxx, pQxy, pQyy, pQeta, PiQv,
                dta, dxa, dya, θν, aνx, aνy, dtnx, dtny,
                dxnx, dxny, dynx, dyny,
                θ, ax, ay, dtux2, dtuy2, dxux, dxuy, dyux, dyuy,
                n, τn, Ds2, h2, hp2, τMq, ηM_charm_2d(T, τn), mq_transport; terms = tm)
            # ── backward Euler on  tau_M u^tau d_tau X = -S(X) ──────────
            # Fixed 2026-09-09. This block used to read
            #     X_new = (A2*X_old + tau_M u^tau * s) / (A2 + 1)
            # and that double-counts the field. `consistent_m2_source_2d`
            # returns s = -S/(tau_M u^tau), and S is affine in X with the
            # field appearing bare at the front of every channel:
            #     S = (1 + geo)*X + R,   geo = tau_M*(5/3 theta + DlnC)
            # (`sxx = pxx + ...`, `sB = PiQ + ...`). So tau_M u^tau * s
            # = -(1+geo)*X_old - R, and the old numerator was
            #     A2*X_old - (1+geo)*X_old - R
            # i.e. an extra -(1+geo)*X_old against the exact implicit solve
            #     X_new = (A2*X_old - R) / (A2 + 1 + geo).
            # The error vanishes as A2 -> infinity and is O(1) at
            # production steps (A2 ~ 5 gives a factor 0.67), so it survived
            # every RHS gate -- those evaluate the source at a state and
            # never step it -- and it does not go away under refinement,
            # which is exactly what the FiVo-vs-Fluidum solve comparison
            # measured: pi_Q^xx amplitude ratio 0.57 and Pi_Q 0.076 against
            # Fluidum, growing from cos = 1.00000 four steps out of the IC.
            # Recover R by adding the field term back, then solve exactly.
            # Fixed 2026-09-09 (second pass). The affine coefficient is not
            # (1 + geo). Every channel is affine in its own field with
            # coefficient (1 + geo) from the explicit `X + geo*X` terms
            # plus a contribution from the class-(iii) coupling
            # pi^{(i}_lambda sigma^{j)lambda}, which is also linear in pi.
            # Measured at a representative state: the true coefficient is
            # 1.6474 against (1 + geo) = 1.4706 -- a 12% error in the
            # relaxation rate, which is exactly the size of the residual
            # that survived normalising pi_Q^xx by each code's own
            # eta_bar (0.733). Both codes' rates agree to all digits
            # (d(rate)/d(pxx) = -6.243942 in each), so this was purely an
            # error in FiVo's implicit solve, invisible to every RHS gate.
            #
            # Rather than re-derive the coefficient analytically, measure
            # it: the row is exactly affine in its own field (the system
            # is quasi-linear), so one extra source evaluation at a
            # perturbed field gives the slope to round-off, and the
            # implicit step is then exact rather than approximate.
            A2   = safe_div(τMq*uτ, Δ)
            # One perturbation per channel: perturbing all four at once
            # would fold the cross-couplings (pi^xx feeds the trace through
            # pi:sigma) into what is meant to be the diagonal coefficient.
            δp = 1e-7 * max(one(pQxx), abs(pQxx), abs(pQxy),
                            abs(pQyy), abs(PiQv))
            m2at(a, b, c, e) = consistent_m2_source_2d(
                ux, uy, uτ, τ, T, dxT2, dyT2, dtT2,
                nux, nuy, a, b, c, pQeta, e,
                dta, dxa, dya, θν, aνx, aνy, dtnx, dtny,
                dxnx, dxny, dynx, dyny,
                θ, ax, ay, dtux2, dtuy2, dxux, dxuy, dyux, dyuy,
                n, τn, Ds2, h2, hp2, τMq, ηM_charm_2d(T, τn), mq_transport; terms = tm)
            # d(rate)/d(field) = -c/(tau_M u^tau)  =>  c = -slope*tau_M*u^tau
            cxx = -(m2at(pQxx+δp, pQxy, pQyy, PiQv)[1] - sxx)/δp * τMq*uτ
            cxy = -(m2at(pQxx, pQxy+δp, pQyy, PiQv)[2] - sxy)/δp * τMq*uτ
            cyy = -(m2at(pQxx, pQxy, pQyy+δp, PiQv)[3] - syy)/δp * τMq*uτ
            cB  = -(m2at(pQxx, pQxy, pQyy, PiQv+δp)[4] - sB )/δp * τMq*uτ
            dn(c) = max(A2 + c, 0.5*(A2 + 1))   # as the shear block guards
            # tau_M u^i d_i X: the transverse half of tau_M u^mu d_mu X.
            # These fields carry no flux entries, so without this the
            # second moment was advected by nothing -- see the note on
            # `relax_advect_m2` in primitives2d.jl.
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
            # tracelessness: correct pQeta alone, as the medium shear does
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
