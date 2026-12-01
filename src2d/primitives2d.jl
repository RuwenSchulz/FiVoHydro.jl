# src2d/primitives2d.jl — primitive state and model struct of the 2+1D solver. The transport
# models (QGPViscosity, SimpleBulkViscosity, viscosity, τ_shear, τ_bulk) are in src/primitives.jl.

"""Primitive state of one cell. Dissipative fields are in physical units."""
struct PrimIdealVisc2D
    T::Float64
    mu::Float64
    ux::Float64
    uy::Float64
    n::Float64
    e::Float64
    P::Float64
    nux::Float64
    nuy::Float64
    Pi::Float64
    pixx::Float64
    pixy::Float64
    piyy::Float64
    pieta::Float64
    ok::Bool
end

@inline utau_of(p::PrimIdealVisc2D) = sqrt(1 + p.ux^2 + p.uy^2)

# ---- model: keyword-constructed, defaults give the bare scheme without stabilizers ----

Base.@kwdef struct IdealDiffVisc2DModel{EOS,PR,SH,BU}
    eos::EOS
    layout::StateLayout2D
    primrec::PR

    # ---- charge diffusion ----
    enable_diff::Bool           = false
    diffusion_drive::Symbol     = :alpha      # only :alpha is implemented
    kappa_coeff::Float64        = 0.0         # D_s·T, dimensionless
    # Charm mass [GeV] in the Bessel ratios of the transport coefficients (A/B, d ln C/d ln T,
    # τ_M, λ_a of the second moment). The mass `m_hq` of the EOS sets the density n(T, α) and
    # may be fitted to a hadron list, so the two can differ. τ_n and h always use the EOS mass.
    # 0 means the EOS mass.
    transport_mass::Float64     = 0.0
    tauN_coeff::Float64         = 1.0
    deltaN_factor::Float64      = 0.0
    diff_dt_coeff::Float64      = 0.0
    # Advection in the finite-volume flux (advect_*) or by upwinding in the relaxation
    # (relax_advect_*), one of the two for each field. The flux variant is unstable for ν on
    # steep initial conditions.
    advect_nu::Bool             = false
    relax_advect_nu::Bool       = true
    # Causality bound |ν| ≤ f n u^τ, the bound |ν| ≤ f n of the local rest frame written in the
    # lab frame. A negative value switches it off.
    nu_clip_factor::Float64     = -1.0

    # Vacuum ramp of the charge sector in the density [fm⁻³]. Below `vacuum_n_lo` the current is
    # zero, and up to `vacuum_n_hi` its drive grows linearly. In the dilute tail n depends
    # exponentially on φ, so a small error of the charge gives a large error of α, and
    # ν_NS = -κ∇α feeds it back into the charge row. Shear and bulk have no such feedback.
    vacuum_n_lo::Float64        = 1e-6
    vacuum_n_hi::Float64        = 2e-3
    # Multiply τ_n by the same weight as the drive. Without it a current made in the dense
    # medium stays in the tail while n drops, and |ν|/n diverges there.
    vacuum_ramp_relax::Bool     = true

    # The consistent first moment (hq_consistent_firstmoment2d.jl). It adds the sources of the
    # full pressure gradient to the drive ν_NS = -κ∇^{⟨i⟩}α. Only sources change, no fluxes.
    consistent_fm::Bool         = false

    # The charm second moment (hq_consistent_m2_2d.jl): piQ^{xx,xy,yy}, piQ^eta_eta and Pi_Q.
    # It is independent of `consistent_fm`.
    consistent_m2::Bool         = false

    # Switches of single terms (terms2d.jl). `show_equations(model)` prints what is integrated.
    terms::Terms2D              = Terms2D()

    # ---- shear ----
    enable_shear::Bool          = false
    shear::SH                   = ZeroViscosity()
    deltaShear_factor::Float64  = 4/3
    taupi_pi_factor::Float64    = 0.0
    shear_dt_coeff::Float64     = 0.0
    advect_pi::Bool             = false
    relax_advect_pi::Bool       = true
    pi_clip_factor::Float64     = -1.0

    # ---- bulk ----
    enable_bulk::Bool           = false
    bulk::BU                    = ZeroBulkViscosity()
    deltaPi_factor::Float64     = 0.0
    lambda_Pi_pi_factor::Float64 = 0.0
    lambda_pi_Pi_factor::Float64 = 0.0
    bulk_dt_coeff::Float64      = 0.0
    advect_Pi::Bool             = false
    relax_advect_Pi::Bool       = true
    # τ_M u^k ∂_k of the charm second moment, upwinded in the relaxation.
    relax_advect_m2::Bool       = true
    Pi_clip_factor::Float64     = -1.0

    # ---- domain radius [fm] ----
    # Evolve the disc r ≤ r_domain and hold the cells outside at vacuum at every stage. A 1-D
    # radial solver covers exactly this disc, without the corners of the square box, where the
    # charge sector can become unstable. Inf evolves the whole box.
    r_domain::Float64           = Inf

    # ---- vacuum cut ----
    # Cells colder than `T_vac_cut` [GeV] become vacuum in `enforce_floors_2d!`. In the box
    # corners e(T) falls by orders of magnitude within a few MeV and the recovery does not
    # converge. The result is insensitive to the cut between 0.02 and 0.09. build_model_2d
    # derives `E_vac_cut` from it; a positive `E_vac_cut` overrides it.
    T_vac_cut::Float64          = 0.05
    E_vac_cut::Float64          = -1.0

    # The correction of the projected comoving derivative, τ_π(u^i c^j + u^j c^i) for the shear
    # and τ_n u^i (ν·a) for the current. Off only for diagnostics.
    shear_projected_deriv::Bool = true
    diff_projected_deriv::Bool  = true

    # ---- shear constraint ----
    # :project restores tracelessness through pieta after each relaxation substep.
    # :monitor measures the residual and does not correct it.
    shear_constraint::Symbol    = :project
end

@inline layout2d(m::IdealDiffVisc2DModel) = m.layout

# Fields that exist for parity with the 1-D model and that the 2-D solver does not read. Setting
# one of them away from its default is an error.
const _UNWIRED_KNOBS_2D = (
    (:diffusion_drive,     :alpha),
    (:diff_dt_coeff,       0.0),
    (:shear_dt_coeff,      0.0),
    (:bulk_dt_coeff,       0.0),
)

"""
    reject_unwired_knobs_2d(model)

Error if a field that the 2-D solver does not read differs from its default, or if switches
contradict each other. Called by `build_model_2d` and at the start of `run_sim_2d!`.
"""
function reject_unwired_knobs_2d(m::IdealDiffVisc2DModel)
    for (knob, def) in _UNWIRED_KNOBS_2D
        v = getfield(m, knob)
        v == def && continue
        error("IdealDiffVisc2DModel: `$knob = $v` is not implemented in the 2-D solver — the field " *
              "exists for parity with the 1-D model, which honours it, but nothing in src2d/ reads it. " *
              "Setting it here would silently run different physics than the same setting in 1-D. " *
              "Use the default ($def), or wire the term into dissipation2d.jl and gate it first.")
    end

    # The consistent first moment needs τ_n = D_s h/T with h = m K₃/K₂. `tauN_coeff` scales τ_n
    # and not this h, so the two cannot be combined.
    if m.consistent_fm && m.tauN_coeff != 1.0
        error("IdealDiffVisc2DModel: `tauN_coeff = $(m.tauN_coeff)` cannot be combined with " *
              "`consistent_fm = true`. The consistent first moment relies on τ_n = D_s·h/T with " *
              "h = m·K₃/K₂ taken in closed form; `tauN_coeff` rescales τ_n but not h, so the tie " *
              "breaks and the sources silently use a different enthalpy than the relaxation time. " *
              "Use `tauN_coeff = 1.0` with the consistent closure, or turn the closure off.")
    end
    m.enable_diff && !m.layout.hasNu &&
        error("IdealDiffVisc2DModel: `enable_diff = true` needs `with_charge = true` (the state carries no current).")
    (m.consistent_fm || m.consistent_m2) && !m.enable_diff &&
        error("IdealDiffVisc2DModel: the consistent closures need `enable_diff = true` (they act on the charm current).")
    m.shear_constraint in (:project, :monitor) ||
        error("IdealDiffVisc2DModel: shear_constraint = :$(m.shear_constraint) is not known (use :project or :monitor).")
    _check_transport_flags!(; advect_nur = m.advect_nu, relax_advect_nur = m.relax_advect_nu,
                              advect_Pi = m.advect_Pi, relax_advect_Pi = m.relax_advect_Pi,
                              advect_pi = m.advect_pi, relax_advect_pi = m.relax_advect_pi)
    check_terms_2d(m)    # a term switch whose sector is off would act on nothing
    return nothing
end
