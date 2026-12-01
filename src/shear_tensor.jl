# src/shear_tensor.jl: the shear-stress tensor in (τ, r, φ, η) for boost-invariant, azimuthally
# symmetric flow. Fluxes, sources and primitive recovery all use `shear_tensor_contravariant`.

"""
    shear_tensor_contravariant(ur, uτ, r, τ, piR_phys, piEta_phys) -> (; tt, tr, rr, phph, etaeta)

The contravariant shear tensor Π^{μν} in (τ, r, φ, η), with u^τ = sqrt(1 + (u^r)²).

`piR_phys` is the component along l = (u^r, u^τ) and `piEta_phys` = τ² Π^{ηη}. Tracelessness
gives r² Π^{φφ} = -(piR_phys + piEta_phys), and orthogonality to u^μ fixes the (τ, r) block,
Π^{ab} = piR_phys l^a l^b.
"""
function shear_tensor_contravariant(
    ur::Float64,
    uτ::Float64,
    r::Float64,
    τ::Float64,
    piR_phys::Float64,
    piEta_phys::Float64,
)
    piPhi_phys = -(piR_phys + piEta_phys)

    invr2  = safe_inv(r * r)
    invτ2  = safe_inv(τ * τ)

    s = piPhi_phys + piEta_phys
    ur2 = ur * ur
    uτ2 = uτ * uτ
    Πtt = -ur2 * s
    Πtr = -(ur * uτ) * s
    Πrr = -uτ2 * s
    Πphph = piPhi_phys * invr2
    Πetaeta = piEta_phys * invτ2


    return (tt=Πtt, tr=Πtr, rr=Πrr, phph=Πphph, etaeta=Πetaeta)
end

  """
      shear_dofs_from_contravariant(ur, uτ, r, τ, Π) -> (piR_phys, piEta_phys)

  Inverse of `shear_tensor_contravariant`, from Π^{φφ}, Π^{ηη} and tracelessness.
  """
  function shear_dofs_from_contravariant(
    ur::Float64,
    uτ::Float64,
    r::Float64,
    τ::Float64,
    Π::NamedTuple,
  )
    piEta_phys = (τ*τ) * Π.etaeta
    piPhi_phys = (r*r) * Π.phph
    piR_phys   = -(piPhi_phys + piEta_phys)
    return (piR_phys, piEta_phys)
  end

  """
      shear_NS_target_contravariant(ur, uτ, r, τ, η, θ, durdr) -> (; tt, tr, rr, phph, etaeta)

  The Navier–Stokes value Π_NS^{μν} = -2η σ^{μν} for shear viscosity `η`, expansion scalar `θ` and
  `durdr` = ∂_r u^r. It uses u^r/r = θ - u^τ/τ - ∂_r u^r, so `θ` must not contain ∂_τ u^τ.
  """
  function shear_NS_target_contravariant(
    ur::Float64,
    uτ::Float64,
    r::Float64,
    τ::Float64,
    η::Float64,
    θ::Float64,
    durdr::Float64,
  )
    invτ = safe_inv(τ)

    uτ_over_τ = uτ * invτ
    ur_over_r = θ - uτ_over_τ - durdr

    σr = durdr      - θ/3
    # mixed φφ component
    σφ = ur_over_r  - θ/3
    ση = uτ_over_τ  - θ/3

    piR_NS_phys   = -2η * σr
    piEta_NS_phys = -2η * ση

    return shear_tensor_contravariant(ur, uτ, r, τ, piR_NS_phys, piEta_NS_phys)
  end

