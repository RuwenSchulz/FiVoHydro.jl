# src2d/shear2d.jl — the shear tensor π^{μν} in 2+1D Milne coordinates (τ, x, y, η).
#
# Metric g_{μν} = diag(-1, 1, 1, τ²), u^μ = (u^τ, u^x, u^y, 0), ∂_η = 0. Boost invariance gives
# π^{τη} = π^{xη} = π^{yη} = 0. Of the seven remaining components three are independent, after
# three orthogonality relations and the trace condition. Four are stored, one of them redundant:
#
#     pixx = π^{xx},  pixy = π^{xy},  piyy = π^{yy},  pieta = π^η_η = τ² π^{ηη}
#
# The τ-row is always derived from the transverse block, so u_μ π^{μν} = 0 holds exactly.
# Tracelessness is restored by `project_shear_traceless_2d`, which corrects `pieta` alone and so
# keeps the x↔y symmetry exactly. Eliminating π^{xx} would single out one axis.

"""
    shear_tensor_contravariant_2d(ux, uy, uτ, τ, pixx, pixy, piyy, pieta)

The contravariant `π^{μν}` as a NamedTuple with fields `tt, tx, ty, xx, xy, yy, etaeta`. The τ-row
follows from `u_μ π^{μν} = 0`:

    π^{τx} = (u^x π^{xx} + u^y π^{xy}) / u^τ
    π^{τy} = (u^x π^{xy} + u^y π^{yy}) / u^τ
    π^{ττ} = (u^x π^{τx} + u^y π^{τy}) / u^τ

and `π^{ηη} = pieta / τ²`. `π^{ττ}` comes from orthogonality and agrees with the trace only when
the shear is traceless.
"""
@inline function shear_tensor_contravariant_2d(
    ux::Float64, uy::Float64, uτ::Float64, τ::Float64,
    pixx::Float64, pixy::Float64, piyy::Float64, pieta::Float64,
)
    invuτ = safe_inv(uτ)

    Πtx = (ux*pixx + uy*pixy) * invuτ
    Πty = (ux*pixy + uy*piyy) * invuτ
    Πtt = (ux*Πtx + uy*Πty) * invuτ

    Πetaeta = pieta * safe_inv(τ*τ)

    return (tt=Πtt, tx=Πtx, ty=Πty, xx=pixx, xy=pixy, yy=piyy, etaeta=Πetaeta)
end

"""
    shear_constraint_residual_2d(ux, uy, uτ, pixx, pixy, piyy, pieta) -> (absres, relres)

Tracelessness residual `R = g_{μν} π^{μν} = -π^{ττ} + pixx + piyy + pieta` with `π^{ττ}` from
orthogonality, and `|R|` divided by the largest component. It should stay at round-off.
"""
@inline function shear_constraint_residual_2d(
    ux::Float64, uy::Float64, uτ::Float64,
    pixx::Float64, pixy::Float64, piyy::Float64, pieta::Float64,
)
    invuτ = safe_inv(uτ)
    Πtx = (ux*pixx + uy*pixy) * invuτ
    Πty = (ux*pixy + uy*piyy) * invuτ
    Πtt = (ux*Πtx + uy*Πty) * invuτ

    R = -Πtt + pixx + piyy + pieta

    scale = max(abs(Πtt), abs(pixx), abs(piyy), abs(pieta), abs(pixy))
    return R, (scale > TINY ? abs(R)/scale : 0.0)
end

"""
    project_shear_traceless_2d(ux, uy, uτ, pixx, pixy, piyy, pieta) -> (pieta_new, R)

Restore tracelessness through `pieta` alone, `pieta_new = π^{ττ} - pixx - piyy` with `π^{ττ}` from
orthogonality, and return the correction as well. The transverse block is untouched. The
correction is bounded by `|π^{ττ}| ≤ 2 max|π^{ij}|`, and for fast flow `π^{ττ}` can exceed the
transverse components.
"""
@inline function project_shear_traceless_2d(
    ux::Float64, uy::Float64, uτ::Float64,
    pixx::Float64, pixy::Float64, piyy::Float64, pieta::Float64,
)
    invuτ = safe_inv(uτ)
    Πtx = (ux*pixx + uy*pixy) * invuτ
    Πty = (ux*pixy + uy*piyy) * invuτ
    Πtt = (ux*Πtx + uy*Πty) * invuτ

    pieta_new = Πtt - pixx - piyy
    return pieta_new, (pieta_new - pieta)
end

"""
    pixx_from_closure_2d(ux, uy, uτ, pixy, piyy, pieta)

`π^{xx}` eliminated with the trace and orthogonality conditions:

    π^{xx} = [ 2u^xu^y π^{xy} + (u^y)² π^{yy} - (u^τ)²(π^{yy} + pieta) ] / (1 + (u^y)²)

The solver does not use it. The tests check that it returns the stored `π^{xx}`.
"""
@inline function pixx_from_closure_2d(
    ux::Float64, uy::Float64, uτ::Float64,
    pixy::Float64, piyy::Float64, pieta::Float64,
)
    num = 2*ux*uy*pixy + (uy*uy)*piyy - (uτ*uτ)*(piyy + pieta)
    den = 1.0 + uy*uy          # ≥ 1
    return num / den
end

# ---- orthogonality of the diffusion current ----

"""
    nu_tau_2d(ux, uy, uτ, nux, nuy)

`ν^τ = (u^x ν^x + u^y ν^y) / u^τ` from `u_μ ν^μ = 0`.
"""
@inline nu_tau_2d(ux::Float64, uy::Float64, uτ::Float64, nux::Float64, nuy::Float64) =
    (ux*nux + uy*nuy) * safe_inv(uτ)
