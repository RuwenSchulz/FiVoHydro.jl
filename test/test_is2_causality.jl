#!/usr/bin/env julia
# test_is2_causality.jl: characteristic speeds of the 5×5 IS2 system over a scan in T and α.
# It requires (a) real eigenvalues, (b) |λ| ≤ 1 in vacuum cells, up to a margin, (c) a rest-frame signal speed ≤ 1,
# which the clamp τ_n ≥ κ/χ in `transport_all` ensures. Exits 0 on pass.

include(joinpath(@__DIR__, "..", "main2IS2.jl"))
using .hydro_current_IS2
using LinearAlgebra
const IS = hydro_current_IS2

function eig_speed(At, Ax)
    F = lu(At; check=false)
    B = issuccess(F) ? (F \ Ax) : (pinv(At) * Ax)
    ev = eigvals(B); cmax = 0.0; allreal = true
    for e in ev
        isfinite(abs(e)) && (cmax = max(cmax, abs(e)))
        abs(imag(e)) > 1e-7*max(1.0, abs(real(e))) && (allreal = false)
    end
    return cmax, allreal
end

function scan(eos, DsT)
    maxrest = 0.0; maxvac = 0.0; nonreal = 0; nvac = 0
    for T in range(0.12, 0.55; length=8), α in range(-8.0, 2.0; length=11)
        tp = IS.transport_all(T, α, DsT, eos)
        At = zeros(5,5); Ax = zeros(5,5); src = zeros(5)
        IS.build_IS2_system!(At, Ax, src, (α,0.0,0.0,0.0,0.0), 3.0, 5.0, 0.0, T,0.0,0.0,0.0,0.0,
            tp.n, tp.dn_dα, tp.dn_dT, tp.κ, tp.τn, tp.τM, tp.ηM, 0.0)
        c, real_ok = eig_speed(copy(At), copy(Ax))   # u^r = 0: rest frame
        real_ok || (nonreal += 1)
        if tp.n >= IS.IS2_VACUUM_N_LO
            maxrest = max(maxrest, c)
        else
            maxvac = max(maxvac, c); nvac += 1
        end
    end
    return maxrest, maxvac, nonreal, nvac
end

allpass = true; fail(m) = (global allpass; allpass = false; println("FAIL: ", m))
maxrest, maxvac, nonreal, nvac = scan(IS.build_eos("lattice"), 0.24)

nvac > 0 || fail("the scan contains no vacuum state, so the vacuum speeds are not tested")
nonreal == 0 || fail("non-real eigenvalues (loss of strong hyperbolicity): $nonreal states")
maxvac <= 1.05 || fail("vacuum cells superluminal: max|λ|=$maxvac")
maxrest <= 1.001 || fail("rest-frame diffusion superluminal (coeff causality fix regressed): v_sig=$maxrest")

println("test_is2_causality: rest-frame max v_sig=$(round(maxrest,digits=4)), ",
        "vacuum max|λ|=$(round(maxvac,digits=4)), all-real=$(nonreal==0)")
println(allpass ? "test_is2_causality: PASS (characterization locked)" : "test_is2_causality: FAIL")
exit(allpass ? 0 : 1)
